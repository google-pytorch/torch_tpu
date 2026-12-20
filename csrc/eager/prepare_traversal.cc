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

#include "csrc/eager/prepare_traversal.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <memory>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/traversal.h"

namespace torch_tpu {

absl::StatusOr<PreparedTraversal> PrepareTraversalFromTensors(
    const std::vector<at::Tensor>& result_tensors,
    const std::vector<at::Tensor>& argument_tensors,
    const absl::Span<const int64_t> donated_inputs) {
  TT_RET_CHECK(!result_tensors.empty(), error::kInvalidArgument)
      << "no result tensors provided";

  std::vector<DeviceBufferRef> argument_refs;
  Indices argument_indices;
  argument_refs.reserve(argument_tensors.size());
  argument_indices.reserve(argument_tensors.size());
  for (const at::Tensor& tensor : argument_tensors) {
    // Get the base buffer, not the view; view tensors will always have
    // deferred ops.
    TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer_ref, GetBaseBuffer(tensor),
                        _.SetPrepend()
                            << "failed to get buffer from argument tensor ("
                            << ToString(tensor) << "): ");
    TT_RET_CHECK(!buffer_ref.is_deferred(), error::kInternal)
        << "argument tensor has deferred ops: " << ToString(tensor);

    // Using a vector scan instead of a hashset for deduplication
    // as `argument_tensors` is expected to have few elements (<100).
    const std::vector<DeviceBufferRef>::const_iterator it =
        absl::c_find(argument_refs, buffer_ref);
    if (it == argument_refs.cend()) {
      argument_indices.push_back(argument_refs.size());
      argument_refs.push_back(std::move(buffer_ref));
    } else {
      argument_indices.push_back(std::distance(argument_refs.cbegin(), it));
    }
  }

  const bool has_duplicates = argument_refs.size() < argument_tensors.size();

  std::vector<DeviceBufferRef> result_refs;
  result_refs.reserve(result_tensors.size());
  for (const at::Tensor& tensor : result_tensors) {
    TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer_ref, GetBuffer(tensor),
                        _.SetPrepend()
                            << "failed to get buffer from result tensor ("
                            << ToString(tensor) << "): ");
    TT_RET_CHECK(!buffer_ref.is_materializing(), error::kInternal)
        << "result tensor is already materializing: " << ToString(tensor);
    result_refs.push_back(std::move(buffer_ref));
  }

  TT_ASSIGN_OR_RETURN(std::unique_ptr<Traversal> traversal,
                      Traversal::Create(std::move(result_refs)),
                      _.SetPrepend() << "failed to traverse graph: ");
  traversal->SortByCreationOrder();

  TT_RETURN_IF_ERROR(
      traversal->ValidateAndReorderArguments(std::move(argument_refs)))
          .SetPrepend()
      << "failed to validate and reorder traversal inputs: ";

  // Re-map donated inputs to deduplicated unique base arguments.
  Indices unique_donated_inputs = CopyIntVector(donated_inputs);
  if (has_duplicates && !donated_inputs.empty()) {
    for (int64_t& donated_idx : unique_donated_inputs) {
      if (donated_idx >= 0 &&
          donated_idx < static_cast<int64_t>(argument_indices.size())) {
        donated_idx = argument_indices[donated_idx];
      }
    }
    std::sort(unique_donated_inputs.begin(), unique_donated_inputs.end());
    unique_donated_inputs.erase(
        std::unique(unique_donated_inputs.begin(), unique_donated_inputs.end()),
        unique_donated_inputs.end());
  }

  return PreparedTraversal{
      .traversal = std::move(traversal),
      .argument_indices = std::move(argument_indices),
      .unique_donated_inputs = std::move(unique_donated_inputs),
      .has_duplicates = has_duplicates,
  };
}

}  // namespace torch_tpu
