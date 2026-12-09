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

#include "csrc/internal/dynamism/dynamism.h"

#include <algorithm>
#include <cstdint>

#include "ATen/core/TensorBody.h"
#include "absl/log/absl_log.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/graph_capture_storage.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"

namespace torch_tpu {

absl::StatusOr<at::Tensor> MarkDynamic(const at::Tensor& tensor,
                                       int64_t dimension, int64_t lower_bound,
                                       int64_t upper_bound) {
  ABSL_VLOG(1) << "[MarkDynamic] Marking dynamic tensor with dim sizes "
               << tensor.sizes() << " on dimension " << dimension
               << " lower_bound " << lower_bound << " upper_bound "
               << upper_bound;
  if (IsGraphCaptureActive() &&
      (GetEagerMode() != EagerMode::kInternalCompileFxGraph ||
       (tensor.has_storage() &&
        IsStorageTrackedByActiveGraphCapture(tensor.storage())))) {
    return TT_ERROR(error::kFailedPrecondition)
           << "cannot mark a tensor dynamic while capturing a graph";
  }
  TT_ASSIGN_OR_RETURN(DeviceBufferRef base_buffer_ref, GetBaseBuffer(tensor));

  TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer_ref, GetBuffer(tensor));

  // Ensure the buffer has already been traversed before mutating its dynamic
  // dimensions for subsequent consumers.
  if (!buffer_ref.is_placeholder() &&
      GetEagerMode() != EagerMode::kInternalCompileFxGraph) {
    TT_RETURN_IF_ERROR(
        Materialize(buffer_ref, MaterializationReason::kExplicitSync));
    TT_RETURN_IF_ERROR(buffer_ref.GetMaterializationFuture().Await());
  }

  auto dynamic_dimensions = buffer_ref.dynamic_dimensions();
  auto it_find = std::find_if(
      dynamic_dimensions.begin(), dynamic_dimensions.end(),
      [dimension](const BoundedDynamicDimension& dynamic_dimension) {
        return dynamic_dimension.dimension == dimension;
      });
  TT_RET_CHECK(
      it_find != dynamic_dimensions.end() || dynamic_dimensions.empty(),
      error::kInvalidArgument)
      << "cannot mark dimension " << dimension
      << " as dynamic, because dimension "
      << dynamic_dimensions.front().dimension
      << " is already marked as dynamic (multiple dynamic dimensions in one "
         "tensor is not yet supported)";
  TT_RETURN_IF_ERROR(
      buffer_ref.MarkDynamic(dimension, lower_bound, upper_bound));

  if (base_buffer_ref == buffer_ref) {
    // The input tensor is not a view tensor, so we can return the input tensor.
    return tensor;
  }
  // The tensor is a view tensor. Create a new tensor holding the new
  // DeviceBufferRef.
  at::Tensor view_tensor = MakeTensor(buffer_ref);
  return view_tensor;
}

absl::StatusOr<absl::Span<const BoundedDynamicDimension>> GetDynamismInfo(
    const at::Tensor& tensor) {
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer_ref, PeekBaseBuffer(tensor));
  // We need a materialized buffer to check for dynamism.
  // However, constants are usually never materialized (or dynamic).
  // If a constant is not dynamic, we will leave it deferred.
  // If a constant is dynamic, it will already have been materialized
  // (see MarkDynamic above).
  // While a graph capture is active, skip materialization and peek at the
  // current slot without tracking: tensors not yet read in capture report
  // their pre-capture bounds (though deferred pre-existing tensors deriving
  // from dynamic inputs may report empty while still failing closed if read in
  // capture via `HasDynamicShape`), captured tensors hold a static placeholder
  // (reporting empty), and pre-capture bounds are restored after capture ends.
  if (!buffer_ref.is_placeholder() && !buffer_ref.is_constant() &&
      GetEagerMode() != EagerMode::kInternalCompileFxGraph &&
      !IsGraphCaptureActive()) {
    TT_RETURN_IF_ERROR(
        Materialize(buffer_ref, MaterializationReason::kExplicitSync));
    TT_RETURN_IF_ERROR(buffer_ref.GetMaterializationFuture().Await());
  }
  return buffer_ref.dynamic_dimensions();
}

}  // namespace torch_tpu
