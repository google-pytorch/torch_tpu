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

#include "csrc/ops/roll/roll_aten_kernels.h"

#include <cstdint>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/status/statusor.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

at::Tensor AtenRoll(const at::Tensor& self, at::IntArrayRef shifts,
                    at::IntArrayRef dims) {
  if (dims.empty() && shifts.size() == 1) {
    const at::Tensor flattened = self.flatten();
    const at::Tensor rolled = AtenRoll(flattened, shifts, {0});
    return rolled.view(self.sizes());
  }

  TT_KERNEL(OpName::kRoll, param_keys, (self, shifts, dims), {
    TT_CHECK_THROW(!shifts.empty(), error::kInvalidArgument)
        << "expected shifts to have at least 1 element, got 0";
    TT_CHECK_THROW(shifts.size() == dims.size(), error::kInvalidArgument)
        << "expected shifts to have the same size as dims (" << dims.size()
        << "), got " << shifts.size();
    TT_CHECK_THROW(self.dim() > 0, error::kIndexError)
        << "expected tensor to be at least 1D, got 0D";

    Dimensions normalized_dims;
    normalized_dims.reserve(dims.size());
    for (const int64_t dim : dims) {
      TT_ASSIGN_OR_THROW(const int64_t normalized_dim,
                         SafeWrapDim(dim, self.dim()));
      normalized_dims.push_back(normalized_dim);
    }

    const Indices shifts_vec = CopyIntVector(shifts);

    TT_ASSIGN_OR_THROW(const mlir::ElementType element_type,
                       ConvertTo<mlir::ElementType>(self.scalar_type()));

    auto op_builder = [shifts_vec, normalized_dims](
                          mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
      return Roll(input, shifts_vec, normalized_dims);
    };

    TT_ASSIGN_OR_THROW(
        auto out_buf,
        (DispatchOp<1>(std::move(op_builder), self,
                       {.out_dtype = element_type,
                        .out_dims = CopyIntVector(self.sizes()),
                        .op_param_cache_keys = std::move(param_keys)})));
    TT_ASSIGN_OR_THROW(
        at::Tensor out,
        MakeEmptyTensor(self.sizes(), self.scalar_type(), self.device()));
    TT_THROW_IF_ERROR(AssignBufferToAtTensor(std::move(out_buf), out));
    return out;
  });
}

}  // namespace torch_tpu
