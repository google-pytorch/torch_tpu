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

#include "csrc/ops/index_select/index_select_aten_kernels.h"

#include <cstdint>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/index_select/index_select.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/resize/resize_aten_kernels.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {

namespace {

// Validated dimension, output shape, and element type shared by
// `TpuAtenIndexSelect` and `TpuAtenIndexSelectOut`.
struct IndexSelectSpec {
  int64_t dim = 0;
  Dimensions output_dims;
  mlir::ElementType computation_dtype = {};
};

// Validates shared `index_select` arguments and computes the wrapped dimension
// and output shape for both functional and `out=` variants.
absl::StatusOr<IndexSelectSpec> PrepareIndexSelect(const at::Tensor& self,
                                                   int64_t dim,
                                                   const at::Tensor& index) {
  // Matches PyTorch CPU (TensorAdvancedIndexing.cpp): validate index dtype
  // unconditionally before shape checks.
  TT_RET_CHECK(
      index.scalar_type() == at::kLong || index.scalar_type() == at::kInt,
      error::kInvalidArgument)
      << "expected index dtype to be int32 or int64, got "
      << ToString(index.scalar_type());
  TT_RET_CHECK(index.dim() <= 1, error::kInvalidArgument)
      << "expected index to be 0D or 1D, got shape " << index.sizes();
  TT_ASSIGN_OR_RETURN(dim, SafeWrapDim(dim, self.dim()));

  Dimensions output_dims;
  if (self.dim() == 0) {
    TT_RET_CHECK(index.numel() == 1, error::kInvalidArgument)
        << "expected index to have 1 element for scalar input, got "
        << index.numel();
    output_dims = {};
  } else {
    // Matches PyTorch CPU: 1D self raises IndexError, N-D self raises
    // RuntimeError.
    TT_RET_CHECK(self.size(dim) > 0 || index.numel() == 0,
                 self.dim() == 1 ? error::kIndexError : error::kInvalidArgument)
        << "index is out of bounds for dimension with size 0";
    output_dims = CopyIntVector(self.sizes());
    output_dims[dim] = index.numel();
  }

  TT_ASSIGN_OR_RETURN(  // ERROR_COV_INFEASIBLE=there is no way to pass self
                        // tensor with unsupported dtype to this point. It
                        // errors out earlier.
      const auto computation_dtype,
      ConvertTo<mlir::ElementType>(self.scalar_type()));

  return IndexSelectSpec{
      .dim = dim,
      .output_dims = std::move(output_dims),
      .computation_dtype = computation_dtype,
  };
}

[[nodiscard]] auto MakeIndexSelectBuilder(const int64_t dim) {
  return [dim](FixedSizeSpan<mlir::MlirOp, 2> inputs)
             -> absl::StatusOr<mlir::MlirOp> {
    auto [self_op, index_op] = inputs;
    return BuildIndexSelectShlo(self_op, dim, index_op);
  };
}

absl::StatusOr<DeviceBufferRef> IndexSelect(const at::Tensor& self,
                                            const int64_t dim,
                                            const at::Tensor& index,
                                            OpParamCacheKeys param_keys) {
  TT_ASSIGN_OR_RETURN(const IndexSelectSpec spec,
                      PrepareIndexSelect(self, dim, index));
  return DispatchOp<2>(MakeIndexSelectBuilder(spec.dim), {self, index},
                       {.out_dtype = spec.computation_dtype,
                        .out_dims = spec.output_dims,
                        .op_param_cache_keys = std::move(param_keys)});
}

absl::Status IndexSelectOut(const at::Tensor& self, const int64_t dim,
                            const at::Tensor& index,
                            OpParamCacheKeys param_keys,
                            const at::Tensor& out) {
  TT_RET_CHECK(IsPrivateUse1Device(self) && IsPrivateUse1Device(index) &&
                   IsPrivateUse1Device(out),
               error::kInvalidArgument)
      << "expected all tensors to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << self.device() << ", " << index.device() << ", and "
      << out.device();
  TT_RETURN_IF_ERROR(ValidateOutDtype(out, self.scalar_type(),
                                      /*allow_out_dtype_cast=*/false));
  TT_RETURN_IF_ERROR(ValidateNoOutOverlap(out, {self, index}));

  TT_ASSIGN_OR_RETURN(const IndexSelectSpec spec,
                      PrepareIndexSelect(self, dim, index));
  TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(out, spec.output_dims));
  // All validation and resizing has completed; skip dispatch on empty output
  // (matching CUDA `index_select_out_cuda_impl`).
  if (out.numel() == 0) {
    return absl::OkStatus();
  }
  return DispatchOpOut<2>(MakeIndexSelectBuilder(spec.dim), {self, index}, out,
                          {.out_dtype = spec.computation_dtype,
                           .out_dims = spec.output_dims,
                           .op_param_cache_keys = std::move(param_keys)});
}

}  // namespace

at::Tensor TpuAtenIndexSelect(const at::Tensor& self, int64_t dim,
                              const at::Tensor& index) {
  TT_KERNEL(OpName::kIndexSelect, param_keys, (self, dim, index), {
    TT_ASSIGN_OR_THROW(DeviceBufferRef result_buf,
                       IndexSelect(self, dim, index, std::move(param_keys)));
    return MakeTensor(std::move(result_buf));
  });
}

at::Tensor& TpuAtenIndexSelectOut(const at::Tensor& self, int64_t dim,
                                  const at::Tensor& index, at::Tensor& out) {
  TT_KERNEL(OpName::kIndexSelectOut, param_keys, (self, dim, index, out), {
    TT_THROW_IF_ERROR(
        IndexSelectOut(self, dim, index, std::move(param_keys), out));
    return out;
  });
}

}  // namespace torch_tpu
