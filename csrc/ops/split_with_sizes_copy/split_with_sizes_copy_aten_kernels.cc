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

#include "csrc/ops/split_with_sizes_copy/split_with_sizes_copy_aten_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/resize/resize_aten_kernels.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {

void AtenSplitWithSizesCopyOut(const at::Tensor& self,
                               at::IntArrayRef split_sizes, int64_t dim,
                               at::TensorList out) {
  TT_KERNEL(
      OpName::kSplitWithSizesCopyOut, _,
      (self, IgnoreInCacheKey(split_sizes, "Doesn't affect SHLO"),
       IgnoreInCacheKey(dim, "Doesn't affect SHLO"), out),
      {
        TT_CHECK_THROW(self.dim() > 0, error::kInvalidArgument)
            << "expected input tensor to be at least 1D, got 0D";
        TT_ASSIGN_OR_THROW(const int64_t normalized_dim,
                           SafeWrapDim(dim, self.dim()));
        int64_t split_sizes_sum = 0;
        for (const int64_t size : split_sizes) {
          TT_CHECK_THROW(size >= 0, error::kInvalidArgument)
              << "expected split_sizes entries to be >= 0, got "
              << ToString(split_sizes);
          TT_ASSIGN_OR_THROW(split_sizes_sum, SafeAdd(split_sizes_sum, size));
        }
        const int64_t dim_size = self.size(normalized_dim);
        TT_CHECK_THROW(split_sizes_sum == dim_size, error::kInvalidArgument)
            << "expected split_sizes to sum to " << dim_size
            << " (the input's size at dimension " << normalized_dim << "), got "
            << ToString(split_sizes);
        TT_CHECK_THROW(out.size() == split_sizes.size(),
                       error::kInvalidArgument)
            << "expected out argument of size " << split_sizes.size()
            << ", got size " << out.size();
        for (size_t i = 0; i < out.size(); ++i) {
          TT_THROW_IF_ERROR(ValidateOutDtype(out[i], self.scalar_type(),
                                             /*allow_out_dtype_cast=*/false));
          Dimensions expected_shape = CopyIntVector(self.sizes());
          expected_shape[normalized_dim] = split_sizes[i];
          TT_THROW_IF_ERROR(ResizeTensorIfShapeDiffers(out[i], expected_shape));
        }
        // split_with_sizes_copy is an undocumented op used by PyTorch's
        // fully_shard() wrapper (FSDP2). The default decomposition, found
        // in
        // https://github.com/pytorch/pytorch/blob/main/torch/_decomp/decompositions.py,
        // performs one copy per split. For FSDP2, the input is a 2-d
        // coalesced tensor of shape (fsdp_world_size, -1). The output
        // slices are reshaped into the unsharded parameters. The
        // resulting multi-dimensional reshapes are slow to compile and
        // execute. This implementation does a more performant sequence of
        // slices and concatenations in the 2-d case. The performance
        // benefits might generalize to other dimensionalities, but for
        // simplicity we choose for now to only target the known use case.
        // All outputs are produced by one program on the flattened input, so
        // that the host work grows neither with fsdp_world_size nor with the
        // number of outputs.
        if (normalized_dim == 1 && self.dim() == 2) {
          const int64_t num_rows = self.size(0);
          const int64_t num_cols = self.size(1);
          // With no rows, every output is empty and there is nothing to copy.
          if (num_rows == 0) {
            return;
          }
          // The flat views below need contiguous tensors.
          const bool can_flatten =
              self.is_contiguous() &&
              std::all_of(out.begin(), out.end(), [](const at::Tensor& t) {
                return t.numel() == 0 || t.is_contiguous();
              });
          if (can_flatten) {
            TT_ASSIGN_OR_THROW(
                const mlir::ElementType dtype,
                ConvertTo<mlir::ElementType>(self.scalar_type()));
            const at::Tensor flat_self = self.view(-1);
            std::vector<at::Tensor> flat_outs;
            std::vector<int64_t> starts;
            std::vector<int64_t> sizes;
            int64_t start = 0;
            for (size_t i = 0; i < out.size(); ++i) {
              const int64_t size = split_sizes[i];
              if (size > 0) {
                flat_outs.push_back(out[i].view(-1));
                starts.push_back(start);
                sizes.push_back(size);
              }
              start += size;
            }
            if (flat_outs.empty()) {
              return;
            }
            auto op_builder =
                [num_rows, num_cols, starts, sizes](
                    mlir::MlirOp flat) -> absl::StatusOr<DynamicMlirOpResults> {
              const Indices stride = {1};
              DynamicMlirOpResults results;
              results.reserve(starts.size());
              for (size_t i = 0; i < starts.size(); ++i) {
                std::vector<mlir::MlirOp> rows;
                rows.reserve(num_rows);
                for (int64_t row = 0; row < num_rows; ++row) {
                  const Indices begin = {row * num_cols + starts[i]};
                  const Indices limit = {row * num_cols + starts[i] + sizes[i]};
                  rows.push_back(
                      mlir::stablehlo::Slice(flat, begin, limit, stride));
                }
                results.push_back(
                    mlir::stablehlo::Concatenate(flat.getBuilder(), rows, 0));
              }
              return results;
            };
            OpParamCacheKeys param_keys = OpParamCacheKeys::Empty();
            TT_THROW_IF_ERROR(param_keys.SetParam("num_rows", num_rows));
            TT_THROW_IF_ERROR(param_keys.SetParam("starts", starts));
            TT_THROW_IF_ERROR(param_keys.SetParam("sizes", sizes));
            std::vector<std::vector<int64_t>> out_dims(sizes.size());
            std::vector<absl::Span<const int64_t>> out_dims_spans;
            out_dims_spans.reserve(sizes.size());
            for (size_t i = 0; i < sizes.size(); ++i) {
              out_dims[i] = {num_rows * sizes[i]};
              out_dims_spans.push_back(out_dims[i]);
            }
            const std::vector<mlir::ElementType> out_dtypes(sizes.size(),
                                                            dtype);
            const absl::Span<const mlir::ElementType> out_dtypes_span(
                out_dtypes);
            const absl::Span<const absl::Span<const int64_t>> out_dims_list(
                out_dims_spans);
            TT_THROW_IF_ERROR((DispatchOpOut<1, kDynamicSize>(
                std::move(op_builder), flat_self, flat_outs,
                {.out_dtypes = out_dtypes_span,
                 .out_dims_list = out_dims_list,
                 .op_param_cache_keys = std::move(param_keys)})));
            return;
          }
        }
        // Fallback to naive implementation: multiple copy_
        int64_t start = 0;
        for (size_t i = 0; i < out.size(); ++i) {
          const int64_t size = split_sizes[i];
          out[i].copy_(self.narrow(normalized_dim, start, size));
          start += size;
        }
      });
}

}  // namespace torch_tpu
