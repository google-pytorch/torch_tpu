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

#include "csrc/ops/convert_indices/convert_indices_aten_kernels.h"

#include <cstdint>
#include <limits>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/ops/cumsum/cumsum.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/resize/resize_aten_kernels.h"
#include "csrc/ops/scatter/scatter.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

enum class CsrToCooOrder {
  kRowCol,
  kColRow,
};

absl::Status ValidateIndexDtype(const at::Tensor& tensor) {
  const at::ScalarType dtype = tensor.scalar_type();
  const bool is_supported =
      dtype == at::ScalarType::Byte || dtype == at::ScalarType::Char ||
      dtype == at::ScalarType::Short || dtype == at::ScalarType::Int ||
      dtype == at::ScalarType::Long;
  TT_RET_CHECK(is_supported, error::kPythonNotImplementedError)
      << "not implemented for " << ToString(dtype);
  return absl::OkStatus();
}

// Validated by ValidateIndexDtype to be one of u8, i8, i16, i32, or i64.
mlir::ElementType ToWideScatterIndexElementType(
    const mlir::ElementType elem_type) {
  return elem_type == mlir::ElementType::I64 ? mlir::ElementType::I64
                                             : mlir::ElementType::I32;
}

// MakeStaticAtBounds and BuildMaybeSlice pass bounded-dynamic upper bounds to
// StableHLO MakeScalarConstant(..., i32), so reject bounds above INT32_MAX
// before invoking them.
absl::Status ValidateDynamicBoundsFitInt32(mlir::MlirOp op) {
  const mlir::RankedTensorType type = GetTensorTypeOrDie(op);
  const Dimensions static_shape = GetStaticShape(op);
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    if (type.isDynamicDim(dim)) {
      TT_RET_CHECK(static_shape[dim] <= std::numeric_limits<int32_t>::max(),
                   error::kInvalidArgument)
          << "bounded dynamic dimension " << dim << " upper bound "
          << static_shape[dim] << " exceeds int32 maximum";
    }
  }
  return absl::OkStatus();
}

absl::Status FillZerosOut(at::Tensor& out, const at::ScalarType out_dtype,
                          const Dimensions& out_dims,
                          OpParamCacheKeys param_keys) {
  TT_ASSIGN_OR_RETURN(const auto out_elem_type,
                      ConvertTo<mlir::ElementType>(out_dtype));
  auto zero_builder =
      [out_elem_type,
       out_dims](mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
    const mlir::Type elem_type =
        mlir::getElementType(builder.getContext(), out_elem_type);
    return MakeConstant(builder, 0, elem_type, out_dims);
  };
  return DispatchOpOut<0>(std::move(zero_builder), {}, out,
                          {.out_dtype = out_elem_type,
                           .out_dims = out_dims,
                           .op_param_cache_keys = std::move(param_keys)});
}

absl::StatusOr<mlir::MlirOp> BuildCooToCsrShlo(
    mlir::MlirOp self_op, const int64_t size,
    const mlir::ElementType out_elem_type) {
  mlir::MlirBuilder& builder = self_op.getBuilder();
  mlir::RankedTensorType self_type = GetTensorTypeOrDie(self_op);
  if (self_type.getRank() == 0) {
    self_op = mlir::stablehlo::Reshape(self_op, {1});
    self_type = GetTensorTypeOrDie(self_op);
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType self_elem,
                      ConvertTo<mlir::ElementType>(self_type.getElementType()));
  const mlir::ElementType scatter_idx_elem =
      ToWideScatterIndexElementType(self_elem);
  if (self_elem != scatter_idx_elem) {
    const mlir::Type scatter_idx_type =
        mlir::getElementType(builder.getContext(), scatter_idx_elem);
    self_op = mlir::stablehlo::ConvertElementType(self_op, scatter_idx_type);
  }

  TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(self_op));
  const StaticAtBounds static_self = MakeStaticAtBounds(self_op);
  const int64_t nnz_bound = GetStaticShape(static_self.op)[0];
  // Narrow count + prefix-sum math to i32 whenever nnz fits, avoiding X64
  // emulation on TPU.
  const mlir::ElementType comp_elem =
      (nnz_bound <= std::numeric_limits<int32_t>::max())
          ? mlir::ElementType::I32
          : mlir::ElementType::I64;
  const mlir::Type comp_type =
      mlir::getElementType(builder.getContext(), comp_elem);

  mlir::MlirOp zeros_counts = MakeConstant(builder, 0, comp_type, {size});
  mlir::MlirOp ones = MakeConstantLike(static_self.op, 1, comp_elem);
  // Zero out padding beyond a bounded dynamic runtime size so trailing garbage
  // elements cannot contribute to row histograms.
  ones = FillPastRuntimeSizes(ones, MakeConstantLike(ones, 0, comp_elem),
                              static_self.runtime_sizes);
  // Relies on StableHLO scatter silently dropping out-of-range/negative row
  // indices.
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp counts,
      BuildScatterShlo(zeros_counts, /*dim=*/0, static_self.op, ones,
                       ScatterOp::kAdd, comp_elem, ScatterIncludeSelf::kYes));

  TT_ASSIGN_OR_RETURN(mlir::MlirOp prefix_counts,
                      BuildCumsumShlo(/*normalized_dim=*/0, comp_elem, counts));

  const mlir::Type out_mlir_type =
      mlir::getElementType(builder.getContext(), out_elem_type);
  if (comp_elem != out_elem_type) {
    prefix_counts =
        mlir::stablehlo::ConvertElementType(prefix_counts, out_mlir_type);
  }

  mlir::MlirOp zero_prefix = MakeConstant(builder, 0, out_mlir_type, {1});
  return mlir::stablehlo::Concatenate(builder, {zero_prefix, prefix_counts},
                                      /*dim=*/0);
}

// Lowers CSR `crow_indices` into per-entry COO row coordinates.
absl::StatusOr<mlir::MlirOp> BuildCsrRowIndicesShlo(
    mlir::MlirOp crow_op, mlir::MlirOp col_op, const int64_t batch_ndim,
    const mlir::ElementType out_elem_type, const mlir::Type out_mlir_type) {
  // Fast path when crow_op has static last dim 2 (or bounded upper bound 2,
  // nrows <= 1), where every valid non-zero entry belongs to row 0 (and
  // BuildCsrToCooShlo masks all outputs to 0 when runtime crow last dim <= 1).
  if (GetStaticShape(crow_op)[batch_ndim] == 2) {
    return MakeConstantLike(col_op, 0, out_elem_type);
  }

  mlir::MlirBuilder& builder = crow_op.getBuilder();
  TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(crow_op));
  TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(col_op));
  // Each internal boundary crow[..., k] (k in 1..nrows-1) adds +1 at
  // position crow[..., k]; a cumsum along the nnz axis yields
  // row[j] = #{k >= 1 : crow[..., k] <= j} in O(nnz + nrows) time.
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp row_starts,
      BuildMaybeSlice(crow_op, /*dimension=*/batch_ndim, /*left_pad=*/-1,
                      /*right_pad=*/-1));
  const mlir::ElementType row_starts_elem = GetElementTypeOrDie(row_starts);
  const mlir::ElementType scatter_idx_elem =
      ToWideScatterIndexElementType(row_starts_elem);
  if (row_starts_elem != scatter_idx_elem) {
    const mlir::Type scatter_idx_type =
        mlir::getElementType(builder.getContext(), scatter_idx_elem);
    row_starts =
        mlir::stablehlo::ConvertElementType(row_starts, scatter_idx_type);
  }

  const int64_t max_nrows = GetStaticShape(crow_op)[batch_ndim] - 1;
  const mlir::ElementType comp_elem =
      (max_nrows - 1 <= std::numeric_limits<int32_t>::max())
          ? mlir::ElementType::I32
          : mlir::ElementType::I64;
  mlir::MlirOp zeros = MakeConstantLike(col_op, 0, comp_elem);
  const StaticAtBounds static_zeros = MakeStaticAtBounds(zeros);
  const StaticAtBounds static_row_starts = MakeStaticAtBounds(row_starts);
  // Align batch upper bounds when crow_op is wider than col_op;
  // BuildScatterShlo handles the symmetric case where col_op is wider.
  mlir::MlirOp scatter_row_starts =
      (batch_ndim > 0)
          ? SliceBatchDimensions(static_row_starts.op, /*dim=*/batch_ndim,
                                 GetTensorTypeOrDie(static_zeros.op))
          : static_row_starts.op;
  mlir::MlirOp ones = MakeConstantLike(scatter_row_starts, 1, comp_elem);
  ones = FillPastRuntimeSizes(ones, MakeConstantLike(ones, 0, comp_elem),
                              static_row_starts.runtime_sizes);
  // Relies on StableHLO scatter silently dropping out-of-bounds boundaries
  // (e.g. trailing empty rows where crow[..., k] == nnz).
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp scatter_diff,
      BuildScatterShlo(static_zeros.op, /*dim=*/batch_ndim, scatter_row_starts,
                       ones, ScatterOp::kAdd, comp_elem,
                       ScatterIncludeSelf::kYes));
  // Run cumsum on the static-bounded scatter output so BuildScanShlo lowers
  // to native chlo.ScanOp instead of a serial O(nnz) stablehlo.while loop.
  // Prefix sums are causal per batch row, so padded positions and padded
  // batch rows cannot affect in-bounds outputs.
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp static_row_idx,
      BuildCumsumShlo(/*normalized_dim=*/batch_ndim, comp_elem, scatter_diff));
  mlir::MlirOp row_idx =
      RestoreDynamicDimSizes(static_row_idx, static_zeros.runtime_sizes);
  if (comp_elem != out_elem_type) {
    row_idx = mlir::stablehlo::ConvertElementType(row_idx, out_mlir_type);
  }
  return row_idx;
}

absl::StatusOr<mlir::MlirOp> BuildCsrToCooShlo(
    mlir::MlirOp crow_op, mlir::MlirOp col_op,
    const mlir::ElementType out_elem_type, const CsrToCooOrder order) {
  mlir::MlirBuilder& builder = crow_op.getBuilder();
  const mlir::RankedTensorType crow_type = GetTensorTypeOrDie(crow_op);
  const mlir::RankedTensorType col_type = GetTensorTypeOrDie(col_op);
  const int64_t batch_ndim = col_type.getRank() - 1;
  const mlir::Type out_mlir_type =
      mlir::getElementType(builder.getContext(), out_elem_type);

  if (batch_ndim > 0) {
    // Flatten multiplies static/upper-bound extents using unchecked int64_t
    // arithmetic; verify the product fits before flattening batch dims.
    TT_RETURN_IF_ERROR(NumElements(GetStaticShape(col_op)).status());
  }

  auto to_output_row =
      [batch_ndim](mlir::MlirOp coord) -> absl::StatusOr<mlir::MlirOp> {
    if (batch_ndim > 0) {
      coord = Flatten(coord);
    }
    return Unsqueeze(coord, /*dim=*/0);
  };

  // Match PyTorch CPU/CUDA: when nrows == 0 (crow_indices.size(-1) == 1),
  // zero all output coordinates while preserving col_op's dynamic bounds.
  if (GetStaticShape(crow_op)[batch_ndim] == 1) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp zero_row, to_output_row(MakeConstantLike(
                                                   col_op, 0, out_elem_type)));
    const llvm::SmallVector<mlir::MlirOp> zero_rows(batch_ndim + 2, zero_row);
    return mlir::stablehlo::Concatenate(builder, zero_rows, /*dim=*/0);
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp row_idx,
                      BuildCsrRowIndicesShlo(crow_op, col_op, batch_ndim,
                                             out_elem_type, out_mlir_type));

  if (mlir::isa<mlir::ComplexType>(col_type.getElementType())) {
    col_op = mlir::stablehlo::Real(col_op);
  }
  if (GetElementTypeOrDie(col_op) != out_elem_type) {
    col_op = mlir::stablehlo::ConvertElementType(col_op, out_mlir_type);
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp row_row, to_output_row(row_idx));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp col_row, to_output_row(col_op));

  llvm::SmallVector<mlir::MlirOp> rows;
  rows.reserve(batch_ndim + 2);
  for (int64_t d = 0; d < batch_ndim; ++d) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp batch_coord,
                        Iota(col_op, /*iota_dimension=*/d, out_mlir_type));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp batch_row, to_output_row(batch_coord));
    rows.push_back(batch_row);
  }
  if (order == CsrToCooOrder::kColRow) {
    rows.push_back(col_row);
    rows.push_back(row_row);
  } else {
    rows.push_back(row_row);
    rows.push_back(col_row);
  }
  mlir::MlirOp result = mlir::stablehlo::Concatenate(builder, rows, /*dim=*/0);

  if (crow_type.isDynamicDim(batch_ndim)) {
    mlir::MlirOp crow_last_size = GetNumElements(
        crow_op, builder.getOpBuilder().getI32Type(), {batch_ndim});
    mlir::MlirOp one_i32 =
        MakeScalarConstant(builder, 1, builder.getOpBuilder().getI32Type());
    mlir::MlirOp is_empty_rows = mlir::stablehlo::Compare(
        crow_last_size, one_i32, mlir::stablehlo::ComparisonDirection::LE);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp empty_mask,
                        BroadcastIfNeeded(is_empty_rows, result));
    mlir::MlirOp zero_result = MakeConstantLike(result, 0, out_elem_type);
    result = mlir::stablehlo::Select(empty_mask, zero_result, result);
  }
  return result;
}

}  // namespace

at::Tensor& AtenConvertIndicesFromCooToCsrOut(const at::Tensor& self,
                                              const int64_t size,
                                              const bool out_int32,
                                              at::Tensor& out) {
  TT_KERNEL(
      OpName::kConvertIndicesFromCooToCsrOut, param_keys,
      (self, size, out_int32, out), {
        TT_THROW_IF_ERROR(ValidateIndexDtype(self));
        TT_CHECK_THROW(IsPrivateUse1Device(self) && IsPrivateUse1Device(out),
                       error::kInvalidArgument)
            << "expected all tensors to be on "
            << GetPrivateUse1DeviceDebugName() << ", got " << self.device()
            << " and " << out.device();
        const at::ScalarType expected_out_dtype =
            out_int32 ? at::ScalarType::Int : at::ScalarType::Long;
        TT_THROW_IF_ERROR(ValidateOutDtype(out, expected_out_dtype,
                                           /*allow_out_dtype_cast=*/false));
        TT_CHECK_THROW(self.dim() <= 1, error::kInvalidArgument)
            << "expected input to be at most 1D, got " << self.dim() << "D";
        TT_CHECK_THROW(size >= 0, error::kInvalidArgument)
            << "expected size to be >= 0, got " << size;
        TT_THROW_IF_ERROR(ValidateNoOutOverlap(out, {self}));

        TT_ASSIGN_OR_THROW(const int64_t out_size, SafeAdd(size, 1));
        const Dimensions out_dims = {out_size};
        if (size == 0 || self.numel() == 0) {
          TT_THROW_IF_ERROR(FillZerosOut(out, expected_out_dtype, out_dims,
                                         std::move(param_keys)));
          return out;
        }

        TT_ASSIGN_OR_THROW(const auto out_elem_type,
                           ConvertTo<mlir::ElementType>(expected_out_dtype));

        auto op_builder =
            [size, out_elem_type](
                mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
          return BuildCooToCsrShlo(input, size, out_elem_type);
        };

        TT_THROW_IF_ERROR(
            DispatchOpOut<1>(std::move(op_builder), self, out,
                             {.out_dtype = out_elem_type,
                              .out_dims = out_dims,
                              .op_param_cache_keys = std::move(param_keys)}));
        return out;
      });
}

at::Tensor& AtenConvertIndicesFromCsrToCooOut(const at::Tensor& crow_indices,
                                              const at::Tensor& col_indices,
                                              const bool out_int32,
                                              const bool transpose,
                                              at::Tensor& out) {
  TT_KERNEL(
      OpName::kConvertIndicesFromCsrToCooOut, param_keys,
      (crow_indices, col_indices, out_int32, transpose, out), {
        // Upstream dispatches on crow_indices dtype and copies col_indices via
        // copy_, casting non-shell dtypes (bool, uint16, float, float8, etc.)
        // to out while rejecting shell dtypes like float4_e2m1fn_x2.
        TT_THROW_IF_ERROR(ValidateIndexDtype(crow_indices));
        TT_CHECK_THROW(!IsShellDtype(col_indices.scalar_type()),
                       error::kPythonNotImplementedError)
            << "not implemented for " << ToString(col_indices.scalar_type());
        TT_CHECK_THROW(IsPrivateUse1Device(crow_indices) &&
                           IsPrivateUse1Device(col_indices) &&
                           IsPrivateUse1Device(out),
                       error::kInvalidArgument)
            << "expected all tensors to be on "
            << GetPrivateUse1DeviceDebugName() << ", got "
            << crow_indices.device() << ", " << col_indices.device() << ", and "
            << out.device();
        const at::ScalarType expected_out_dtype =
            out_int32 ? at::ScalarType::Int : at::ScalarType::Long;
        TT_THROW_IF_ERROR(ValidateOutDtype(out, expected_out_dtype,
                                           /*allow_out_dtype_cast=*/false));
        TT_CHECK_THROW(crow_indices.dim() == col_indices.dim(),
                       error::kInvalidArgument)
            << "expected crow_indices and col_indices to have the same "
               "rank, got "
            << crow_indices.dim() << "D vs " << col_indices.dim() << "D";
        TT_CHECK_THROW(crow_indices.dim() >= 1, error::kIndexError)
            << "expected crow_indices to be at least 1D, got "
            << crow_indices.dim() << "D";

        const int64_t batch_ndim = crow_indices.dim() - 1;
        TT_CHECK_THROW(crow_indices.sizes().slice(0, batch_ndim) ==
                           col_indices.sizes().slice(0, batch_ndim),
                       error::kInvalidArgument)
            << "expected batch dimensions of crow_indices and "
               "col_indices to match, got "
            << ToString(crow_indices.sizes().slice(0, batch_ndim)) << " vs "
            << ToString(col_indices.sizes().slice(0, batch_ndim));
        TT_THROW_IF_ERROR(
            ValidateNoOutOverlap(out, {crow_indices, col_indices}));

        const int64_t total_nnz = col_indices.numel();
        const Dimensions out_dims = {col_indices.dim() + 1, total_nnz};
        if (total_nnz == 0) {
          TT_THROW_IF_ERROR(ResizeTensorIfShapeDiffers(out, out_dims));
          return out;
        }

        TT_CHECK_THROW(crow_indices.size(-1) >= 1, error::kInvalidArgument)
            << "expected crow_indices last dimension to be >= 1, got "
            << crow_indices.size(-1);

        TT_ASSIGN_OR_THROW(const auto out_elem_type,
                           ConvertTo<mlir::ElementType>(expected_out_dtype));

        const CsrToCooOrder order =
            transpose ? CsrToCooOrder::kColRow : CsrToCooOrder::kRowCol;
        auto op_builder = [out_elem_type,
                           order](FixedSizeSpan<mlir::MlirOp, 2> inputs)
            -> absl::StatusOr<mlir::MlirOp> {
          auto& [crow_op, col_op] = inputs;
          return BuildCsrToCooShlo(crow_op, col_op, out_elem_type, order);
        };

        TT_THROW_IF_ERROR(DispatchOpOut<2>(
            std::move(op_builder), {crow_indices, col_indices}, out,
            {.out_dtype = out_elem_type,
             .out_dims = out_dims,
             .op_param_cache_keys = std::move(param_keys)}));
        return out;
      });
}

}  // namespace torch_tpu
