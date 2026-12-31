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

#include "csrc/ops/masked_scatter/masked_scatter_aten_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>

#include "ATen/ExpandUtils.h"
#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/common/warnings.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/as_strided/as_strided_aten_kernels.h"
#include "csrc/ops/copy_from/copy_common.h"
#include "csrc/ops/copy_from/tpu_to_cpu.h"
#include "csrc/ops/cumsum/cumsum.h"
#include "csrc/ops/index_select/index_select.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/nonzero/nonzero.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {

namespace {

// A helper struct describing how a mask in the masked_scatter operation
// should partition the input tensor into rows for more efficient
// implementation.
struct RowPartition {
  // Number of trailing dimensions folded into one row.
  int64_t num_folded_trailing_dims;
  // Number of elements per row, i.e. the product of the folded dimensions.
  int64_t row_size;
  // Number of rows, the number of elements divided by `row_size`.
  int64_t num_rows;
};

bool IsBroadcastOrUnitOperandDim(const mlir::ArrayRef<int64_t> operand_shape,
                                 const mlir::ArrayRef<int64_t> bcast_dims,
                                 const int64_t mask_dim) {
  for (size_t i = 0; i < bcast_dims.size(); ++i) {
    if (bcast_dims[i] == mask_dim) {
      return operand_shape[i] == 1;
    }
  }
  return true;
}

// Narrows trailing dimensions of `mask` that were broadcast from size 1 (e.g.
// via `expand_as(inputs_embeds)` lowered to `stablehlo.broadcast_in_dim` in
// `torch.compile`), restoring their size to 1 so `ComputeRowPartition` folds
// whole feature rows instead of decomposing into scalar gathers.
mlir::MlirOp NarrowTrailingBroadcastMask(mlir::MlirOp mask) {
  auto bcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
      mask.getValue().getDefiningOp());
  if (!bcast) {
    return mask;
  }
  const mlir::RankedTensorType mask_type = GetTensorTypeOrDie(mask);
  const mlir::RankedTensorType operand_type =
      mlir::dyn_cast<mlir::RankedTensorType>(bcast.getOperand().getType());
  if (!operand_type || !mask_type.hasStaticShape() ||
      !operand_type.hasStaticShape()) {
    return mask;
  }
  const mlir::ArrayRef<int64_t> mask_shape = mask_type.getShape();
  const mlir::ArrayRef<int64_t> operand_shape = operand_type.getShape();
  const mlir::ArrayRef<int64_t> bcast_dims = bcast.getBroadcastDimensions();
  const int64_t mask_rank = mask_shape.size();

  Dimensions start_indices(mask_rank, 0);
  Dimensions limit_indices = CopyIntVector(mask_shape);
  Strides strides(mask_rank, 1);
  bool narrowed = false;

  for (int64_t d = mask_rank - 1; d >= 0; --d) {
    if (mask_shape[d] <= 1) {
      continue;
    }
    if (!IsBroadcastOrUnitOperandDim(operand_shape, bcast_dims, d)) {
      break;
    }
    limit_indices[d] = 1;
    narrowed = true;
  }

  if (!narrowed) {
    return mask;
  }
  return mlir::stablehlo::Slice(mask, start_indices, limit_indices, strides);
}

// Folds trailing dims where `mask_shape` is 1 into a single contiguous row of
// size `row_size` (e.g. folding a `[B, S, 4096]` tensor with a `[B, S, 1]` mask
// into `B*S` rows of 4096). When `divisible_by > 0`, stops before `row_size`
// would stop evenly dividing `divisible_by`.
[[nodiscard]] RowPartition ComputeRowPartition(
    const mlir::ArrayRef<int64_t> input_shape,
    const mlir::ArrayRef<int64_t> mask_shape, const int64_t divisible_by = 0) {
  const int64_t rank = input_shape.size();
  const int64_t mask_rank = mask_shape.size();
  int64_t num_folded_trailing_dims = 0;
  int64_t row_size = 1;
  for (int64_t i = 0; i < rank; ++i) {
    const int64_t mask_dim = i < mask_rank ? mask_shape[mask_rank - 1 - i] : 1;
    const int64_t next_row_size = row_size * input_shape[rank - 1 - i];
    if (mask_dim != 1 || next_row_size == 0 ||
        (divisible_by > 0 && divisible_by % next_row_size != 0)) {
      break;
    }
    row_size = next_row_size;
    ++num_folded_trailing_dims;
  }
  int64_t numel = 1;
  for (const int64_t dim : input_shape) {
    numel *= dim;
  }
  return RowPartition{.num_folded_trailing_dims = num_folded_trailing_dims,
                      .row_size = row_size,
                      .num_rows = numel / row_size};
}

struct RowMaskAndOffsets {
  // 1-D boolean tensor of shape [num_rows]: true for each selected row.
  mlir::MlirOp row_mask;
  // 1-D int32 tensor of shape [num_rows]: 0-based source row index for each
  // selected row (computed via cumsum(row_mask) - 1; ignored for false rows).
  mlir::MlirOp offsets;
};

// Maps each row of `full_shape` to a boolean (`row_mask`) and the 0-based
// source row index it pairs with (`offsets`), e.g.:
//   row_mask = [False, True, False, True]  ->  offsets = [-1, 0, 0, 1]
absl::StatusOr<RowMaskAndOffsets> BuildRowMaskAndOffsets(
    mlir::MlirOp mask, const mlir::ArrayRef<int64_t> full_shape,
    const RowPartition& partition) {
  const int64_t rank = full_shape.size();
  Dimensions row_mask_shape = CopyIntVector(full_shape);
  for (int64_t i = rank - partition.num_folded_trailing_dims; i < rank; ++i) {
    row_mask_shape[i] = 1;
  }
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp broadcast_mask,
      BroadcastIfNeeded(mask, absl::MakeConstSpan(row_mask_shape)));
  mlir::MlirOp row_mask =
      mlir::stablehlo::Reshape(broadcast_mask, {partition.num_rows});

  // Keep offsets in i32: TPU vector registers cannot materialize i64 prefix
  // sums (`Unsupported conversion from vmreg/vreg to U64`). `BuildCumsumShlo`
  // converts `PRED` to `I32` internally.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp selected_row_count,
                      BuildCumsumShlo(0, mlir::ElementType::I32, row_mask));
  mlir::MlirOp ones =
      MakeConstantLike(selected_row_count, static_cast<int32_t>(1));
  return RowMaskAndOffsets{
      .row_mask = row_mask,
      .offsets = mlir::stablehlo::Subtract(selected_row_count, ones)};
}

// Replaces the elements of `input` that `mask` selects by the leading elements
// of `source`, taken in row-major order.
//
// `mask` is right-aligned against `input`, so its rank must not exceed the rank
// of `input`. Trailing dimensions that `mask` is uniform over are moved as
// whole rows, so a caller holding a mask already expanded to the shape of
// `input` should narrow those dimensions back to size one to avoid a much
// slower scalar gather.
absl::StatusOr<mlir::MlirOp> BuildMaskedScatterShlo(mlir::MlirOp input,
                                                    mlir::MlirOp mask,
                                                    mlir::MlirOp source) {
  mlir::MlirBuilder& builder = input.getBuilder();
  mask = NarrowTrailingBroadcastMask(mask);
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const mlir::RankedTensorType mask_type = GetTensorTypeOrDie(mask);
  const mlir::RankedTensorType source_type = GetTensorTypeOrDie(source);

  const int64_t numel = input_type.getNumElements();
  if (numel == 0) {
    return input;
  }

  // 1. Partition `input` and `source` into rows of the same size.
  const mlir::ArrayRef<int64_t> input_shape = input_type.getShape();
  const RowPartition input_partition =
      ComputeRowPartition(input_shape, mask_type.getShape());
  const int64_t source_numel = source_type.getNumElements();
  const int64_t num_source_rows = source_numel / input_partition.row_size;
  if (num_source_rows == 0) {
    // `source` holds less than a row, so selecting any row would already
    // overrun it, and the gather below needs a non-empty operand.
    return input;
  }

  // 2. Reshape `input` into [num_rows, row_size] and compute per-row offsets.
  // False rows have dummy offsets (-1 before the first True, or the previous
  // True's index); gather clamps -1 to 0, and step 5's select discards False
  // rows anyway.
  mlir::MlirOp input_rows = mlir::stablehlo::Reshape(
      mlir::makeTensorType(builder.getContext(),
                           {input_partition.num_rows, input_partition.row_size},
                           input_type.getElementType()),
      input);
  TT_ASSIGN_OR_RETURN(
      const RowMaskAndOffsets mask_and_offsets,
      BuildRowMaskAndOffsets(mask, input_shape, input_partition));

  // 3. Reshape the source into rows, dropping a partial trailing one. Rows of
  // `source` are consumed in order, one per selected row, so a legal call never
  // reads past its last whole row.
  mlir::MlirOp source_rows = source;
  if (num_source_rows * input_partition.row_size != source_numel) {
    mlir::MlirOp flat_source = mlir::stablehlo::Reshape(
        mlir::makeTensorType(builder.getContext(), {source_numel},
                             source_type.getElementType()),
        source_rows);
    source_rows = mlir::stablehlo::Slice(
        flat_source, Dimensions{0},
        Dimensions{num_source_rows * input_partition.row_size}, Dimensions{1});
  }
  source_rows = mlir::stablehlo::Reshape(
      mlir::makeTensorType(builder.getContext(),
                           {num_source_rows, input_partition.row_size},
                           source_type.getElementType()),
      source_rows);

  // 4. Gather one source row per row of the input.
  mlir::MlirOp gathered_rows;
  const mlir::Type elem_type = input_type.getElementType();
  if (input_partition.row_size >= 128 && num_source_rows > 0 &&
      num_source_rows <= 1024 &&
      (elem_type.isBF16() || elem_type.isF16() || elem_type.isF32())) {
    const mlir::Type i32_type = builder.getOpBuilder().getI32Type();
    const auto mat_i32_type = mlir::makeTensorType(
        builder.getContext(), {input_partition.num_rows, num_source_rows},
        i32_type);
    mlir::MlirOp indices_2d = mlir::stablehlo::BroadcastInDim(
        mat_i32_type, mask_and_offsets.offsets, llvm::ArrayRef<int64_t>{0});
    mlir::MlirOp iota_2d = mlir::stablehlo::Iota(builder, mat_i32_type, 1);
    mlir::MlirOp eq_mask = mlir::stablehlo::Compare(
        indices_2d, iota_2d, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp indicator =
        mlir::stablehlo::ConvertElementType(eq_mask, elem_type);
    auto dot_dims = mlir::stablehlo::DotDimensionNumbersAttr::get(
        &builder.getContext(),
        /*lhs_batching_dimensions=*/{},
        /*rhs_batching_dimensions=*/{},
        /*lhs_contracting_dimensions=*/{1},
        /*rhs_contracting_dimensions=*/{0});
    mlir::ArrayAttr precision_config;
    if (elem_type.isF16() || elem_type.isF32()) {
      const mlir::stablehlo::Precision precisions[2] = {
          mlir::stablehlo::Precision::
              HIGHEST,  // EXPLICIT_PRECISION_OK=one_hot_lhs
          mlir::stablehlo::Precision::
              HIGHEST,  // EXPLICIT_PRECISION_OK=exact_row_gather
      };
      precision_config = mlir::stablehlo::PrecisionConfigAttr::get(
          &builder.getContext(), precisions);
    }
    gathered_rows = mlir::stablehlo::DotGeneral(
        indicator, source_rows, dot_dims, /*precisionConfig=*/precision_config);
  } else {
    gathered_rows =
        BuildIndexSelectShlo(source_rows, 0, mask_and_offsets.offsets);
  }

  // 5. Take the gathered rows where the mask is true, and reshape back.
  mlir::MlirOp row_mask_2d = mlir::stablehlo::BroadcastInDim(
      mlir::makeTensorType(builder.getContext(),
                           {input_partition.num_rows, input_partition.row_size},
                           mask_type.getElementType()),
      mask_and_offsets.row_mask, llvm::ArrayRef<int64_t>{0});
  mlir::MlirOp output_rows =
      mlir::stablehlo::Select(row_mask_2d, gathered_rows, input_rows);

  return mlir::stablehlo::Reshape(input_type, output_rows);
}

// Extracts the elements of `grad_output` selected by `mask` in row-major order,
// pads any remaining positions up to `source_numel` with zeros, and reshapes to
// `sizes_vec`.
absl::StatusOr<mlir::MlirOp> BuildMaskedScatterBackwardShlo(
    mlir::MlirOp grad_output, mlir::MlirOp mask,
    const absl::Span<const int64_t> sizes_vec, const int64_t source_numel,
    const int64_t broadcast_numel) {
  mlir::MlirBuilder& builder = grad_output.getBuilder();
  const mlir::RankedTensorType grad_type = GetTensorTypeOrDie(grad_output);
  const mlir::RankedTensorType raw_mask_type = GetTensorTypeOrDie(mask);
  TT_RET_CHECK(grad_type.hasStaticShape() && raw_mask_type.hasStaticShape(),
               error::kPythonNotImplementedError)
      << "not implemented for inputs with dynamic dimensions";

  const mlir::Type elem_type = grad_type.getElementType();
  if (source_numel == 0) {
    return MakeZeroSizedTensor(builder, elem_type, AsArrayRef(sizes_vec));
  }
  if (broadcast_numel == 0) {
    return MakeConstant(builder, 0, elem_type, AsArrayRef(sizes_vec));
  }

  // Compute the broadcast shape before narrowing so a `broadcast_in_dim` mask
  // cannot shrink trailing dims where `grad_output` has size 1.
  TT_ASSIGN_OR_RETURN(
      const Dimensions broadcast_shape,
      InferSize(grad_type.getShape(), raw_mask_type.getShape()));
  mask = NarrowTrailingBroadcastMask(mask);

  const mlir::ArrayRef<int64_t> broadcast_shape_ref =
      AsArrayRef(absl::MakeConstSpan(broadcast_shape));
  const RowPartition partition = ComputeRowPartition(
      broadcast_shape_ref, GetTensorTypeOrDie(mask).getShape(),
      /*divisible_by=*/source_numel);
  const int64_t num_source_rows = source_numel / partition.row_size;

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp broadcast_grad,
      BroadcastIfNeeded(grad_output, absl::MakeConstSpan(broadcast_shape)));
  mlir::MlirOp grad_rows = mlir::stablehlo::Reshape(
      broadcast_grad, {partition.num_rows, partition.row_size});
  TT_ASSIGN_OR_RETURN(
      const RowMaskAndOffsets mask_and_offsets,
      BuildRowMaskAndOffsets(mask, broadcast_shape_ref, partition));

  // Scatter selected grad rows into a zero buffer of `num_source_rows` rows.
  // Send False rows to index `num_source_rows` (out of bounds), which StableHLO
  // scatter drops as a no-op.
  mlir::MlirOp zero_buf = MakeConstant(builder, 0, elem_type,
                                       {num_source_rows, partition.row_size});
  mlir::MlirOp oob_index = MakeConstantLike(
      mask_and_offsets.offsets, static_cast<int32_t>(num_source_rows));
  mlir::MlirOp safe_pos = mlir::stablehlo::Select(
      mask_and_offsets.row_mask, mask_and_offsets.offsets, oob_index);
  mlir::MlirOp scatter_indices =
      mlir::stablehlo::Reshape(safe_pos, {partition.num_rows, 1});

  const auto scatter_dims = mlir::stablehlo::ScatterDimensionNumbersAttr::get(
      &builder.getContext(),
      /*update_window_dims=*/{1},
      /*inserted_window_dims=*/{0},
      /*input_batching_dims=*/{},
      /*scatter_indices_batching_dims=*/{},
      /*scatter_dims_to_operand_dims=*/{0},
      /*index_vector_dim=*/1);
  const mlir::RankedTensorType scalar_elem_type =
      mlir::RankedTensorType::get({}, elem_type);
  const auto overwrite_body = [scalar_elem_type](mlir::RegionBuilder& rb) {
    [[maybe_unused]] mlir::MlirOp prev_val =
        mlir::Argument(rb, scalar_elem_type);
    mlir::MlirOp update_val = mlir::Argument(rb, scalar_elem_type);
    mlir::stablehlo::Return(rb, {update_val});
  };
  mlir::MlirOp scattered = mlir::stablehlo::Scatter(
      zero_buf, scatter_indices, grad_rows, overwrite_body, scatter_dims)[0];
  return mlir::stablehlo::Reshape(scattered, AsArrayRef(sizes_vec));
}

// Undoes the expansion of `mask` along its trailing dimensions. ATen's
// composite `masked_scatter` expands the mask to the shape of the tensor it
// scatters into, hiding that one mask element covers a whole row;
// `BuildMaskedScatterShlo` and `BuildMaskedScatterBackwardShlo` need the stride
// zero dimensions back at size one. Uses `AsStrided` directly instead of
// `at::Tensor::slice` to avoid nested ATen dispatch inside `TT_KERNEL`.
absl::StatusOr<at::Tensor> NarrowBroadcastTrailingDims(const at::Tensor& mask) {
  if (!IsPrivateUse1Device(mask)) {
    return mask;
  }
  Dimensions narrowed_sizes = CopyIntVector(mask.sizes());
  bool narrowed = false;
  for (int64_t dim = mask.dim() - 1; dim >= 0; --dim) {
    if (mask.size(dim) <= 1) {
      continue;
    }
    if (mask.stride(dim) != 0) {
      break;
    }
    narrowed_sizes[dim] = 1;
    narrowed = true;
  }
  if (!narrowed) {
    return mask;
  }
  return AsStrided(mask, at::IntArrayRef(narrowed_sizes), mask.strides(),
                   mask.storage_offset());
}

template <typename... Tensors>
[[nodiscard]] bool AllOnSameTpuDevice(const at::Tensor& first,
                                      const Tensors&... rest) {
  return IsPrivateUse1Device(first) &&
         ((rest.device() == first.device()) && ...);
}

// Validates that `source_numel` is at least the number of `True` entries in
// `narrowed_mask` after broadcasting to `broadcast_numel` elements.
//
// Counting `True` entries requires a device-to-host sync, so the check only
// runs when debug checks are enabled (and never during FX graph compilation,
// deferred tracing, or an active graph capture), and is skipped whenever
// `source_numel >= broadcast_numel` statically guarantees sufficiency.
absl::Status ValidateSourceSize(const at::Tensor& narrowed_mask,
                                const int64_t broadcast_numel,
                                const int64_t source_numel) {
  if (broadcast_numel == 0 || source_numel >= broadcast_numel) {
    return absl::OkStatus();
  }

  // Skip synchronous device-to-host transfer during compilation/tracing or
  // manual-sync deferral on the calling thread, or while a graph capture is
  // active in the process.
  if (!AllowsHostSyncValidation()) {
    return absl::OkStatus();
  }

  if (!GetEnableDebugChecks()) {
    TT_WARN_ONCE(
        WarningCategory::kCorrectness,
        "Unlike PyTorch on CUDA or CPU, TorchTPU doesn't by default check "
        "that source/sizes has enough elements for the True entries in mask "
        "in masked_scatter_()/masked_scatter_backward(). Set the "
        "TORCH_TPU_ENABLE_DEBUG_CHECKS environment variable to \"1\" to "
        "enable this check, which incurs a performance penalty.");
    return absl::OkStatus();
  }

  auto count_builder =
      [](mlir::MlirOp mask_op) -> absl::StatusOr<mlir::MlirOp> {
    return BuildNonzeroGetOutputSizeShlo(mlir::ElementType::I64, mask_op);
  };
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef count_buf,
      DispatchOp<1>(std::move(count_builder), narrowed_mask,
                    {.op_name = OpName::kNonzeroSize,
                     .out_dtype = mlir::ElementType::I64,
                     .out_dims = Dimensions(),
                     .op_param_cache_keys = OpParamCacheKeys::Empty()}));

  int64_t narrowed_true_count = 0;
  TT_RETURN_IF_ERROR(
      CopyDeviceBufferRefToCpuPtr(count_buf, &narrowed_true_count,
                                  GetTransferSyncMode(/*non_blocking=*/false)));

  // `broadcast_numel > 0` and `narrowed_mask` is expandable to the broadcast
  // shape, so every element of `narrowed_mask` is broadcast
  // `broadcast_numel / narrowed_mask.numel()` times.
  const int64_t broadcast_factor = broadcast_numel / narrowed_mask.numel();
  const int64_t mask_true_count = narrowed_true_count * broadcast_factor;
  TT_RET_CHECK(source_numel >= mask_true_count, error::kInvalidArgument)
      << "expected source to have at least " << mask_true_count
      << " elements for the number of True values in mask, got "
      << source_numel;
  return absl::OkStatus();
}

}  // namespace

at::Tensor AtenMaskedScatterBackward(const at::Tensor& grad_output,
                                     const at::Tensor& mask,
                                     const at::IntArrayRef sizes) {
  TT_KERNEL(
      OpName::kMaskedScatterBackward, param_keys, (grad_output, mask, sizes), {
        TT_ASSIGN_OR_THROW(
            const mlir::ElementType out_dtype,
            ConvertTo<mlir::ElementType>(grad_output.scalar_type()));
        // TPU unpacks the last dim of `float4_e2m1fn_x2` by 2x, and
        // `float8_e8m0fnu` has no zero encoding for zero-padding.
        TT_CHECK_THROW(!IsPackedSubByteType(out_dtype) &&
                           out_dtype != mlir::ElementType::F8E8M0FNU,
                       error::kPythonNotImplementedError)
            << "not implemented for " << ToString(out_dtype);

        TT_CHECK_THROW(mask.scalar_type() == at::kBool, error::kInvalidArgument)
            << "expected Boolean tensor for mask, got "
            << ToString(mask.scalar_type());

        const Dimensions sizes_vec = CopyIntVector(sizes);
        for (const int64_t dim_size : sizes_vec) {
          TT_CHECK_THROW(dim_size >= 0, error::kInvalidArgument)
              << "expected dimension sizes to be >= 0, got " << dim_size;
        }
        TT_ASSIGN_OR_THROW(const int64_t source_numel, NumElements(sizes_vec));
        TT_ASSIGN_OR_THROW(const Dimensions broadcast_shape,
                           InferSize(grad_output.sizes(), mask.sizes()));
        TT_ASSIGN_OR_THROW(const int64_t broadcast_numel,
                           NumElements(broadcast_shape));
        TT_CHECK_THROW(broadcast_numel <= std::numeric_limits<int32_t>::max() &&
                           source_numel <= std::numeric_limits<int32_t>::max(),
                       error::kPythonNotImplementedError)
            << "expected grad_output, mask, and output sizes to contain "
               "at most "
            << std::numeric_limits<int32_t>::max()
            << " elements because masked_scatter_backward uses int32 "
               "offsets, got "
            << std::max(broadcast_numel, source_numel);

        // Only narrow stride-0 trailing dims when `grad_output` already
        // holds the full broadcast shape so we don't shrink a trailing
        // dim whose extent comes from `mask`.
        at::Tensor narrowed_mask = mask;
        if (grad_output.sizes() == absl::MakeConstSpan(broadcast_shape)) {
          TT_ASSIGN_OR_THROW(narrowed_mask, NarrowBroadcastTrailingDims(mask));
        }
        if (AllOnSameTpuDevice(grad_output, narrowed_mask)) {
          TT_THROW_IF_ERROR(
              ValidateSourceSize(narrowed_mask, broadcast_numel, source_numel));
        }

        auto shlo_builder = [sizes_vec, source_numel, broadcast_numel](
                                FixedSizeSpan<mlir::MlirOp, 2> inputs)
            -> absl::StatusOr<mlir::MlirOp> {
          return BuildMaskedScatterBackwardShlo(inputs[0], inputs[1], sizes_vec,
                                                source_numel, broadcast_numel);
        };

        TT_ASSIGN_OR_THROW(
            DeviceBufferRef out_buf,
            (DispatchOp<2>(std::move(shlo_builder),
                           {grad_output, narrowed_mask},
                           {.out_dtype = out_dtype,
                            .out_dims = sizes_vec,
                            .op_param_cache_keys = std::move(param_keys)})));
        return MakeTensor(std::move(out_buf));
      });
}

at::Tensor& AtenMaskedScatter_(at::Tensor& self, const at::Tensor& mask,
                               const at::Tensor& source) {
  TT_KERNEL(OpName::kMaskedScatter_, _, (self, mask, source), {
    TT_ASSIGN_OR_THROW(const auto mask_dtype,
                       ConvertTo<mlir::ElementType>(mask.scalar_type()));
    TT_CHECK_THROW(mask.scalar_type() == at::kBool, error::kInvalidArgument)
        << "expected Boolean tensor for mask, got " << ToString(mask_dtype);

    TT_ASSIGN_OR_THROW(const auto self_dtype,
                       ConvertTo<mlir::ElementType>(self.scalar_type()));
    TT_ASSIGN_OR_THROW(const auto source_dtype,
                       ConvertTo<mlir::ElementType>(source.scalar_type()));
    TT_CHECK_THROW(self_dtype == source_dtype, error::kInvalidArgument)
        << "expected same dtype for self and source,"
        << " got self dtype " << ToString(self_dtype) << " and source dtype "
        << ToString(source_dtype);

    // `masked_scatter_` writes into `self` in place, so the mask has to fit
    // `self` rather than the two being broadcast against each other.
    TT_CHECK_THROW(at::is_expandable_to(mask.sizes(), self.sizes()),
                   error::kInvalidArgument)
        << "expected mask to be broadcastable to self shape, got "
        << mask.sizes() << " vs " << self.sizes();

    TT_CHECK_THROW(self.numel() <= std::numeric_limits<int32_t>::max(),
                   error::kPythonNotImplementedError)
        << "expected the input to contain at most "
        << std::numeric_limits<int32_t>::max()
        << " elements because masked_scatter_ uses int32 source offsets, got "
        << self.numel();

    TT_ASSIGN_OR_THROW(const at::Tensor narrowed_mask,
                       NarrowBroadcastTrailingDims(mask));
    if (AllOnSameTpuDevice(self, narrowed_mask, source)) {
      TT_THROW_IF_ERROR(
          ValidateSourceSize(narrowed_mask, self.numel(), source.numel()));
    }

    TT_ASSIGN_OR_THROW(auto param_keys, *OpParamCacheKeysBuilder());
    Dimensions out_dims = CopyIntVector(self.sizes());

    auto shlo_builder = [](FixedSizeSpan<mlir::MlirOp, 3> inputs)
        -> absl::StatusOr<mlir::MlirOp> {
      // inputs[0]: self, inputs[1]: mask, inputs[2]: source
      return BuildMaskedScatterShlo(inputs[0], inputs[1], inputs[2]);
    };

    TT_THROW_IF_ERROR(DispatchOpOut<3>(
        std::move(shlo_builder), {self, narrowed_mask, source}, self,
        {.out_dtype = self_dtype,
         .out_dims = out_dims,
         .op_param_cache_keys = std::move(param_keys)}));

    return self;
  });
}

}  // namespace torch_tpu
