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

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/ExpandUtils.h"
#include "ATen/core/TensorBody.h"
#include "absl/algorithm/container.h"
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
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"

namespace torch_tpu {

namespace {

// A helper struct describing how a mask in the masked_scatter operation
// should partition the input tensor into rows for more efficient
// implementation.
struct RowPartition {
  // Number of trailing dimensions folded into one row.
  int64_t num_folded_trailing_dims = 0;
  // Number of elements per row, i.e. the product of the folded dimensions.
  int64_t row_size = 1;
};

bool IsBroadcastOrUnitOperandDim(const mlir::RankedTensorType operand_type,
                                 const mlir::ArrayRef<int64_t> bcast_dims,
                                 const int64_t mask_dim) {
  for (size_t i = 0; i < bcast_dims.size(); ++i) {
    if (bcast_dims[i] == mask_dim) {
      return !operand_type.isDynamicDim(i) && operand_type.getDimSize(i) == 1;
    }
  }
  return true;
}

// Narrows trailing static dimensions of `mask` that were broadcast from size 1
// (e.g. via `expand_as(inputs_embeds)` lowered to `stablehlo.broadcast_in_dim`,
// optionally wrapped in `stablehlo.set_dimension_size` by `_dynamic_broadcast`
// in `torch.compile`), restoring their size to 1 so `ComputeRowPartition` folds
// whole feature rows instead of decomposing into scalar gathers.
mlir::MlirOp NarrowTrailingBroadcastMask(mlir::MlirOp mask) {
  mlir::Value cur = mask.getValue();
  while (auto set_dim =
             mlir::dyn_cast_or_null<mlir::stablehlo::SetDimensionSizeOp>(
                 cur.getDefiningOp())) {
    cur = set_dim.getOperand();
  }
  auto bcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
      cur.getDefiningOp());
  if (!bcast) {
    return mask;
  }
  const mlir::RankedTensorType mask_type = GetTensorTypeOrDie(mask);
  const mlir::RankedTensorType operand_type =
      mlir::dyn_cast<mlir::RankedTensorType>(bcast.getOperand().getType());
  if (!operand_type) {
    return mask;
  }
  const Dimensions mask_shape = GetStaticShape(mask);
  const mlir::ArrayRef<int64_t> bcast_dims = bcast.getBroadcastDimensions();
  const int64_t mask_rank = static_cast<int64_t>(mask_shape.size());

  Dimensions start_indices(mask_rank, 0);
  Dimensions limit_indices = mask_shape;
  Strides strides(mask_rank, 1);
  bool narrowed = false;

  for (int64_t d = mask_rank - 1; d >= 0; --d) {
    if (mask_type.isDynamicDim(d)) {
      break;
    }
    if (mask_shape[d] <= 1) {
      continue;
    }
    if (!IsBroadcastOrUnitOperandDim(operand_type, bcast_dims, d)) {
      break;
    }
    limit_indices[d] = 1;
    narrowed = true;
  }

  if (!narrowed) {
    return mask;
  }
  std::vector<std::optional<mlir::MlirOp>> out_runtime_sizes(mask_rank);
  if (!mask_type.hasStaticShape()) {
    for (int64_t d = 0; d < mask_rank; ++d) {
      if (mask_type.isDynamicDim(d)) {
        out_runtime_sizes[d] = mlir::stablehlo::GetDimensionSize(mask, d);
      }
    }
  }
  return Slice(mask, start_indices, limit_indices, strides, out_runtime_sizes);
}

absl::StatusOr<int64_t> ValidateUpperBoundNumelFitsInt32(
    mlir::MlirOp op, const std::string_view name) {
  const Dimensions static_shape = GetStaticShape(op);
  const absl::StatusOr<int64_t> bound_numel = NumElements(static_shape);
  TT_RET_CHECK(
      bound_numel.ok() && *bound_numel <= std::numeric_limits<int32_t>::max(),
      error::kPythonNotImplementedError)
      << "expected the " << name << " upper-bound shape to contain at most "
      << std::numeric_limits<int32_t>::max()
      << " elements because masked_scatter_ uses int32 source offsets, got "
      << ToString(static_shape);
  return *bound_numel;
}

// Calculates how `input_dims` partitions into rows over trailing static
// dimensions where `mask_dims` has static size 1 (including implicit leading
// 1s). Both inputs are already verified non-empty.
RowPartition ComputeRowPartition(const mlir::stablehlo::Dimensions& input_dims,
                                 const mlir::stablehlo::Dimensions& mask_dims) {
  const int64_t rank = static_cast<int64_t>(input_dims.size());
  const int64_t mask_rank = static_cast<int64_t>(mask_dims.size());
  int64_t num_folded_trailing_dims = 0;
  int64_t row_size = 1;
  for (int64_t i = 0; i < rank; ++i) {
    const mlir::stablehlo::DimensionInfo& input_dim = input_dims[rank - 1 - i];
    if (input_dim.boundOp.has_value()) {
      break;
    }
    if (i < mask_rank) {
      const mlir::stablehlo::DimensionInfo& mask_dim =
          mask_dims[mask_rank - 1 - i];
      if (mask_dim.boundOp.has_value() || mask_dim.size != 1) {
        break;
      }
    }
    row_size *= input_dim.size;
    ++num_folded_trailing_dims;
  }
  if (row_size == 1) {
    num_folded_trailing_dims = 0;
  }
  return RowPartition{.num_folded_trailing_dims = num_folded_trailing_dims,
                      .row_size = row_size};
}

// Returns true when `source_dims` has a static trailing suffix whose product
// equals `row_size`, allowing a 2D reshape without slicing a dynamic dimension.
bool HasStaticTrailingRowSize(const mlir::stablehlo::Dimensions& source_dims,
                              const int64_t row_size) {
  int64_t suffix_prod = 1;
  for (int64_t i = static_cast<int64_t>(source_dims.size()) - 1; i >= 0; --i) {
    if (source_dims[i].boundOp.has_value()) {
      return false;
    }
    suffix_prod *= source_dims[i].size;
    if (suffix_prod >= row_size) {
      return suffix_prod == row_size;
    }
  }
  return false;
}

// Reshapes `source` into 2D `[num_source_rows, row_size]`, dropping a partial
// trailing row for static sources. Rows are consumed in order, one per selected
// row, so a legal call never reads past its last whole row.
absl::StatusOr<mlir::MlirOp> ReshapeSourceToRows(
    mlir::MlirOp source, const mlir::RankedTensorType source_type,
    const int64_t source_bound_numel, const int64_t num_source_rows,
    const int64_t row_size) {
  if (source_type.hasStaticShape()) {
    mlir::MlirOp source_rows = source;
    if (num_source_rows * row_size != source_bound_numel) {
      mlir::MlirOp flat_source = Flatten(source_rows);
      source_rows = mlir::stablehlo::Slice(
          flat_source, Dimensions{0}, Dimensions{num_source_rows * row_size},
          Dimensions{1});
    }
    return mlir::stablehlo::Reshape(
        mlir::makeTensorType(source.getContext(), {num_source_rows, row_size},
                             source_type.getElementType()),
        source_rows);
  }
  if (row_size == 1) {
    return Unsqueeze(Flatten(source), 1);
  }
  return ReshapeToStaticDimensions(source, {num_source_rows, row_size});
}

mlir::MlirOp GatherRowsWithDotGeneral(mlir::MlirBuilder& builder,
                                      mlir::MlirOp source_rows,
                                      mlir::MlirOp source_row_indices,
                                      const mlir::Type elem_type,
                                      const mlir::Type i32_type,
                                      const int64_t num_rows,
                                      const int64_t num_source_rows) {
  const auto mat_i32_type = mlir::makeTensorType(
      builder.getContext(), {num_rows, num_source_rows}, i32_type);
  mlir::MlirOp indices_2d = mlir::stablehlo::BroadcastInDim(
      mat_i32_type, source_row_indices, llvm::ArrayRef<int64_t>{0});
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
  return mlir::stablehlo::DotGeneral(indicator, source_rows, dot_dims,
                                     /*precisionConfig=*/precision_config);
}

// Replaces the elements of `input` that `mask` selects by the leading elements
// of `source`, taken in row-major order.
//
// `mask` is right-aligned against `input`, so its rank must not exceed the rank
// of `input`, and callers are expected to have aligned `mask` and `input`
// bounds (matching `BroadcastIfNeeded`). Trailing static dimensions that `mask`
// is uniform over are moved as whole rows (when `source` aligns for dynamic
// sources), so a caller holding a mask already expanded to the shape of `input`
// should narrow those dimensions back to size one to avoid a much slower scalar
// gather.
absl::StatusOr<mlir::MlirOp> BuildMaskedScatterShlo(mlir::MlirOp input,
                                                    mlir::MlirOp mask,
                                                    mlir::MlirOp source) {
  mlir::MlirBuilder& builder = input.getBuilder();
  mask = NarrowTrailingBroadcastMask(mask);
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const mlir::RankedTensorType mask_type = GetTensorTypeOrDie(mask);
  const mlir::RankedTensorType source_type = GetTensorTypeOrDie(source);
  const bool is_static = input_type.hasStaticShape() &&
                         mask_type.hasStaticShape() &&
                         source_type.hasStaticShape();

  if (absl::c_linear_search(GetStaticShape(input), 0) ||
      absl::c_linear_search(GetStaticShape(source), 0)) {
    return input;
  }

  int64_t source_bound_numel = 0;
  if (is_static) {
    source_bound_numel = source_type.getNumElements();
  } else {
    TT_RETURN_IF_ERROR(
        ValidateUpperBoundNumelFitsInt32(input, "input").status());
    TT_ASSIGN_OR_RETURN(source_bound_numel,
                        ValidateUpperBoundNumelFitsInt32(source, "source"));
  }

  // 1. Partition `input` and `source` into rows of the same size.
  const mlir::stablehlo::Dimensions input_dims = GetDimensions(input);
  const int64_t rank = static_cast<int64_t>(input_dims.size());
  RowPartition input_partition =
      ComputeRowPartition(input_dims, GetDimensions(mask));
  if (input_partition.row_size > 1 && !source_type.hasStaticShape() &&
      !HasStaticTrailingRowSize(GetDimensions(source),
                                input_partition.row_size)) {
    input_partition = RowPartition{};
  }
  const int64_t num_source_rows = source_bound_numel / input_partition.row_size;
  if (num_source_rows == 0) {
    // `source` holds less than a row, so selecting any row would already
    // overrun it, and the gather below needs a non-empty operand.
    return input;
  }

  // 2. Reshape the mask into one element per row, broadcasting the mask only
  // along the dimensions that are not folded.
  mlir::stablehlo::Dimensions row_mask_dims = input_dims;
  for (int64_t i = rank - input_partition.num_folded_trailing_dims; i < rank;
       ++i) {
    row_mask_dims[i] = {1};
  }
  TT_ASSIGN_OR_RETURN(mlir::MlirOp row_mask_nd,
                      BroadcastIfNeeded(mask, row_mask_dims));
  mlir::MlirOp row_mask = Flatten(row_mask_nd);

  // 3. Reshape the source into rows.
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp source_rows,
      ReshapeSourceToRows(source, source_type, source_bound_numel,
                          num_source_rows, input_partition.row_size));

  // 4. Convert the row mask from bool to i32 and prefix sum it. Keep the source
  // offsets in i32: TPU vector registers cannot materialize the i64 values with
  // `Unsupported conversion from vmreg/vreg to U64`.
  const mlir::Type i32_type = builder.getOpBuilder().getI32Type();
  mlir::MlirOp row_mask_i32 =
      mlir::stablehlo::ConvertElementType(row_mask, i32_type);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp selected_row_count,
                      BuildCumsumShlo(0, mlir::ElementType::I32, row_mask_i32));

  // 5. Subtract one to make the source row indices zero based. Unselected rows
  // keep the index consumed before them, or -1 before the first selected row;
  // `stablehlo.gather` clamps that and the select below discards the row.
  mlir::MlirOp ones =
      MakeConstantLike(selected_row_count, static_cast<int32_t>(1));
  mlir::MlirOp source_row_indices =
      mlir::stablehlo::Subtract(selected_row_count, ones);

  // 6. Gather one source row per row of the input.
  const mlir::Type elem_type = input_type.getElementType();
  mlir::MlirOp gathered_rows =
      (is_static && input_partition.row_size >= 128 &&
       num_source_rows <= 1024 &&
       (elem_type.isBF16() || elem_type.isF16() || elem_type.isF32()))
          ? GatherRowsWithDotGeneral(
                builder, source_rows, source_row_indices, elem_type, i32_type,
                GetStaticShape(row_mask)[0], num_source_rows)
          : BuildIndexSelectShlo(source_rows, 0, source_row_indices);

  // 7. Reshape before selecting into `input` so `input` is never flattened and
  // the splitting reshape is never the module root.
  // TODO: b/599766844 - Remove this ordering constraint once XLA
  // DynamicPadder's `RewriteDynamicReshapeSplitInput` updates the computation
  // root instruction when rewriting the root.
  mlir::MlirOp gathered = Reshape(gathered_rows, input_dims);
  mlir::MlirOp broadcast_mask = row_mask_nd;
  if (input_partition.num_folded_trailing_dims > 0) {
    TT_ASSIGN_OR_RETURN(broadcast_mask, BroadcastIfNeeded(row_mask_nd, input));
  }
  return mlir::stablehlo::Select(broadcast_mask, gathered, input);
}

// Undoes the expansion of `mask` along its trailing dimensions. ATen's
// composite `masked_scatter` expands the mask to the shape of the tensor it
// scatters into, hiding that one mask element covers a whole row;
// `BuildMaskedScatterShlo` needs the stride zero dimensions back at size one.
at::Tensor NarrowBroadcastTrailingDims(const at::Tensor& mask) {
  at::Tensor narrowed = mask;
  for (int64_t dim = mask.dim() - 1; dim >= 0; --dim) {
    if (mask.size(dim) <= 1) {
      continue;
    }
    if (mask.stride(dim) != 0) {
      break;
    }
    narrowed = narrowed.slice(dim, /*start=*/0, /*end=*/1);
  }
  return narrowed;
}

// Validates that `source` has at least as many elements as the number of `True`
// entries in `mask` after broadcasting to `self.sizes()`.
//
// Counting `True` entries requires a device-to-host sync, so the check only
// runs when debug checks are enabled (and never during FX graph compilation,
// deferred tracing, or an active graph capture), and is skipped whenever
// `source.numel() >= self.numel()` statically guarantees sufficiency.
absl::Status ValidateSourceSize(const at::Tensor& self,
                                const at::Tensor& narrowed_mask,
                                const at::Tensor& source) {
  const int64_t self_numel = self.numel();
  const int64_t source_numel = source.numel();
  if (self_numel == 0 || source_numel >= self_numel) {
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
        "that source has enough elements for the True entries in mask in "
        "masked_scatter_(). Set the TORCH_TPU_ENABLE_DEBUG_CHECKS environment "
        "variable to \"1\" to enable this check, which incurs a performance "
        "penalty.");
    return absl::OkStatus();
  }

  // If any operand is on a non-TPU or mismatched device, let DispatchOpOut
  // report the standard device error rather than failing inside the check.
  if (!IsPrivateUse1Device(self) || !IsPrivateUse1Device(narrowed_mask) ||
      !IsPrivateUse1Device(source) || self.device() != narrowed_mask.device() ||
      self.device() != source.device()) {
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

  // `self_numel > 0` and `narrowed_mask` is expandable to `self`, so every
  // element of `narrowed_mask` is broadcast `self_numel /
  // narrowed_mask.numel()` times.
  const int64_t broadcast_factor = self_numel / narrowed_mask.numel();
  const int64_t mask_true_count = narrowed_true_count * broadcast_factor;
  TT_RET_CHECK(source_numel >= mask_true_count, error::kInvalidArgument)
      << "expected source to have at least " << mask_true_count
      << " elements for the number of True values in mask, got "
      << source_numel;
  return absl::OkStatus();
}

}  // namespace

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

    const at::Tensor narrowed_mask = NarrowBroadcastTrailingDims(mask);
    TT_THROW_IF_ERROR(ValidateSourceSize(self, narrowed_mask, source));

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
