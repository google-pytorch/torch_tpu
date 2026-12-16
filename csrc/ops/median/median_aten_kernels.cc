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

#include "csrc/ops/median/median_aten_kernels.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <utility>

#include "ATen/core/TensorBody.h"
#include "ATen/native/ReduceOpsUtils.h"
#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/reductions/reductions.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace stablehlo = mlir::stablehlo;

namespace {

struct MedianOutputs {
  mlir::MlirOp values;
  mlir::MlirOp indices;
};

// Computes the median values along `dim` for a tensor of rank >= 1 with
// non-zero elements, either retaining `dim` as size 1 (`kKeepDims`) or dropping
// it (`kDropDims`).
absl::StatusOr<mlir::MlirOp> ComputeMedianValues(mlir::MlirOp input_op,
                                                 const int64_t dim,
                                                 const ReductionMode mode) {
  TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(input_op));
  mlir::MlirBuilder& builder = input_op.getBuilder();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  const mlir::Type element_type = input_type.getElementType();

  auto comparator = [element_type](mlir::RegionBuilder& rb) {
    mlir::OpBuilder& op_builder = rb.getOpBuilder();
    std::optional<llvm::StringRef> compare_type = std::nullopt;
    if (mlir::isa<mlir::FloatType>(element_type)) {
      compare_type = "TOTALORDER";
    }
    stablehlo::buildSortComparisonBody(
        {element_type}, stablehlo::ComparisonDirection::LT, compare_type,
        &rb.getRegion(), &op_builder);
  };
  // StableHLO Sort preserves bounded dynamic dimensions, and XLA's
  // DynamicPadder automatically sorts out-of-bounds padding elements after all
  // in-bounds elements.
  mlir::MlirOp sorted_values = stablehlo::Sort(builder, {input_op}, comparator,
                                               dim, /*is_stable=*/false)[0];

  // Compute lower-median index k = (N - 1) / 2 using logical right shift and
  // slice sorted_values along `dim`, narrowing index math to i32 when the
  // dimension bound fits in int32_t and falling back to i64 otherwise to avoid
  // truncation.
  Dimensions slice_sizes = GetStaticShape(input_op);
  const bool use_i32_indices =
      slice_sizes[dim] <= std::numeric_limits<int32_t>::max();
  slice_sizes[dim] = 1;
  const mlir::Type index_type = use_i32_indices
                                    ? builder.getOpBuilder().getI32Type()
                                    : builder.getOpBuilder().getI64Type();
  mlir::MlirOp dim_size = GetNumElements(input_op, index_type, {dim});
  mlir::MlirOp zero = MakeScalarConstant(builder, int64_t{0}, index_type);
  mlir::MlirOp one = MakeScalarConstant(builder, int64_t{1}, index_type);
  mlir::MlirOp last_idx = stablehlo::Subtract(dim_size, one);
  mlir::MlirOp k = stablehlo::ShiftRightLogical(last_idx, one);

  llvm::SmallVector<mlir::MlirOp, 4> starts(input_type.getRank(), zero);
  starts[dim] = k;
  mlir::MlirOp result = DynamicSlice(sorted_values, starts, slice_sizes);

  if (mlir::isa<mlir::FloatType>(element_type)) {
    // TOTALORDER places valid -NaN at index 0 and valid +NaN at index N - 1
    // (XLA's DynamicPadder keeps all in-bounds elements in [0, N - 1]).
    starts[dim] = zero;
    mlir::MlirOp first_val = DynamicSlice(sorted_values, starts, slice_sizes);
    mlir::MlirOp first_is_nan = stablehlo::Compare(
        first_val, first_val, stablehlo::ComparisonDirection::NE);
    result = stablehlo::Select(first_is_nan, first_val, result);

    starts[dim] = last_idx;
    mlir::MlirOp last_val = DynamicSlice(sorted_values, starts, slice_sizes);
    mlir::MlirOp last_is_nan = stablehlo::Compare(
        last_val, last_val, stablehlo::ComparisonDirection::NE);
    result = stablehlo::Select(last_is_nan, last_val, result);
  }

  if (mode == ReductionMode::kDropDims) {
    return Squeeze(result, {dim});
  }
  return result;
}

// Builds StableHLO ops to compute the global median value of `input_op`.
absl::StatusOr<mlir::MlirOp> BuildMedianValuesShlo(mlir::MlirOp input_op) {
  mlir::MlirBuilder& builder = input_op.getBuilder();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  if (absl::c_linear_search(input_type.getShape(), 0)) {
    mlir::MlirOp nan_f32 =
        MakeScalarConstant(builder, std::numeric_limits<float>::quiet_NaN(),
                           mlir::ElementType::F32);
    return stablehlo::ConvertElementType(nan_f32, input_type.getElementType());
  }
  if (input_type.getRank() == 0) {
    return input_op;
  }
  // TODO(kseven): Remove once Flatten computes dynamic bounds in int64_t
  // (with overflow checks) instead of narrowing to 32-bit int.
  TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(input_op));
  mlir::MlirOp flattened = Flatten(input_op);
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp median,
      ComputeMedianValues(flattened, /*dim=*/0, ReductionMode::kDropDims));
  if (!input_type.hasStaticShape()) {
    // Handle bounded dynamic tensors whose runtime size becomes 0.
    const mlir::Type i64_type = builder.getOpBuilder().getI64Type();
    mlir::MlirOp numel = GetNumElements(input_op, i64_type);
    mlir::MlirOp zero = MakeScalarConstant(builder, int64_t{0}, i64_type);
    mlir::MlirOp is_empty =
        stablehlo::Compare(numel, zero, stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp nan_f32 =
        MakeScalarConstant(builder, std::numeric_limits<float>::quiet_NaN(),
                           mlir::ElementType::F32);
    mlir::MlirOp empty_val =
        stablehlo::ConvertElementType(nan_f32, input_type.getElementType());
    median = stablehlo::Select(is_empty, empty_val, median);
  }
  return median;
}

// Computes the smallest index along `dim` where `matches` is true, using
// `IndexT` for the full-tensor index scan and reduction.
template <typename IndexT>
absl::StatusOr<mlir::MlirOp> BuildFirstMatchIndicesShlo(
    mlir::MlirOp input_op, mlir::MlirOp matches, const int64_t dim,
    const ReductionMode mode, const mlir::Type index_type) {
  mlir::MlirBuilder& builder = input_op.getBuilder();
  constexpr IndexT kMaxIndex = std::numeric_limits<IndexT>::max();

  TT_ASSIGN_OR_RETURN(mlir::MlirOp iota, Iota(input_op, dim, index_type));
  mlir::MlirOp max_index_scalar =
      MakeScalarConstant(builder, kMaxIndex, index_type);
  mlir::MlirOp max_index_like = MakeConstantLike(iota, kMaxIndex);
  mlir::MlirOp candidate_indices =
      stablehlo::Select(matches, iota, max_index_like);

  return BuildReductionShlo(
      candidate_indices, {dim}, index_type, max_index_scalar,
      [index_type](mlir::RegionBuilder& rb) {
        stablehlo::buildReduceBody<stablehlo::MinOp>(index_type, rb.getRegion(),
                                                     rb.getOpBuilder());
      },
      mode);
}

// Builds StableHLO ops to compute the median values and their first-occurrence
// indices along `dim` of `input_op`.
absl::StatusOr<MedianOutputs> BuildMedianDimShlo(const int64_t dim,
                                                 const ReductionMode mode,
                                                 mlir::MlirOp input_op) {
  mlir::MlirBuilder& builder = input_op.getBuilder();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  const mlir::Type element_type = input_type.getElementType();

  if (input_type.getRank() == 0) {
    return MedianOutputs{
        .values = input_op,
        .indices =
            MakeScalarConstant(builder, int64_t{0}, mlir::ElementType::I64),
    };
  }
  if (input_type.hasStaticShape() && input_type.getNumElements() == 0) {
    Dimensions out_shape = CopyIntVector(input_type.getShape());
    if (mode == ReductionMode::kKeepDims) {
      out_shape[dim] = 1;
    } else {
      out_shape.erase(out_shape.begin() + dim);
    }
    TT_ASSIGN_OR_RETURN(mlir::MlirOp empty_values,
                        MakeZeroSizedTensor(builder, element_type,
                                            AsArrayRef<int64_t>(out_shape)));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp empty_indices,
                        MakeZeroSizedTensor(builder, mlir::ElementType::I64,
                                            AsArrayRef<int64_t>(out_shape)));
    return MedianOutputs{.values = empty_values, .indices = empty_indices};
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp values,
                      ComputeMedianValues(input_op, dim, mode));

  // Find the smallest index along `dim` where `input_op` equals the median
  // value (or where both `input_op` and the median value are NaN).
  const Dimensions bcast_dims =
      mode == ReductionMode::kDropDims
          ? GetBatchDimensions(input_type.getRank(), dim)
          : Dimensions{};
  TT_ASSIGN_OR_RETURN(mlir::MlirOp median_bcast,
                      BroadcastIfNeeded(values, input_op, bcast_dims));
  mlir::MlirOp matches = stablehlo::Compare(input_op, median_bcast,
                                            stablehlo::ComparisonDirection::EQ);
  if (mlir::isa<mlir::FloatType>(element_type)) {
    mlir::MlirOp input_is_nan = stablehlo::Compare(
        input_op, input_op, stablehlo::ComparisonDirection::NE);
    mlir::MlirOp median_is_nan = stablehlo::Compare(
        median_bcast, median_bcast, stablehlo::ComparisonDirection::NE);
    mlir::MlirOp both_nan = stablehlo::And(input_is_nan, median_is_nan);
    matches = stablehlo::Or(matches, both_nan);
  }

  // Narrow full-tensor index selection and reduction to i32 when the dimension
  // bound fits in int32_t (since TPU emulates i64 as 32-bit pairs), casting
  // only the reduced output back to i64.
  if (GetStaticShape(input_op)[dim] <= std::numeric_limits<int32_t>::max()) {
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp indices_i32,
        BuildFirstMatchIndicesShlo<int32_t>(
            input_op, matches, dim, mode, builder.getOpBuilder().getI32Type()));
    return MedianOutputs{
        .values = values,
        .indices =
            stablehlo::ConvertElementType(indices_i32, mlir::ElementType::I64),
    };
  }
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp indices,
      BuildFirstMatchIndicesShlo<int64_t>(input_op, matches, dim, mode,
                                          builder.getOpBuilder().getI64Type()));
  return MedianOutputs{.values = values, .indices = indices};
}

[[nodiscard]] bool IsSupportedMedianDimDtype(const at::ScalarType dtype) {
  switch (dtype) {
    case at::ScalarType::Byte:
    case at::ScalarType::Char:
    case at::ScalarType::Short:
    case at::ScalarType::Int:
    case at::ScalarType::Long:
    case at::ScalarType::Half:
    case at::ScalarType::BFloat16:
    case at::ScalarType::Float:
    case at::ScalarType::Double:
      return true;
    default:
      return false;
  }
}

absl::Status ValidateMedianUnaryDtype(const at::Tensor& self) {
  const at::ScalarType dtype = self.scalar_type();
  TT_RET_CHECK(
      dtype == at::ScalarType::Bool || IsSupportedMedianDimDtype(dtype),
      error::kPythonNotImplementedError)
      << "not implemented for " << ToString(dtype);
  return absl::OkStatus();
}

absl::Status ValidateMedianDimDtype(const at::Tensor& self) {
  const at::ScalarType dtype = self.scalar_type();
  TT_RET_CHECK(IsSupportedMedianDimDtype(dtype),
               error::kPythonNotImplementedError)
      << "not implemented for " << ToString(dtype);
  return absl::OkStatus();
}

}  // namespace

at::Tensor AtenMedian(const at::Tensor& self) {
  TT_KERNEL(OpName::kMedian, _, (self), {
    TT_THROW_IF_ERROR(ValidateMedianUnaryDtype(self));
    TT_ASSIGN_OR_THROW(const mlir::ElementType output_dtype,
                       ConvertTo<mlir::ElementType>(self.scalar_type()));

    auto op_builder =
        [](mlir::MlirOp input) -> absl::StatusOr<MlirOpResults<1>> {
      return BuildMedianValuesShlo(input);
    };

    TT_ASSIGN_OR_THROW(
        DeviceBufferRef result,
        DispatchOp<1>(std::move(op_builder), self,
                      {.out_dtype = output_dtype,
                       .out_dims = {},
                       .op_param_cache_keys = OpParamCacheKeys::Empty()}));
    return MakeTensor(std::move(result));
  });
}

std::tuple<at::Tensor&, at::Tensor&> AtenMedianDimValues(const at::Tensor& self,
                                                         const int64_t dim,
                                                         const bool keepdim,
                                                         at::Tensor& values,
                                                         at::Tensor& indices) {
  TT_KERNEL(
      OpName::kMedianDimValues, param_keys,
      (self, dim, keepdim, values, indices), {
        TT_CHECK_THROW(IsPrivateUse1Device(self), error::kInvalidArgument)
            << "expected tensor to be on " << GetPrivateUse1DeviceDebugName()
            << ", got " << self.device();
        TT_CHECK_THROW(IsPrivateUse1Device(values), error::kInvalidArgument)
            << "expected values tensor to be on "
            << GetPrivateUse1DeviceDebugName() << ", got " << values.device();
        TT_CHECK_THROW(IsPrivateUse1Device(indices), error::kInvalidArgument)
            << "expected indices tensor to be on "
            << GetPrivateUse1DeviceDebugName() << ", got " << indices.device();
        TT_THROW_IF_ERROR(ValidateOutDtype(indices, at::kLong,
                                           /*allow_out_dtype_cast=*/false));
        TT_THROW_IF_ERROR(ValidateOutDtype(values, self.scalar_type(),
                                           /*allow_out_dtype_cast=*/false));
        TT_THROW_IF_ERROR(ValidateMedianDimDtype(self));
        TT_ASSIGN_OR_THROW(const int64_t normalized_dim,
                           SafeWrapDim(dim, self.dim()));
        if (self.dim() > 0) {
          TT_CHECK_THROW(self.size(normalized_dim) != 0,
                         error::kPythonIndexError)
              << "expected reduction dim " << normalized_dim
              << " to have non-zero size, got 0";
        }

        const Dimensions output_dims = CopyIntVector(
            at::meta::get_reduction_shape(self, {normalized_dim}, keepdim,
                                          /*allow_empty_dims=*/false));
        TT_ASSIGN_OR_THROW(const mlir::ElementType output_dtype,
                           ConvertTo<mlir::ElementType>(self.scalar_type()));

        const ReductionMode mode =
            keepdim ? ReductionMode::kKeepDims : ReductionMode::kDropDims;
        auto op_builder =
            [normalized_dim,
             mode](mlir::MlirOp input) -> absl::StatusOr<MlirOpResults<2>> {
          TT_ASSIGN_OR_RETURN(MedianOutputs median_outputs,
                              BuildMedianDimShlo(normalized_dim, mode, input));
          return {{median_outputs.values, median_outputs.indices}};
        };

        TT_THROW_IF_ERROR((DispatchOpOut<1, 2>(
            std::move(op_builder), self, {values, indices},
            {.out_dtypes = {output_dtype, mlir::ElementType::I64},
             .out_dims_list = {output_dims, output_dims},
             .op_param_cache_keys = std::move(param_keys)})));
        return {values, indices};
      });
}

}  // namespace torch_tpu
