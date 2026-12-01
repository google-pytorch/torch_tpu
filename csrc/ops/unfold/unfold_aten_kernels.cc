// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "csrc/ops/unfold/unfold_aten_kernels.h"

#include <cstdint>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/empty.h"
#include "absl/algorithm/container.h"
#include "absl/status/statusor.h"
#include "c10/core/SymIntArrayRef.h"
#include "c10/util/Optional.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/as_strided/as_strided_aten_kernels.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/nullary_aten_kernels.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {
namespace {

absl::StatusOr<mlir::MlirOp> BuildUnfoldBackwardShlo(
    mlir::MlirOp grad_in, const SmallInt64Vector& input_sizes,
    int64_t normalized_dim, int64_t size, int64_t step) {
  auto& builder = grad_in.getBuilder();
  auto& op_builder = builder.getOpBuilder();

  const mlir::RankedTensorType grad_in_type = GetTensorTypeOrDie(grad_in);
  const auto grad_in_shape = grad_in_type.getShape();
  const int64_t rank = input_sizes.size();

  SmallInt64Vector permutation;
  int64_t batch = 1;
  for (int i = 0; i < rank; ++i) {
    if (i != normalized_dim) {
      permutation.push_back(i);
      batch *= input_sizes[i];
    }
  }
  permutation.push_back(rank);
  permutation.push_back(normalized_dim);

  const int64_t num_windows = grad_in_shape[normalized_dim];
  const bool is_bool = IsBooleanType(grad_in_type);
  const mlir::Type element_type = grad_in_type.getElementType();
  const mlir::Type compute_element_type =
      is_bool ? static_cast<mlir::Type>(op_builder.getI32Type()) : element_type;

  mlir::MlirOp transposed_grad_in =
      mlir::stablehlo::Transpose(grad_in, permutation);
  mlir::MlirOp reshaped_grad_in =
      mlir::stablehlo::Reshape(transposed_grad_in, {batch, size, num_windows});
  if (is_bool) {
    reshaped_grad_in = mlir::stablehlo::ConvertElementType(
        reshaped_grad_in, compute_element_type);
  }

  mlir::MlirOp iota = mlir::stablehlo::Iota(
      builder, mlir::RankedTensorType::get({size}, op_builder.getI32Type()), 0);
  const mlir::RankedTensorType matrix_type =
      mlir::RankedTensorType::get({size, size}, op_builder.getI32Type());
  mlir::MlirOp iota_row_reshaped = mlir::stablehlo::Reshape(iota, {size, 1});
  mlir::MlirOp iota_row =
      mlir::stablehlo::BroadcastInDim(matrix_type, iota_row_reshaped, {0, 1});
  mlir::MlirOp iota_col_reshaped = mlir::stablehlo::Reshape(iota, {1, size});
  mlir::MlirOp iota_col =
      mlir::stablehlo::BroadcastInDim(matrix_type, iota_col_reshaped, {0, 1});
  mlir::MlirOp identity_bool = mlir::stablehlo::Compare(
      iota_row, iota_col, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp identity =
      mlir::stablehlo::ConvertElementType(identity_bool, compute_element_type);

  mlir::MlirOp weights = mlir::stablehlo::Reshape(identity, {1, size, size});

  const int64_t pad_left = size - 1;
  const int64_t normalized_dim_size = input_sizes[normalized_dim];
  const int64_t pad_right = normalized_dim_size - 1 - (num_windows - 1) * step;

  const mlir::RankedTensorType padding_type =
      mlir::RankedTensorType::get({1, 2}, op_builder.getI64Type());
  const mlir::DenseIntElementsAttr padding_attr =
      mlir::DenseIntElementsAttr::get(padding_type, {pad_left, pad_right});

  const mlir::RankedTensorType conv_output_type = mlir::RankedTensorType::get(
      {batch, 1, normalized_dim_size}, compute_element_type);

  // The weights are exactly 0 or 1, so the convolution only moves and adds the
  // elements of `grad_in`. The default precision would round float32, float16
  // and complex64 elements to bfloat16 on the MXU, so keep their full
  // significand. The weights are exact in bfloat16 and need no extra precision.
  mlir::ArrayAttr precision_config;
  const mlir::ElementType real_dtype =
      RealComponentOf(GetElementTypeOrDie(grad_in));
  if (real_dtype == mlir::ElementType::F32 ||
      real_dtype == mlir::ElementType::F16) {
    const mlir::stablehlo::Precision precisions[2] = {
        mlir::stablehlo::Precision::
            HIGHEST,  // EXPLICIT_PRECISION_OK=exact_unfold_backward
        mlir::stablehlo::Precision::
            DEFAULT,  // EXPLICIT_PRECISION_OK=zero_one_weights
    };
    precision_config = mlir::stablehlo::PrecisionConfigAttr::get(
        &builder.getContext(), precisions);
  }

  mlir::MlirOp conv = mlir::stablehlo::Convolution(
      conv_output_type, reshaped_grad_in, weights,
      mlir::stablehlo::ConvDimensionNumbersAttr::get(
          &builder.getContext(),
          /*inputBatchDimension=*/0,
          /*inputFeatureDimension=*/1,
          /*inputSpatialDimensions=*/{2},
          /*kernelInputFeatureDimension=*/1,
          /*kernelOutputFeatureDimension=*/0,
          /*kernelSpatialDimensions=*/{2},
          /*outputBatchDimension=*/0,
          /*outputFeatureDimension=*/1,
          /*outputSpatialDimensions=*/{2}),
      /*feature_group_count=*/1,
      /*batch_group_count=*/1,
      /*window_strides=*/op_builder.getDenseI64ArrayAttr({1}),
      /*padding=*/padding_attr,
      /*lhs_dilation=*/op_builder.getDenseI64ArrayAttr({step}),
      /*rhs_dilation=*/op_builder.getDenseI64ArrayAttr({1}),
      /*window_reversal=*/op_builder.getDenseBoolArrayAttr({true}),
      /*precision_config=*/precision_config);
  if (is_bool) {
    conv = GetNonzeroMask(conv);
  }

  SmallInt64Vector reshaped_conv_shape;
  for (int i = 0; i < rank; ++i) {
    if (i != normalized_dim) {
      reshaped_conv_shape.push_back(input_sizes[i]);
    }
  }
  reshaped_conv_shape.push_back(normalized_dim_size);

  mlir::MlirOp reshaped_conv =
      mlir::stablehlo::Reshape(conv, reshaped_conv_shape);

  SmallInt64Vector inv_permutation;
  for (int i = 0; i < normalized_dim; ++i) {
    inv_permutation.push_back(i);
  }
  inv_permutation.push_back(rank - 1);
  for (int i = 0; i < rank - 1 - normalized_dim; ++i) {
    inv_permutation.push_back(normalized_dim + i);
  }

  return mlir::stablehlo::Transpose(reshaped_conv, inv_permutation);
}

}  // namespace

at::Tensor AtenUnfold(const at::Tensor& self, int64_t dimension, int64_t size,
                      int64_t step) {
  TT_KERNEL(
      OpName::kUnfold, _,
      (self, IgnoreInCacheKey(dimension, "Delegates to AtenAsStrided"),
       IgnoreInCacheKey(size, "Delegates to AtenAsStrided"),
       IgnoreInCacheKey(step, "Delegates to AtenAsStrided")),
      {
        const bool self_is_scalar = self.dim() == 0;
        at::Tensor self_reshaped = self_is_scalar ? self.unsqueeze(0) : self;
        int64_t dims = self_reshaped.dim();

        TT_CHECK_THROW(step > 0, error::kInvalidArgument)
            << "expected step > 0, got " << step;

        TT_CHECK_THROW(dimension >= -dims && dimension < dims,
                       error::kPythonIndexError)
            << "expected dimension to be in range of [" << -dims << ", "
            << dims - 1 << "] for shape " << self.sizes() << ", got "
            << dimension;

        TT_ASSIGN_OR_THROW(const int64_t normalized_dim,
                           SafeWrapDim(dimension, dims));
        TT_CHECK_THROW(size >= 0, error::kInvalidArgument)
            << "expected size >= 0, got " << size;
        TT_CHECK_THROW(size <= self_reshaped.size(normalized_dim),
                       error::kInvalidArgument)
            << "expected size <= dimension size (shape[" << dimension
            << "]: " << self_reshaped.size(normalized_dim)
            << "), got size: " << size;

        if (self_is_scalar) {
          return size == 0 ? at::empty({0}, self.options()) : self_reshaped;
        }

        // Compute the new layout.
        const int64_t num_windows =
            (self.size(normalized_dim) - size) / step + 1;
        Dimensions new_size = CopyIntVector(self.sizes());
        Strides new_stride = CopyIntVector(self.strides());
        // The unfolded dimension goes from old_size, old_stride
        // to num_windows, old_stride * step.
        new_size[normalized_dim] = num_windows;
        new_stride[normalized_dim] *= step;
        // A new dimension is added with the given size and the same stride as
        // the pre-unfolded dimension.
        new_size.push_back(size);
        new_stride.push_back(self.stride(normalized_dim));

        c10::SymIntArrayRef new_size_sym =
            c10::fromIntArrayRefKnownNonNegative(new_size);
        c10::SymIntArrayRef new_stride_sym =
            c10::fromIntArrayRefKnownNonNegative(new_stride);
        c10::optional<c10::SymInt> storage_offset_sym_opt = c10::nullopt;

        return AtenAsStrided(self, new_size_sym, new_stride_sym,
                             storage_offset_sym_opt);
      });
}

at::Tensor AtenUnfoldBackward(const at::Tensor& grad_in,
                              at::IntArrayRef input_sizes, int64_t dimension,
                              int64_t size, int64_t step) {
  TT_KERNEL(
      OpName::kUnfoldBackward, param_keys,
      (grad_in, input_sizes, dimension, size, step), {
        TT_CHECK_THROW(step > 0, error::kInvalidArgument)
            << "expected step > 0, got " << step;
        TT_CHECK_THROW(
            absl::c_all_of(input_sizes,
                           [](int64_t dim_size) { return dim_size >= 0; }),
            error::kInvalidArgument)
            << "expected all input_sizes to be >= 0, got "
            << ToString(input_sizes);
        TT_CHECK_THROW(size >= 0, error::kInvalidArgument)
            << "expected size >= 0, got " << size;
        TT_ASSIGN_OR_THROW(const int64_t normalized_dim,
                           SafeWrapDim(dimension, input_sizes.size()));

        const int64_t max_size =
            input_sizes.empty() ? 1 : input_sizes[normalized_dim];
        TT_CHECK_THROW(size <= max_size, error::kInvalidArgument)
            << "expected size <= dimension size (" << max_size << "), got "
            << size;

        Dimensions expected_grad_shape;
        if (input_sizes.empty()) {
          expected_grad_shape.push_back(size);
        } else {
          expected_grad_shape = CopyIntVector(input_sizes);
          TT_ASSIGN_OR_THROW(
              expected_grad_shape[normalized_dim],
              SafeAdd((input_sizes[normalized_dim] - size) / step, 1));
          expected_grad_shape.push_back(size);
        }
        TT_CHECK_THROW(absl::c_equal(grad_in.sizes(), expected_grad_shape),
                       error::kInvalidArgument)
            << "expected grad_in shape " << ToString(expected_grad_shape)
            << ", got " << ToString(grad_in.sizes());

        TT_ASSIGN_OR_THROW(const mlir::ElementType elem_type,
                           ConvertTo<mlir::ElementType>(grad_in.scalar_type()));

        if (grad_in.numel() == 0) {
          // Covers empty dimensions and size == 0 (including 0D scalars),
          // emitting a zero tensor directly in SHLO without calling
          // AtenEfficientZeroTensor (which triggers CompositeOpCheck).
          auto zero_builder =
              [out_sizes = CopyIntVector(input_sizes), elem_type](
                  mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
            mlir::RankedTensorType type = mlir::makeTensorType(
                builder.getContext(), out_sizes, elem_type);
            return MakeConstant(builder, 0.0, type);
          };
          return ApplyNullaryOp(std::move(zero_builder), grad_in.scalar_type(),
                                input_sizes, std::move(param_keys));
        }

        if (input_sizes.empty()) {
          // The forward pass unsqueezed the scalar to [1] to extract windows of
          // size 1. Reshape [1] -> [] directly to avoid delegating to
          // squeeze(0) / as_strided.
          auto squeeze_builder =
              [](mlir::MlirOp grad_in) -> absl::StatusOr<mlir::MlirOp> {
            return mlir::stablehlo::Reshape(grad_in, {});
          };
          TT_ASSIGN_OR_THROW(
              DeviceBufferRef result,
              DispatchOp<1>(std::move(squeeze_builder), {grad_in},
                            {.out_dtype = elem_type,
                             .out_dims = {},
                             .op_param_cache_keys = std::move(param_keys)}));
          return MakeTensor(std::move(result));
        }

        Dimensions out_dims = CopyIntVector(input_sizes);

        auto op_builder = [input_sizes = CopyIntVector(input_sizes),
                           normalized_dim, size, step](mlir::MlirOp grad_in) {
          return BuildUnfoldBackwardShlo(grad_in, input_sizes, normalized_dim,
                                         size, step);
        };

        TT_ASSIGN_OR_THROW(
            DeviceBufferRef result,
            DispatchOp<1>(std::move(op_builder), {grad_in},
                          {.out_dtype = elem_type,
                           .out_dims = std::move(out_dims),
                           .op_param_cache_keys = std::move(param_keys)}));

        return MakeTensor(std::move(result));
      });
}

}  // namespace torch_tpu
