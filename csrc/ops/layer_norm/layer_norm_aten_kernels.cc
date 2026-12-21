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

#include "csrc/ops/layer_norm/layer_norm_aten_kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBase.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/util/Optional.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/layer_norm/layer_norm.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

absl::Status ValidateInputDtypes(const at::Tensor& input,
                                 const std::optional<at::Tensor>& weight,
                                 const std::optional<at::Tensor>& bias) {
  TT_RET_CHECK(IsFloatingPoint(input), error::kInvalidArgument)
      << "expected the input dtype to be floating point, got "
      << ToString(input.scalar_type());
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(input));

  // The parameters may have a different floating point dtype than the input
  // (e.g. float32 parameters with a bfloat16 input under autocast), but must
  // not be silently converted from a non-floating point dtype.
  if (weight.has_value()) {
    TT_RET_CHECK(IsFloatingPoint(*weight), error::kInvalidArgument)
        << "expected the weight dtype to be floating point, got "
        << ToString(weight->scalar_type());
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(*weight));
  }

  if (bias.has_value()) {
    TT_RET_CHECK(IsFloatingPoint(*bias), error::kInvalidArgument)
        << "expected the bias dtype to be floating point, got "
        << ToString(bias->scalar_type());
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(*bias));
  }

  return absl::OkStatus();
}

absl::Status ValidateInputShapes(const at::Tensor& input,
                                 const at::IntArrayRef normalized_shape,
                                 const std::optional<at::Tensor>& weight,
                                 const std::optional<at::Tensor>& bias) {
  TT_RET_CHECK(!normalized_shape.empty(), error::kInvalidArgument)
      << "the normalized shape must have >= 1 dimensions";

  TT_RET_CHECK(normalized_shape.size() <= input.dim(), error::kInvalidArgument)
      << "expected the normalized shape to have <= " << input.dim()
      << " dimensions, got " << normalized_shape.size()
      << " dimensions of shape " << ToString(normalized_shape);

  const int64_t axis =
      input.dim() - static_cast<int64_t>(normalized_shape.size());
  for (size_t i = 0; i < normalized_shape.size(); ++i) {
    TT_RET_CHECK(input.size(axis + i) == normalized_shape[i],
                 error::kInvalidArgument)
        << "expected trailing dimensions of input to match normalized_shape "
        << ToString(normalized_shape) << ", got input shape "
        << ToString(input.sizes());
  }

  TT_RET_CHECK(!weight.has_value() || weight->sizes() == normalized_shape,
               error::kInvalidArgument)
      << "expected weight to have shape " << ToString(normalized_shape)
      << ", got " << ToString(weight->sizes());

  TT_RET_CHECK(!bias.has_value() || bias->sizes() == normalized_shape,
               error::kInvalidArgument)
      << "expected bias to have shape " << ToString(normalized_shape)
      << ", got " << ToString(bias->sizes());

  return absl::OkStatus();
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenNativeLayerNorm(
    const at::Tensor& input, const at::IntArrayRef normalized_shape,
    const c10::optional<at::Tensor>& weight_opt,
    const c10::optional<at::Tensor>& bias_opt, const double eps) {
  TT_KERNEL(
      OpName::kLayerNorm, param_keys,
      (input, normalized_shape, weight_opt, bias_opt, eps), {
        const auto sanitized_weight = SanitizeOptionalTensor(weight_opt);
        const auto sanitized_bias = SanitizeOptionalTensor(bias_opt);
        TT_THROW_IF_ERROR(
            ValidateInputDtypes(input, sanitized_weight, sanitized_bias));
        TT_THROW_IF_ERROR(ValidateInputShapes(
            input, normalized_shape, sanitized_weight, sanitized_bias));

        const bool has_weight = sanitized_weight.has_value();
        const bool has_bias = sanitized_bias.has_value();
        const size_t normalized_shape_dims = normalized_shape.size();

        auto op_builder = [has_weight, has_bias, normalized_shape_dims, eps](
                              absl::Span<const mlir::MlirOp> inputs,
                              mlir::MlirBuilder& builder)
            -> absl::StatusOr<MlirOpResults<3>> {
          LayerNormShloResults results;
          std::optional<mlir::MlirOp> weight_op;
          std::optional<mlir::MlirOp> bias_op;
          if (has_weight && has_bias) {
            ABSL_CHECK_EQ(  // CRASH_OK=Input not set correctly by the backend.
                inputs.size(), 3);
            weight_op = inputs[1];
            bias_op = inputs[2];
          } else if (has_weight) {
            ABSL_CHECK_EQ(  // CRASH_OK=Input not set correctly by the backend.
                inputs.size(), 2);
            weight_op = inputs[1];
          } else if (has_bias) {
            ABSL_CHECK_EQ(  // CRASH_OK=Input not set correctly by the backend.
                inputs.size(), 2);
            bias_op = inputs[1];
          }
          auto input_op = inputs[0];
          TT_ASSIGN_OR_RETURN(results,
                              BuildLayerNormShlo(input_op, weight_op, bias_op,
                                                 normalized_shape_dims, eps));

          return {{results.normalized_values, results.mean,
                   results.reciprocal_std}};
        };

        // Get output dtype and output dims.
        TT_ASSIGN_OR_THROW(const auto output_dtype,
                           ConvertTo<mlir::ElementType>(input.scalar_type()));
        mlir::ElementType stats_dtype = output_dtype;
        if (output_dtype != mlir::ElementType::F32 &&
            output_dtype != mlir::ElementType::F64) {
          stats_dtype = mlir::ElementType::F32;
        }

        const at::IntArrayRef input_sizes = input.sizes();
        const size_t input_dims = input_sizes.size();
        Dimensions output_dims = CopyIntVector(input_sizes);

        // The StableHLO reduction op will remove all normalized dimensions, but
        // PyTorch expects the dimensions to be retained as size 1.
        // We return a DeviceBufferRef without these size-1 dimensions, wrapped
        // in an at::Tensor with them. Future uses will prepend view logic
        // as necessary to get the desired shape.
        Dimensions mean_rstd_buffer_shape;
        Dimensions mean_rstd_tensor_shape;
        mean_rstd_buffer_shape.reserve(input_dims - normalized_shape_dims);
        mean_rstd_tensor_shape.reserve(input_dims);
        for (int i = 0; i < input_dims - normalized_shape_dims; ++i) {
          mean_rstd_buffer_shape.push_back(input_sizes[i]);
          mean_rstd_tensor_shape.push_back(input_sizes[i]);
        }
        for (int i = input_dims - normalized_shape_dims; i < input_dims; ++i) {
          mean_rstd_tensor_shape.push_back(1);
        }

        // Build inputs for the op.
        std::vector<at::Tensor> inputs = {input};
        if (has_weight) {
          inputs.push_back(*sanitized_weight);
        }
        if (has_bias) {
          inputs.push_back(*sanitized_bias);
        }
        const auto elem_dtype = output_dtype;
        const auto stats_elem_dtype = stats_dtype;
        TT_ASSIGN_OR_THROW(
            (auto [output_buf, mean_buf, rstd_buf]),
            (DispatchOp<kDynamicSize, 3>(
                std::move(op_builder), inputs,
                {.out_dtypes = {elem_dtype, stats_elem_dtype, stats_elem_dtype},
                 .out_dims_list = {output_dims, mean_rstd_buffer_shape,
                                   mean_rstd_buffer_shape},
                 .op_param_cache_keys = std::move(param_keys)})));
        return {
            MakeTensor(std::move(output_buf)),
            MakeTensor(std::move(mean_buf)).reshape(mean_rstd_tensor_shape),
            MakeTensor(std::move(rstd_buf)).reshape(mean_rstd_tensor_shape)};
      });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenLayerNormBackward(
    const at::Tensor& dY, const at::Tensor& input,
    at::IntArrayRef normalized_shape, const at::Tensor& mean,
    const at::Tensor& rstd, const std::optional<at::Tensor>& weight_opt,
    const std::optional<at::Tensor>& bias_opt,
    std::array<bool, 3> grad_input_mask) {
  TT_KERNEL(
      OpName::kNativeLayerNormBackward, param_keys,
      (dY, input, normalized_shape, mean, rstd, weight_opt, bias_opt,
       grad_input_mask),
      {
        // Alias input to x, for readability.
        const at::Tensor& x = input;

        // Note that bias is not an input to the backward compute.
        // We just need to know if it was present, in order to compute dbeta
        // from dy.
        const auto sanitized_bias = SanitizeOptionalTensor(bias_opt);
        const auto sanitized_weight = SanitizeOptionalTensor(weight_opt);
        TT_THROW_IF_ERROR(
            ValidateInputDtypes(x, sanitized_weight, sanitized_bias));
        TT_CHECK_THROW(dY.scalar_type() == x.scalar_type(),
                       error::kInvalidArgument)
            << "expected grad_out dtype to match input dtype "
            << ToString(x.scalar_type()) << ", got "
            << ToString(dY.scalar_type());
        const at::ScalarType stats_dtype =
            InferComputationDtype(x.scalar_type());
        const bool stats_allows_input_dtype = stats_dtype != x.scalar_type();
        TT_CHECK_THROW(mean.scalar_type() == stats_dtype ||
                           mean.scalar_type() == x.scalar_type(),
                       error::kInvalidArgument)
            << "expected mean dtype to be " << ToString(stats_dtype)
            << (stats_allows_input_dtype ? " or " : "")
            << (stats_allows_input_dtype ? ToString(x.scalar_type())
                                         : std::string_view{})
            << ", got " << ToString(mean.scalar_type());
        TT_CHECK_THROW(rstd.scalar_type() == stats_dtype ||
                           rstd.scalar_type() == x.scalar_type(),
                       error::kInvalidArgument)
            << "expected rstd dtype to be " << ToString(stats_dtype)
            << (stats_allows_input_dtype ? " or " : "")
            << (stats_allows_input_dtype ? ToString(x.scalar_type())
                                         : std::string_view{})
            << ", got " << ToString(rstd.scalar_type());
        TT_THROW_IF_ERROR(ValidateInputShapes(
            x, normalized_shape, sanitized_weight, sanitized_bias));
        TT_CHECK_THROW(dY.sizes() == x.sizes(), error::kInvalidArgument)
            << "expected grad_out shape to match input shape "
            << ToString(x.sizes()) << ", got " << ToString(dY.sizes());
        const size_t norm_dims = normalized_shape.size();
        const size_t x_dims = x.dim();
        Dimensions expected_stats_shape;
        expected_stats_shape.reserve(x_dims);
        for (size_t i = 0; i < x_dims - norm_dims; ++i) {
          expected_stats_shape.push_back(x.size(i));
        }
        for (size_t i = x_dims - norm_dims; i < x_dims; ++i) {
          expected_stats_shape.push_back(1);
        }
        TT_CHECK_THROW(mean.sizes() == expected_stats_shape,
                       error::kInvalidArgument)
            << "expected mean to have shape " << ToString(expected_stats_shape)
            << ", got " << ToString(mean.sizes());
        TT_CHECK_THROW(rstd.sizes() == expected_stats_shape,
                       error::kInvalidArgument)
            << "expected rstd to have shape " << ToString(expected_stats_shape)
            << ", got " << ToString(rstd.sizes());

        const bool compute_dbeta = sanitized_bias.has_value();
        const bool has_weight = sanitized_weight.has_value();

        // Get output dtypes. The parameter gradients have the dtypes of the
        // parameters, which may differ from the input dtype (e.g. under
        // autocast).
        TT_ASSIGN_OR_THROW(const auto output_dtype,
                           ConvertTo<mlir::ElementType>(x.scalar_type()));
        mlir::ElementType grad_weight_dtype = output_dtype;
        if (has_weight) {
          TT_ASSIGN_OR_THROW(
              grad_weight_dtype,
              ConvertTo<mlir::ElementType>(sanitized_weight->scalar_type()));
        }
        std::optional<mlir::ElementType> bias_dtype;
        if (compute_dbeta) {
          TT_ASSIGN_OR_THROW(bias_dtype, ConvertTo<mlir::ElementType>(
                                             sanitized_bias->scalar_type()));
        }

        Dimensions normalized_shape_vec = CopyIntVector(normalized_shape);
        // Builds all the gradients. Each op below returns some of them, and XLA
        // removes the computation of the others.
        const auto build_gradients =
            [has_weight, bias_dtype,
             normalized_shape_vec](absl::Span<const mlir::MlirOp> inputs)
            -> absl::StatusOr<LayerNormBackwardShloResults> {
          std::optional<mlir::MlirOp> weight_op;
          auto dy = inputs[0];
          auto x = inputs[1];
          auto mean = inputs[2];
          auto rstd = inputs[3];
          if (has_weight) {
            ABSL_CHECK_EQ(  // CRASH_OK=Input not set correctly by the backend.
                inputs.size(), 5);
            weight_op = inputs[4];
          } else {
            ABSL_CHECK_EQ(  // CRASH_OK=Input not set correctly by the backend.
                inputs.size(), 4);
          }

          return BuildLayerNormBackwardShlo(dy, x, mean, rstd, weight_op,
                                            normalized_shape_vec, bias_dtype);
        };

        const auto elem_dtype = output_dtype;

        Dimensions input_dims = CopyIntVector(x.sizes());

        // Build inputs for the op.
        std::vector<at::Tensor> inputs = {dY, x, mean, rstd};
        if (has_weight) {
          inputs.push_back(*sanitized_weight);
        }

        // The input gradient is dispatched as its own op, apart from the
        // parameter gradients. The outputs of one op share a
        // `DeviceBufferList`, which frees its device memory only when all of
        // them are dead, so a single op would keep the activation-sized input
        // gradient allocated for as long as a parameter's `.grad` lives. The
        // parameter gradients are small, so they share an op.
        at::Tensor grad_input;  // UNINITIALIZED_TENSOR_OK
        if (grad_input_mask[0]) {
          // The "gradient" key tells the two ops apart in the compilation
          // cache. The key also holds the whole `grad_input_mask`, although
          // neither op depends on it.
          OpParamCacheKeys grad_input_keys = param_keys.Clone();
          TT_THROW_IF_ERROR(grad_input_keys.SetParam("gradient", "input"));
          auto op_builder =
              [build_gradients](
                  absl::Span<const mlir::MlirOp> mlir_inputs,
                  mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
            TT_ASSIGN_OR_RETURN(LayerNormBackwardShloResults results,
                                build_gradients(mlir_inputs));
            return results.grad_input;
          };
          TT_ASSIGN_OR_THROW(
              DeviceBufferRef grad_input_buf,
              DispatchOp<kDynamicSize>(
                  std::move(op_builder), inputs,
                  {.out_dtype = elem_dtype,
                   .out_dims = input_dims,
                   .op_param_cache_keys = std::move(grad_input_keys)}));
          grad_input = MakeTensor(std::move(grad_input_buf));
        }

        at::Tensor grad_weight;  // UNINITIALIZED_TENSOR_OK
        at::Tensor grad_bias;    // UNINITIALIZED_TENSOR_OK
        const bool return_grad_weight = grad_input_mask[1] && has_weight;
        const bool return_grad_bias = grad_input_mask[2] && compute_dbeta;
        if (return_grad_weight || return_grad_bias) {
          TT_THROW_IF_ERROR(param_keys.SetParam("gradient", "parameters"));
          auto op_builder = [build_gradients](
                                absl::Span<const mlir::MlirOp> mlir_inputs,
                                mlir::MlirBuilder& builder)
              -> absl::StatusOr<MlirOpResults<2>> {
            TT_ASSIGN_OR_RETURN(LayerNormBackwardShloResults results,
                                build_gradients(mlir_inputs));
            return MlirOpResults<2>{results.grad_weight, results.grad_bias};
          };
          const Dimensions normalized_dims = CopyIntVector(normalized_shape);
          // An absent parameter's gradient is a scalar placeholder.
          const Dimensions weight_grad_dims =
              has_weight ? normalized_dims : Dimensions();
          const Dimensions bias_grad_dims =
              compute_dbeta ? normalized_dims : Dimensions();
          TT_ASSIGN_OR_THROW(
              (auto [grad_weight_buf, grad_bias_buf]),
              (DispatchOp<kDynamicSize, 2>(
                  std::move(op_builder), inputs,
                  {.out_dtypes = {grad_weight_dtype,
                                  bias_dtype.value_or(elem_dtype)},
                   .out_dims_list = {weight_grad_dims, bias_grad_dims},
                   .op_param_cache_keys = std::move(param_keys)})));
          if (return_grad_weight) {
            grad_weight = MakeTensor(std::move(grad_weight_buf));
          }
          if (return_grad_bias) {
            grad_bias = MakeTensor(std::move(grad_bias_buf));
          }
        }

        return {std::move(grad_input), std::move(grad_weight),
                std::move(grad_bias)};
      });
}

}  // namespace torch_tpu
