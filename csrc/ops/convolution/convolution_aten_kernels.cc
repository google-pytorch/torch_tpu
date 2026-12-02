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

#include "csrc/ops/convolution/convolution_aten_kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>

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
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/convolution/convolution.h"
#include "csrc/ops/convolution/convolution_checks.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/precision_context.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

// This helper function handles PyTorch's parameter broadcasting for
// convolutions. It ensures that convolution parameters (specifically stride,
// padding, dilation, and output_padding) have the correct number of elements to
// match the input's spatial dimensions (e.g., 2 elements for conv2d, 1 for
// conv1d). This function is needed because in PyTorch a user can provide
// convolution parameters in two ways:
//
//   1. A tuple matching the rank: For conv2d, providing stride=(2, 2).
//   2. A single integer (broadcasted): Providing stride=2.
//
//  When the PyTorch dispatcher calls the backend kernel, these are often passed
//  as at::IntArrayRef. If a single value is passed (like [2]), the backend must
//  "expand" it to match the spatial dimensions (becoming [2, 2]) before it can
//  be used for output shape calculations or used to generate StableHLO, which
//  expects the full array. Without this expansion, the code below would see an
//  input with 2 spatial dimensions but a stride with only 1 dimension.
Dimensions ExpandIfNecessary(at::IntArrayRef param, int num_spatial_dims) {
  if (param.size() == 1) {
    return Dimensions(num_spatial_dims, param[0]);
  }
  return CopyIntVector(param);
}

absl::Status ValidateConvolutionInputs(
    const at::Tensor& input, const at::Tensor& weight,
    absl::Span<const int64_t> bias, absl::Span<const int64_t> stride,
    absl::Span<const int64_t> padding, absl::Span<const int64_t> dilation,
    bool transposed, absl::Span<const int64_t> output_padding, int64_t groups) {
  TT_RETURN_IF_ERROR(ValidateConvolutionInput(input.sizes()));

  // Number of dimensions, excluding the batch and channel dimensions.
  const int64_t num_spatial_dims = input.dim() - 2;
  const int64_t in_channels = input.size(1);

  TT_RETURN_IF_ERROR(ValidateConvolutionSpatialDimensionsMatch(
      num_spatial_dims, stride, "stride"));
  TT_RETURN_IF_ERROR(ValidateConvolutionSpatialDimensionsMatch(
      num_spatial_dims, padding, "padding"));
  TT_RETURN_IF_ERROR(ValidateConvolutionSpatialDimensionsMatch(
      num_spatial_dims, dilation, "dilation"));
  TT_RETURN_IF_ERROR(ValidateConvolutionSpatialDimensionsMatch(
      num_spatial_dims, output_padding, "output_padding"));
  TT_RETURN_IF_ERROR(ValidateConvolutionSpatialParameters(
      stride, padding, dilation, output_padding, transposed));

  TT_RETURN_IF_ERROR(ValidateConvolutionWeight(
      weight.sizes(), num_spatial_dims, in_channels, groups, transposed));

  if (!bias.empty()) {
    const int64_t out_channels =
        transposed ? weight.size(1) * groups : weight.size(0);
    TT_RETURN_IF_ERROR(ValidateConvolutionBias(bias, out_channels));
  }

  return absl::OkStatus();
}

absl::Status ValidateConvolutionInputs(
    const at::Tensor& input, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias_opt, absl::Span<const int64_t> stride,
    absl::Span<const int64_t> padding, absl::Span<const int64_t> dilation,
    bool transposed, absl::Span<const int64_t> output_padding, int64_t groups) {
  const auto sanitized_bias = SanitizeOptionalTensor(bias_opt);
  auto bias_dimensions =
      sanitized_bias.has_value() ? sanitized_bias->sizes() : at::IntArrayRef();
  return ValidateConvolutionInputs(input, weight, bias_dimensions, stride,
                                   padding, dilation, transposed,
                                   output_padding, groups);
}

absl::StatusOr<Dimensions> GetOutputDimensions(
    const at::Tensor& input, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias_opt, absl::Span<const int64_t> stride,
    absl::Span<const int64_t> padding, absl::Span<const int64_t> dilation,
    bool transposed, absl::Span<const int64_t> output_padding, int64_t groups) {
  // Number of dimensions, excluding the batch and channel dimensions.
  const int64_t num_spatial_dims = input.dim() - 2;
  Dimensions output_sizes;

  output_sizes.reserve(num_spatial_dims + 2);
  output_sizes.push_back(input.size(0));  // Batch
  if (transposed) {
    output_sizes.push_back(weight.size(1) * groups);  // Output features
  } else {
    output_sizes.push_back(weight.size(0));  // Output features
  }

  for (int i = 0; i < num_spatial_dims; ++i) {
    int64_t output_dim_size = 0;
    if (transposed) {
      // H_out = (H_in - 1) * stride - 2 * padding + dilation * (kernel_size -
      // 1)
      // + output_padding + 1
      output_dim_size = (input.size(i + 2) - 1) * stride[i];
      output_dim_size -= 2 * padding[i];
      output_dim_size += dilation[i] * (weight.size(i + 2) - 1);
      output_dim_size += output_padding[i] + 1;
    } else {
      // Output shape formula for spatial dimensions:
      // https://docs.pytorch.org/docs/stable/generated/torch.nn.Conv2d.html#torch.nn.Conv2d
      const int64_t padded_input = input.size(i + 2) + padding[i] * 2;
      const int64_t dilated_kernel = (weight.size(i + 2) - 1) * dilation[i] + 1;
      output_dim_size = padded_input >= dilated_kernel
                            ? (padded_input - dilated_kernel) / stride[i] + 1
                            : padded_input - dilated_kernel;
    }
    TT_RET_CHECK(output_dim_size >= 1, error::kInvalidArgument)
        << "expected calculated output spatial size to be at least 1, got "
        << output_dim_size << " at spatial dimension " << i;
    output_sizes.push_back(output_dim_size);
  }
  return output_sizes;
}

absl::Status IsTypeSupported(const at::Tensor& tensor,
                             const std::string_view arg_name) {
  TT_RET_CHECK(!IsBool(tensor) && !IsLong(tensor), error::kInvalidArgument)
      << "expected the dtype of the " << arg_name
      << " tensor to be neither long nor bool, got "
      << ToString(tensor.scalar_type());
  return absl::OkStatus();
}

absl::StatusOr<at::ScalarType> GetPromotedType(
    const at::Tensor& input, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias_opt) {
  TT_RETURN_IF_ERROR(IsTypeSupported(input, "input"));
  TT_RETURN_IF_ERROR(IsTypeSupported(weight, "weight"));
  TT_RET_CHECK(input.scalar_type() == weight.scalar_type(),
               error::kInvalidArgument)
      << "expected input and weight to have the same dtype, got "
      << ToString(input.scalar_type()) << " and "
      << ToString(weight.scalar_type());

  const at::ScalarType promoted_type = input.scalar_type();

  // CUDA runs zero-batch and zero-channel convolutions on a dtype-agnostic
  // path, so only non-empty int32 inputs fail.
  TT_RET_CHECK(
      (input.dim() >= 2 && (input.size(0) == 0 || input.size(1) == 0)) ||
          promoted_type != at::kInt,
      error::kPythonNotImplementedError)
      << "not implemented for " << ToString(promoted_type);

  if (const auto sanitized_bias = SanitizeOptionalTensor(bias_opt);
      sanitized_bias.has_value()) {
    // TODO: native PyTorch does not errors on boolean bias.
    TT_RETURN_IF_ERROR(IsTypeSupported(*sanitized_bias, "bias"));
    TT_RET_CHECK(input.scalar_type() == sanitized_bias->scalar_type(),
                 error::kInvalidArgument)
        << "expected input and bias to have the same dtype, got "
        << ToString(input.scalar_type()) << " and "
        << ToString(sanitized_bias->scalar_type());
  }

  return promoted_type;
}

struct ConvolutionDispatchParams {
  Dimensions expanded_stride;
  Dimensions expanded_padding;
  Dimensions expanded_dilation;
  Dimensions expanded_output_padding;
  Dimensions output_dims;
  mlir::ElementType mlir_dtype;
  mlir::stablehlo::Precision current_precision;
};

absl::StatusOr<ConvolutionDispatchParams> PrepareConvolutionDispatch(
    const at::Tensor& input, const at::Tensor& weight,
    const std::optional<at::Tensor>& bias_opt, at::IntArrayRef stride,
    at::IntArrayRef padding, at::IntArrayRef dilation, bool transposed,
    at::IntArrayRef output_padding, int64_t groups, const at::Tensor& out,
    OpParamCacheKeys& param_keys) {
  TT_RETURN_IF_ERROR(ValidateConvolutionInput(input.sizes()));
  const int num_spatial_dims = input.dim() - 2;
  Dimensions expanded_stride = ExpandIfNecessary(stride, num_spatial_dims);
  Dimensions expanded_padding = ExpandIfNecessary(padding, num_spatial_dims);
  Dimensions expanded_dilation = ExpandIfNecessary(dilation, num_spatial_dims);
  Dimensions expanded_output_padding =
      ExpandIfNecessary(output_padding, num_spatial_dims);

  const auto current_precision = GetAndAddPrecisionTo(param_keys);
  TT_RETURN_IF_ERROR(ValidateConvolutionInputs(
      input, weight, bias_opt, expanded_stride, expanded_padding,
      expanded_dilation, transposed, expanded_output_padding, groups));
  TT_ASSIGN_OR_RETURN(
      Dimensions output_dims,
      GetOutputDimensions(input, weight, bias_opt, expanded_stride,
                          expanded_padding, expanded_dilation, transposed,
                          expanded_output_padding, groups));
  TT_ASSIGN_OR_RETURN(const at::ScalarType promoted_dtype,
                      GetPromotedType(input, weight, bias_opt));
  TT_RETURN_IF_ERROR(IsTypeSupported(out, "out"));
  TT_RETURN_IF_ERROR(ValidateOutDtype(out, promoted_dtype,
                                      /*allow_out_dtype_cast=*/false));
  TT_ASSIGN_OR_RETURN(const auto mlir_dtype,
                      ConvertTo<mlir::ElementType>(promoted_dtype));

  return ConvolutionDispatchParams{
      .expanded_stride = std::move(expanded_stride),
      .expanded_padding = std::move(expanded_padding),
      .expanded_dilation = std::move(expanded_dilation),
      .expanded_output_padding = std::move(expanded_output_padding),
      .output_dims = std::move(output_dims),
      .mlir_dtype = mlir_dtype,
      .current_precision = current_precision,
  };
}

absl::Status ConvolutionBinaryOut(
    const at::Tensor& input, const at::Tensor& weight, at::IntArrayRef stride,
    at::IntArrayRef padding, at::IntArrayRef dilation, bool transposed,
    at::IntArrayRef output_padding, int64_t groups, at::Tensor& out,
    OpParamCacheKeys param_keys) {
  TT_ASSIGN_OR_RETURN(
      ConvolutionDispatchParams params,
      PrepareConvolutionDispatch(input, weight, std::nullopt, stride, padding,
                                 dilation, transposed, output_padding, groups,
                                 out, param_keys));

  auto op_builder =
      [stride = params.expanded_stride, padding = params.expanded_padding,
       dilation = params.expanded_dilation, transposed,
       output_padding = params.expanded_output_padding, groups,
       output_dims = params.output_dims, mlir_dtype = params.mlir_dtype,
       current_precision =
           params.current_precision](FixedSizeSpan<mlir::MlirOp, 2> inputs) {
        auto& [input, weight] = inputs;
        return BuildConvolution(input, weight, std::nullopt, stride, padding,
                                dilation, transposed, output_padding, groups,
                                output_dims, mlir_dtype, current_precision);
      };

  DispatchOpOptions<1> options = {
      .out_dtype = params.mlir_dtype,
      .out_dims = std::move(params.output_dims),
      .op_param_cache_keys = std::move(param_keys),
  };
  return DispatchOpOut<2>(std::move(op_builder), {input, weight}, out,
                          std::move(options));
}

absl::Status ConvolutionTernaryOut(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& bias,
    at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation,
    bool transposed, at::IntArrayRef output_padding, int64_t groups,
    at::Tensor& out, OpParamCacheKeys param_keys) {
  TT_ASSIGN_OR_RETURN(ConvolutionDispatchParams params,
                      PrepareConvolutionDispatch(
                          input, weight, bias, stride, padding, dilation,
                          transposed, output_padding, groups, out, param_keys));

  auto op_builder =
      [stride = params.expanded_stride, padding = params.expanded_padding,
       dilation = params.expanded_dilation, transposed,
       output_padding = params.expanded_output_padding, groups,
       output_dims = params.output_dims, mlir_dtype = params.mlir_dtype,
       current_precision =
           params.current_precision](FixedSizeSpan<mlir::MlirOp, 3> inputs) {
        auto& [input, weight, bias] = inputs;
        return BuildConvolution(input, weight, bias, stride, padding, dilation,
                                transposed, output_padding, groups, output_dims,
                                mlir_dtype, current_precision);
      };

  DispatchOpOptions<1> options = {
      .out_dtype = params.mlir_dtype,
      .out_dims = std::move(params.output_dims),
      .op_param_cache_keys = std::move(param_keys),
  };
  return DispatchOpOut<3>(std::move(op_builder), {input, weight, bias}, out,
                          std::move(options));
}

absl::Status ConvolutionOut(const at::Tensor& input, const at::Tensor& weight,
                            const std::optional<at::Tensor>& bias_opt,
                            at::IntArrayRef stride, at::IntArrayRef padding,
                            at::IntArrayRef dilation, bool transposed,
                            at::IntArrayRef output_padding, int64_t groups,
                            at::Tensor& out, OpParamCacheKeys param_keys) {
  if (const auto sanitized_bias = SanitizeOptionalTensor(bias_opt);
      sanitized_bias.has_value()) {
    TT_RETURN_IF_ERROR(param_keys.SetParam("ternary", true));
    return ConvolutionTernaryOut(input, weight, *sanitized_bias, stride,
                                 padding, dilation, transposed, output_padding,
                                 groups, out, std::move(param_keys));
  }
  return ConvolutionBinaryOut(input, weight, stride, padding, dilation,
                              transposed, output_padding, groups, out,
                              std::move(param_keys));
}

absl::StatusOr<at::ScalarType> GetPromotedTypeBackward(
    const at::Tensor& grad_output, const at::Tensor& input,
    const at::Tensor& weight) {
  TT_RETURN_IF_ERROR(IsTypeSupported(grad_output, "grad"));
  TT_RETURN_IF_ERROR(IsTypeSupported(input, "input"));
  TT_RETURN_IF_ERROR(IsTypeSupported(weight, "weight"));
  TT_RET_CHECK(input.scalar_type() == weight.scalar_type(),
               error::kInvalidArgument)
      << "expected input and weight to have the same dtype, got "
      << ToString(input.scalar_type()) << " and "
      << ToString(weight.scalar_type());
  TT_RET_CHECK(input.scalar_type() == grad_output.scalar_type(),
               error::kInvalidArgument)
      << "expected input and grad_output to have the same dtype, got "
      << ToString(input.scalar_type()) << " and "
      << ToString(grad_output.scalar_type());
  return input.scalar_type();
}

absl::Status ValidateGradOutputShape(
    absl::Span<const int64_t> grad_out_sizes,
    absl::Span<const int64_t> expected_out_dims,
    std::optional<mlir::RankedTensorType> grad_out_type = std::nullopt,
    std::optional<mlir::RankedTensorType> in_type = std::nullopt) {
  bool matches = grad_out_sizes.size() == expected_out_dims.size();
  for (size_t d = 0; matches && d < expected_out_dims.size(); ++d) {
    const bool is_grad_out_dynamic =
        grad_out_type.has_value() &&
        d < static_cast<size_t>(grad_out_type->getRank()) &&
        grad_out_type->isDynamicDim(d);
    const bool is_in_dynamic = d != 1 && in_type.has_value() &&
                               d < static_cast<size_t>(in_type->getRank()) &&
                               in_type->isDynamicDim(d);
    if (!is_grad_out_dynamic && !is_in_dynamic) {
      matches = (grad_out_sizes[d] == expected_out_dims[d]);
    }
  }
  TT_RET_CHECK(matches, error::kInvalidArgument)
      << "expected grad_output to have shape " << ToString(expected_out_dims)
      << ", got " << ToString(grad_out_sizes);
  return absl::OkStatus();
}

// Validated spatial and scalar configuration shared by the convolution
// backward input-gradient and parameter-gradient op builders.
struct ConvolutionBackwardSpec {
  Dimensions stride;
  Dimensions padding;
  Dimensions dilation;
  Dimensions expected_out_dims;
  Dimensions grad_out_sizes;
  int64_t groups;
  bool transposed;
  bool is_compile_fx_graph;
  mlir::ElementType output_dtype;
  mlir::stablehlo::Precision precision;
};

struct ConvolutionBackwardParameterOutputs {
  at::Tensor grad_weight;  // UNINITIALIZED_TENSOR_OK
  at::Tensor grad_bias;    // UNINITIALIZED_TENSOR_OK
};

// When tracing an FX graph, `grad_output` may have dynamic dimensions, so the
// op builders validate its shape instead of doing it eagerly.
absl::Status ValidateConvolutionBackwardGradOut(
    const ConvolutionBackwardSpec& spec, mlir::MlirOp grad_out,
    mlir::MlirOp in) {
  if (!spec.is_compile_fx_graph) {
    return absl::OkStatus();
  }
  return ValidateGradOutputShape(spec.grad_out_sizes, spec.expected_out_dims,
                                 GetTensorTypeOrDie(grad_out),
                                 GetTensorTypeOrDie(in));
}

// Dispatches the op computing the convolution input gradient.
absl::StatusOr<at::Tensor> ConvolutionBackwardInput(
    const ConvolutionBackwardSpec& spec, const at::Tensor& grad_output,
    const at::Tensor& input, const at::Tensor& weight,
    OpParamCacheKeys param_keys) {
  // The "gradient" key tells the two ops apart in the compilation cache.
  TT_RETURN_IF_ERROR(param_keys.SetParam("gradient", "input"));
  auto op_builder = [spec](FixedSizeSpan<mlir::MlirOp, 3> inputs)
      -> absl::StatusOr<mlir::MlirOp> {
    auto& [grad_out, in, w] = inputs;
    TT_RETURN_IF_ERROR(ValidateConvolutionBackwardGradOut(spec, grad_out, in));
    return BuildConvolutionBackwardInput(
        grad_out, in, w, spec.stride, spec.padding, spec.dilation, spec.groups,
        spec.transposed, spec.output_dtype, spec.precision);
  };
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef grad_input_buffer,
      DispatchOp<3>(std::move(op_builder), {grad_output, input, weight},
                    {.out_dtype = spec.output_dtype,
                     .out_dims = input.sizes(),
                     .op_param_cache_keys = std::move(param_keys)}));
  return MakeTensor(std::move(grad_input_buffer));
}

// Dispatches the op computing the convolution weight and bias gradients
// enabled in `output_mask`.
absl::StatusOr<ConvolutionBackwardParameterOutputs>
ConvolutionBackwardParameters(const ConvolutionBackwardSpec& spec,
                              const at::Tensor& grad_output,
                              const at::Tensor& input, const at::Tensor& weight,
                              const std::array<bool, 3> output_mask,
                              OpParamCacheKeys param_keys) {
  TT_RETURN_IF_ERROR(param_keys.SetParam("gradient", "parameters"));
  TT_RETURN_IF_ERROR(param_keys.SetParam("grad_weight", output_mask[1]));
  TT_RETURN_IF_ERROR(param_keys.SetParam("grad_bias", output_mask[2]));
  auto op_builder = [spec, output_mask](FixedSizeSpan<mlir::MlirOp, 3> inputs)
      -> absl::StatusOr<MlirOpResults<2>> {
    auto& [grad_out, in, w] = inputs;
    TT_RETURN_IF_ERROR(ValidateConvolutionBackwardGradOut(spec, grad_out, in));

    mlir::MlirOp grad_w, grad_b;
    auto make_undefined =
        [&grad_out,
         output_dtype = spec.output_dtype]() -> absl::StatusOr<mlir::MlirOp> {
      return MakeZeroSizedTensor(
          grad_out.getBuilder(),
          mlir::getElementType(grad_out.getContext(), output_dtype));
    };

    if (output_mask[1]) {
      TT_ASSIGN_OR_RETURN(
          grad_w,
          BuildConvolutionBackwardWeight(
              in, grad_out, w, spec.stride, spec.padding, spec.dilation,
              spec.groups, spec.transposed, spec.output_dtype, spec.precision));
    } else {
      TT_ASSIGN_OR_RETURN(grad_w, make_undefined());
    }

    if (output_mask[2]) {
      TT_ASSIGN_OR_RETURN(
          grad_b, BuildConvolutionBackwardBias(grad_out, spec.output_dtype));
    } else {
      TT_ASSIGN_OR_RETURN(grad_b, make_undefined());
    }

    return MlirOpResults<2>{grad_w, grad_b};
  };

  const std::array<mlir::ElementType, 2> out_dtypes = {spec.output_dtype,
                                                       spec.output_dtype};
  const Dimensions bias_dims = {spec.transposed ? spec.groups * weight.size(1)
                                                : weight.size(0)};
  const Dimensions empty_dims = {0};
  const absl::Span<const int64_t> weight_sizes = weight.sizes();
  const std::array<absl::Span<const int64_t>, 2> out_dims_list = {
      output_mask[1] ? weight_sizes : absl::Span<const int64_t>(empty_dims),
      output_mask[2] ? absl::Span<const int64_t>(bias_dims)
                     : absl::Span<const int64_t>(empty_dims)};

  TT_ASSIGN_OR_RETURN(
      (auto [grad_weight_buffer, grad_bias_buffer]),
      (DispatchOp<3, 2>(
          std::move(op_builder), {grad_output, input, weight},
          {.out_dtypes = FixedSizeSpan<const mlir::ElementType, 2>(out_dtypes),
           .out_dims_list =
               FixedSizeSpan<const absl::Span<const int64_t>, 2>(out_dims_list),
           .op_param_cache_keys = std::move(param_keys)})));

  ConvolutionBackwardParameterOutputs outputs;
  if (output_mask[1]) {
    outputs.grad_weight = MakeTensor(std::move(grad_weight_buffer));
  }
  if (output_mask[2]) {
    outputs.grad_bias = MakeTensor(std::move(grad_bias_buffer));
  }
  return outputs;
}

// Computes the gradients of `aten::convolution` enabled in `output_mask`, and
// returns undefined tensors for the disabled ones.
//
// The input gradient is dispatched as its own op, apart from the parameter
// gradients. The outputs of one op share a `DeviceBufferList`, which frees its
// device memory only when all of them are dead, so a single op would keep the
// activation-sized input gradient allocated for as long as a parameter's
// `.grad` lives. The parameter gradients are small, so they share an op.
absl::StatusOr<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
ConvolutionBackward(const at::Tensor& grad_output, const at::Tensor& input,
                    const at::Tensor& weight,
                    const at::OptionalIntArrayRef bias_sizes,
                    const at::IntArrayRef stride, const at::IntArrayRef padding,
                    const at::IntArrayRef dilation, const bool transposed,
                    const at::IntArrayRef output_padding, const int64_t groups,
                    const std::array<bool, 3> output_mask,
                    OpParamCacheKeys param_keys) {
  TT_RETURN_IF_ERROR(ValidateConvolutionInput(input.sizes()));
  const int num_spatial_dims = input.dim() - 2;
  Dimensions expanded_stride = ExpandIfNecessary(stride, num_spatial_dims);
  Dimensions expanded_padding = ExpandIfNecessary(padding, num_spatial_dims);
  Dimensions expanded_dilation = ExpandIfNecessary(dilation, num_spatial_dims);
  const Dimensions expanded_output_padding =
      ExpandIfNecessary(output_padding, num_spatial_dims);

  const mlir::stablehlo::Precision current_precision =
      GetAndAddPrecisionTo(param_keys);

  // A non-empty `bias_dimensions` will trigger a bias dimensions check.
  // This should only be run if we are computing the backwards w.r.t. the
  // bias tensor. Otherwise, do not check it.
  const at::IntArrayRef bias_dimensions =
      (output_mask[2] && bias_sizes.has_value()) ? bias_sizes.value()
                                                 : at::IntArrayRef();

  TT_RETURN_IF_ERROR(ValidateConvolutionInputs(
      input, weight, bias_dimensions, expanded_stride, expanded_padding,
      expanded_dilation, transposed, expanded_output_padding, groups));
  TT_ASSIGN_OR_RETURN(
      Dimensions expected_out_dims,
      GetOutputDimensions(input, weight, /*bias_opt=*/std::nullopt,
                          expanded_stride, expanded_padding, expanded_dilation,
                          transposed, expanded_output_padding, groups));
  TT_ASSIGN_OR_RETURN(const at::ScalarType promoted_dtype,
                      GetPromotedTypeBackward(grad_output, input, weight));
  const bool is_compile_fx_graph =
      GetEagerMode() == EagerMode::kInternalCompileFxGraph;
  if (!is_compile_fx_graph) {
    TT_RETURN_IF_ERROR(
        ValidateGradOutputShape(grad_output.sizes(), expected_out_dims));
  }
  TT_ASSIGN_OR_RETURN(const mlir::ElementType output_dtype,
                      ConvertTo<mlir::ElementType>(promoted_dtype));

  const ConvolutionBackwardSpec spec = {
      .stride = std::move(expanded_stride),
      .padding = std::move(expanded_padding),
      .dilation = std::move(expanded_dilation),
      .expected_out_dims = std::move(expected_out_dims),
      .grad_out_sizes = CopyIntVector(grad_output.sizes()),
      .groups = groups,
      .transposed = transposed,
      .is_compile_fx_graph = is_compile_fx_graph,
      .output_dtype = output_dtype,
      .precision = current_precision,
  };

  at::Tensor grad_input;  // UNINITIALIZED_TENSOR_OK
  if (output_mask[0]) {
    TT_ASSIGN_OR_RETURN(
        grad_input, ConvolutionBackwardInput(spec, grad_output, input, weight,
                                             param_keys.Clone()));
  }

  ConvolutionBackwardParameterOutputs parameter_outputs;
  if (output_mask[1] || output_mask[2]) {
    TT_ASSIGN_OR_RETURN(
        parameter_outputs,
        ConvolutionBackwardParameters(spec, grad_output, input, weight,
                                      output_mask, std::move(param_keys)));
  }

  return std::make_tuple(std::move(grad_input),
                         std::move(parameter_outputs.grad_weight),
                         std::move(parameter_outputs.grad_bias));
}

}  // namespace

at::Tensor AtenConvolution(const at::Tensor& input, const at::Tensor& weight,
                           const std::optional<at::Tensor>& bias_opt,
                           at::IntArrayRef stride, at::IntArrayRef padding,
                           at::IntArrayRef dilation, bool transposed,
                           at::IntArrayRef output_padding, int64_t groups) {
  TT_KERNEL(
      OpName::kConvolution, param_keys,
      (input, weight, bias_opt, stride, padding, dilation, transposed,
       output_padding, groups),
      {
        TT_ASSIGN_OR_THROW(
            at::ScalarType promoted_dtype,
            GetPromotedType(input, weight, SanitizeOptionalTensor(bias_opt)));
        TT_ASSIGN_OR_THROW(
            at::Tensor out,
            MakeEmptyTensor(/*size=*/{0}, promoted_dtype, input.device()));
        TT_THROW_IF_ERROR(ConvolutionOut(
            input, weight, bias_opt, stride, padding, dilation, transposed,
            output_padding, groups, out, std::move(param_keys)));
        return out;
      });
}

at::Tensor& AtenConvolutionOut(const at::Tensor& input,
                               const at::Tensor& weight,
                               const std::optional<at::Tensor>& bias_opt,
                               at::IntArrayRef stride, at::IntArrayRef padding,
                               at::IntArrayRef dilation, bool transposed,
                               at::IntArrayRef output_padding, int64_t groups,
                               at::Tensor& out) {
  TT_KERNEL(OpName::kConvolutionOut, param_keys,
            (input, weight, bias_opt, stride, padding, dilation, transposed,
             output_padding, groups, out),
            {
              TT_THROW_IF_ERROR(ConvolutionOut(input, weight, bias_opt, stride,
                                               padding, dilation, transposed,
                                               output_padding, groups, out,
                                               std::move(param_keys)));
              return out;
            });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenConvolutionBackward(
    const at::Tensor& grad_output, const at::Tensor& input,
    const at::Tensor& weight, at::OptionalIntArrayRef bias_sizes,
    at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation,
    bool transposed, at::IntArrayRef output_padding, int64_t groups,
    std::array<bool, 3> output_mask) {
  TT_KERNEL(
      OpName::kConvolutionBackward, param_keys,
      (grad_output, input, weight, bias_sizes, stride, padding, dilation,
       transposed, output_padding, groups,
       IgnoreInCacheKey(output_mask,
                        "Only the parameter op depends on output_mask[1..2]")),
      {
        TT_ASSIGN_OR_THROW(
            auto gradients,
            ConvolutionBackward(grad_output, input, weight, bias_sizes, stride,
                                padding, dilation, transposed, output_padding,
                                groups, output_mask, std::move(param_keys)));
        return gradients;
      });
}

}  // namespace torch_tpu
