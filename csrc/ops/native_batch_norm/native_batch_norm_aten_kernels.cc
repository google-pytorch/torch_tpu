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

#include "csrc/ops/native_batch_norm/native_batch_norm_aten_kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/log/absl_log.h"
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
#include "csrc/common/layout_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/native_batch_norm/native_batch_norm.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/stride/stride_helper.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

enum class EmptyParamPolicy {
  kDisallow,
  kAllow,
};

absl::Status ValidateIsFloating(const at::Tensor& tensor,
                                const std::string_view arg_name) {
  TT_RET_CHECK(c10::isFloatingType(tensor.scalar_type()),
               error::kInvalidArgument)
      << "expected " << arg_name << " to be floating point, got "
      << ToString(tensor.scalar_type());
  return ValidateNotLowPrecisionFloat(tensor);
}

absl::Status ValidateInputRank(const at::Tensor& input) {
  TT_RET_CHECK(input.dim() >= 2, error::kInvalidArgument)
      << "expected input to have >= 2 dimensions, got " << input.dim() << "D";
  return absl::OkStatus();
}

absl::Status ValidateBatchNormParam(
    const std::optional<at::Tensor>& param, const std::string_view arg_name,
    const int64_t num_features,
    const EmptyParamPolicy empty_policy = EmptyParamPolicy::kDisallow) {
  if (!param.has_value()) {
    return absl::OkStatus();
  }
  TT_RETURN_IF_ERROR(ValidateIsFloating(*param, arg_name));
  const bool allow_empty = empty_policy == EmptyParamPolicy::kAllow;
  const bool is_valid_shape =
      param->dim() == 1 &&
      (param->size(0) == num_features || (allow_empty && param->size(0) == 0));
  TT_RET_CHECK(is_valid_shape, error::kInvalidArgument)
      << "expected " << arg_name << " to have shape [" << num_features
      << "], got " << ToString(param->sizes());
  return absl::OkStatus();
}

absl::Status ValidateBatchNormForwardInputs(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_variance, const bool training) {
  TT_RETURN_IF_ERROR(ValidateIsFloating(input, /*arg_name=*/"input"));
  TT_RETURN_IF_ERROR(ValidateInputRank(input));
  TT_RET_CHECK(running_mean.has_value() == running_variance.has_value(),
               error::kInvalidArgument)
      << "running_mean and running_var must either both be provided or both be "
         "omitted";
  // Evaluation mode normalizes with the running stats, so there are no defaults
  // to fall back on.
  TT_RET_CHECK(training || running_mean.has_value(), error::kInvalidArgument)
      << "running_mean and running_var must be provided when training=False";
  const int64_t num_features = input.size(kTorchFeaturesDimensionIndex);
  TT_RETURN_IF_ERROR(ValidateBatchNormParam(weight, "weight", num_features));
  TT_RETURN_IF_ERROR(ValidateBatchNormParam(bias, "bias", num_features));
  TT_RETURN_IF_ERROR(
      ValidateBatchNormParam(running_mean, "running_mean", num_features));
  TT_RETURN_IF_ERROR(
      ValidateBatchNormParam(running_variance, "running_var", num_features));
  return absl::OkStatus();
}

absl::Status ValidateBatchNormBackwardInputs(
    const at::Tensor& grad_out, const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_variance,
    const std::optional<at::Tensor>& save_mean,
    const std::optional<at::Tensor>& save_invstd, const bool training) {
  TT_RETURN_IF_ERROR(ValidateIsFloating(input, /*arg_name=*/"input"));
  TT_RETURN_IF_ERROR(ValidateIsFloating(grad_out, /*arg_name=*/"grad_out"));
  TT_RETURN_IF_ERROR(ValidateInputRank(input));
  TT_RET_CHECK(grad_out.sizes() == input.sizes(), error::kInvalidArgument)
      << "expected grad_out to have shape " << ToString(input.sizes())
      << ", got " << ToString(grad_out.sizes());
  TT_RET_CHECK(grad_out.scalar_type() == input.scalar_type(),
               error::kInvalidArgument)
      << "expected grad_out to have dtype " << ToString(input.scalar_type())
      << ", got " << ToString(grad_out.scalar_type());

  const int64_t num_features = input.size(kTorchFeaturesDimensionIndex);
  TT_RETURN_IF_ERROR(ValidateBatchNormParam(weight, "weight", num_features));
  TT_RETURN_IF_ERROR(
      ValidateBatchNormParam(running_mean, "running_mean", num_features));
  TT_RETURN_IF_ERROR(
      ValidateBatchNormParam(running_variance, "running_var", num_features));
  // In eval mode, callers (e.g. CPU/cuDNN autograd) may pass empty [0] save
  // stats tensors.
  const EmptyParamPolicy save_stats_policy =
      training ? EmptyParamPolicy::kDisallow : EmptyParamPolicy::kAllow;
  TT_RETURN_IF_ERROR(ValidateBatchNormParam(save_mean, "save_mean",
                                            num_features, save_stats_policy));
  TT_RETURN_IF_ERROR(ValidateBatchNormParam(save_invstd, "save_invstd",
                                            num_features, save_stats_policy));
  return absl::OkStatus();
}

absl::StatusOr<mlir::ElementType> InferBackwardWeightDtype(
    const mlir::ElementType fallback_dtype, const bool training,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_variance,
    const std::optional<at::Tensor>& save_mean,
    const std::optional<at::Tensor>& save_invstd) {
  for (const auto& param : {weight, running_mean, running_variance}) {
    if (param.has_value()) {
      return ConvertTo<mlir::ElementType>(param->scalar_type());
    }
  }
  if (training) {
    for (const auto& param : {save_mean, save_invstd}) {
      if (param.has_value()) {
        return ConvertTo<mlir::ElementType>(param->scalar_type());
      }
    }
  }
  return fallback_dtype;
}

inline std::optional<mlir::MlirOp> GetOptionalMlirOp(
    absl::Span<mlir::MlirOp> mlir_inputs, int index) {
  if (index != -1) {
    return mlir_inputs[index];
  }
  return std::nullopt;
}

struct BatchNormDispatchParams {
  std::vector<at::Tensor> inputs;
  std::array<mlir::ElementType, 3> output_dtypes;
  std::array<Dimensions, 3> output_dims;
  NAryMlirOpBuilder<kDynamicSize, 3> op_builder;
};

absl::StatusOr<BatchNormDispatchParams> PrepareBatchNormDispatch(
    const at::Tensor& input, std::optional<at::Tensor> weight,
    std::optional<at::Tensor> bias, std::optional<at::Tensor> running_mean,
    std::optional<at::Tensor> running_variance, bool training, double momentum,
    double eps) {
  TT_RETURN_IF_ERROR(ValidateBatchNormForwardInputs(
      input, weight, bias, running_mean, running_variance, training));
  ABSL_VLOG(1) << "TpuBatchNorm weight: " << !!weight << ", bias: " << !!bias
               << ", running_mean: " << !!running_mean
               << ", running_variance: " << !!running_variance
               << ", training: " << training << ", momentum: " << momentum
               << ", eps: " << eps;

  absl::Span<const int64_t> input_dims = input.sizes();
  TT_ASSIGN_OR_RETURN(const auto input_dtype,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  Dimensions features_dims = {input.size(kTorchFeaturesDimensionIndex)};

  // To match CUDA semantics, save_mean and save_invstd are per-channel, i.e.
  // dim=[C], in both training and inference modes.
  Dimensions output_mean_dims = features_dims;
  Dimensions output_variance_inverted_dims = features_dims;

  const auto acc_type = ToAccumulateType(input.scalar_type());
  TT_ASSIGN_OR_RETURN(const auto acc_dtype,
                      ConvertTo<mlir::ElementType>(acc_type));

  const std::array<Dimensions, 3> output_dims = {CopyIntVector(input_dims),
                                                 output_mean_dims,
                                                 output_variance_inverted_dims};
  const std::array<mlir::ElementType, 3> output_dtypes = {input_dtype,
                                                          acc_dtype, acc_dtype};

  std::vector<at::Tensor> inputs;
  inputs.reserve(5);
  inputs.push_back(input);

  const int weight_idx = weight ? inputs.size() : -1;
  if (weight) {
    inputs.push_back(*weight);
  }

  const int bias_idx = bias ? inputs.size() : -1;
  if (bias) {
    inputs.push_back(*bias);
  }

  const int running_mean_idx = running_mean ? inputs.size() : -1;
  if (running_mean) {
    inputs.push_back(*running_mean);
  }

  const int running_var_idx = running_variance ? inputs.size() : -1;
  if (running_variance) {
    inputs.push_back(*running_variance);
  }

  auto op_builder =
      [weight_idx, bias_idx, running_mean_idx, running_var_idx, training,
       momentum, eps, acc_dtype](
          absl::Span<mlir::MlirOp> mlir_inputs,
          mlir::MlirBuilder& builder) -> absl::StatusOr<MlirOpResults<3>> {
    mlir::MlirOp input_op = mlir_inputs[0];
    std::optional<mlir::MlirOp> weight_op =
        GetOptionalMlirOp(mlir_inputs, weight_idx);
    std::optional<mlir::MlirOp> bias_op =
        GetOptionalMlirOp(mlir_inputs, bias_idx);
    std::optional<mlir::MlirOp> running_mean_op =
        GetOptionalMlirOp(mlir_inputs, running_mean_idx);
    std::optional<mlir::MlirOp> running_var_op =
        GetOptionalMlirOp(mlir_inputs, running_var_idx);

    return BuildBatchNorm(input_op, weight_op, bias_op, running_mean_op,
                          running_var_op, training, momentum, eps, acc_dtype);
  };

  return BatchNormDispatchParams{
      .inputs = std::move(inputs),
      .output_dtypes = output_dtypes,
      .output_dims = output_dims,
      .op_builder = std::move(op_builder),
  };
}

// Returns true if training-mode batch norm must update the running stats.
// PyTorch requires both running stats or neither. Like `at::batch_norm`, an
// empty input leaves them unchanged.
bool ShouldUpdateRunningStats(const at::Tensor& input,
                              const std::optional<at::Tensor>& running_mean,
                              const std::optional<at::Tensor>& running_variance,
                              bool training) {
  return training && running_mean && running_variance && input.numel() > 0;
}

// Appends `tensor` to `inputs` if present and returns its index, or -1.
int AppendOptionalTensor(std::vector<at::Tensor>& inputs,
                         const std::optional<at::Tensor>& tensor) {
  if (!tensor.has_value()) {
    return -1;
  }
  const int index = static_cast<int>(inputs.size());
  inputs.push_back(*tensor);
  return index;
}

// Returns an error if `destination` can't be written by
// `TpuBatchNormTrainingUpdateStats`.
absl::Status ValidateTrainingDestination(const at::Tensor& destination) {
  TT_RETURN_IF_ERROR(PeekBaseBuffer(destination).status());
  TT_RETURN_IF_ERROR(ValidateNoOutOverlap(destination, /*inputs=*/{}));
  // `ValidateNoOutOverlap` misses overlapping views with non-zero strides.
  TT_ASSIGN_OR_RETURN(const TpuLayout layout, ResolveTpuLayout(destination));
  TT_RET_CHECK(!IsOverlapping(layout.sizes, layout.strides),
               error::kInvalidArgument)
      << "unsupported operation: more than one element of the written-to "
         "tensor refers to a single memory location";
  return absl::OkStatus();
}

// Assigns `results[i]` to `*destinations[i]`, first the destinations whose base
// buffers are donated: assigning a destination that isn't donated can write it
// back into its base and execute the stream in DeferNever, which must not
// consume a donated base that is still unassigned. An undefined destination is
// set to a new tensor. The first `num_running_stats` destinations are updated
// without bumping their version counters, like PyTorch's CPU and CUDA kernels
// do: autograd saves the running stats for the backward.
absl::Status AssignResultsDonatedFirst(
    absl::Span<at::Tensor* const> destinations,
    absl::Span<std::optional<DeviceBufferRef>> results,
    absl::Span<const bool> donated, const size_t num_running_stats) {
  for (const bool donated_pass : {true, false}) {
    for (size_t i = 0; i < destinations.size(); ++i) {
      if (donated[i] != donated_pass) {
        continue;
      }
      if (!destinations[i]->defined()) {
        *destinations[i] = MakeTensor(*std::move(results[i]));
        continue;
      }
      TT_RETURN_IF_ERROR(internal::AssignBufferToOutput(
          *destinations[i], *std::move(results[i]), donated[i],
          i < num_running_stats ? VersionBump::kSkip : VersionBump::kBump));
    }
  }
  return absl::OkStatus();
}

// Runs training-mode batch norm, and writes the updated running stats into
// `running_mean` and `running_variance` in place, as PyTorch's CPU and CUDA
// kernels do.
//
// The outputs of one op share a `DeviceBufferList`, which frees its device
// memory only when all of them are dead. So the batch statistics and the
// running stats update (all of shape [C]) are dispatched as one op, and the
// activation-sized `out` as another op that reads them. Otherwise `out` would
// stay allocated for as long as the persistent running stats, or the saved
// stats that autograd keeps for the backward, live.
//
// `outputs` holds (out, save_mean, save_invstd). A defined tensor is an out
// tensor: it gets the result, resized if needed. An undefined one is set to a
// new tensor holding the result.
absl::Status TpuBatchNormTrainingUpdateStats(
    const at::Tensor& input, std::optional<at::Tensor> weight,
    std::optional<at::Tensor> bias, const at::Tensor& running_mean,
    const at::Tensor& running_variance, const double momentum, const double eps,
    OpParamCacheKeys param_keys, std::array<at::Tensor, 3>& outputs) {
  TT_RETURN_IF_ERROR(ValidateBatchNormForwardInputs(
      input, weight, bias, running_mean, running_variance, /*training=*/true));
  // Validate the destinations before `AutoDonateInPlaceBuffers` and the first
  // op (`GetBaseDonation` treats non-TPU tensors as donatable), so that
  // assigning the results can't fail once the ops have donated buffers.
  for (const at::Tensor* tensor : std::array<const at::Tensor*, 5>{
           &running_mean, &running_variance, &outputs[0], &outputs[1],
           &outputs[2]}) {
    if (tensor->defined()) {
      TT_RETURN_IF_ERROR(ValidateTrainingDestination(*tensor));
    }
  }
  for (const std::optional<at::Tensor>* param : {&weight, &bias}) {
    if (param->has_value()) {
      TT_RETURN_IF_ERROR(PeekBaseBuffer(**param).status());
    }
  }
  TT_ASSIGN_OR_RETURN(const auto input_dtype,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  const auto acc_type = ToAccumulateType(input.scalar_type());
  TT_ASSIGN_OR_RETURN(const auto acc_dtype,
                      ConvertTo<mlir::ElementType>(acc_type));
  TT_ASSIGN_OR_RETURN(const auto running_mean_dtype,
                      ConvertTo<mlir::ElementType>(running_mean.scalar_type()));
  TT_ASSIGN_OR_RETURN(
      const auto running_var_dtype,
      ConvertTo<mlir::ElementType>(running_variance.scalar_type()));
  const Dimensions features_dims = {input.size(kTorchFeaturesDimensionIndex)};

  // Pass momentum as a tensor input rather than a constant, so the program
  // does not depend on its value.
  TT_ASSIGN_OR_RETURN(const at::Tensor momentum_tensor,
                      PromoteScalar(at::Scalar(momentum)).GetTensor(acc_type));

  const std::array<at::Tensor, 4> stats_inputs = {
      input, running_mean, running_variance, momentum_tensor};
  auto stats_op_builder =
      [eps, acc_dtype](FixedSizeSpan<mlir::MlirOp, 4> mlir_inputs) {
        return BuildBatchNormTrainingStats(
            /*input=*/mlir_inputs[0], /*running_mean=*/mlir_inputs[1],
            /*running_variance=*/mlir_inputs[2], /*momentum=*/mlir_inputs[3],
            eps, acc_dtype);
      };
  const std::array<mlir::ElementType, 4> stats_out_dtypes = {
      acc_dtype, acc_dtype, running_mean_dtype, running_var_dtype};
  const std::array<absl::Span<const int64_t>, 4> stats_out_dims = {
      features_dims, features_dims, features_dims, features_dims};

  // The saved stats are appended last, once the stats op has produced them, so
  // that the indices of the other inputs stay valid for donation.
  std::vector<at::Tensor> output_inputs;
  output_inputs.reserve(5);
  output_inputs.push_back(input);
  const int weight_idx = AppendOptionalTensor(output_inputs, weight);
  const int bias_idx = AppendOptionalTensor(output_inputs, bias);
  const int save_mean_idx = static_cast<int>(output_inputs.size());
  auto output_op_builder =
      [weight_idx, bias_idx, save_mean_idx, acc_dtype](
          absl::Span<mlir::MlirOp> mlir_inputs,
          mlir::MlirBuilder& /*builder*/) -> absl::StatusOr<mlir::MlirOp> {
    return BuildBatchNormTrainingOutput(
        /*input=*/mlir_inputs[0], GetOptionalMlirOp(mlir_inputs, weight_idx),
        GetOptionalMlirOp(mlir_inputs, bias_idx),
        /*save_mean=*/mlir_inputs[save_mean_idx],
        /*save_invstd=*/mlir_inputs[save_mean_idx + 1], acc_dtype);
  };
  const absl::Span<const int64_t> output_dims = input.sizes();

  // Like DispatchOpOut, donate the buffers of the tensors written in place
  // (the running stats, and out tensors that alias an input) in eager mode.
  // DispatchOpOut itself is not used, as it bumps the version counters.
  // Both ops run in the same graph whenever either donates, so a base buffer
  // that both would donate (e.g. `out` and `running_mean` are slices of one
  // tensor) is donated once.
  const std::array<at::Tensor, 1> output_destinations = {outputs[0]};
  const std::array<at::Tensor, 4> stats_destinations = {
      outputs[1], outputs[2], running_mean, running_variance};

  std::vector<uint8_t> stats_output_donated(stats_destinations.size(), 0);
  Indices stats_donated_indices;
  const bool stats_autodonated = internal::AutoDonateInPlaceBuffers(
      stats_destinations, stats_out_dtypes, stats_out_dims, stats_inputs,
      OpSplitMode::kNone, stats_donated_indices, stats_output_donated);
  std::vector<uint8_t> output_donated(output_destinations.size(), 0);
  Indices output_donated_indices;
  const bool output_autodonated = internal::AutoDonateInPlaceBuffers(
      output_destinations, absl::MakeConstSpan(&input_dtype, 1),
      absl::MakeConstSpan(&output_dims, 1), output_inputs, OpSplitMode::kNone,
      output_donated_indices, output_donated);
  // Postpone materialization across both ops whenever either donates a buffer,
  // so no graph break runs before all destination tensors are reassigned (and
  // DeferNever executes the pair in one graph with separate DeviceBufferLists).
  const bool autodonated = stats_autodonated || output_autodonated;

  // The "stage" key tells the two ops apart in the compilation cache.
  OpParamCacheKeys stats_param_keys = param_keys.Clone();
  TT_RETURN_IF_ERROR(stats_param_keys.SetParam("stage", "stats"));
  TT_RETURN_IF_ERROR(param_keys.SetParam("stage", "output"));

  // Run postponed materialization even on error (after dropping result refs)
  // so `kDeferAndFuse` breaks resume and `kDeferNever` flushes reassigned outs.
  absl::Status status =
      [&]() -> absl::Status {  // REF_CAPTURE_OK=called locally
    // Dispatch the stats op before assigning `outputs` so an `out=` tensor
    // aliasing `running_mean` or `running_variance` cannot overwrite them.
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRefArray<4> stats_results,
        (DispatchOp<4, 4>(
            std::move(stats_op_builder),
            {input, running_mean, running_variance, momentum_tensor},
            {.out_dtypes = stats_out_dtypes,
             .out_dims_list = stats_out_dims,
             .op_param_cache_keys = std::move(stats_param_keys),
             .donated_indices = std::move(stats_donated_indices),
             .autodonated = autodonated})));
    // The saved-stats tensors, and `output_keep_alive` below, keep both ops'
    // results referenced until every destination is assigned: assigning a view
    // destination can execute the stream in DeferNever, which must materialize
    // the results that are not assigned yet. They are dropped when this lambda
    // returns, before `RunPostponedMaterialization()`.
    std::vector<at::Tensor> op_inputs = std::move(output_inputs);
    op_inputs.push_back(MakeTensor(stats_results[0]));
    op_inputs.push_back(MakeTensor(stats_results[1]));
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRef output_result,
        DispatchOp<kDynamicSize>(
            std::move(output_op_builder), op_inputs,
            {.out_dtype = input_dtype,
             .out_dims = output_dims,
             .op_param_cache_keys = std::move(param_keys),
             .donated_indices = std::move(output_donated_indices),
             .autodonated = autodonated}));
    const at::Tensor output_keep_alive = MakeTensor(output_result);

    // Within each pass of `AssignResultsDonatedFirst`, the running stats come
    // first. Handles to the running stats, which share their storage.
    at::Tensor running_mean_handle = running_mean;
    at::Tensor running_variance_handle = running_variance;
    const std::array<at::Tensor*, 5> destinations = {
        &running_mean_handle, &running_variance_handle, &outputs[1],
        &outputs[2], &outputs[0]};
    std::array<std::optional<DeviceBufferRef>, 5> results = {
        std::move(stats_results[2]), std::move(stats_results[3]),
        std::move(stats_results[0]), std::move(stats_results[1]),
        std::move(output_result)};
    const std::array<bool, 5> donated = {
        stats_output_donated[2] != 0, stats_output_donated[3] != 0,
        stats_output_donated[0] != 0, stats_output_donated[1] != 0,
        output_donated[0] != 0};
    return AssignResultsDonatedFirst(destinations, absl::MakeSpan(results),
                                     donated, /*num_running_stats=*/2);
  }();
  if (autodonated) {
    status.Update(internal::RunPostponedMaterialization());
  }
  return status;
}

absl::StatusOr<DeviceBufferRefArray<3>> TpuBatchNorm(
    const at::Tensor& input, std::optional<at::Tensor> weight,
    std::optional<at::Tensor> bias, std::optional<at::Tensor> running_mean,
    std::optional<at::Tensor> running_variance, bool training, double momentum,
    double eps, OpParamCacheKeys param_keys) {
  TT_ASSIGN_OR_RETURN(auto p, PrepareBatchNormDispatch(
                                  input, weight, bias, running_mean,
                                  running_variance, training, momentum, eps));
  const std::array<absl::Span<const int64_t>, 3> output_dims = {
      p.output_dims[0], p.output_dims[1], p.output_dims[2]};
  std::optional<DeviceBufferRefArray<3>> results;
  TT_ASSIGN_OR_RETURN(results,
                      (DispatchOp<kDynamicSize, 3>(
                          std::move(p.op_builder), p.inputs,
                          {.out_dtypes = p.output_dtypes,
                           .out_dims_list = output_dims,
                           .op_param_cache_keys = std::move(param_keys)})));
  return std::move(*results);
}

absl::Status TpuBatchNormOut(const at::Tensor& input,
                             std::optional<at::Tensor> weight,
                             std::optional<at::Tensor> bias,
                             std::optional<at::Tensor> running_mean,
                             std::optional<at::Tensor> running_variance,
                             bool training, double momentum, double eps,
                             OpParamCacheKeys param_keys, at::Tensor& out,
                             at::Tensor& save_mean, at::Tensor& save_invstd) {
  TT_RETURN_IF_ERROR(ValidateBatchNormForwardInputs(
      input, weight, bias, running_mean, running_variance, training));
  const auto acc_type = ToAccumulateType(input.scalar_type());
  TT_RETURN_IF_ERROR(ValidateOutDtype(out, input.scalar_type(),
                                      /*allow_out_dtype_cast=*/false));
  TT_RETURN_IF_ERROR(
      ValidateOutDtype(save_mean, acc_type, /*allow_out_dtype_cast=*/false));
  TT_RETURN_IF_ERROR(
      ValidateOutDtype(save_invstd, acc_type, /*allow_out_dtype_cast=*/false));
  if (ShouldUpdateRunningStats(input, running_mean, running_variance,
                               training)) {
    std::array<at::Tensor, 3> outputs = {out, save_mean, save_invstd};
    return TpuBatchNormTrainingUpdateStats(
        input, std::move(weight), std::move(bias), *running_mean,
        *running_variance, momentum, eps, std::move(param_keys), outputs);
  }
  TT_ASSIGN_OR_RETURN(auto p, PrepareBatchNormDispatch(
                                  input, weight, bias, running_mean,
                                  running_variance, training, momentum, eps));
  const std::array<absl::Span<const int64_t>, 3> output_dims = {
      p.output_dims[0], p.output_dims[1], p.output_dims[2]};
  return DispatchOpOut<kDynamicSize, 3>(
      std::move(p.op_builder), p.inputs, {out, save_mean, save_invstd},
      {.out_dtypes = p.output_dtypes,
       .out_dims_list = output_dims,
       .op_param_cache_keys = std::move(param_keys)});
}

// Scalar configuration and optional-input indices shared by the backward
// parameter-gradient and input-gradient op builders.
struct BatchNormBackwardSpec {
  int weight_idx;
  int running_mean_idx;
  int running_var_idx;
  int save_mean_idx;
  int save_invstd_idx;
  bool training;
  bool share_reductions;
  double eps;
  mlir::ElementType acc_dtype;
};

// Outputs of the backward parameter-gradient op, including the training
// reductions when shared with the input-gradient op.
struct BatchNormBackwardParameterOutputs {
  at::Tensor grad_weight;  // UNINITIALIZED_TENSOR_OK
  at::Tensor grad_bias;    // UNINITIALIZED_TENSOR_OK
  std::vector<at::Tensor> reduction_tensors;
};

// Builds the gradients enabled in `mask`, and zero-sized placeholders for the
// disabled ones. Reuses `reductions` if given.
absl::StatusOr<MlirOpResults<3>> BuildBatchNormBackwardGradients(
    const BatchNormBackwardSpec& spec, absl::Span<mlir::MlirOp> mlir_inputs,
    const std::array<bool, 3> mask,
    const std::optional<MlirOpResults<2>>& reductions) {
  mlir::MlirOp grad_out_op = mlir_inputs[0];
  mlir::MlirOp input_op = mlir_inputs[1];
  std::optional<mlir::MlirOp> weight_op =
      GetOptionalMlirOp(mlir_inputs, spec.weight_idx);
  std::optional<mlir::MlirOp> running_mean_op =
      GetOptionalMlirOp(mlir_inputs, spec.running_mean_idx);
  std::optional<mlir::MlirOp> running_var_op =
      GetOptionalMlirOp(mlir_inputs, spec.running_var_idx);
  std::optional<mlir::MlirOp> save_mean_op =
      GetOptionalMlirOp(mlir_inputs, spec.save_mean_idx);
  std::optional<mlir::MlirOp> save_invstd_op =
      GetOptionalMlirOp(mlir_inputs, spec.save_invstd_idx);

  if (reductions.has_value()) {
    return BuildBatchNormBackwardTrainingFromReductions(
        grad_out_op, input_op, weight_op, running_mean_op, running_var_op,
        *save_mean_op, *save_invstd_op, (*reductions)[0], (*reductions)[1],
        mask, spec.acc_dtype);
  }
  return BuildBatchNormBackward(grad_out_op, input_op, weight_op,
                                running_mean_op, running_var_op, save_mean_op,
                                save_invstd_op, spec.training, spec.eps, mask,
                                spec.acc_dtype);
}

// Dispatches the op computing `grad_weight`, `grad_bias`, and (when
// `spec.share_reductions` is set) the two training reductions for the input
// gradient op to reuse.
absl::StatusOr<BatchNormBackwardParameterOutputs>
DispatchBatchNormBackwardParameters(const BatchNormBackwardSpec& spec,
                                    const std::vector<at::Tensor>& inputs,
                                    const std::array<bool, 3> output_mask,
                                    const mlir::ElementType weight_dtype,
                                    const int64_t num_features,
                                    OpParamCacheKeys param_keys) {
  TT_RETURN_IF_ERROR(param_keys.SetParam("gradient", "parameters"));
  auto op_builder =
      [spec,
       param_mask = std::array<bool, 3>{false, output_mask[1], output_mask[2]}](
          absl::Span<mlir::MlirOp> mlir_inputs,
          mlir::MlirBuilder& builder) -> absl::StatusOr<DynamicMlirOpResults> {
    std::optional<MlirOpResults<2>> reductions;
    if (spec.share_reductions) {
      TT_ASSIGN_OR_RETURN(
          reductions,
          BuildBatchNormBackwardTrainingReductions(
              /*grad_out=*/mlir_inputs[0],
              /*input=*/mlir_inputs[1],
              /*save_mean=*/mlir_inputs[spec.save_mean_idx], spec.acc_dtype));
    }
    TT_ASSIGN_OR_RETURN(MlirOpResults<3> gradients,
                        BuildBatchNormBackwardGradients(
                            spec, mlir_inputs, param_mask, reductions));
    DynamicMlirOpResults outputs = {gradients[1], gradients[2]};
    if (reductions.has_value()) {
      outputs.append(reductions->begin(), reductions->end());
    }
    return outputs;
  };

  const Dimensions feature_dims = {num_features};
  const Dimensions empty_dims = {0};
  const Dimensions grad_weight_dims =
      output_mask[1] ? feature_dims : empty_dims;
  const Dimensions grad_bias_dims = output_mask[2] ? feature_dims : empty_dims;
  std::vector<mlir::ElementType> output_dtypes = {weight_dtype, weight_dtype};
  std::vector<absl::Span<const int64_t>> output_dims_list = {grad_weight_dims,
                                                             grad_bias_dims};
  if (spec.share_reductions) {
    output_dtypes.insert(output_dtypes.end(), {spec.acc_dtype, spec.acc_dtype});
    output_dims_list.insert(output_dims_list.end(),
                            {feature_dims, feature_dims});
  }

  TT_ASSIGN_OR_RETURN(std::vector<DeviceBufferRef> results,
                      (DispatchOp<kDynamicSize, kDynamicSize>(
                          std::move(op_builder), inputs,
                          {.out_dtypes = output_dtypes,
                           .out_dims_list = output_dims_list,
                           .op_param_cache_keys = std::move(param_keys)})));

  BatchNormBackwardParameterOutputs outputs;
  if (output_mask[1]) {
    outputs.grad_weight = MakeTensor(std::move(results[0]));
  }
  if (output_mask[2]) {
    outputs.grad_bias = MakeTensor(std::move(results[1]));
  }
  if (spec.share_reductions) {
    outputs.reduction_tensors.push_back(MakeTensor(std::move(results[2])));
    outputs.reduction_tensors.push_back(MakeTensor(std::move(results[3])));
  }
  return outputs;
}

// Dispatches the op computing `grad_input`, reusing `reduction_tensors` from
// the parameter-gradient op when `spec.share_reductions` is set.
absl::StatusOr<at::Tensor> DispatchBatchNormBackwardInput(
    const BatchNormBackwardSpec& spec, const std::vector<at::Tensor>& inputs,
    const absl::Span<const at::Tensor> reduction_tensors,
    const mlir::ElementType output_dtype,
    const absl::Span<const int64_t> input_dims, OpParamCacheKeys param_keys) {
  TT_RETURN_IF_ERROR(param_keys.SetParam("gradient", "input"));
  std::vector<at::Tensor> grad_input_inputs;
  grad_input_inputs.reserve(inputs.size() + reduction_tensors.size());
  grad_input_inputs.insert(grad_input_inputs.end(), inputs.begin(),
                           inputs.end());
  grad_input_inputs.insert(grad_input_inputs.end(), reduction_tensors.begin(),
                           reduction_tensors.end());
  auto op_builder =
      [spec](absl::Span<mlir::MlirOp> mlir_inputs,
             mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
    // The parameter op's reductions are the last two inputs.
    std::optional<MlirOpResults<2>> reductions;
    if (spec.share_reductions) {
      reductions = MlirOpResults<2>{mlir_inputs[mlir_inputs.size() - 2],
                                    mlir_inputs[mlir_inputs.size() - 1]};
    }
    TT_ASSIGN_OR_RETURN(
        MlirOpResults<3> gradients,
        BuildBatchNormBackwardGradients(spec, mlir_inputs, {true, false, false},
                                        reductions));
    return gradients[0];
  };
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef grad_input_buffer,
      DispatchOp<kDynamicSize>(std::move(op_builder), grad_input_inputs,
                               {.out_dtype = output_dtype,
                                .out_dims = input_dims,
                                .op_param_cache_keys = std::move(param_keys)}));
  return MakeTensor(std::move(grad_input_buffer));
}

// Computes the gradients of `aten::native_batch_norm` enabled in `output_mask`,
// and returns undefined tensors for the disabled ones.
//
// The input gradient is dispatched as its own op, apart from the parameter
// gradients. The outputs of one op share a `DeviceBufferList`, which frees its
// device memory only when all of them are dead, so a single op would keep the
// activation-sized input gradient allocated for as long as a parameter's
// `.grad` lives. The parameter gradients are small, so they share an op.
absl::StatusOr<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
TpuBatchNormBackward(const at::Tensor& grad_out, const at::Tensor& input,
                     const std::optional<at::Tensor>& weight,
                     const std::optional<at::Tensor>& running_mean,
                     const std::optional<at::Tensor>& running_variance,
                     const std::optional<at::Tensor>& save_mean,
                     const std::optional<at::Tensor>& save_invstd,
                     const bool training, const double eps,
                     const std::array<bool, 3> output_mask,
                     OpParamCacheKeys param_keys) {
  TT_RETURN_IF_ERROR(ValidateBatchNormBackwardInputs(
      grad_out, input, weight, running_mean, running_variance, save_mean,
      save_invstd, training));

  std::vector<at::Tensor> inputs;
  inputs.reserve(7);  // Max inputs
  inputs.push_back(grad_out);
  inputs.push_back(input);

  const int weight_idx = AppendOptionalTensor(inputs, weight);
  const int running_mean_idx = AppendOptionalTensor(inputs, running_mean);
  const int running_var_idx = AppendOptionalTensor(inputs, running_variance);
  const int save_mean_idx = AppendOptionalTensor(inputs, save_mean);
  const int save_invstd_idx = AppendOptionalTensor(inputs, save_invstd);

  const c10::ScalarType acc_type = ToAccumulateType(input.scalar_type());
  TT_ASSIGN_OR_RETURN(const mlir::ElementType acc_dtype,
                      ConvertTo<mlir::ElementType>(acc_type));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType output_dtype,
                      ConvertTo<mlir::ElementType>(grad_out.scalar_type()));

  TT_ASSIGN_OR_RETURN(
      const mlir::ElementType weight_dtype,
      InferBackwardWeightDtype(output_dtype, training, weight, running_mean,
                               running_variance, save_mean, save_invstd));

  // In training, the input gradient needs two reductions over the batch, and
  // each parameter gradient needs one of them. When both the input gradient and
  // a parameter gradient are requested, the parameter op also returns them, and
  // the input op reuses them instead of computing them again; when only the
  // input gradient is requested, only the input op runs and computes them
  // inline. Training without the save stats is an error, which
  // `BuildBatchNormBackward` reports.
  const bool has_param_grads = output_mask[1] || output_mask[2];
  const BatchNormBackwardSpec spec = {
      .weight_idx = weight_idx,
      .running_mean_idx = running_mean_idx,
      .running_var_idx = running_var_idx,
      .save_mean_idx = save_mean_idx,
      .save_invstd_idx = save_invstd_idx,
      .training = training,
      .share_reductions = output_mask[0] && has_param_grads && training &&
                          save_mean && save_invstd,
      .eps = eps,
      .acc_dtype = acc_dtype,
  };

  // The "gradient" key tells the two ops apart in the compilation cache. The
  // key also holds the whole `output_mask`, which distinguishes the input op
  // with shared reductions from the one that computes them inline.
  BatchNormBackwardParameterOutputs parameter_outputs;
  if (has_param_grads) {
    TT_ASSIGN_OR_RETURN(
        parameter_outputs,
        DispatchBatchNormBackwardParameters(
            spec, inputs, output_mask, weight_dtype,
            input.size(kTorchFeaturesDimensionIndex), param_keys.Clone()));
  }

  at::Tensor grad_input;  // UNINITIALIZED_TENSOR_OK
  if (output_mask[0]) {
    TT_ASSIGN_OR_RETURN(
        grad_input, DispatchBatchNormBackwardInput(
                        spec, inputs, parameter_outputs.reduction_tensors,
                        output_dtype, input.sizes(), std::move(param_keys)));
  }

  return std::make_tuple(std::move(grad_input),
                         std::move(parameter_outputs.grad_weight),
                         std::move(parameter_outputs.grad_bias));
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenNativeBatchNorm(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_variance, bool training,
    double momentum, double eps) {
  TT_KERNEL(
      OpName::kNativeBatchNorm, param_keys,
      (input, weight, bias, running_mean, running_variance, training,
       IgnoreInCacheKey(momentum, "Passed as a tensor input when used"), eps),
      {
        if (ShouldUpdateRunningStats(
                input, SanitizeOptionalTensor(running_mean),
                SanitizeOptionalTensor(running_variance), training)) {
          std::array<at::Tensor, 3> outputs;
          TT_THROW_IF_ERROR(TpuBatchNormTrainingUpdateStats(
              input, SanitizeOptionalTensor(weight),
              SanitizeOptionalTensor(bias), *running_mean, *running_variance,
              momentum, eps, std::move(param_keys), outputs));
          return {outputs[0], outputs[1], outputs[2]};
        }
        TT_ASSIGN_OR_THROW(
            (auto [output, mean, variance_inverse]),
            TpuBatchNorm(input, SanitizeOptionalTensor(weight),
                         SanitizeOptionalTensor(bias),
                         SanitizeOptionalTensor(running_mean),
                         SanitizeOptionalTensor(running_variance), training,
                         momentum, eps, std::move(param_keys)));
        return {MakeTensor(std::move(output)), MakeTensor(std::move(mean)),
                MakeTensor(std::move(variance_inverse))};
      });
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> AtenNativeBatchNormOut(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_variance, bool training,
    double momentum, double eps, at::Tensor& out, at::Tensor& save_mean,
    at::Tensor& save_invstd) {
  TT_KERNEL(
      OpName::kNativeBatchNormOut, param_keys,
      (input, weight, bias, running_mean, running_variance, training,
       IgnoreInCacheKey(momentum, "Passed as a tensor input when used"), eps,
       out, save_mean, save_invstd),
      {
        TT_THROW_IF_ERROR(TpuBatchNormOut(
            input, SanitizeOptionalTensor(weight), SanitizeOptionalTensor(bias),
            SanitizeOptionalTensor(running_mean),
            SanitizeOptionalTensor(running_variance), training, momentum, eps,
            std::move(param_keys), out, save_mean, save_invstd));

        return {out, save_mean, save_invstd};
      });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenNativeBatchNormLegit(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, at::Tensor& running_mean,
    at::Tensor& running_variance, bool training, double momentum, double eps) {
  TT_KERNEL(
      OpName::kNativeBatchNormLegit, _,
      (input, IgnoreInCacheKey(weight, "Delegates to AtenNativeBatchNorm"),
       IgnoreInCacheKey(bias, "Delegates to AtenNativeBatchNorm"), running_mean,
       running_variance,
       IgnoreInCacheKey(training, "Delegates to AtenNativeBatchNorm"),
       IgnoreInCacheKey(momentum, "Delegates to AtenNativeBatchNorm"),
       IgnoreInCacheKey(eps, "Delegates to AtenNativeBatchNorm")),
      {
        return AtenNativeBatchNorm(input, weight, bias, running_mean,
                                   running_variance, training, momentum, eps);
      });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenNativeBatchNormLegitNoStats(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, bool training, double momentum,
    double eps) {
  TT_KERNEL(
      OpName::kNativeBatchNormLegitNoStats, _,
      (input, IgnoreInCacheKey(weight, "Delegates to AtenNativeBatchNorm"),
       IgnoreInCacheKey(bias, "Delegates to AtenNativeBatchNorm"),
       IgnoreInCacheKey(training, "Delegates to AtenNativeBatchNorm"),
       IgnoreInCacheKey(momentum, "Delegates to AtenNativeBatchNorm"),
       IgnoreInCacheKey(eps, "Delegates to AtenNativeBatchNorm")),
      {
        return AtenNativeBatchNorm(
            input, weight, bias, /*running_mean=*/std::nullopt,
            /*running_variance=*/std::nullopt, training, momentum, eps);
      });
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> AtenNativeBatchNormLegitOut(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, at::Tensor& running_mean,
    at::Tensor& running_variance, bool training, double momentum, double eps,
    at::Tensor& out, at::Tensor& save_mean, at::Tensor& save_invstd) {
  TT_KERNEL(
      OpName::kNativeBatchNormLegitOut, param_keys,
      (input, weight, bias, running_mean, running_variance, training,
       IgnoreInCacheKey(momentum, "Passed as a tensor input when used"), eps,
       out, save_mean, save_invstd),
      {
        TT_THROW_IF_ERROR(TpuBatchNormOut(
            input, SanitizeOptionalTensor(weight), SanitizeOptionalTensor(bias),
            SanitizeOptionalTensor(running_mean),
            SanitizeOptionalTensor(running_variance), training, momentum, eps,
            std::move(param_keys), out, save_mean, save_invstd));

        return {out, save_mean, save_invstd};
      });
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&>
AtenNativeBatchNormLegitNoStatsOut(const at::Tensor& input,
                                   const std::optional<at::Tensor>& weight,
                                   const std::optional<at::Tensor>& bias,
                                   bool training, double momentum, double eps,
                                   at::Tensor& out, at::Tensor& save_mean,
                                   at::Tensor& save_invstd) {
  TT_KERNEL(
      OpName::kNativeBatchNormLegitNoStatsOut, param_keys,
      (input, weight, bias, training,
       IgnoreInCacheKey(momentum, "Doesn't affect SHLO"), eps, out, save_mean,
       save_invstd),
      {
        TT_THROW_IF_ERROR(TpuBatchNormOut(
            input, SanitizeOptionalTensor(weight), SanitizeOptionalTensor(bias),
            /*running_mean=*/std::nullopt, /*running_variance=*/std::nullopt,
            training, momentum, eps, std::move(param_keys), out, save_mean,
            save_invstd));

        return {out, save_mean, save_invstd};
      });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenNativeBatchNormBackward(
    const at::Tensor& grad_out, const at::Tensor& input,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& running_mean,
    const std::optional<at::Tensor>& running_variance,
    const std::optional<at::Tensor>& save_mean,
    const std::optional<at::Tensor>& save_invstd, bool training, double eps,
    std::array<bool, 3> output_mask) {
  TT_KERNEL(OpName::kNativeBatchNormBackward, param_keys,
            (grad_out, input, weight, running_mean, running_variance, save_mean,
             save_invstd, training, eps, output_mask),
            {
              TT_ASSIGN_OR_THROW(
                  auto gradients,
                  TpuBatchNormBackward(
                      grad_out, input, SanitizeOptionalTensor(weight),
                      SanitizeOptionalTensor(running_mean),
                      SanitizeOptionalTensor(running_variance),
                      SanitizeOptionalTensor(save_mean),
                      SanitizeOptionalTensor(save_invstd), training, eps,
                      output_mask, std::move(param_keys)));
              return gradients;
            });
}

}  // namespace torch_tpu
