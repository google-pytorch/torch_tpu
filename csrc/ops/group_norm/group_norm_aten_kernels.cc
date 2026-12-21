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

#include "csrc/ops/group_norm/group_norm_aten_kernels.h"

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
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/DeviceGuard.h"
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
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

struct GroupNormForwardShloResults {
  mlir::MlirOp output;
  mlir::MlirOp mean;
  mlir::MlirOp rstd;
};

// Builds `ds` and `db` of the group norm backward (see below), which all the
// gradients depend on, in the computation dtype of `input_op`.
absl::StatusOr<MlirOpResults<2>> BuildGroupNormBackwardReductions(
    mlir::MlirOp grad_output_op, mlir::MlirOp input_op, const int64_t n,
    const int64_t c, const int64_t h_w) {
  mlir::MlirBuilder& builder = input_op.getBuilder();
  TT_ASSIGN_OR_RETURN(const mlir::ElementType comp_elem_type,
                      InferComputationDtype(GetElementTypeOrDie(input_op)));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_output_comp,
                      CastIfNeeded(grad_output_op, comp_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_comp,
                      CastIfNeeded(input_op, comp_elem_type));
  const mlir::Type comp_type = GetTensorTypeOrDie(input_comp).getElementType();
  mlir::MlirOp zeros = MakeScalarConstant(builder, 0.0, comp_type);
  const auto sum_reduce_builder = [comp_type](mlir::RegionBuilder& rb) {
    mlir::stablehlo::buildReduceBody<mlir::stablehlo::AddOp>(
        comp_type, rb.getRegion(), rb.getOpBuilder());
  };

  // Reshape the inputs to [N, C, HxW], and reduce them to [N, C].
  const Dimensions n_c_hxw_shape = {n, c, h_w};
  mlir::MlirOp grad_output_reshaped =
      mlir::stablehlo::Reshape(grad_output_comp, n_c_hxw_shape);
  mlir::MlirOp input_reshaped =
      mlir::stablehlo::Reshape(input_comp, n_c_hxw_shape);
  mlir::MlirOp mul_in_grad =
      mlir::stablehlo::Mul(grad_output_reshaped, input_reshaped);
  mlir::MlirOp ds = mlir::stablehlo::Reduce(builder, mul_in_grad, zeros,
                                            sum_reduce_builder, {2})[0];
  mlir::MlirOp db = mlir::stablehlo::Reduce(builder, grad_output_reshaped,
                                            zeros, sum_reduce_builder, {2})[0];
  return MlirOpResults<2>{ds, db};
}

// Builds `d_input` of the group norm backward from `ds` and `db` (see
// BuildGroupNormBackwardReductions).
//
// Math pseudo code, referencing pytorch decomposition:
// py/torch/_decomp/decompositions.py;l=1512
//
//   cpg = C // group
//   s = 1.0 / (HxW * cpg)
//   If weight exists:
//      ds_val = sum(ds * weight, dim=2_of_group) -> [N, G]
//      db_val = sum(db * weight, dim=2_of_group) -> [N, G]
//      c1 = rstd[..., None] * weight
//   Else:
//      ds_val = sum(ds, dim=2_of_group) -> [N, G]
//      db_val = sum(db, dim=2_of_group) -> [N, G]
//      c1 = rstd[..., None] * 1
//
//   c2 = (db_val * mean - ds_val) * rstd^3 * s
//   c3 = -c2 * mean - db_val * rstd * s
//   dX = grad * c1 + input * c2 + c3
absl::StatusOr<mlir::MlirOp> BuildGroupNormBackwardInput(
    mlir::MlirOp grad_output_op, mlir::MlirOp input_op, mlir::MlirOp mean_op,
    mlir::MlirOp rstd_op, std::optional<mlir::MlirOp> weight_op,
    mlir::MlirOp ds, mlir::MlirOp db, const int64_t n, const int64_t c,
    const int64_t h_w, const int64_t group) {
  mlir::MlirBuilder& builder = input_op.getBuilder();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  const mlir::ElementType input_elem_type = GetElementTypeOrDie(input_op);

  TT_ASSIGN_OR_RETURN(const mlir::ElementType comp_elem_type,
                      InferComputationDtype(input_elem_type));

  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_output_comp,
                      CastIfNeeded(grad_output_op, comp_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_comp,
                      CastIfNeeded(input_op, comp_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp mean_comp,
                      CastIfNeeded(mean_op, comp_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp rstd_comp,
                      CastIfNeeded(rstd_op, comp_elem_type));
  std::optional<mlir::MlirOp> weight_comp;
  if (weight_op.has_value()) {
    TT_ASSIGN_OR_RETURN(weight_comp,
                        CastIfNeeded(weight_op.value(), comp_elem_type));
  }

  const mlir::Type comp_type = GetTensorTypeOrDie(input_comp).getElementType();
  mlir::MlirOp zeros = MakeScalarConstant(builder, 0.0, comp_type);
  const auto sum_reduce_builder = [comp_type](mlir::RegionBuilder& rb) {
    mlir::stablehlo::buildReduceBody<mlir::stablehlo::AddOp>(
        comp_type, rb.getRegion(), rb.getOpBuilder());
  };

  const int64_t cpg = c / group;
  mlir::MlirOp ds_val, db_val, c1;
  const Dimensions n_g_cpg_shape = {n, group, cpg};
  const mlir::RankedTensorType type_ngc =
      mlir::RankedTensorType::get(n_g_cpg_shape, comp_type);

  if (weight_comp.has_value()) {
    // weight: [C] -> Broadcast to [N, C] to multiply with ds/db
    mlir::MlirOp weight_broadcast_nc = mlir::stablehlo::BroadcastInDim(
        GetTensorTypeOrDie(ds), weight_comp.value(),
        /*broadcast_dimensions=*/{1});

    mlir::MlirOp ds_weighted = mlir::stablehlo::Mul(ds, weight_broadcast_nc);
    mlir::MlirOp db_weighted = mlir::stablehlo::Mul(db, weight_broadcast_nc);

    // Reshape weighted ds/db to [N, C] -> [N, G, CPG]
    mlir::MlirOp ds_weighted_reshaped =
        mlir::stablehlo::Reshape(ds_weighted, n_g_cpg_shape);
    mlir::MlirOp db_weighted_reshaped =
        mlir::stablehlo::Reshape(db_weighted, n_g_cpg_shape);

    // Reduce on dim 2 (CPG) -> [N, G]
    ds_val = mlir::stablehlo::Reduce(builder, ds_weighted_reshaped, zeros,
                                     sum_reduce_builder, {2})[0];
    db_val = mlir::stablehlo::Reduce(builder, db_weighted_reshaped, zeros,
                                     sum_reduce_builder, {2})[0];

    // rstd: [N, G] -> Broadcast to [N, G, CPG] (dims 0, 1)
    mlir::MlirOp rstd_bcast_ngc =
        mlir::stablehlo::BroadcastInDim(type_ngc, rstd_comp,
                                        /*broadcast_dimensions=*/{0, 1});

    // weight: [C] -> Reshape [G, CPG] -> Broadcast to [N, G, CPG] (dims 1, 2)
    mlir::MlirOp weight_reshaped_gc =
        mlir::stablehlo::Reshape(weight_comp.value(), {group, cpg});
    mlir::MlirOp weight_bcast_ngc =
        mlir::stablehlo::BroadcastInDim(type_ngc, weight_reshaped_gc,
                                        /*broadcast_dimensions=*/{1, 2});

    // c1 = rstd.unsqueeze(-1) * weight.reshape(1, group, cpg)
    c1 = mlir::stablehlo::Mul(rstd_bcast_ngc, weight_bcast_ngc);
  } else {
    mlir::MlirOp ds_reshaped = mlir::stablehlo::Reshape(ds, n_g_cpg_shape);
    mlir::MlirOp db_reshaped = mlir::stablehlo::Reshape(db, n_g_cpg_shape);

    ds_val = mlir::stablehlo::Reduce(builder, ds_reshaped, zeros,
                                     sum_reduce_builder, {2})[0];
    db_val = mlir::stablehlo::Reduce(builder, db_reshaped, zeros,
                                     sum_reduce_builder, {2})[0];

    // c1 = rstd.unsqueeze(-1) * 1
    // Effectively just broadcasting rstd [N, G] -> [N, G, CPG]
    c1 = mlir::stablehlo::BroadcastInDim(type_ngc, rstd_comp,
                                         /*broadcast_dimensions=*/{0, 1});
  }

  const double s_val = 1.0 / (h_w * cpg);
  mlir::MlirOp s = MakeScalarConstant(builder, s_val, comp_type);
  mlir::MlirOp s_broadcast =
      mlir::stablehlo::BroadcastInDim(GetTensorTypeOrDie(ds_val), s,
                                      /*broadcast_dimensions=*/{});

  // All ops here are [N, G]
  // c2 = (db_val * mean - ds_val) * rstd * rstd * rstd * s
  mlir::MlirOp db_val_mean = mlir::stablehlo::Mul(db_val, mean_comp);
  mlir::MlirOp mean_sub_ds = mlir::stablehlo::Subtract(db_val_mean, ds_val);
  mlir::MlirOp rstd_pow2 = mlir::stablehlo::Mul(rstd_comp, rstd_comp);
  mlir::MlirOp rstd_pow3 = mlir::stablehlo::Mul(rstd_pow2, rstd_comp);
  mlir::MlirOp c2_term = mlir::stablehlo::Mul(mean_sub_ds, rstd_pow3);
  mlir::MlirOp c2 = mlir::stablehlo::Mul(c2_term, s_broadcast);

  // c3 = -c2 * mean - db_val * rstd * s
  mlir::MlirOp neg_c2 = mlir::stablehlo::Neg(c2);
  mlir::MlirOp neg_c2_mean = mlir::stablehlo::Mul(neg_c2, mean_comp);
  mlir::MlirOp db_val_rstd = mlir::stablehlo::Mul(db_val, rstd_comp);
  mlir::MlirOp db_val_rstd_s = mlir::stablehlo::Mul(db_val_rstd, s_broadcast);
  mlir::MlirOp c3 = mlir::stablehlo::Subtract(neg_c2_mean, db_val_rstd_s);

  // d_input = grad_output * c1 + input * c2 + c3
  // Need to broadcast c1, c2, c3 to [N, G, CPG, HxW]
  const Dimensions n_g_cpg_hxw_shape = {n, group, cpg, h_w};
  const mlir::RankedTensorType target_type =
      mlir::RankedTensorType::get(n_g_cpg_hxw_shape, comp_type);

  // c1 [N, G, CPG] -> [N, G, CPG, HxW] (dims 0, 1, 2)
  mlir::MlirOp c1_final =
      mlir::stablehlo::BroadcastInDim(target_type, c1,
                                      /*broadcast_dimensions=*/{0, 1, 2});
  // c2 [N, G] -> [N, G, CPG, HxW] (dims 0, 1)
  mlir::MlirOp c2_final =
      mlir::stablehlo::BroadcastInDim(target_type, c2,
                                      /*broadcast_dimensions=*/{0, 1});
  // c3 [N, G] -> [N, G, CPG, HxW] (dims 0, 1)
  mlir::MlirOp c3_final =
      mlir::stablehlo::BroadcastInDim(target_type, c3,
                                      /*broadcast_dimensions=*/{0, 1});

  // Reshape grad_output/input to [N, G, CPG, HxW]
  mlir::MlirOp grad_reshaped_full =
      mlir::stablehlo::Reshape(grad_output_comp, n_g_cpg_hxw_shape);
  mlir::MlirOp input_reshaped_full =
      mlir::stablehlo::Reshape(input_comp, n_g_cpg_hxw_shape);

  mlir::MlirOp term1 = mlir::stablehlo::Mul(grad_reshaped_full, c1_final);
  mlir::MlirOp term2 = mlir::stablehlo::Mul(input_reshaped_full, c2_final);

  mlir::MlirOp dx_full = mlir::stablehlo::Add(term1, term2);
  dx_full = mlir::stablehlo::Add(dx_full, c3_final);

  // Reshape back to [N, C, HxW]
  mlir::MlirOp dx_reshaped =
      mlir::stablehlo::Reshape(dx_full, input_type.getShape());
  return CastIfNeeded(dx_reshaped, input_elem_type);
}

// Builds `d_weight` and `d_bias` of the group norm backward from `mean`,
// `rstd`, and `ds`/`db` (see BuildGroupNormBackwardReductions). Disabled
// outputs are scalar placeholders.
//
// Math pseudo code:
//   term = (ds - db * mean) * rstd  (all viewed as [N, G, CPG])
//   d_weight = sum(term, dim=0) -> [C]
//   d_bias = sum(db, dim=0) -> [C]
absl::StatusOr<MlirOpResults<2>> BuildGroupNormBackwardParameters(
    mlir::MlirOp mean_op, mlir::MlirOp rstd_op, mlir::MlirOp ds,
    mlir::MlirOp db, const int64_t n, const int64_t c, const int64_t group,
    const mlir::ElementType input_elem_type,
    const mlir::ElementType weight_elem_type,
    const std::array<bool, 3> output_mask) {
  mlir::MlirBuilder& builder = db.getBuilder();
  TT_ASSIGN_OR_RETURN(const mlir::ElementType comp_elem_type,
                      InferComputationDtype(input_elem_type));
  const mlir::Type comp_type = GetTensorTypeOrDie(db).getElementType();
  mlir::MlirOp zeros = MakeScalarConstant(builder, 0.0, comp_type);
  const auto sum_reduce_builder = [comp_type](mlir::RegionBuilder& rb) {
    mlir::stablehlo::buildReduceBody<mlir::stablehlo::AddOp>(
        comp_type, rb.getRegion(), rb.getOpBuilder());
  };

  mlir::MlirOp d_weight_op;
  if (output_mask[1]) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp mean_comp,
                        CastIfNeeded(mean_op, comp_elem_type));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp rstd_comp,
                        CastIfNeeded(rstd_op, comp_elem_type));

    const int64_t cpg = c / group;
    const Dimensions n_g_cpg_shape = {n, group, cpg};
    const mlir::RankedTensorType type_ngc =
        mlir::RankedTensorType::get(n_g_cpg_shape, comp_type);

    mlir::MlirOp ds_view = mlir::stablehlo::Reshape(ds, n_g_cpg_shape);
    mlir::MlirOp db_view = mlir::stablehlo::Reshape(db, n_g_cpg_shape);

    // mean/rstd [N, G] -> [N, G, CPG] (dims 0, 1)
    mlir::MlirOp mean_bcast =
        mlir::stablehlo::BroadcastInDim(type_ngc, mean_comp,
                                        /*broadcast_dimensions=*/{0, 1});
    mlir::MlirOp rstd_bcast =
        mlir::stablehlo::BroadcastInDim(type_ngc, rstd_comp,
                                        /*broadcast_dimensions=*/{0, 1});

    mlir::MlirOp db_mean = mlir::stablehlo::Mul(db_view, mean_bcast);
    mlir::MlirOp diff = mlir::stablehlo::Subtract(ds_view, db_mean);
    mlir::MlirOp mul_rstd = mlir::stablehlo::Mul(diff, rstd_bcast);

    // sum(dim=0) -> [G, CPG]
    mlir::MlirOp sum_term = mlir::stablehlo::Reduce(builder, mul_rstd, zeros,
                                                    sum_reduce_builder, {0})[0];

    // Reshape [G, CPG] -> [C]
    mlir::MlirOp d_weight_comp = mlir::stablehlo::Reshape(sum_term, {c});
    TT_ASSIGN_OR_RETURN(d_weight_op,
                        CastIfNeeded(d_weight_comp, weight_elem_type));
  } else {
    // Dispatcher expects a scalar placeholder when output_mask[1] is false.
    d_weight_op = MakeScalarConstant(builder, 0.0, weight_elem_type);
  }

  mlir::MlirOp d_bias_op;
  if (output_mask[2]) {
    mlir::MlirOp d_bias_comp =
        mlir::stablehlo::Reduce(builder, db, zeros, sum_reduce_builder, {0})[0];
    TT_ASSIGN_OR_RETURN(d_bias_op, CastIfNeeded(d_bias_comp, weight_elem_type));
  } else {
    // Dispatcher expects a scalar placeholder when output_mask[2] is false.
    d_bias_op = MakeScalarConstant(builder, 0.0, weight_elem_type);
  }

  return MlirOpResults<2>{d_weight_op, d_bias_op};
}

absl::StatusOr<at::Tensor> MakeEmptyTensorIf(const bool enabled,
                                             at::IntArrayRef sizes,
                                             const c10::ScalarType dtype,
                                             const at::Tensor& device_source) {
  if (!enabled) {
    return at::Tensor();
  }
  return MakeEmptyTensor(sizes, dtype, device_source.device());
}

absl::Status ValidateTpuTensorDevice(const at::Tensor& tensor,
                                     const std::string_view name) {
  TT_RET_CHECK(IsPrivateUse1Device(tensor), error::kInvalidArgument)
      << "expected " << name << " to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << tensor.device();
  return absl::OkStatus();
}

absl::StatusOr<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
DispatchEmptyGroupNormBackward(const at::Tensor& input, const at::Tensor& mean,
                               const std::optional<at::Tensor>& weight,
                               const bool has_weight, const int64_t c,
                               const mlir::ElementType weight_dtype,
                               const std::array<bool, 3> output_mask,
                               const Dimensions& weight_grad_dims,
                               const Dimensions& bias_grad_dims,
                               OpParamCacheKeys param_keys) {
  const c10::DeviceGuard device_guard(input.device());
  TT_ASSIGN_OR_RETURN(at::Tensor d_input,
                      MakeEmptyTensorIf(output_mask[0], input.sizes(),
                                        input.scalar_type(), input));
  const c10::ScalarType weight_scalar_type =
      has_weight ? weight->scalar_type() : mean.scalar_type();
  if (c == 0) {
    TT_ASSIGN_OR_RETURN(
        at::Tensor d_weight,
        MakeEmptyTensorIf(output_mask[1], {0}, weight_scalar_type, input));
    TT_ASSIGN_OR_RETURN(
        at::Tensor d_bias,
        MakeEmptyTensorIf(output_mask[2], {0}, weight_scalar_type, input));
    return std::make_tuple(std::move(d_input), std::move(d_weight),
                           std::move(d_bias));
  }
  if (!output_mask[1] && !output_mask[2]) {
    return std::make_tuple(std::move(d_input), at::Tensor(), at::Tensor());
  }
  TT_RETURN_IF_ERROR(param_keys.SetParam("gradient", "empty_parameters"));
  std::vector<at::Tensor> zero_inputs;
  if (has_weight) {
    zero_inputs.push_back(*weight);
  }
  auto zero_builder =
      [c, weight_dtype, output_mask](
          absl::Span<const mlir::MlirOp> /*inputs*/,
          mlir::MlirBuilder& builder) -> absl::StatusOr<MlirOpResults<2>> {
    mlir::MlirOp zero_weight_scalar =
        MakeScalarConstant(builder, 0.0, weight_dtype);
    const mlir::RankedTensorType weight_tensor_type =
        mlir::makeTensorType(builder.getContext(), {c}, weight_dtype);
    mlir::MlirOp zero_channel = mlir::stablehlo::BroadcastInDim(
        weight_tensor_type, zero_weight_scalar, /*broadcast_dimensions=*/{});
    return {{output_mask[1] ? zero_channel : zero_weight_scalar,
             output_mask[2] ? zero_channel : zero_weight_scalar}};
  };
  TT_ASSIGN_OR_RETURN((auto [d_weight_buf, d_bias_buf]),
                      (DispatchOp<kDynamicSize, 2>(
                          std::move(zero_builder),
                          /*inputs=*/zero_inputs,
                          {.out_dtypes = {weight_dtype, weight_dtype},
                           .out_dims_list = {weight_grad_dims, bias_grad_dims},
                           .op_param_cache_keys = std::move(param_keys)})));
  return std::make_tuple(
      std::move(d_input),
      output_mask[1] ? MakeTensor(std::move(d_weight_buf)) : at::Tensor(),
      output_mask[2] ? MakeTensor(std::move(d_bias_buf)) : at::Tensor());
}

absl::Status ValidateGroupNormBackwardInputs(
    const at::Tensor& grad_out, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& rstd, const std::optional<at::Tensor>& weight,
    const int64_t n, const int64_t c, const int64_t h_w, const int64_t group) {
  const bool has_weight = weight.has_value() && weight->defined();
  TT_RETURN_IF_ERROR(ValidateTpuTensorDevice(grad_out, "grad_out"));
  TT_RETURN_IF_ERROR(ValidateTpuTensorDevice(input, "input"));
  TT_RETURN_IF_ERROR(ValidateTpuTensorDevice(mean, "mean"));
  TT_RETURN_IF_ERROR(ValidateTpuTensorDevice(rstd, "rstd"));
  if (has_weight) {
    TT_RETURN_IF_ERROR(ValidateTpuTensorDevice(*weight, "weight"));
  }
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(grad_out));
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(input));
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(mean));
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(rstd));
  if (has_weight) {
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(*weight));
  }
  TT_RET_CHECK(grad_out.scalar_type() == input.scalar_type(),
               error::kInvalidArgument)
      << "expected grad_out and input to have the same dtype, got "
      << ToString(grad_out.scalar_type()) << " and "
      << ToString(input.scalar_type());
  // Input validations:
  // grad_out & input shape: (N, C, HxW)
  // mean & rstd shape: (N, group)
  // weight shape: (C) if provided else ()
  TT_RET_CHECK(n >= 0, error::kInvalidArgument)
      << "expected batch size to be >= 0, got " << n;
  if (n > 0) {
    TT_RET_CHECK(IsFloatingPoint(input), error::kInvalidArgument)
        << "expected input dtype to be floating point, got "
        << ToString(input.scalar_type());
  }
  const bool has_mixed =
      mean.scalar_type() != input.scalar_type() ||
      rstd.scalar_type() != input.scalar_type() ||
      (has_weight && weight->scalar_type() != input.scalar_type());
  if (has_mixed) {
    const bool is_half_or_bf16 =
        input.scalar_type() == at::ScalarType::Half ||
        input.scalar_type() == at::ScalarType::BFloat16;
    TT_RET_CHECK(is_half_or_bf16, error::kInvalidArgument)
        << "expected float16 or bfloat16 input for mixed-dtype group_norm, "
        << "got " << ToString(input.scalar_type());
    TT_RET_CHECK(mean.scalar_type() == at::ScalarType::Float,
                 error::kInvalidArgument)
        << "expected mean dtype to be float32 for mixed-dtype group_norm, "
        << "got " << ToString(mean.scalar_type());
    TT_RET_CHECK(rstd.scalar_type() == at::ScalarType::Float,
                 error::kInvalidArgument)
        << "expected rstd dtype to be float32 for mixed-dtype group_norm, "
        << "got " << ToString(rstd.scalar_type());
    TT_RET_CHECK(!has_weight || weight->scalar_type() == at::ScalarType::Float,
                 error::kInvalidArgument)
        << "expected weight dtype to be float32 for mixed-dtype group_norm, "
        << "got " << ToString(weight->scalar_type());
  }
  TT_RET_CHECK(c >= 0, error::kInvalidArgument)
      << "expected number of channels to be >= 0, got " << c;
  TT_RET_CHECK(h_w >= 0, error::kInvalidArgument)
      << "expected HxW to be >= 0, got " << h_w;
  TT_ASSIGN_OR_RETURN(const int64_t nc, SafeMultiply(n, c));
  TT_ASSIGN_OR_RETURN(const int64_t expected_numel, SafeMultiply(nc, h_w));
  TT_RET_CHECK(grad_out.numel() == expected_numel, error::kInvalidArgument)
      << "expected grad_out to have " << expected_numel << " elements"
      << ", got " << grad_out.numel();
  TT_RET_CHECK(input.numel() == expected_numel, error::kInvalidArgument)
      << "expected input to have " << expected_numel << " elements"
      << ", got " << input.numel();
  TT_RET_CHECK(grad_out.sizes() == input.sizes(), error::kInvalidArgument)
      << "expected grad_out and input to have the same dimensions, "
         "got grad_out size "
      << grad_out.sizes() << ", input size " << input.sizes();
  TT_RET_CHECK(mean.sizes() == at::IntArrayRef({n, group}),
               error::kInvalidArgument)
      << "expected mean to have shape [" << n << ", " << group << "]"
      << ", got " << mean.sizes();
  TT_RET_CHECK(mean.sizes() == rstd.sizes(), error::kInvalidArgument)
      << "expected mean and rstd to have the same shape"
      << ", got mean size " << mean.sizes() << " and rstd size "
      << rstd.sizes();

  // If weight exists, grad_weight is [C]
  if (has_weight) {
    TT_RET_CHECK(weight->numel() == c, error::kInvalidArgument)
        << "expected weight to have " << c << " elements"
        << ", got " << weight->numel();
  }
  TT_RET_CHECK(group > 0, error::kInvalidArgument)
      << "expected num groups to be greater than 0, got " << group;
  TT_RET_CHECK(c % group == 0, error::kInvalidArgument)
      << "expected number of channels to be divisible by num_groups (" << group
      << "), got " << c;
  return absl::OkStatus();
}

absl::Status ValidateGroupNormForwardInputs(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, int64_t n, int64_t c, int64_t h_w,
    int64_t group) {
  TT_RETURN_IF_ERROR(ValidateTpuTensorDevice(input, "input"));
  if (weight.has_value()) {
    TT_RETURN_IF_ERROR(ValidateTpuTensorDevice(*weight, "weight"));
  }
  if (bias.has_value()) {
    TT_RETURN_IF_ERROR(ValidateTpuTensorDevice(*bias, "bias"));
  }
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(input));
  if (weight.has_value()) {
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(*weight));
  }
  if (bias.has_value()) {
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(*bias));
  }
  TT_RET_CHECK(n >= 0, error::kInvalidArgument)
      << "expected batch size to be >= 0, got " << n;
  if (n > 0) {
    TT_RET_CHECK(IsFloatingPoint(input), error::kInvalidArgument)
        << "expected input dtype to be floating point, got "
        << ToString(input.scalar_type());
  }
  TT_RET_CHECK(c > 0, error::kInvalidArgument)
      << "expected number of channels to be greater than 0, got " << c;
  TT_RET_CHECK(h_w > 0, error::kInvalidArgument)
      << "expected HxW to be greater than 0, got " << h_w;
  TT_RET_CHECK(group > 0, error::kInvalidArgument)
      << "expected num groups to be greater than 0, got " << group;
  TT_RET_CHECK(c % group == 0, error::kInvalidArgument)
      << "expected number of channels to be divisible by num_groups (" << group
      << "), got " << c;
  TT_ASSIGN_OR_RETURN(const int64_t nc, SafeMultiply(n, c));
  TT_ASSIGN_OR_RETURN(const int64_t expected_numel, SafeMultiply(nc, h_w));
  TT_RET_CHECK(input.numel() == expected_numel, error::kInvalidArgument)
      << "expected input to have " << expected_numel << " elements, got "
      << input.numel();
  if (weight.has_value()) {
    TT_RET_CHECK(weight->dim() == 1 && weight->numel() == c,
                 error::kInvalidArgument)
        << "expected weight to be a 1D tensor of size " << c << ", got "
        << ToString(weight->sizes());
  }
  if (bias.has_value()) {
    TT_RET_CHECK(bias->dim() == 1 && bias->numel() == c,
                 error::kInvalidArgument)
        << "expected bias to be a 1D tensor of size " << c << ", got "
        << ToString(bias->sizes());
  }
  const bool has_mixed =
      (weight.has_value() && weight->scalar_type() != input.scalar_type()) ||
      (bias.has_value() && bias->scalar_type() != input.scalar_type());
  if (has_mixed) {
    const bool is_half_or_bf16 =
        input.scalar_type() == at::ScalarType::Half ||
        input.scalar_type() == at::ScalarType::BFloat16;
    TT_RET_CHECK(is_half_or_bf16, error::kInvalidArgument)
        << "expected float16 or bfloat16 input for mixed-dtype group_norm, "
        << "got " << ToString(input.scalar_type());
    TT_RET_CHECK(
        !weight.has_value() || weight->scalar_type() == at::ScalarType::Float,
        error::kInvalidArgument)
        << "expected weight dtype to be float32 for mixed-dtype group_norm, "
        << "got " << ToString(weight->scalar_type());
    TT_RET_CHECK(
        !bias.has_value() || bias->scalar_type() == at::ScalarType::Float,
        error::kInvalidArgument)
        << "expected bias dtype to be float32 for mixed-dtype group_norm, "
        << "got " << ToString(bias->scalar_type());
  }
  return absl::OkStatus();
}

at::ScalarType ResolveGroupNormStatDtype(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias) {
  if (weight.has_value() && weight->scalar_type() != input.scalar_type()) {
    return weight->scalar_type();
  }
  if (bias.has_value() && bias->scalar_type() != input.scalar_type()) {
    return bias->scalar_type();
  }
  return input.scalar_type();
}

absl::StatusOr<GroupNormForwardShloResults> BuildGroupNormForwardShlo(
    mlir::MlirOp input_op, std::optional<mlir::MlirOp> weight_op,
    std::optional<mlir::MlirOp> bias_op, int64_t n, int64_t c, int64_t h_w,
    int64_t group, double eps, mlir::ElementType stat_elem_type) {
  mlir::MlirBuilder& builder = input_op.getBuilder();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  const mlir::ElementType input_elem_type = GetElementTypeOrDie(input_op);
  TT_RET_CHECK(input_type.hasStaticShape() &&
                   (!weight_op.has_value() ||
                    GetTensorTypeOrDie(*weight_op).hasStaticShape()) &&
                   (!bias_op.has_value() ||
                    GetTensorTypeOrDie(*bias_op).hasStaticShape()),
               error::kPythonNotImplementedError)
      << "bounded dynamic shapes are not yet supported";

  if (n == 0) {
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp empty_mean,
        MakeZeroSizedTensor(builder, stat_elem_type, {0, group}));
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp empty_rstd,
        MakeZeroSizedTensor(builder, stat_elem_type, {0, group}));
    return GroupNormForwardShloResults{
        .output = input_op, .mean = empty_mean, .rstd = empty_rstd};
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType comp_elem_type,
                      InferComputationDtype(input_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_comp,
                      CastIfNeeded(input_op, comp_elem_type));
  std::optional<mlir::MlirOp> weight_comp;
  if (weight_op.has_value()) {
    TT_ASSIGN_OR_RETURN(weight_comp,
                        CastIfNeeded(weight_op.value(), comp_elem_type));
  }
  std::optional<mlir::MlirOp> bias_comp;
  if (bias_op.has_value()) {
    TT_ASSIGN_OR_RETURN(bias_comp,
                        CastIfNeeded(bias_op.value(), comp_elem_type));
  }

  const mlir::Type comp_type = GetTensorTypeOrDie(input_comp).getElementType();
  const mlir::MlirOp zeros = MakeScalarConstant(builder, 0.0, comp_type);
  const auto sum_reduce_builder = [comp_type](mlir::RegionBuilder& rb) {
    mlir::stablehlo::buildReduceBody<mlir::stablehlo::AddOp>(
        comp_type, rb.getRegion(), rb.getOpBuilder());
  };

  TT_ASSIGN_OR_RETURN(const int64_t group_size, SafeMultiply(c / group, h_w));
  const Dimensions n_g_s_shape = {n, group, group_size};
  mlir::MlirOp input_grouped =
      mlir::stablehlo::Reshape(input_comp, n_g_s_shape);

  mlir::MlirOp sum_x = mlir::stablehlo::Reduce(builder, input_grouped, zeros,
                                               sum_reduce_builder, {2})[0];
  mlir::MlirOp inv_group_size =
      MakeConstantLike(sum_x, 1.0 / static_cast<double>(group_size));
  mlir::MlirOp mean_comp = mlir::stablehlo::Mul(sum_x, inv_group_size);

  const mlir::RankedTensorType grouped_type = GetTensorTypeOrDie(input_grouped);
  mlir::MlirOp mean_bcast = mlir::stablehlo::BroadcastInDim(
      grouped_type, mean_comp, /*broadcast_dimensions=*/{0, 1});
  mlir::MlirOp diff = mlir::stablehlo::Subtract(input_grouped, mean_bcast);
  mlir::MlirOp sq_diff = mlir::stablehlo::Mul(diff, diff);
  mlir::MlirOp sum_sq = mlir::stablehlo::Reduce(builder, sq_diff, zeros,
                                                sum_reduce_builder, {2})[0];
  mlir::MlirOp var_comp = mlir::stablehlo::Mul(sum_sq, inv_group_size);
  mlir::MlirOp eps_const = MakeConstantLike(var_comp, eps);
  mlir::MlirOp var_eps = mlir::stablehlo::Add(var_comp, eps_const);
  mlir::MlirOp rstd_comp = mlir::stablehlo::Rsqrt(var_eps);

  mlir::MlirOp rstd_bcast = mlir::stablehlo::BroadcastInDim(
      grouped_type, rstd_comp, /*broadcast_dimensions=*/{0, 1});
  mlir::MlirOp normalized = mlir::stablehlo::Mul(diff, rstd_bcast);

  const Dimensions n_c_hxw_shape = {n, c, h_w};
  mlir::MlirOp y_comp = mlir::stablehlo::Reshape(normalized, n_c_hxw_shape);
  const mlir::RankedTensorType nch_type = GetTensorTypeOrDie(y_comp);
  if (weight_comp.has_value()) {
    mlir::MlirOp weight_bcast = mlir::stablehlo::BroadcastInDim(
        nch_type, weight_comp.value(), /*broadcast_dimensions=*/{1});
    y_comp = mlir::stablehlo::Mul(y_comp, weight_bcast);
  }
  if (bias_comp.has_value()) {
    mlir::MlirOp bias_bcast = mlir::stablehlo::BroadcastInDim(
        nch_type, bias_comp.value(), /*broadcast_dimensions=*/{1});
    y_comp = mlir::stablehlo::Add(y_comp, bias_bcast);
  }

  mlir::MlirOp y_reshaped =
      mlir::stablehlo::Reshape(y_comp, input_type.getShape());
  TT_ASSIGN_OR_RETURN(mlir::MlirOp y_out,
                      CastIfNeeded(y_reshaped, input_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp mean_out,
                      CastIfNeeded(mean_comp, stat_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp rstd_out,
                      CastIfNeeded(rstd_comp, stat_elem_type));
  return GroupNormForwardShloResults{
      .output = y_out, .mean = mean_out, .rstd = rstd_out};
}
struct GroupNormForwardDispatchParams {
  std::vector<at::Tensor> inputs;
  at::ScalarType stat_scalar_type;
  std::array<mlir::ElementType, 3> out_dtypes;
  std::array<Dimensions, 3> out_dims;
  NAryMlirOpBuilder<kDynamicSize, 3> op_builder;
};

absl::StatusOr<GroupNormForwardDispatchParams> PrepareGroupNormForwardDispatch(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, int64_t n, int64_t c, int64_t h_w,
    int64_t group, double eps) {
  const std::optional<at::Tensor> sanitized_weight =
      SanitizeOptionalTensor(weight);
  const std::optional<at::Tensor> sanitized_bias = SanitizeOptionalTensor(bias);
  TT_RETURN_IF_ERROR(ValidateGroupNormForwardInputs(
      input, sanitized_weight, sanitized_bias, n, c, h_w, group));

  const bool has_weight = sanitized_weight.has_value();
  const bool has_bias = sanitized_bias.has_value();
  const at::ScalarType stat_scalar_type =
      ResolveGroupNormStatDtype(input, sanitized_weight, sanitized_bias);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType input_dtype,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType stat_dtype,
                      ConvertTo<mlir::ElementType>(stat_scalar_type));

  auto op_builder =
      [has_weight, has_bias, n, c, h_w, group, eps, stat_dtype](
          absl::Span<mlir::MlirOp> inputs,
          mlir::MlirBuilder& /*builder*/) -> absl::StatusOr<MlirOpResults<3>> {
    std::optional<mlir::MlirOp> weight_op;
    std::optional<mlir::MlirOp> bias_op;
    size_t idx = 1;
    if (has_weight) {
      weight_op = inputs[idx++];
    }
    if (has_bias) {
      bias_op = inputs[idx++];
    }
    TT_ASSIGN_OR_RETURN(
        GroupNormForwardShloResults results,
        BuildGroupNormForwardShlo(inputs[0], weight_op, bias_op, n, c, h_w,
                                  group, eps, stat_dtype));
    return {{results.output, results.mean, results.rstd}};
  };

  std::vector<at::Tensor> inputs = {input};
  if (has_weight) {
    inputs.push_back(*sanitized_weight);
  }
  if (has_bias) {
    inputs.push_back(*sanitized_bias);
  }

  const Dimensions stats_dims = {n, group};
  return GroupNormForwardDispatchParams{
      .inputs = std::move(inputs),
      .stat_scalar_type = stat_scalar_type,
      .out_dtypes = {input_dtype, stat_dtype, stat_dtype},
      .out_dims = {CopyIntVector(input.sizes()), stats_dims, stats_dims},
      .op_builder = std::move(op_builder),
  };
}
}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenNativeGroupNorm(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, int64_t n, int64_t c, int64_t h_w,
    int64_t group, double eps) {
  TT_KERNEL(
      OpName::kNativeGroupNorm, param_keys,
      (input, weight, bias, n, c, h_w, group, eps), {
        TT_ASSIGN_OR_THROW(GroupNormForwardDispatchParams params,
                           PrepareGroupNormForwardDispatch(
                               input, weight, bias, n, c, h_w, group, eps));
        const std::array<absl::Span<const int64_t>, 3> out_dims_list = {
            params.out_dims[0], params.out_dims[1], params.out_dims[2]};
        TT_ASSIGN_OR_THROW(
            (auto [y_buf, mean_buf, rstd_buf]),
            (DispatchOp<kDynamicSize, 3>(
                std::move(params.op_builder), params.inputs,
                {.out_dtypes = params.out_dtypes,
                 .out_dims_list = out_dims_list,
                 .op_param_cache_keys = std::move(param_keys)})));
        return {MakeTensor(std::move(y_buf)), MakeTensor(std::move(mean_buf)),
                MakeTensor(std::move(rstd_buf))};
      });
}

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> AtenNativeGroupNormOut(
    const at::Tensor& input, const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& bias, int64_t n, int64_t c, int64_t h_w,
    int64_t group, double eps, at::Tensor& out0, at::Tensor& out1,
    at::Tensor& out2) {
  TT_KERNEL(
      OpName::kNativeGroupNormOut, param_keys,
      (input, weight, bias, n, c, h_w, group, eps, out0, out1, out2), {
        TT_CHECK_THROW(IsPrivateUse1Device(out0) && IsPrivateUse1Device(out1) &&
                           IsPrivateUse1Device(out2),
                       error::kInvalidArgument)
            << "expected all output tensors to be on "
            << GetPrivateUse1DeviceDebugName() << ", got " << out0.device()
            << ", " << out1.device() << ", and " << out2.device();
        TT_ASSIGN_OR_THROW(GroupNormForwardDispatchParams params,
                           PrepareGroupNormForwardDispatch(
                               input, weight, bias, n, c, h_w, group, eps));
        TT_THROW_IF_ERROR(ValidateOutDtype(out0, input.scalar_type(),
                                           /*allow_out_dtype_cast=*/false));
        TT_THROW_IF_ERROR(ValidateOutDtype(out1, params.stat_scalar_type,
                                           /*allow_out_dtype_cast=*/false));
        TT_THROW_IF_ERROR(ValidateOutDtype(out2, params.stat_scalar_type,
                                           /*allow_out_dtype_cast=*/false));
        const std::array<absl::Span<const int64_t>, 3> out_dims_list = {
            params.out_dims[0], params.out_dims[1], params.out_dims[2]};
        OpOutputs<3> outputs = {out0, out1, out2};
        TT_THROW_IF_ERROR((DispatchOpOut<kDynamicSize, 3>(
            std::move(params.op_builder), params.inputs, outputs,
            {.out_dtypes = params.out_dtypes,
             .out_dims_list = out_dims_list,
             .op_param_cache_keys = std::move(param_keys)})));
        return std::tie(out0, out1, out2);
      });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenNativeGroupNormBackward(
    const at::Tensor& grad_out, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& rstd, const std::optional<at::Tensor>& weight, int64_t n,
    int64_t c, int64_t h_w, int64_t group, std::array<bool, 3> output_mask) {
  TT_KERNEL(
      OpName::kNativeGroupNormBackward, param_keys,
      (grad_out, input, mean, rstd, weight, n, c,
       IgnoreInCacheKey(h_w,
                        "Only ops that read grad_out and input depend on h_w"),
       group, output_mask),
      {
        TT_THROW_IF_ERROR(ValidateGroupNormBackwardInputs(
            grad_out, input, mean, rstd, weight, n, c, h_w, group));
        const bool has_weight = weight.has_value() && weight->defined();

        TT_ASSIGN_OR_THROW(auto input_dtype,
                           ConvertTo<mlir::ElementType>(input.scalar_type()));
        Dimensions input_dims = CopyIntVector(input.sizes());
        // Disabled parameter gradients are scalar placeholders.
        const Dimensions weight_grad_dims =
            output_mask[1] ? Dimensions{c} : Dimensions();
        const Dimensions bias_grad_dims =
            output_mask[2] ? Dimensions{c} : Dimensions();

        TT_ASSIGN_OR_THROW(
            const mlir::ElementType weight_dtype,
            ConvertTo<mlir::ElementType>(has_weight ? weight->scalar_type()
                                                    : mean.scalar_type()));

        if (n == 0 || c == 0 || h_w == 0) {
          TT_ASSIGN_OR_THROW(
              auto empty_result,
              DispatchEmptyGroupNormBackward(
                  input, mean, weight, has_weight, c, weight_dtype, output_mask,
                  weight_grad_dims, bias_grad_dims, std::move(param_keys)));
          return empty_result;
        }

        // The input gradient is dispatched as its own op, apart from the
        // parameter gradients. The outputs of one op share a
        // `DeviceBufferList`, which frees its device memory only when all of
        // them are dead, so a single op would keep the activation-sized input
        // gradient allocated for as long as a parameter's `.grad` lives. The
        // parameter gradients are small, so they share an op.
        //
        // The input gradient needs the reductions `ds` and `db`, and so do the
        // parameter gradients. When both the input gradient and a parameter
        // gradient are requested, `ds` and `db` are dispatched in their own op
        // and reused by both gradient ops instead of computing them twice. A
        // separate op keeps their `[N, C]` buffers out of the parameter op's
        // `DeviceBufferList` (otherwise `weight.grad` / `bias.grad` would pin
        // them in HBM, which can rival or exceed `d_input` when `h_w` is
        // small): no returned tensor owns them, so they stay unmaterialized
        // under `DEFER_AND_FUSE` and `torch.compile` and free once backward
        // returns in `DEFER_NEVER`. When only one gradient op runs, it computes
        // the reductions inline.
        //
        // The "gradient" key tells the ops apart in the compilation cache. The
        // key also holds the whole `output_mask`, which distinguishes ops with
        // shared reductions from those that compute them inline, and `h_w` is
        // added only to ops that read `grad_out` and `input`.
        const bool has_param_grads = output_mask[1] || output_mask[2];
        const bool share_reductions = output_mask[0] && has_param_grads;
        at::Tensor ds_tensor;  // UNINITIALIZED_TENSOR_OK
        at::Tensor db_tensor;  // UNINITIALIZED_TENSOR_OK
        if (share_reductions) {
          OpParamCacheKeys reduction_op_keys = param_keys.Clone();
          TT_THROW_IF_ERROR(reduction_op_keys.SetParam("h_w", h_w));
          TT_THROW_IF_ERROR(
              reduction_op_keys.SetParam("gradient", "reductions"));
          auto reduction_builder =
              [n, c, h_w](FixedSizeSpan<mlir::MlirOp, 2> mlir_inputs)
              -> absl::StatusOr<MlirOpResults<2>> {
            return BuildGroupNormBackwardReductions(
                /*grad_output_op=*/mlir_inputs[0], /*input_op=*/mlir_inputs[1],
                n, c, h_w);
          };
          TT_ASSIGN_OR_THROW(const mlir::ElementType reduction_dtype,
                             InferComputationDtype(input_dtype));
          const Dimensions reduction_dims = {n, c};
          TT_ASSIGN_OR_THROW(
              (auto [ds_buf, db_buf]),
              (DispatchOp<2, 2>(
                  std::move(reduction_builder), {grad_out, input},
                  {.out_dtypes = {reduction_dtype, reduction_dtype},
                   .out_dims_list = {reduction_dims, reduction_dims},
                   .op_param_cache_keys = std::move(reduction_op_keys)})));
          ds_tensor = MakeTensor(std::move(ds_buf));
          db_tensor = MakeTensor(std::move(db_buf));
        }

        at::Tensor d_weight;  // UNINITIALIZED_TENSOR_OK
        at::Tensor d_bias;    // UNINITIALIZED_TENSOR_OK
        if (has_param_grads) {
          OpParamCacheKeys parameter_op_keys = param_keys.Clone();
          if (!share_reductions) {
            TT_THROW_IF_ERROR(parameter_op_keys.SetParam("h_w", h_w));
          }
          TT_THROW_IF_ERROR(
              parameter_op_keys.SetParam("gradient", "parameters"));
          auto op_builder =
              [n, c, h_w, group, input_dtype, weight_dtype, output_mask,
               share_reductions](FixedSizeSpan<mlir::MlirOp, 4> mlir_inputs)
              -> absl::StatusOr<MlirOpResults<2>> {
            mlir::MlirOp mean_op;
            mlir::MlirOp rstd_op;
            mlir::MlirOp ds;
            mlir::MlirOp db;
            if (share_reductions) {
              mean_op = mlir_inputs[0];
              rstd_op = mlir_inputs[1];
              ds = mlir_inputs[2];
              db = mlir_inputs[3];
            } else {
              TT_ASSIGN_OR_RETURN(const MlirOpResults<2> reductions,
                                  BuildGroupNormBackwardReductions(
                                      /*grad_output_op=*/mlir_inputs[0],
                                      /*input_op=*/mlir_inputs[1], n, c, h_w));
              mean_op = mlir_inputs[2];
              rstd_op = mlir_inputs[3];
              ds = reductions[0];
              db = reductions[1];
            }
            return BuildGroupNormBackwardParameters(mean_op, rstd_op, ds, db, n,
                                                    c, group, input_dtype,
                                                    weight_dtype, output_mask);
          };
          // When `share_reductions` is true, pass only `{mean, rstd, ds, db}`
          // so the parameter op does not retain activation-sized `grad_out` or
          // `input` buffers in `DeferredOp::inputs_`.
          const OpInputs<4> param_inputs =
              share_reductions ? OpInputs<4>{mean, rstd, ds_tensor, db_tensor}
                               : OpInputs<4>{grad_out, input, mean, rstd};
          TT_ASSIGN_OR_THROW(
              (auto [d_weight_buf, d_bias_buf]),
              (DispatchOp<4, 2>(
                  std::move(op_builder), param_inputs,
                  {.out_dtypes = {weight_dtype, weight_dtype},
                   .out_dims_list = {weight_grad_dims, bias_grad_dims},
                   .op_param_cache_keys = std::move(parameter_op_keys)})));
          if (output_mask[1]) {
            d_weight = MakeTensor(std::move(d_weight_buf));
          }
          if (output_mask[2]) {
            d_bias = MakeTensor(std::move(d_bias_buf));
          }
        }

        at::Tensor d_input;  // UNINITIALIZED_TENSOR_OK
        if (output_mask[0]) {
          TT_THROW_IF_ERROR(param_keys.SetParam("h_w", h_w));
          TT_THROW_IF_ERROR(param_keys.SetParam("gradient", "input"));
          std::vector<at::Tensor> input_op_inputs = {grad_out, input, mean,
                                                     rstd};
          if (has_weight) {
            input_op_inputs.push_back(*weight);
          }
          if (share_reductions) {
            input_op_inputs.push_back(std::move(ds_tensor));
            input_op_inputs.push_back(std::move(db_tensor));
          }
          auto op_builder =
              [n, c, h_w, group, has_weight, share_reductions](
                  absl::Span<const mlir::MlirOp> mlir_inputs,
                  mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
            mlir::MlirOp ds;
            mlir::MlirOp db;
            if (share_reductions) {
              ds = mlir_inputs[mlir_inputs.size() - 2];
              db = mlir_inputs[mlir_inputs.size() - 1];
            } else {
              TT_ASSIGN_OR_RETURN(const MlirOpResults<2> reductions,
                                  BuildGroupNormBackwardReductions(
                                      /*grad_output_op=*/mlir_inputs[0],
                                      /*input_op=*/mlir_inputs[1], n, c, h_w));
              ds = reductions[0];
              db = reductions[1];
            }
            std::optional<mlir::MlirOp> weight_op;
            if (has_weight) {
              weight_op = mlir_inputs[4];
            }
            return BuildGroupNormBackwardInput(
                /*grad_output_op=*/mlir_inputs[0], /*input_op=*/mlir_inputs[1],
                /*mean_op=*/mlir_inputs[2], /*rstd_op=*/mlir_inputs[3],
                weight_op, ds, db, n, c, h_w, group);
          };
          TT_ASSIGN_OR_THROW(
              DeviceBufferRef d_input_buf,
              DispatchOp<kDynamicSize>(
                  std::move(op_builder), input_op_inputs,
                  {.out_dtype = input_dtype,
                   .out_dims = input_dims,
                   .op_param_cache_keys = std::move(param_keys)}));
          d_input = MakeTensor(std::move(d_input_buf));
        }

        return {std::move(d_input), std::move(d_weight), std::move(d_bias)};
      });
}
}  // namespace torch_tpu
