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
#include <numeric>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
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
#include "csrc/ops/reductions/sum.h"
#include "csrc/ops/resize/resize_aten_kernels.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

enum class InputLayout {
  // Input shape starts with [N, C, ...], so spatial axes need not be flattened.
  kNcPrefix,
  // Input does not start with [N, C, ...] (e.g. flat 1D tensor of N*C*HxW).
  kFlat,
};

InputLayout DetermineGroupNormLayout(const at::Tensor& input, const int64_t n,
                                     const int64_t c) {
  return (input.dim() >= 2 && input.size(0) == n && input.size(1) == c)
             ? InputLayout::kNcPrefix
             : InputLayout::kFlat;
}

Dimensions MakeDimRange(int64_t start_dim, int64_t end_dim_exclusive) {
  Dimensions dims(end_dim_exclusive - start_dim);
  std::iota(dims.begin(), dims.end(), start_dim);
  return dims;
}

struct GroupNormForwardShloResults {
  mlir::MlirOp output;
  mlir::MlirOp mean;
  mlir::MlirOp rstd;
};

// Reshapes flat-layout backward inputs to [N, C, HxW], rejecting bounded
// dynamic shapes that lack an [N, C] prefix.
absl::StatusOr<MlirOpResults<2>> NormalizeFlatBackwardPair(
    mlir::MlirOp grad_output_comp, mlir::MlirOp input_comp, const int64_t n,
    const int64_t c, const int64_t h_w) {
  TT_RET_CHECK(GetTensorTypeOrDie(input_comp).hasStaticShape() &&
                   GetTensorTypeOrDie(grad_output_comp).hasStaticShape(),
               error::kPythonNotImplementedError)
      << "expected static input and grad_out shapes when input does not start "
         "with [N, C], got input "
      << ToString(GetStaticShape(input_comp)) << " and grad_out "
      << ToString(GetStaticShape(grad_output_comp));
  const Dimensions n_c_hxw_shape = {n, c, h_w};
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp grad_out_reshaped,
      ReshapeToStaticDimensions(grad_output_comp, n_c_hxw_shape));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_reshaped,
                      ReshapeToStaticDimensions(input_comp, n_c_hxw_shape));
  return MlirOpResults<2>{grad_out_reshaped, input_reshaped};
}

// Builds `ds` and `db` of the group norm backward (see below), which all the
// gradients depend on, in the computation dtype of `input_op`.
absl::StatusOr<MlirOpResults<2>> BuildGroupNormBackwardReductions(
    mlir::MlirOp grad_output_op, mlir::MlirOp input_op, const int64_t n,
    const int64_t c, const int64_t h_w, const InputLayout layout) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType comp_elem_type,
                      InferComputationDtype(GetElementTypeOrDie(input_op)));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_output_comp,
                      CastIfNeeded(grad_output_op, comp_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_comp,
                      CastIfNeeded(input_op, comp_elem_type));

  // Keep [N, C, *] layout directly whenever input starts with [N, C] so spatial
  // dimensions are never flattened; fall back to [N, C, HxW] for static flat
  // inputs.
  if (layout == InputLayout::kFlat) {
    TT_ASSIGN_OR_RETURN(
        (auto [grad_out_flat, input_flat]),
        NormalizeFlatBackwardPair(grad_output_comp, input_comp, n, c, h_w));
    grad_output_comp = grad_out_flat;
    input_comp = input_flat;
  }

  TT_ASSIGN_OR_RETURN((auto [grad_output_aligned, input_aligned]),
                      ApplyBroadcastIfNeeded(grad_output_comp, input_comp));
  mlir::MlirOp mul_in_grad =
      mlir::stablehlo::Mul(grad_output_aligned, input_aligned);
  const int64_t comp_rank = GetTensorTypeOrDie(input_aligned).getRank();
  mlir::MlirOp ds = mul_in_grad;
  mlir::MlirOp db = grad_output_aligned;
  if (comp_rank > 2) {
    const Dimensions spatial_dims = MakeDimRange(2, comp_rank);
    TT_ASSIGN_OR_RETURN(ds, BuildSumShlo(mul_in_grad, spatial_dims));
    TT_ASSIGN_OR_RETURN(db, BuildSumShlo(grad_output_aligned, spatial_dims));
  }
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
    const int64_t h_w, const int64_t group, const InputLayout layout) {
  mlir::MlirBuilder& builder = input_op.getBuilder();
  const Dimensions input_static_shape = GetStaticShape(input_op);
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

  if (layout == InputLayout::kFlat) {
    TT_ASSIGN_OR_RETURN(
        (auto [grad_out_flat, input_flat]),
        NormalizeFlatBackwardPair(grad_output_comp, input_comp, n, c, h_w));
    grad_output_comp = grad_out_flat;
    input_comp = input_flat;
  }
  TT_ASSIGN_OR_RETURN((auto [grad_output_aligned, input_aligned]),
                      ApplyBroadcastIfNeeded(grad_output_comp, input_comp));
  grad_output_comp = grad_output_aligned;
  input_comp = input_aligned;

  mlir::MlirOp ds_val, db_val, c1;

  if (weight_comp.has_value()) {
    // weight: [C] -> Broadcast to [N, C] to multiply with ds/db
    TT_ASSIGN_OR_RETURN(mlir::MlirOp weight_broadcast_nc,
                        BroadcastIfNeeded(weight_comp.value(), ds,
                                          /*broadcast_dimensions=*/{1}));

    mlir::MlirOp ds_weighted = mlir::stablehlo::Mul(ds, weight_broadcast_nc);
    mlir::MlirOp db_weighted = mlir::stablehlo::Mul(db, weight_broadcast_nc);

    // Split weighted ds/db [N, C] -> [N, G, CPG]
    TT_ASSIGN_OR_RETURN(mlir::MlirOp ds_weighted_reshaped,
                        SplitDim(ds_weighted, /*dim=*/1, /*outer_size=*/group));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp db_weighted_reshaped,
                        SplitDim(db_weighted, /*dim=*/1, /*outer_size=*/group));

    // Reduce on dim 2 (CPG) -> [N, G]
    TT_ASSIGN_OR_RETURN(ds_val, BuildSumShlo(ds_weighted_reshaped, {2}));
    TT_ASSIGN_OR_RETURN(db_val, BuildSumShlo(db_weighted_reshaped, {2}));

    // rstd: [N, G] -> Broadcast to [N, G, CPG] (dims 0, 1)
    TT_ASSIGN_OR_RETURN(mlir::MlirOp rstd_bcast_ngc,
                        BroadcastIfNeeded(rstd_comp, ds_weighted_reshaped,
                                          /*broadcast_dimensions=*/{0, 1}));

    // weight: [C] -> Split [G, CPG] -> Broadcast to [N, G, CPG] (dims 1, 2)
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp weight_reshaped_gc,
        SplitDim(weight_comp.value(), /*dim=*/0, /*outer_size=*/group));
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp weight_bcast_ngc,
        BroadcastIfNeeded(weight_reshaped_gc, ds_weighted_reshaped,
                          /*broadcast_dimensions=*/{1, 2}));

    // c1 = rstd.unsqueeze(-1) * weight.reshape(1, group, cpg)
    c1 = mlir::stablehlo::Mul(rstd_bcast_ngc, weight_bcast_ngc);
  } else {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp ds_reshaped,
                        SplitDim(ds, /*dim=*/1, /*outer_size=*/group));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp db_reshaped,
                        SplitDim(db, /*dim=*/1, /*outer_size=*/group));

    TT_ASSIGN_OR_RETURN(ds_val, BuildSumShlo(ds_reshaped, {2}));
    TT_ASSIGN_OR_RETURN(db_val, BuildSumShlo(db_reshaped, {2}));

    // c1 = rstd.unsqueeze(-1) * 1
    // Effectively just broadcasting rstd [N, G] -> [N, G, CPG]
    TT_ASSIGN_OR_RETURN(c1, BroadcastIfNeeded(rstd_comp, ds_reshaped,
                                              /*broadcast_dimensions=*/{0, 1}));
  }

  // Split grad_output/input to [N, G, CPG, *]
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp grad_grouped,
      SplitDim(grad_output_comp, /*dim=*/1, /*outer_size=*/group));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_grouped,
                      SplitDim(input_comp, /*dim=*/1, /*outer_size=*/group));
  const int64_t grouped_rank = GetTensorTypeOrDie(grad_grouped).getRank();
  const Dimensions group_reduce_dims = MakeDimRange(2, grouped_rank);

  // Derive s = 1.0 / (HxW * CPG) from runtime dimension sizes.
  mlir::MlirOp group_elem_count =
      GetNumElements(grad_grouped, comp_type, group_reduce_dims);
  mlir::MlirOp one = MakeScalarConstant(builder, 1.0, comp_type);
  mlir::MlirOp s = mlir::stablehlo::Div(one, group_elem_count);
  TT_ASSIGN_OR_RETURN(
      (auto [ds_val_aligned, db_val_aligned, mean_aligned, rstd_aligned]),
      ApplyBroadcastIfNeeded(ds_val, db_val, mean_comp, rstd_comp));
  ds_val = ds_val_aligned;
  db_val = db_val_aligned;
  mean_comp = mean_aligned;
  rstd_comp = rstd_aligned;
  TT_ASSIGN_OR_RETURN(mlir::MlirOp s_broadcast, BroadcastIfNeeded(s, ds_val));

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
  // Broadcast c1, c2, c3 to [N, G, CPG, *]
  TT_ASSIGN_OR_RETURN(mlir::MlirOp c1_final,
                      BroadcastIfNeeded(c1, grad_grouped,
                                        /*broadcast_dimensions=*/{0, 1, 2}));
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp c2_final,
      BroadcastIfNeeded(c2, grad_grouped, /*broadcast_dimensions=*/{0, 1}));
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp c3_final,
      BroadcastIfNeeded(c3, grad_grouped, /*broadcast_dimensions=*/{0, 1}));

  mlir::MlirOp term1 = mlir::stablehlo::Mul(grad_grouped, c1_final);
  mlir::MlirOp term2 = mlir::stablehlo::Mul(input_grouped, c2_final);

  mlir::MlirOp dx_full = mlir::stablehlo::Add(term1, term2);
  dx_full = mlir::stablehlo::Add(dx_full, c3_final);

  // Merge [N, G, CPG, *] -> [N, C, *]
  mlir::MlirOp dx_reshaped =
      MergeAdjacentDims(dx_full, /*start_dim=*/1, /*end_dim=*/2);
  if (layout == InputLayout::kFlat) {
    TT_ASSIGN_OR_RETURN(dx_reshaped, ReshapeToStaticDimensions(
                                         dx_reshaped, input_static_shape));
  }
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
    mlir::MlirOp db, const int64_t group,
    const mlir::ElementType input_elem_type,
    const mlir::ElementType weight_elem_type,
    const std::array<bool, 3> output_mask) {
  mlir::MlirBuilder& builder = db.getBuilder();
  TT_ASSIGN_OR_RETURN(const mlir::ElementType comp_elem_type,
                      InferComputationDtype(input_elem_type));

  mlir::MlirOp d_weight_op;
  if (output_mask[1]) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp mean_comp,
                        CastIfNeeded(mean_op, comp_elem_type));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp rstd_comp,
                        CastIfNeeded(rstd_op, comp_elem_type));

    // All views are [N, G, CPG]
    // (ds.view - db.view * mean.unsqueeze) * rstd.unsqueeze
    TT_ASSIGN_OR_RETURN(mlir::MlirOp ds_view,
                        SplitDim(ds, /*dim=*/1, /*outer_size=*/group));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp db_view,
                        SplitDim(db, /*dim=*/1, /*outer_size=*/group));

    // mean/rstd [N, G] -> [N, G, CPG] (dims 0, 1)
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp mean_bcast,
        BroadcastIfNeeded(mean_comp, ds_view, /*broadcast_dimensions=*/{0, 1}));
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp rstd_bcast,
        BroadcastIfNeeded(rstd_comp, ds_view, /*broadcast_dimensions=*/{0, 1}));

    mlir::MlirOp db_mean = mlir::stablehlo::Mul(db_view, mean_bcast);
    mlir::MlirOp diff = mlir::stablehlo::Subtract(ds_view, db_mean);
    mlir::MlirOp mul_rstd = mlir::stablehlo::Mul(diff, rstd_bcast);

    // sum(dim=0) -> [G, CPG]
    TT_ASSIGN_OR_RETURN(mlir::MlirOp sum_term, BuildSumShlo(mul_rstd, {0}));

    // Merge [G, CPG] -> [C]
    mlir::MlirOp d_weight_comp =
        MergeAdjacentDims(sum_term, /*start_dim=*/0, /*end_dim=*/1);
    TT_ASSIGN_OR_RETURN(d_weight_op,
                        CastIfNeeded(d_weight_comp, weight_elem_type));
  } else {
    // Dispatcher expects a scalar placeholder when output_mask[1] is false.
    d_weight_op = MakeScalarConstant(builder, 0.0, weight_elem_type);
  }

  mlir::MlirOp d_bias_op;
  if (output_mask[2]) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp d_bias_comp, BuildSumShlo(db, {0}));
    TT_ASSIGN_OR_RETURN(d_bias_op, CastIfNeeded(d_bias_comp, weight_elem_type));
  } else {
    // Dispatcher expects a scalar placeholder when output_mask[2] is false.
    d_bias_op = MakeScalarConstant(builder, 0.0, weight_elem_type);
  }

  return MlirOpResults<2>{d_weight_op, d_bias_op};
}

at::Tensor MakeEmptyTensorIf(const bool enabled, at::IntArrayRef sizes,
                             const c10::ScalarType dtype,
                             const at::Tensor& device_source) {
  if (!enabled) {
    return at::Tensor();
  }
  TT_ASSIGN_OR_THROW(at::Tensor result,
                     MakeEmptyTensor(sizes, dtype, device_source.device()));
  return result;
}

absl::Status ValidateTpuTensorDevice(const at::Tensor& tensor,
                                     const std::string_view name) {
  TT_RET_CHECK(IsPrivateUse1Device(tensor), error::kInvalidArgument)
      << "expected " << name << " to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << tensor.device();
  return absl::OkStatus();
}

absl::StatusOr<MlirOpResults<2>> BuildZeroChannelGradsShlo(
    absl::Span<const mlir::MlirOp> inputs, mlir::MlirBuilder& builder,
    const int64_t c, const mlir::ElementType weight_dtype,
    const std::array<bool, 3> output_mask) {
  mlir::MlirOp zero_scalar = MakeScalarConstant(builder, 0.0, weight_dtype);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp zero_c,
                      inputs.empty()
                          ? BroadcastIfNeeded(zero_scalar, {c})
                          : BroadcastIfNeeded(zero_scalar, inputs[0]));
  return {{output_mask[1] ? zero_c : zero_scalar,
           output_mask[2] ? zero_c : zero_scalar}};
}

// Handles empty inputs (`n == 0 || c == 0 || h_w == 0`) before DispatchOp so
// zero-sized tensors (which dynamic padding adapters omit) are not passed into
// an executable.
std::tuple<at::Tensor, at::Tensor, at::Tensor> DispatchEmptyGroupNormBackward(
    const at::Tensor& input, const at::Tensor& mean,
    const std::optional<at::Tensor>& weight, const bool has_weight,
    const int64_t c, const mlir::ElementType weight_dtype,
    const std::array<bool, 3> output_mask, const Dimensions& weight_grad_dims,
    const Dimensions& bias_grad_dims, OpParamCacheKeys param_keys) {
  const c10::DeviceGuard device_guard(input.device());
  at::Tensor d_input = MakeEmptyTensorIf(output_mask[0], input.sizes(),
                                         input.scalar_type(), input);
  const c10::ScalarType weight_scalar_type =
      has_weight ? weight->scalar_type() : mean.scalar_type();
  if (c == 0) {
    return {
        std::move(d_input),
        MakeEmptyTensorIf(output_mask[1], {0}, weight_scalar_type, input),
        MakeEmptyTensorIf(output_mask[2], {0}, weight_scalar_type, input),
    };
  }
  if (!output_mask[1] && !output_mask[2]) {
    return {std::move(d_input), at::Tensor(), at::Tensor()};
  }
  TT_THROW_IF_ERROR(param_keys.SetParam("gradient", "empty_parameters"));
  std::vector<at::Tensor> zero_inputs;
  if (has_weight) {
    zero_inputs.push_back(*weight);
  } else {
    TT_THROW_IF_ERROR(param_keys.SetParam("c", c));
  }
  auto zero_builder = [c, weight_dtype, output_mask](
                          absl::Span<const mlir::MlirOp> inputs,
                          mlir::MlirBuilder& builder) {
    return BuildZeroChannelGradsShlo(inputs, builder, c, weight_dtype,
                                     output_mask);
  };
  TT_ASSIGN_OR_THROW((auto [d_weight_buf, d_bias_buf]),
                     (DispatchOp<kDynamicSize, 2>(
                         std::move(zero_builder),
                         /*inputs=*/zero_inputs,
                         {.out_dtypes = {weight_dtype, weight_dtype},
                          .out_dims_list = {weight_grad_dims, bias_grad_dims},
                          .op_param_cache_keys = std::move(param_keys)})));
  return {
      std::move(d_input),
      output_mask[1] ? MakeTensor(std::move(d_weight_buf)) : at::Tensor(),
      output_mask[2] ? MakeTensor(std::move(d_bias_buf)) : at::Tensor(),
  };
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
  TT_ASSIGN_OR_RETURN(const int64_t expected_numel, NumElements({n, c, h_w}));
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
    int64_t group, double eps, mlir::ElementType stat_elem_type,
    InputLayout layout) {
  const Dimensions input_static_shape = GetStaticShape(input_op);
  const mlir::ElementType input_elem_type = GetElementTypeOrDie(input_op);

  TT_ASSIGN_OR_RETURN(const mlir::ElementType comp_elem_type,
                      InferComputationDtype(input_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_comp,
                      CastIfNeeded(input_op, comp_elem_type));
  const mlir::Type comp_type = GetTensorTypeOrDie(input_comp).getElementType();

  if (layout == InputLayout::kFlat) {
    TT_RET_CHECK(GetTensorTypeOrDie(input_comp).hasStaticShape(),
                 error::kPythonNotImplementedError)
        << "expected static input shape when input does not start with [N, C], "
           "got "
        << ToString(GetStaticShape(input_comp));
    TT_ASSIGN_OR_RETURN(input_comp,
                        ReshapeToStaticDimensions(input_comp, {n, c, h_w}));
  }

  // Split channel axis [N, C, *] -> [N, G, C/G, *] without flattening spatial
  // dimensions so all dynamic batch/channel/spatial bounds are preserved.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grouped,
                      SplitDim(input_comp, /*dim=*/1, /*outer_size=*/group));
  const int64_t grouped_rank = GetTensorTypeOrDie(grouped).getRank();
  const Dimensions group_reduce_dims = MakeDimRange(2, grouped_rank);

  mlir::MlirOp group_elem_count =
      GetNumElements(grouped, comp_type, group_reduce_dims);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp sum_x,
                      BuildSumShlo(grouped, group_reduce_dims));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp count_bcast,
                      BroadcastIfNeeded(group_elem_count, sum_x));
  mlir::MlirOp mean = mlir::stablehlo::Div(sum_x, count_bcast);

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp mean_bcast,
      BroadcastIfNeeded(mean, grouped, /*broadcast_dimensions=*/{0, 1}));
  mlir::MlirOp centered = mlir::stablehlo::Subtract(grouped, mean_bcast);
  mlir::MlirOp sq_diff = mlir::stablehlo::Mul(centered, centered);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp sum_sq_diff,
                      BuildSumShlo(sq_diff, group_reduce_dims));
  mlir::MlirOp variance = mlir::stablehlo::Div(sum_sq_diff, count_bcast);

  mlir::MlirOp eps_op = MakeConstantLike(variance, eps);
  mlir::MlirOp variance_plus_eps = mlir::stablehlo::Add(variance, eps_op);
  mlir::MlirOp rstd = mlir::stablehlo::Rsqrt(variance_plus_eps);

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp rstd_bcast,
      BroadcastIfNeeded(rstd, grouped, /*broadcast_dimensions=*/{0, 1}));
  mlir::MlirOp norm_grouped = mlir::stablehlo::Mul(centered, rstd_bcast);
  mlir::MlirOp out_comp =
      MergeAdjacentDims(norm_grouped, /*start_dim=*/1, /*end_dim=*/2);

  if (weight_op.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp weight_comp,
                        CastIfNeeded(*weight_op, comp_elem_type));
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp weight_bcast,
        BroadcastIfNeeded(weight_comp, out_comp, /*broadcast_dimensions=*/{1}));
    out_comp = mlir::stablehlo::Mul(out_comp, weight_bcast);
  }
  if (bias_op.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp bias_comp,
                        CastIfNeeded(*bias_op, comp_elem_type));
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp bias_bcast,
        BroadcastIfNeeded(bias_comp, out_comp, /*broadcast_dimensions=*/{1}));
    out_comp = mlir::stablehlo::Add(out_comp, bias_bcast);
  }
  if (layout == InputLayout::kFlat) {
    TT_ASSIGN_OR_RETURN(
        out_comp, ReshapeToStaticDimensions(out_comp, input_static_shape));
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp output,
                      CastIfNeeded(out_comp, input_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp mean_out,
                      CastIfNeeded(mean, stat_elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp rstd_out,
                      CastIfNeeded(rstd, stat_elem_type));
  return GroupNormForwardShloResults{
      .output = output, .mean = mean_out, .rstd = rstd_out};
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
    int64_t group, double eps, OpParamCacheKeys& param_keys) {
  const std::optional<at::Tensor> sanitized_weight =
      SanitizeOptionalTensor(weight);
  const std::optional<at::Tensor> sanitized_bias = SanitizeOptionalTensor(bias);
  TT_RETURN_IF_ERROR(ValidateGroupNormForwardInputs(
      input, sanitized_weight, sanitized_bias, n, c, h_w, group));

  const InputLayout layout = DetermineGroupNormLayout(input, n, c);
  if (layout == InputLayout::kFlat) {
    TT_RETURN_IF_ERROR(param_keys.SetParam("n", n));
    TT_RETURN_IF_ERROR(param_keys.SetParam("c", c));
    TT_RETURN_IF_ERROR(param_keys.SetParam("h_w", h_w));
  }

  const bool has_weight = sanitized_weight.has_value();
  const bool has_bias = sanitized_bias.has_value();
  const at::ScalarType stat_scalar_type =
      ResolveGroupNormStatDtype(input, sanitized_weight, sanitized_bias);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType input_dtype,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType stat_dtype,
                      ConvertTo<mlir::ElementType>(stat_scalar_type));

  auto op_builder =
      [has_weight, has_bias, n, c, h_w, group, eps, stat_dtype, layout](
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
                                  group, eps, stat_dtype, layout));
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
      (input, weight, bias,
       IgnoreInCacheKey(n, "Only affects flat-layout fallback"),
       IgnoreInCacheKey(c, "Only affects flat-layout fallback"),
       IgnoreInCacheKey(h_w, "Only affects flat-layout fallback"), group, eps),
      {
        TT_ASSIGN_OR_THROW(
            GroupNormForwardDispatchParams params,
            PrepareGroupNormForwardDispatch(input, weight, bias, n, c, h_w,
                                            group, eps, param_keys));
        if (n == 0) {
          const c10::DeviceGuard device_guard(input.device());
          TT_ASSIGN_OR_THROW(at::Tensor y,
                             MakeEmptyTensor(input.sizes(), input.scalar_type(),
                                             input.device()));
          TT_ASSIGN_OR_THROW(
              at::Tensor mean,
              MakeEmptyTensor(params.out_dims[1], params.stat_scalar_type,
                              input.device()));
          TT_ASSIGN_OR_THROW(
              at::Tensor rstd,
              MakeEmptyTensor(params.out_dims[2], params.stat_scalar_type,
                              input.device()));
          return {std::move(y), std::move(mean), std::move(rstd)};
        }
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
      (input, weight, bias,
       IgnoreInCacheKey(n, "Only affects flat-layout fallback"),
       IgnoreInCacheKey(c, "Only affects flat-layout fallback"),
       IgnoreInCacheKey(h_w, "Only affects flat-layout fallback"), group, eps,
       out0, out1, out2),
      {
        TT_CHECK_THROW(IsPrivateUse1Device(out0) && IsPrivateUse1Device(out1) &&
                           IsPrivateUse1Device(out2),
                       error::kInvalidArgument)
            << "expected all output tensors to be on "
            << GetPrivateUse1DeviceDebugName() << ", got " << out0.device()
            << ", " << out1.device() << ", and " << out2.device();
        TT_ASSIGN_OR_THROW(
            GroupNormForwardDispatchParams params,
            PrepareGroupNormForwardDispatch(input, weight, bias, n, c, h_w,
                                            group, eps, param_keys));
        TT_THROW_IF_ERROR(ValidateOutDtype(out0, input.scalar_type(),
                                           /*allow_out_dtype_cast=*/false));
        TT_THROW_IF_ERROR(ValidateOutDtype(out1, params.stat_scalar_type,
                                           /*allow_out_dtype_cast=*/false));
        TT_THROW_IF_ERROR(ValidateOutDtype(out2, params.stat_scalar_type,
                                           /*allow_out_dtype_cast=*/false));
        if (n == 0) {
          TT_THROW_IF_ERROR(
              ResizeTensorIfShapeDiffers(out0, params.out_dims[0]));
          TT_THROW_IF_ERROR(
              ResizeTensorIfShapeDiffers(out1, params.out_dims[1]));
          TT_THROW_IF_ERROR(
              ResizeTensorIfShapeDiffers(out2, params.out_dims[2]));
          return std::tie(out0, out1, out2);
        }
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
      (grad_out, input, mean, rstd, weight,
       IgnoreInCacheKey(n, "Only affects flat-layout fallback"),
       IgnoreInCacheKey(c, "Only affects flat-layout fallback"),
       IgnoreInCacheKey(h_w, "Only affects flat-layout fallback"), group,
       output_mask),
      {
        const bool has_weight = weight.has_value() && weight->defined();
        TT_THROW_IF_ERROR(ValidateTpuTensorDevice(grad_out, "grad_out"));
        TT_THROW_IF_ERROR(ValidateTpuTensorDevice(input, "input"));
        TT_THROW_IF_ERROR(ValidateTpuTensorDevice(mean, "mean"));
        TT_THROW_IF_ERROR(ValidateTpuTensorDevice(rstd, "rstd"));
        if (has_weight) {
          TT_THROW_IF_ERROR(ValidateTpuTensorDevice(*weight, "weight"));
        }
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(grad_out));
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(input));
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(mean));
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(rstd));
        if (has_weight) {
          TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(*weight));
        }
        // Input validations:
        // grad_out & input shape: (N, C, HxW)
        // mean & rstd shape: (N, group)
        // weight shape: (C) if provided else ()
        TT_CHECK_THROW(n >= 0, error::kInvalidArgument)
            << "expected batch size to be >= 0, got " << n;
        TT_CHECK_THROW(c >= 0, error::kInvalidArgument)
            << "expected number of channels to be >= 0, got " << c;
        TT_CHECK_THROW(h_w >= 0, error::kInvalidArgument)
            << "expected HxW to be >= 0, got " << h_w;
        TT_ASSIGN_OR_THROW(const int64_t expected_numel,
                           NumElements({n, c, h_w}));
        TT_CHECK_THROW(grad_out.numel() == expected_numel,
                       error::kInvalidArgument)
            << "expected grad_out to have " << expected_numel << " elements"
            << ", got " << grad_out.numel();
        TT_CHECK_THROW(input.numel() == expected_numel, error::kInvalidArgument)
            << "expected input to have " << expected_numel << " elements"
            << ", got " << input.numel();
        TT_CHECK_THROW(grad_out.sizes() == input.sizes(),
                       error::kInvalidArgument)
            << "expected grad_out and input to have the same dimensions, "
               "got grad_out size "
            << grad_out.sizes() << ", input size " << input.sizes();
        TT_CHECK_THROW(mean.sizes() == at::IntArrayRef({n, group}),
                       error::kInvalidArgument)
            << "expected mean to have shape [" << n << ", " << group << "]"
            << ", got " << mean.sizes();
        TT_CHECK_THROW(mean.sizes() == rstd.sizes(), error::kInvalidArgument)
            << "expected mean and rstd to have the same shape"
            << ", got mean size " << mean.sizes() << " and rstd size "
            << rstd.sizes();

        // If weight exists, grad_weight is [C]
        if (has_weight) {
          TT_CHECK_THROW(weight.value().numel() == c, error::kInvalidArgument)
              << "expected weight to have " << c << " elements"
              << ", got " << (weight ? weight->numel() : -1);
        }
        TT_CHECK_THROW(group > 0, error::kInvalidArgument)
            << "expected num groups to be greater than 0, got " << group;
        TT_CHECK_THROW(c % group == 0, error::kInvalidArgument)
            << "expected number of channels to be divisible by num_groups ("
            << group << "), got " << c;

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
          return DispatchEmptyGroupNormBackward(
              input, mean, weight, has_weight, c, weight_dtype, output_mask,
              weight_grad_dims, bias_grad_dims, std::move(param_keys));
        }

        const InputLayout layout = DetermineGroupNormLayout(input, n, c);
        if (layout == InputLayout::kFlat) {
          TT_THROW_IF_ERROR(param_keys.SetParam("n", n));
          TT_THROW_IF_ERROR(param_keys.SetParam("c", c));
          TT_THROW_IF_ERROR(param_keys.SetParam("h_w", h_w));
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
        // shared reductions from those that compute them inline, and `n`/`c`/
        // `h_w` are added only when falling back to flat-layout reshapes.
        const bool has_param_grads = output_mask[1] || output_mask[2];
        const bool share_reductions = output_mask[0] && has_param_grads;
        at::Tensor ds_tensor;  // UNINITIALIZED_TENSOR_OK
        at::Tensor db_tensor;  // UNINITIALIZED_TENSOR_OK
        if (share_reductions) {
          OpParamCacheKeys reduction_op_keys = param_keys.Clone();
          TT_THROW_IF_ERROR(
              reduction_op_keys.SetParam("gradient", "reductions"));
          auto reduction_builder =
              [n, c, h_w, layout](FixedSizeSpan<mlir::MlirOp, 2> mlir_inputs)
              -> absl::StatusOr<MlirOpResults<2>> {
            return BuildGroupNormBackwardReductions(
                /*grad_output_op=*/mlir_inputs[0], /*input_op=*/mlir_inputs[1],
                n, c, h_w, layout);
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
          TT_THROW_IF_ERROR(
              parameter_op_keys.SetParam("gradient", "parameters"));
          auto op_builder = [n, c, h_w, group, input_dtype, weight_dtype,
                             output_mask, share_reductions,
                             layout](FixedSizeSpan<mlir::MlirOp, 4> mlir_inputs)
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
              TT_ASSIGN_OR_RETURN(
                  const MlirOpResults<2> reductions,
                  BuildGroupNormBackwardReductions(
                      /*grad_output_op=*/mlir_inputs[0],
                      /*input_op=*/mlir_inputs[1], n, c, h_w, layout));
              mean_op = mlir_inputs[2];
              rstd_op = mlir_inputs[3];
              ds = reductions[0];
              db = reductions[1];
            }
            return BuildGroupNormBackwardParameters(mean_op, rstd_op, ds, db,
                                                    group, input_dtype,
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
              [n, c, h_w, group, has_weight, share_reductions, layout](
                  absl::Span<const mlir::MlirOp> mlir_inputs,
                  mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
            mlir::MlirOp ds;
            mlir::MlirOp db;
            if (share_reductions) {
              ds = mlir_inputs[mlir_inputs.size() - 2];
              db = mlir_inputs[mlir_inputs.size() - 1];
            } else {
              TT_ASSIGN_OR_RETURN(
                  const MlirOpResults<2> reductions,
                  BuildGroupNormBackwardReductions(
                      /*grad_output_op=*/mlir_inputs[0],
                      /*input_op=*/mlir_inputs[1], n, c, h_w, layout));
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
                weight_op, ds, db, n, c, h_w, group, layout);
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
