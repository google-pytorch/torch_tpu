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
#include <cstdint>
#include <optional>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/zeros.h"
#include "ATen/ops/zeros_like.h"
#include "absl/log/log.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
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

namespace torch_tpu {

namespace {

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
    TT_ASSIGN_OR_RETURN(d_bias_op, CastIfNeeded(d_bias_comp, input_elem_type));
  } else {
    // Dispatcher expects a scalar placeholder when output_mask[2] is false.
    d_bias_op = MakeScalarConstant(builder, 0.0, input_elem_type);
  }

  return MlirOpResults<2>{d_weight_op, d_bias_op};
}
}  // namespace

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
        // Input validations:
        // grad_out & input shape: (N, C, HxW)
        // mean & rstd shape: (N, group)
        // weight shape: (C) if provided else ()
        TT_CHECK_THROW(grad_out.numel() == n * c * h_w, error::kInvalidArgument)
            << "expected grad_out to have " << n * c * h_w << " elements"
            << ", got " << grad_out.numel();
        TT_CHECK_THROW(input.numel() == n * c * h_w, error::kInvalidArgument)
            << "expected input to have " << n * c * h_w << " elements"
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

        // Early return for empty inputs to prevent division-by-zero
        if (c == 0 || h_w == 0 || c < group) {
          at::Tensor d_input, d_weight, d_bias;
          if (output_mask[0]) {
            d_input = at::zeros_like(input, input.options());
          }
          if (output_mask[1]) {
            d_weight = (weight.has_value() && weight->defined())
                           ? at::zeros_like(*weight, weight->options())
                           : at::zeros({c}, input.options());
          }
          if (output_mask[2]) {
            d_bias = at::zeros({c}, input.options());
          }
          return {d_input, d_weight, d_bias};
        }

        TT_ASSIGN_OR_THROW(auto input_dtype,
                           ConvertTo<mlir::ElementType>(input.scalar_type()));
        Dimensions input_dims = CopyIntVector(input.sizes());

        // If weight exists, grad_weight is [C]
        bool has_weight = weight.has_value() && weight->defined();
        if (has_weight) {
          TT_CHECK_THROW(weight.value().numel() == c, error::kInvalidArgument)
              << "expected weight to have " << c << " elements"
              << ", got " << (weight ? weight->numel() : -1);
        }

        mlir::ElementType weight_dtype = input_dtype;
        if (has_weight) {
          TT_ASSIGN_OR_THROW(weight_dtype, ConvertTo<mlir::ElementType>(
                                               weight->scalar_type()));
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
          // Disabled parameter gradients are scalar placeholders.
          const Dimensions weight_grad_dims =
              output_mask[1] ? Dimensions{c} : Dimensions();
          const Dimensions bias_grad_dims =
              output_mask[2] ? Dimensions{c} : Dimensions();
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
                  {.out_dtypes = {weight_dtype, input_dtype},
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
