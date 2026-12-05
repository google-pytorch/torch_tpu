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

struct GroupNormBackwardShloResults {
  mlir::MlirOp grad_input;
  mlir::MlirOp grad_weight;
  mlir::MlirOp grad_bias;
};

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

// Math pseudo code, referencing pytorch decomposition:
// py/torch/_decomp/decompositions.py;l=1512
//
// Common parts (see BuildGroupNormBackwardReductions):
//   cpg = C // group
//   ds = sum(grad_output * input, dim=2)  -> [N, C]
//   db = sum(grad_output, dim=2)          -> [N, C]
//
// d_input (Mask 0):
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
//
// d_weight (Mask 1):
//   term = (ds - db * mean) * rstd  (all viewed as [N, G, CPG])
//   d_weight = sum(term, dim=0) -> [C]
//
// d_bias (Mask 2):
//   d_bias = sum(db, dim=0) -> [C]
absl::StatusOr<GroupNormBackwardShloResults> BuildGroupNormBackwardShlo(
    mlir::MlirOp grad_output_op, mlir::MlirOp input_op, mlir::MlirOp mean_op,
    mlir::MlirOp rstd_op, std::optional<mlir::MlirOp> weight_op,
    mlir::MlirOp ds, mlir::MlirOp db, int64_t n, int64_t c, int64_t h_w,
    int64_t group, std::array<bool, 3> output_mask) {
  mlir::MlirBuilder& builder = input_op.getBuilder();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input_op);
  const mlir::ElementType input_elem_type = GetElementTypeOrDie(input_op);
  const mlir::ElementType weight_elem_type =
      weight_op.has_value() ? GetElementTypeOrDie(weight_op.value())
                            : input_elem_type;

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

  const auto zeros = MakeScalarConstant(builder, 0.0, comp_type);
  const auto sum_reduce_builder = [comp_type](mlir::RegionBuilder& rb) {
    mlir::stablehlo::buildReduceBody<mlir::stablehlo::AddOp>(
        comp_type, rb.getRegion(), rb.getOpBuilder());
  };

  int64_t cpg = c / group;

  // Initialize Outputs with Default Zeros
  mlir::MlirOp d_input_op = MakeConstantLike(input_op, 0.0);
  mlir::MlirOp d_bias_op = MakeConstant(builder, 0.0, input_elem_type, {c});
  // If output_mask[1] is set, Dispatcher expects a [C] tensor.
  // Else, Dispatcher expects a Scalar, but the shape is not important.
  mlir::MlirOp d_weight_op;
  if (output_mask[1]) {
    d_weight_op = MakeConstant(builder, 0.0, weight_elem_type, {c});
  } else {
    d_weight_op = MakeScalarConstant(builder, 0.0, weight_elem_type);
  }

  // 2. Compute d_input_op
  if (output_mask[0]) {
    mlir::MlirOp ds_val, db_val, c1;
    Dimensions n_g_cpg_shape = {n, group, cpg};
    auto type_ngc = mlir::RankedTensorType::get(n_g_cpg_shape, comp_type);

    if (weight_comp.has_value()) {
      // weight: [C] -> Broadcast to [N, C] to multiply with ds/db
      auto weight_broadcast_nc = mlir::stablehlo::BroadcastInDim(
          GetTensorTypeOrDie(ds), weight_comp.value(),
          /*broadcast_dimensions=*/{1});

      auto ds_weighted = mlir::stablehlo::Mul(ds, weight_broadcast_nc);
      auto db_weighted = mlir::stablehlo::Mul(db, weight_broadcast_nc);

      // Reshape weighted ds/db to [N, C] -> [N, G, CPG]
      auto ds_weighted_reshaped =
          mlir::stablehlo::Reshape(ds_weighted, n_g_cpg_shape);
      auto db_weighted_reshaped =
          mlir::stablehlo::Reshape(db_weighted, n_g_cpg_shape);

      // Reduce on dim 2 (CPG) -> [N, G]
      ds_val = mlir::stablehlo::Reduce(builder, ds_weighted_reshaped, zeros,
                                       sum_reduce_builder, {2})[0];
      db_val = mlir::stablehlo::Reduce(builder, db_weighted_reshaped, zeros,
                                       sum_reduce_builder, {2})[0];

      // rstd: [N, G] -> Broadcast to [N, G, CPG] (dims 0, 1)
      auto rstd_bcast_ngc =
          mlir::stablehlo::BroadcastInDim(type_ngc, rstd_comp,
                                          /*broadcast_dimensions=*/{0, 1});

      // weight: [C] -> Reshape [G, CPG] -> Broadcast to [N, G, CPG] (dims 1, 2)
      auto weight_reshaped_gc =
          mlir::stablehlo::Reshape(weight_comp.value(), {group, cpg});
      auto weight_bcast_ngc =
          mlir::stablehlo::BroadcastInDim(type_ngc, weight_reshaped_gc,
                                          /*broadcast_dimensions=*/{1, 2});

      // c1 = rstd.unsqueeze(-1) * weight.reshape(1, group, cpg)
      c1 = mlir::stablehlo::Mul(rstd_bcast_ngc, weight_bcast_ngc);
    } else {
      auto ds_reshaped = mlir::stablehlo::Reshape(ds, n_g_cpg_shape);
      auto db_reshaped = mlir::stablehlo::Reshape(db, n_g_cpg_shape);

      ds_val = mlir::stablehlo::Reduce(builder, ds_reshaped, zeros,
                                       sum_reduce_builder, {2})[0];
      db_val = mlir::stablehlo::Reduce(builder, db_reshaped, zeros,
                                       sum_reduce_builder, {2})[0];

      // c1 = rstd.unsqueeze(-1) * 1
      // Effectively just broadcasting rstd [N, G] -> [N, G, CPG]
      c1 = mlir::stablehlo::BroadcastInDim(type_ngc, rstd_comp,
                                           /*broadcast_dimensions=*/{0, 1});
    }

    auto s_val = 1.0 / (h_w * cpg);
    auto s = MakeScalarConstant(builder, s_val, comp_type);
    auto s_broadcast =
        mlir::stablehlo::BroadcastInDim(GetTensorTypeOrDie(ds_val), s,
                                        /*broadcast_dimensions=*/{});

    // All ops here are [N, G]
    // c2 = (db_val * mean - ds_val) * rstd * rstd * rstd * s
    auto db_val_mean = mlir::stablehlo::Mul(db_val, mean_comp);
    auto mean_sub_ds = mlir::stablehlo::Subtract(db_val_mean, ds_val);
    auto rstd_pow2 = mlir::stablehlo::Mul(rstd_comp, rstd_comp);
    auto rstd_pow3 = mlir::stablehlo::Mul(rstd_pow2, rstd_comp);
    auto c2_term = mlir::stablehlo::Mul(mean_sub_ds, rstd_pow3);
    auto c2 = mlir::stablehlo::Mul(c2_term, s_broadcast);

    // c3 = -c2 * mean - db_val * rstd * s
    auto neg_c2 = mlir::stablehlo::Neg(c2);
    auto neg_c2_mean = mlir::stablehlo::Mul(neg_c2, mean_comp);
    auto db_val_rstd = mlir::stablehlo::Mul(db_val, rstd_comp);
    auto db_val_rstd_s = mlir::stablehlo::Mul(db_val_rstd, s_broadcast);
    auto c3 = mlir::stablehlo::Subtract(neg_c2_mean, db_val_rstd_s);

    // d_input = grad_output * c1 + input * c2 + c3
    // Need to broadcast c1, c2, c3 to [N, G, CPG, HxW]
    Dimensions n_g_cpg_hxw_shape = {n, group, cpg, h_w};
    auto target_type =
        mlir::RankedTensorType::get(n_g_cpg_hxw_shape, comp_type);

    // c1 [N, G, CPG] -> [N, G, CPG, HxW] (dims 0, 1, 2)
    auto c1_final =
        mlir::stablehlo::BroadcastInDim(target_type, c1,
                                        /*broadcast_dimensions=*/{0, 1, 2});
    // c2 [N, G] -> [N, G, CPG, HxW] (dims 0, 1)
    auto c2_final =
        mlir::stablehlo::BroadcastInDim(target_type, c2,
                                        /*broadcast_dimensions=*/{0, 1});
    // c3 [N, G] -> [N, G, CPG, HxW] (dims 0, 1)
    auto c3_final =
        mlir::stablehlo::BroadcastInDim(target_type, c3,
                                        /*broadcast_dimensions=*/{0, 1});

    // Reshape grad_output/input to [N, G, CPG, HxW]
    auto grad_reshaped_full =
        mlir::stablehlo::Reshape(grad_output_comp, n_g_cpg_hxw_shape);
    auto input_reshaped_full =
        mlir::stablehlo::Reshape(input_comp, n_g_cpg_hxw_shape);

    auto term1 = mlir::stablehlo::Mul(grad_reshaped_full, c1_final);
    auto term2 = mlir::stablehlo::Mul(input_reshaped_full, c2_final);

    auto dx_full = mlir::stablehlo::Add(term1, term2);
    dx_full = mlir::stablehlo::Add(dx_full, c3_final);

    // Reshape back to [N, C, HxW]
    auto dx_reshaped = mlir::stablehlo::Reshape(dx_full, input_type.getShape());
    TT_ASSIGN_OR_RETURN(d_input_op, CastIfNeeded(dx_reshaped, input_elem_type));
  }

  // 3. Compute d_weight_op
  if (output_mask[1]) {
    // All views are [N, G, CPG]
    // (ds.view - db.view * mean.unsqueeze) * rstd.unsqueeze
    Dimensions n_g_cpg_shape = {n, group, cpg};
    auto type_ngc = mlir::RankedTensorType::get(n_g_cpg_shape, comp_type);

    auto ds_view = mlir::stablehlo::Reshape(ds, n_g_cpg_shape);
    auto db_view = mlir::stablehlo::Reshape(db, n_g_cpg_shape);

    // mean/rstd [N, G] -> [N, G, CPG] (dims 0, 1)
    auto mean_bcast =
        mlir::stablehlo::BroadcastInDim(type_ngc, mean_comp,
                                        /*broadcast_dimensions=*/{0, 1});
    auto rstd_bcast =
        mlir::stablehlo::BroadcastInDim(type_ngc, rstd_comp,
                                        /*broadcast_dimensions=*/{0, 1});

    auto db_mean = mlir::stablehlo::Mul(db_view, mean_bcast);
    auto diff = mlir::stablehlo::Subtract(ds_view, db_mean);
    auto mul_rstd = mlir::stablehlo::Mul(diff, rstd_bcast);

    // sum(dim=0) -> [G, CPG]
    const auto sum_term = mlir::stablehlo::Reduce(builder, mul_rstd, zeros,
                                                  sum_reduce_builder, {0})[0];

    // Reshape [G, CPG] -> [C]
    const auto d_weight_comp = mlir::stablehlo::Reshape(sum_term, {c});
    TT_ASSIGN_OR_RETURN(d_weight_op,
                        CastIfNeeded(d_weight_comp, weight_elem_type));
  }

  // 4. Compute d_bias_op
  if (output_mask[2]) {
    auto d_bias_comp =
        mlir::stablehlo::Reduce(builder, db, zeros, sum_reduce_builder, {0})[0];
    TT_ASSIGN_OR_RETURN(d_bias_op, CastIfNeeded(d_bias_comp, input_elem_type));
  }

  return GroupNormBackwardShloResults{.grad_input = d_input_op,
                                      .grad_weight = d_weight_op,
                                      .grad_bias = d_bias_op};
}
}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenNativeGroupNormBackward(
    const at::Tensor& grad_out, const at::Tensor& input, const at::Tensor& mean,
    const at::Tensor& rstd, const std::optional<at::Tensor>& weight, int64_t n,
    int64_t c, int64_t h_w, int64_t group, std::array<bool, 3> output_mask) {
  TT_KERNEL(
      OpName::kNativeGroupNormBackward, param_keys,
      (grad_out, input, mean, rstd, weight, n, c, h_w, group, output_mask), {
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

        // Builds the gradients enabled in `mask` from `reductions`, the `ds`
        // and `db` built by BuildGroupNormBackwardReductions.
        const auto build_gradients = [n, c, h_w, group, has_weight](
                                         absl::Span<const mlir::MlirOp> inputs,
                                         const MlirOpResults<2>& reductions,
                                         const std::array<bool, 3> mask)
            -> absl::StatusOr<GroupNormBackwardShloResults> {
          auto grad_out_op = inputs[0];
          auto input_op = inputs[1];
          auto mean_op = inputs[2];
          auto rstd_op = inputs[3];

          std::optional<mlir::MlirOp> weight_op;
          if (has_weight) {
            weight_op = inputs[4];
          }

          return BuildGroupNormBackwardShlo(
              grad_out_op, input_op, mean_op, rstd_op, weight_op,
              /*ds=*/reductions[0], /*db=*/reductions[1], n, c, h_w, group,
              mask);
        };

        // Construct Inputs Vector
        std::vector<at::Tensor> inputs = {grad_out, input, mean, rstd};
        if (weight.has_value() && weight->defined()) {
          inputs.push_back(weight.value());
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
        // gradient are requested, the parameter op also returns them, and the
        // input op reuses them instead of computing them again. They are
        // [N, C], much smaller than the input gradient, so keeping them with
        // the parameter gradients is cheap. When only the input gradient is
        // requested, only the input op runs and computes the reductions itself.
        //
        // The "gradient" key tells the two ops apart in the compilation cache.
        // The key also holds the whole `output_mask`, which distinguishes the
        // input op with shared reductions from the one that computes them.
        const bool has_param_grads = output_mask[1] || output_mask[2];
        const bool share_reductions = output_mask[0] && has_param_grads;
        at::Tensor d_weight;  // UNINITIALIZED_TENSOR_OK
        at::Tensor d_bias;    // UNINITIALIZED_TENSOR_OK
        std::vector<at::Tensor> reduction_tensors;
        if (has_param_grads) {
          OpParamCacheKeys parameter_op_keys = param_keys.Clone();
          TT_THROW_IF_ERROR(
              parameter_op_keys.SetParam("gradient", "parameters"));
          auto op_builder =
              [build_gradients, n, c, h_w, share_reductions,
               param_mask =
                   std::array<bool, 3>{false, output_mask[1], output_mask[2]}](
                  absl::Span<const mlir::MlirOp> mlir_inputs,
                  mlir::MlirBuilder& builder)
              -> absl::StatusOr<DynamicMlirOpResults> {
            TT_ASSIGN_OR_RETURN(MlirOpResults<2> reductions,
                                BuildGroupNormBackwardReductions(
                                    /*grad_output_op=*/mlir_inputs[0],
                                    /*input_op=*/mlir_inputs[1], n, c, h_w));
            TT_ASSIGN_OR_RETURN(
                GroupNormBackwardShloResults results,
                build_gradients(mlir_inputs, reductions, param_mask));
            DynamicMlirOpResults outputs = {results.grad_weight,
                                            results.grad_bias};
            if (share_reductions) {
              outputs.append(reductions.begin(), reductions.end());
            }
            return outputs;
          };
          // The disabled parameter gradients are placeholders: a scalar for
          // the weight, and zeros for the bias.
          const Dimensions weight_grad_dims =
              output_mask[1] ? Dimensions{c} : Dimensions();
          const Dimensions bias_grad_dims = {c};
          const Dimensions reduction_dims = {n, c};
          std::vector<mlir::ElementType> out_dtypes = {weight_dtype,
                                                       input_dtype};
          std::vector<absl::Span<const int64_t>> out_dims_list = {
              weight_grad_dims, bias_grad_dims};
          if (share_reductions) {
            TT_ASSIGN_OR_THROW(const mlir::ElementType reduction_dtype,
                               InferComputationDtype(input_dtype));
            out_dtypes.insert(out_dtypes.end(),
                              {reduction_dtype, reduction_dtype});
            out_dims_list.insert(out_dims_list.end(),
                                 {reduction_dims, reduction_dims});
          }
          TT_ASSIGN_OR_THROW(
              std::vector<DeviceBufferRef> results,
              (DispatchOp<kDynamicSize, kDynamicSize>(
                  std::move(op_builder), inputs,
                  {.out_dtypes = out_dtypes,
                   .out_dims_list = out_dims_list,
                   .op_param_cache_keys = std::move(parameter_op_keys)})));
          if (output_mask[1]) {
            d_weight = MakeTensor(std::move(results[0]));
          }
          if (output_mask[2]) {
            d_bias = MakeTensor(std::move(results[1]));
          }
          if (share_reductions) {
            reduction_tensors.push_back(MakeTensor(std::move(results[2])));
            reduction_tensors.push_back(MakeTensor(std::move(results[3])));
          }
        }

        at::Tensor d_input;  // UNINITIALIZED_TENSOR_OK
        if (output_mask[0]) {
          TT_THROW_IF_ERROR(param_keys.SetParam("gradient", "input"));
          std::vector<at::Tensor> d_input_inputs = inputs;
          d_input_inputs.insert(d_input_inputs.end(), reduction_tensors.begin(),
                                reduction_tensors.end());
          auto op_builder =
              [build_gradients, n, c, h_w, share_reductions](
                  absl::Span<const mlir::MlirOp> mlir_inputs,
                  mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
            // When shared, the parameter op's reductions are the last two
            // inputs.
            TT_ASSIGN_OR_RETURN(
                const MlirOpResults<2> reductions,
                share_reductions
                    ? absl::StatusOr<MlirOpResults<2>>(
                          MlirOpResults<2>{mlir_inputs[mlir_inputs.size() - 2],
                                           mlir_inputs[mlir_inputs.size() - 1]})
                    : BuildGroupNormBackwardReductions(
                          /*grad_output_op=*/mlir_inputs[0],
                          /*input_op=*/mlir_inputs[1], n, c, h_w));
            TT_ASSIGN_OR_RETURN(
                GroupNormBackwardShloResults results,
                build_gradients(mlir_inputs, reductions, {true, false, false}));
            return results.grad_input;
          };
          TT_ASSIGN_OR_THROW(
              DeviceBufferRef d_input_buf,
              DispatchOp<kDynamicSize>(
                  std::move(op_builder), d_input_inputs,
                  {.out_dtype = input_dtype,
                   .out_dims = input_dims,
                   .op_param_cache_keys = std::move(param_keys)}));
          d_input = MakeTensor(std::move(d_input_buf));
        }

        return {std::move(d_input), std::move(d_weight), std::move(d_bias)};
      });
}
}  // namespace torch_tpu
