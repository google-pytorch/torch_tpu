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

#include "csrc/ops/lstm/lstm_aten_kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/LegacyTypeDispatch.h"
#include "ATen/core/TensorBody.h"
#include "ATen/core/dispatch/Dispatcher.h"
#include "ATen/ops/empty.h"
#include "ATen/ops/lstm_native.h"
#include "ATen/ops/zeros.h"
#include "absl/base/no_destructor.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "c10/core/SymInt.h"
#include "c10/core/SymIntArrayRef.h"
#include "c10/util/ArrayRef.h"  // IWYU pragma: keep for operator==
#include "c10/util/DimVector.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fake_tensor_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/op_name_stack.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_gen_impl.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/internal/device/vmem_capacity.h"
#include "csrc/ops/lstm/lstm_mosaic_kernels.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/precision_context.h"
#include "csrc/ops/python_context.h"
#include "csrc/ops/reductions/sum.h"
#include "csrc/ops/rng_utils.h"
#include "csrc/ops/uniform/uniform.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"  // IWYU pragma: keep for mlir::SmallVector
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/csrc/autograd/custom_function.h"  // IWYU pragma: keep for torch::autograd::variable_list
#include "torch/csrc/autograd/function_hook.h"
#include "torch/csrc/autograd/functions/utils.h"
#include "torch/headeronly/core/ScalarType.h"

// =============================================================================
// Unified Kiln Mosaic + StableHLO LSTM Forward & Backward Kernels
// =============================================================================
//
// `aten::lstm.input` lowers through one shared outer StableHLO graph (input
// validation, multi-layer loop, bidirectional reversal, inter-layer dropout,
// batched input projection `X @ W_ih + b`, and batched post-loop weight
// gradient contractions).
//
// Each single-direction recurrent layer dispatches to:
// - Kiln Mosaic (`BuildMosaicLstmLayerForward` / `Backward`) for all positive
//   `float32`, `bfloat16`, and `float16` shapes (including `proj_size > 0` and
//   arbitrary batch/hidden sizes via B-grid tiling and H-tiled `W_hh`
//   streaming).
// - A minimal StableHLO `while`-loop fallback (`BuildShloLstmLayerForward` /
//   `Backward`) solely for `float64` (no native TPU MXU/Mosaic `f64` support)
//   and degenerate zero-sized hidden dims.
//
// Autograd: PyTorch core has no `derivatives.yaml` formula for
// `aten::lstm.input`, so `AtenLstmInputAutograd` bridges forward/backward via
// `tpu::_lstm_input_forward_cached` and `tpu::_lstm_input_backward`, caching 3
// tensors per layer/direction (`hs`, `cs`, `gs`).

namespace torch_tpu {
namespace {

// Validates that recurrent initial hidden state (h_0) and cell state (c_0)
// match expected 3D rank and shapes:
// - c_0: [num_layers * num_directions, batch, hidden_size]
// - h_0: [num_layers * num_directions, batch, out_size] where out_size is
//   proj_size if proj_size > 0, else hidden_size.
absl::Status ValidateLstmTensorShapes(const at::TensorList hx,
                                      const int64_t num_layers,
                                      const c10::SymInt& batch,
                                      const bool bidirectional = false) {
  const int64_t num_directions = bidirectional ? 2 : 1;
  const at::Tensor& h_0 = hx[0];
  const at::Tensor& c_0 = hx[1];
  TT_RET_CHECK(h_0.dim() == 3, error::kInvalidArgument)
      << "expected the initial hidden state h_0 (first element of hx) to be a "
         "3D tensor [num_layers * num_directions, batch, out_size], got "
      << h_0.dim() << "D tensor of shape " << ToString(h_0.sym_sizes());
  TT_RET_CHECK(c_0.dim() == 3, error::kInvalidArgument)
      << "expected the initial cell state c_0 (second element of hx) to be a "
         "3D tensor [num_layers * num_directions, batch, hidden_size], got "
      << c_0.dim() << "D tensor of shape " << ToString(c_0.sym_sizes());
  TT_RET_CHECK(h_0.sym_size(0) == num_layers * num_directions,
               error::kInvalidArgument)
      << "expected the size of the initial hidden state h_0 (first element of "
         "hx) at dimension 0 to be "
      << num_layers * num_directions
      << " (num_layers * number of directions), got " << h_0.sym_size(0);
  TT_RET_CHECK(h_0.sym_size(1) == batch, error::kInvalidArgument)
      << "expected the size of the initial hidden state h_0 (first element of "
         "hx) at dimension 1 to be "
      << batch << " (batch size), got " << h_0.sym_size(1);
  TT_RET_CHECK(c_0.sym_size(0) == num_layers * num_directions,
               error::kInvalidArgument)
      << "expected the size of the initial cell state c_0 (second element of "
         "hx) at dimension 0 to be "
      << num_layers * num_directions
      << " (num_layers * number of directions), got " << c_0.sym_size(0);
  TT_RET_CHECK(c_0.sym_size(1) == batch, error::kInvalidArgument)
      << "expected the size of the initial cell state c_0 (second element of "
         "hx) at dimension 1 to be "
      << batch << " (batch size), got " << c_0.sym_size(1);
  TT_RET_CHECK(h_0.sym_size(2) <= c_0.sym_size(2), error::kInvalidArgument)
      << "expected the size of the initial hidden state h_0 (first element of "
         "hx) at dimension 2 to be <= "
      << c_0.sym_size(2)
      << " (size of the initial cell state c_0 -- second element of hx) at "
         "dimension 2, got "
      << h_0.sym_size(2);
  return absl::OkStatus();
}

// Validates that weights and biases conform to PyTorch's parameter layout:
// - Without proj_size:
//   - Without bias (2 tensors/layer/direction): {W_ih_l, W_hh_l}
//   - With bias (4 tensors/layer/direction):    {W_ih_l, W_hh_l, b_ih_l,
//     b_hh_l}
// - With proj_size (proj_size > 0):
//   - Without bias (3 tensors/layer/direction): {W_ih_l, W_hh_l, W_hr_l}
//   - With bias (5 tensors/layer/direction):    {W_ih_l, W_hh_l, b_ih_l,
//     b_hh_l, W_hr_l}
absl::Status ValidateLstmWeights(const at::TensorList params,
                                 const bool has_biases,
                                 const int64_t num_layers,
                                 const c10::SymInt& input_size,
                                 const c10::SymInt& hidden,
                                 const c10::SymInt& proj_size = 0,
                                 const bool bidirectional = false) {
  const int64_t num_directions = bidirectional ? 2 : 1;
  const size_t params_per_direction =
      has_biases ? (proj_size > 0 ? 5 : 4) : (proj_size > 0 ? 3 : 2);
  const size_t params_per_layer = params_per_direction * num_directions;
  const c10::SymInt out_h = (proj_size > 0) ? proj_size : hidden;
  TT_RET_CHECK(
      params.size() == static_cast<size_t>(num_layers * params_per_layer),
      error::kInvalidArgument)
      << "expected " << num_layers * params_per_layer << " parameters, got "
      << params.size();

  for (int64_t l = 0; l < num_layers; ++l) {
    const c10::SymInt in_dim = (l == 0) ? input_size : out_h * num_directions;
    for (int64_t d_dir = 0; d_dir < num_directions; ++d_dir) {
      const size_t p_offset =
          (l * num_directions + d_dir) * params_per_direction;
      const std::string_view dir_str = (d_dir == 0) ? "forward" : "reverse";

      TT_RET_CHECK(params[p_offset].sym_sizes() ==
                       c10::SymIntArrayRef({4 * hidden, in_dim}),
                   error::kInvalidArgument)
          << "expected the input-hidden weight tensor of layer " << l << " ("
          << dir_str << " direction) to have shape [" << 4 * hidden << ", "
          << in_dim << "], got " << ToString(params[p_offset].sym_sizes());

      TT_RET_CHECK(params[p_offset + 1].sym_sizes() ==
                       c10::SymIntArrayRef({4 * hidden, out_h}),
                   error::kInvalidArgument)
          << "expected the hidden-hidden weight tensor of layer " << l << " ("
          << dir_str << " direction) to have shape [" << 4 * hidden << ", "
          << out_h << "], got " << ToString(params[p_offset + 1].sym_sizes());

      if (has_biases) {
        TT_RET_CHECK(params[p_offset + 2].sym_sizes() ==
                         c10::SymIntArrayRef({4 * hidden}),
                     error::kInvalidArgument)
            << "expected the input-hidden bias tensor of layer " << l << " ("
            << dir_str << " direction) to have shape [" << 4 * hidden
            << "], got " << ToString(params[p_offset + 2].sym_sizes());

        TT_RET_CHECK(params[p_offset + 3].sym_sizes() ==
                         c10::SymIntArrayRef({4 * hidden}),
                     error::kInvalidArgument)
            << "expected the hidden-hidden bias tensor of layer " << l << " ("
            << dir_str << " direction) to have shape [" << 4 * hidden
            << "], got " << ToString(params[p_offset + 3].sym_sizes());

        if (proj_size > 0) {
          TT_RET_CHECK(params[p_offset + 4].sym_sizes() ==
                           c10::SymIntArrayRef({proj_size, hidden}),
                       error::kInvalidArgument)
              << "expected the recurrent projection weight tensor of layer "
              << l << " (" << dir_str << " direction) to have shape ["
              << proj_size << ", " << hidden << "], got "
              << ToString(params[p_offset + 4].sym_sizes());
        }
      } else {
        if (proj_size > 0) {
          TT_RET_CHECK(params[p_offset + 2].sym_sizes() ==
                           c10::SymIntArrayRef({proj_size, hidden}),
                       error::kInvalidArgument)
              << "expected the recurrent projection weight tensor of layer "
              << l << " (" << dir_str << " direction) to have shape ["
              << proj_size << ", " << hidden << "], got "
              << ToString(params[p_offset + 2].sym_sizes());
        }
      }
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateLstmInputs(const at::Tensor& input,
                                const at::TensorList hx,
                                const at::TensorList params,
                                const bool has_biases, const int64_t num_layers,
                                const double dropout, const bool train,
                                const bool bidirectional,
                                const bool batch_first) {
  const at::ScalarType dtype = input.scalar_type();
  TT_RET_CHECK(c10::isFloatingType(dtype), error::kPythonNotImplementedError)
      << "not implemented for " << ToString(dtype);
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(dtype));
  // A bfloat16 or float16 input is computed in float32, so the states and
  // parameters may be float32 too. No other dtype is converted.
  const at::ScalarType compute_dtype = ToAccumulateType(dtype);
  const auto allowed_dtypes = [dtype, compute_dtype]() -> std::string {
    if (compute_dtype != dtype) {
      return absl::StrCat(ToString(dtype), " or ", ToString(compute_dtype));
    }
    return std::string(ToString(dtype));
  };
  for (const at::Tensor& state : hx) {
    TT_RET_CHECK(
        state.scalar_type() == dtype || state.scalar_type() == compute_dtype,
        error::kInvalidArgument)
        << "expected the initial states (hx) to have dtype " << allowed_dtypes()
        << ", got " << ToString(state.scalar_type());
  }
  for (const at::Tensor& param : params) {
    TT_RET_CHECK(
        param.scalar_type() == dtype || param.scalar_type() == compute_dtype,
        error::kInvalidArgument)
        << "expected the weights and biases (params) to have dtype "
        << allowed_dtypes() << ", got " << ToString(param.scalar_type());
  }

  TT_RET_CHECK(input.dim() == 3, error::kInvalidArgument)
      << "expected input to be a 3D tensor, got " << input.dim() << "D";
  TT_RET_CHECK(hx.size() == 2, error::kInvalidArgument)
      << "expected hx to be a list of 2 tensors (the initial hidden states h_0 "
         "and c_0, in order), got "
      << FormatCount(hx.size(), "tensor", "tensors");

  const int64_t batch = (batch_first ? input.sym_size(0) : input.sym_size(1))
                            .guard_int(__FILE__, __LINE__);
  const int64_t seq_len = (batch_first ? input.sym_size(1) : input.sym_size(0))
                              .guard_int(__FILE__, __LINE__);
  const c10::SymInt input_size = input.sym_size(2);

  TT_RET_CHECK(seq_len > 0, error::kInvalidArgument)
      << "expected the sequence length to be > 0, got " << seq_len;
  TT_RET_CHECK(batch > 0, error::kInvalidArgument)
      << "expected the batch size to be > 0, got " << batch;
  TT_RET_CHECK(num_layers > 0, error::kInvalidArgument)
      << "expected the number of layers (num_layers) to be > 0, got "
      << num_layers;
  TT_RET_CHECK(dropout >= 0.0 && dropout <= 1.0, error::kInvalidArgument)
      << "expected the dropout probability (dropout) to be in range [0, 1], "
         "got "
      << dropout;

  const int64_t hidden =
      hx[1].dim() == 3 ? hx[1].sym_size(2).guard_int(__FILE__, __LINE__) : 0;
  const int64_t out_h =
      hx[0].dim() == 3 ? hx[0].sym_size(2).guard_int(__FILE__, __LINE__) : 0;
  const int64_t proj_size =
      (hx[0].dim() == 3 && hx[1].dim() == 3 && out_h < hidden) ? out_h : 0;
  TT_RETURN_IF_ERROR(
      ValidateLstmTensorShapes(hx, num_layers, batch, bidirectional));
  return ValidateLstmWeights(params, has_biases, num_layers, input_size, hidden,
                             proj_size, bidirectional);
}

mlir::MlirOp ConcatDim(mlir::MlirBuilder& builder,
                       absl::Span<const mlir::MlirOp> ops, int64_t dim) {
  return (ops.size() == 1) ? ops[0]
                           : mlir::stablehlo::Concatenate(builder, ops, dim);
}

mlir::MlirOp ExtractLayer2D(mlir::MlirOp tensor_3d, int64_t layer_idx,
                            int64_t batch, int64_t hidden) {
  mlir::MlirOp sl = mlir::stablehlo::Slice(
      tensor_3d, {layer_idx, 0, 0}, {layer_idx + 1, batch, hidden}, {1, 1, 1});
  return mlir::stablehlo::Reshape(sl, {batch, hidden});
}

mlir::MlirOp ApplyInterLayerDropout(mlir::MlirOp layer_out,
                                    mlir::MlirOp rand_tensor, double dropout) {
  if (dropout <= 0.0) {
    return layer_out;
  }
  mlir::MlirOp zero = MakeConstantLike(layer_out, 0.0);
  if (dropout >= 1.0) {
    return zero;
  }
  mlir::MlirOp p_const = MakeConstantLike(rand_tensor, dropout);
  mlir::MlirOp mask = mlir::stablehlo::Compare(
      rand_tensor, p_const, mlir::stablehlo::ComparisonDirection::GE);
  mlir::MlirOp masked = mlir::stablehlo::Select(mask, layer_out, zero);
  mlir::MlirOp scale_const = MakeConstantLike(masked, 1.0 / (1.0 - dropout));
  return mlir::stablehlo::Mul(masked, scale_const);
}

mlir::MlirOp ApplyDropoutBackward(mlir::MlirOp grad_output, mlir::MlirOp mask,
                                  double dropout) {
  if (dropout <= 0.0) {
    return grad_output;
  }
  mlir::MlirOp zero = MakeConstantLike(grad_output, 0.0);
  if (dropout >= 1.0) {
    return zero;
  }
  mlir::MlirOp masked = mlir::stablehlo::Select(mask, grad_output, zero);
  mlir::MlirOp scale_const = MakeConstantLike(masked, 1.0 / (1.0 - dropout));
  return mlir::stablehlo::Mul(masked, scale_const);
}

// =============================================================================
// Minimal StableHLO While-Loop Fallback (float64 / zero-hidden only)
// =============================================================================

mlir::MlirOp DotGeneralAcc(mlir::MlirOp lhs, mlir::MlirOp rhs,
                           llvm::ArrayRef<int64_t> lhs_contracting,
                           llvm::ArrayRef<int64_t> rhs_contracting,
                           mlir::ElementType acc_dtype,
                           mlir::stablehlo::Precision precision) {
  mlir::MLIRContext& ctx = lhs.getContext();
  const auto dot_dims = mlir::stablehlo::DotDimensionNumbersAttr::get(
      &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
      lhs_contracting, rhs_contracting);
  const mlir::stablehlo::Precision precisions[2] = {precision, precision};
  const auto prec_attr =
      mlir::stablehlo::PrecisionConfigAttr::get(&ctx, precisions);
  lhs = mlir::stablehlo::ConvertElementType(lhs, acc_dtype);
  rhs = mlir::stablehlo::ConvertElementType(rhs, acc_dtype);
  return mlir::stablehlo::DotGeneral(lhs, rhs, dot_dims, prec_attr, acc_dtype);
}

mlir::MlirOp ShloZeroTensor(mlir::MlirBuilder& builder,
                            llvm::ArrayRef<int64_t> shape,
                            mlir::ElementType elem_type) {
  mlir::MlirOp zero = MakeScalarConstant(builder, 0.0, elem_type);
  mlir::Type mlir_elem = GetTensorTypeOrDie(zero).getElementType();
  return mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get(shape, mlir_elem), zero, {});
}

// Minimal StableHLO `while`-loop forward recurrence for one single-direction
// layer (used only for `float64` and zero-hidden edge cases).
MosaicLstmLayerForwardResult BuildShloLstmLayerForward(
    mlir::MlirBuilder& builder, mlir::MlirOp x_in, mlir::MlirOp h0,
    mlir::MlirOp c0, mlir::MlirOp w_ih, mlir::MlirOp w_hh,
    std::optional<mlir::MlirOp> b_ih, std::optional<mlir::MlirOp> b_hh,
    std::optional<mlir::MlirOp> w_hr, const int64_t seq_len,
    const int64_t batch, const int64_t hidden, const int64_t out_h,
    const LstmSequenceLayout input_layout, const mlir::ElementType acc_dtype,
    const mlir::stablehlo::Precision precision,
    const LstmCacheMode cache_mode) {
  const bool is_projected = (out_h != hidden) && w_hr.has_value();
  const bool save_for_bwd = (cache_mode == LstmCacheMode::kSaveForBackward);
  mlir::MlirOp h_init = mlir::stablehlo::ConvertElementType(h0, acc_dtype);
  mlir::MlirOp c_init = mlir::stablehlo::ConvertElementType(c0, acc_dtype);

  mlir::MlirOp x_gates =
      DotGeneralAcc(x_in, w_ih, {2}, {1}, acc_dtype, precision);
  if (input_layout == LstmSequenceLayout::kBatchFirst) {
    x_gates = mlir::stablehlo::Transpose(x_gates, {1, 0, 2});
  }
  if (b_ih.has_value() && b_hh.has_value()) {
    mlir::MlirOp b_ih_acc =
        mlir::stablehlo::ConvertElementType(*b_ih, acc_dtype);
    mlir::MlirOp b_hh_acc =
        mlir::stablehlo::ConvertElementType(*b_hh, acc_dtype);
    mlir::MlirOp b_tot = mlir::stablehlo::Add(b_ih_acc, b_hh_acc);
    mlir::MlirOp b_bcast = mlir::stablehlo::BroadcastInDim(
        GetTensorTypeOrDie(x_gates), b_tot, {/*broadcast_dimensions=*/2});
    x_gates = mlir::stablehlo::Add(x_gates, b_bcast);
  }

  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  const mlir::Location loc = builder.getLoc();
  const mlir::ElementType i32 = mlir::ElementType::I32;
  mlir::MlirOp zero_i32 = MakeScalarConstant(builder, 0, i32);
  mlir::MlirOp hs_init =
      ShloZeroTensor(builder, {seq_len, batch, out_h}, acc_dtype);
  mlir::MlirOp cs_init =
      ShloZeroTensor(builder, {seq_len, batch, hidden}, acc_dtype);
  mlir::MlirOp gs_init =
      ShloZeroTensor(builder, {seq_len, batch, 4 * hidden}, acc_dtype);

  llvm::SmallVector<mlir::Type, 6> loop_types = {
      zero_i32.getType(), h_init.getType(), c_init.getType(),
      hs_init.getType()};
  llvm::SmallVector<mlir::Value, 6> loop_inits = {
      zero_i32.getValue(), h_init.getValue(), c_init.getValue(),
      hs_init.getValue()};
  if (save_for_bwd) {
    loop_types.push_back(cs_init.getType());
    loop_types.push_back(gs_init.getType());
    loop_inits.push_back(cs_init.getValue());
    loop_inits.push_back(gs_init.getValue());
  }

  auto while_op =
      mlir::stablehlo::WhileOp::create(op_builder, loc, loop_types, loop_inits);

  // Condition: t < seq_len
  mlir::Block* const cond_block = op_builder.createBlock(&while_op.getCond());
  cond_block->addArguments(
      loop_types, llvm::SmallVector<mlir::Location>(loop_types.size(), loc));
  op_builder.setInsertionPointToStart(cond_block);
  mlir::MlirOp limit = MakeScalarConstant(builder, seq_len, i32);
  const mlir::Value cond =
      mlir::stablehlo::CompareOp::create(
          op_builder, loc, cond_block->getArgument(0), limit.getValue(),
          mlir::stablehlo::ComparisonDirection::LT)
          .getResult();
  mlir::stablehlo::ReturnOp::create(op_builder, loc, cond);

  // Body
  mlir::Block* const body_block = op_builder.createBlock(&while_op.getBody());
  body_block->addArguments(
      loop_types, llvm::SmallVector<mlir::Location>(loop_types.size(), loc));
  op_builder.setInsertionPointToStart(body_block);

  mlir::MlirOp t(builder, body_block->getArgument(0));
  mlir::MlirOp h(builder, body_block->getArgument(1));
  mlir::MlirOp c(builder, body_block->getArgument(2));
  mlir::MlirOp hs(builder, body_block->getArgument(3));
  mlir::MlirOp z0 = MakeScalarConstant(builder, 0, i32);

  mlir::MlirOp xg_t = mlir::stablehlo::Reshape(
      mlir::stablehlo::DynamicSlice(x_gates, {t, z0, z0},
                                    {1, batch, 4 * hidden}),
      {batch, 4 * hidden});
  mlir::MlirOp h_proj = DotGeneralAcc(h, w_hh, {1}, {1}, acc_dtype, precision);
  mlir::MlirOp gates = mlir::stablehlo::Add(xg_t, h_proj);
  mlir::MlirOp i_pre =
      mlir::stablehlo::Slice(gates, {0, 0}, {batch, hidden}, {1, 1});
  mlir::MlirOp f_pre =
      mlir::stablehlo::Slice(gates, {0, hidden}, {batch, 2 * hidden}, {1, 1});
  mlir::MlirOp g_pre = mlir::stablehlo::Slice(gates, {0, 2 * hidden},
                                              {batch, 3 * hidden}, {1, 1});
  mlir::MlirOp o_pre = mlir::stablehlo::Slice(gates, {0, 3 * hidden},
                                              {batch, 4 * hidden}, {1, 1});
  mlir::MlirOp i_gate = mlir::stablehlo::Logistic(i_pre);
  mlir::MlirOp f_gate = mlir::stablehlo::Logistic(f_pre);
  mlir::MlirOp g_gate = mlir::stablehlo::Tanh(g_pre);
  mlir::MlirOp o_gate = mlir::stablehlo::Logistic(o_pre);

  mlir::MlirOp fc = mlir::stablehlo::Mul(f_gate, c);
  mlir::MlirOp ig = mlir::stablehlo::Mul(i_gate, g_gate);
  mlir::MlirOp c_new = mlir::stablehlo::Add(fc, ig);
  mlir::MlirOp tanh_c = mlir::stablehlo::Tanh(c_new);
  mlir::MlirOp h_raw = mlir::stablehlo::Mul(o_gate, tanh_c);
  mlir::MlirOp h_new =
      is_projected ? DotGeneralAcc(h_raw, *w_hr, {1}, {1}, acc_dtype, precision)
                   : h_raw;

  mlir::MlirOp h_upd = mlir::stablehlo::Reshape(h_new, {1, batch, out_h});
  mlir::MlirOp hs_new =
      mlir::stablehlo::DynamicUpdateSlice(hs, h_upd, {t, z0, z0});
  mlir::MlirOp one_i32 = MakeScalarConstant(builder, 1, i32);
  mlir::MlirOp next_t = mlir::stablehlo::Add(t, one_i32);

  llvm::SmallVector<mlir::Value, 6> body_results = {
      next_t.getValue(), h_new.getValue(), c_new.getValue(), hs_new.getValue()};
  if (save_for_bwd) {
    mlir::MlirOp cs(builder, body_block->getArgument(4));
    mlir::MlirOp gs(builder, body_block->getArgument(5));
    mlir::MlirOp c_upd = mlir::stablehlo::Reshape(c_new, {1, batch, hidden});
    mlir::MlirOp cs_new =
        mlir::stablehlo::DynamicUpdateSlice(cs, c_upd, {t, z0, z0});
    mlir::MlirOp gs_t = mlir::stablehlo::Concatenate(
        builder, {i_gate, f_gate, g_gate, o_gate}, /*dimension=*/1);
    mlir::MlirOp gs_upd =
        mlir::stablehlo::Reshape(gs_t, {1, batch, 4 * hidden});
    mlir::MlirOp gs_new =
        mlir::stablehlo::DynamicUpdateSlice(gs, gs_upd, {t, z0, z0});
    body_results.push_back(cs_new.getValue());
    body_results.push_back(gs_new.getValue());
  }
  mlir::stablehlo::ReturnOp::create(op_builder, loc, body_results);
  op_builder.setInsertionPointAfter(while_op);

  mlir::MlirOp hs_out(builder, while_op.getResult(3));
  MosaicLstmLayerForwardResult res{
      .output_seq = hs_out,
      .final_h = mlir::MlirOp(builder, while_op.getResult(1)),
      .final_c = mlir::MlirOp(builder, while_op.getResult(2)),
  };
  if (save_for_bwd) {
    res.hs_pad = hs_out;
    res.cs_pad = mlir::MlirOp(builder, while_op.getResult(4));
    res.gs_pad = mlir::MlirOp(builder, while_op.getResult(5));
  }
  return res;
}

// Minimal StableHLO `while`-loop backward recurrence for one single-direction
// layer (used only for `float64` and zero-hidden edge cases).
absl::StatusOr<MosaicLstmLayerBackwardResult> BuildShloLstmLayerBackward(
    mlir::MlirBuilder& builder, mlir::MlirOp x_in, mlir::MlirOp h0,
    mlir::MlirOp c0, mlir::MlirOp w_ih, mlir::MlirOp w_hh,
    std::optional<mlir::MlirOp> w_hr, mlir::MlirOp hs, mlir::MlirOp cs,
    mlir::MlirOp gs, mlir::MlirOp grad_y_seq, mlir::MlirOp grad_hy,
    mlir::MlirOp grad_cy, const int64_t seq_len, const int64_t batch,
    const int64_t hidden, const int64_t out_h, const LstmBiasMode bias_mode,
    const LstmSequenceLayout input_layout, const mlir::ElementType acc_dtype,
    const mlir::stablehlo::Precision precision) {
  const bool is_projected = (out_h != hidden) && w_hr.has_value();
  mlir::MlirOp c0_acc = mlir::stablehlo::ConvertElementType(c0, acc_dtype);
  mlir::MlirOp dh_rec_init =
      mlir::stablehlo::ConvertElementType(grad_hy, acc_dtype);
  mlir::MlirOp dc_next_init =
      mlir::stablehlo::ConvertElementType(grad_cy, acc_dtype);

  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  const mlir::Location loc = builder.getLoc();
  const mlir::ElementType i32 = mlir::ElementType::I32;
  mlir::MlirOp zero_i32 = MakeScalarConstant(builder, 0, i32);
  mlir::MlirOp dg_init =
      ShloZeroTensor(builder, {seq_len, batch, 4 * hidden}, acc_dtype);
  mlir::MlirOp dh_tot_init =
      ShloZeroTensor(builder, {seq_len, batch, out_h}, acc_dtype);

  llvm::SmallVector<mlir::Type, 5> loop_types = {
      zero_i32.getType(), dh_rec_init.getType(), dc_next_init.getType(),
      dg_init.getType()};
  llvm::SmallVector<mlir::Value, 5> loop_inits = {
      zero_i32.getValue(), dh_rec_init.getValue(), dc_next_init.getValue(),
      dg_init.getValue()};
  if (is_projected) {
    loop_types.push_back(dh_tot_init.getType());
    loop_inits.push_back(dh_tot_init.getValue());
  }

  auto while_op =
      mlir::stablehlo::WhileOp::create(op_builder, loc, loop_types, loop_inits);

  // Condition: u < seq_len
  mlir::Block* const cond_block = op_builder.createBlock(&while_op.getCond());
  cond_block->addArguments(
      loop_types, llvm::SmallVector<mlir::Location>(loop_types.size(), loc));
  op_builder.setInsertionPointToStart(cond_block);
  mlir::MlirOp limit = MakeScalarConstant(builder, seq_len, i32);
  const mlir::Value cond =
      mlir::stablehlo::CompareOp::create(
          op_builder, loc, cond_block->getArgument(0), limit.getValue(),
          mlir::stablehlo::ComparisonDirection::LT)
          .getResult();
  mlir::stablehlo::ReturnOp::create(op_builder, loc, cond);

  // Body
  mlir::Block* const body_block = op_builder.createBlock(&while_op.getBody());
  body_block->addArguments(
      loop_types, llvm::SmallVector<mlir::Location>(loop_types.size(), loc));
  op_builder.setInsertionPointToStart(body_block);

  mlir::MlirOp u(builder, body_block->getArgument(0));
  mlir::MlirOp dh_rec(builder, body_block->getArgument(1));
  mlir::MlirOp dc_next(builder, body_block->getArgument(2));
  mlir::MlirOp dg_seq(builder, body_block->getArgument(3));
  mlir::MlirOp z0 = MakeScalarConstant(builder, 0, i32);
  mlir::MlirOp one_i32 = MakeScalarConstant(builder, 1, i32);
  mlir::MlirOp last_t = MakeScalarConstant(builder, seq_len - 1, i32);
  mlir::MlirOp t = mlir::stablehlo::Subtract(last_t, u);

  mlir::MlirOp dh_t = mlir::stablehlo::Reshape(
      mlir::stablehlo::DynamicSlice(grad_y_seq, {t, z0, z0}, {1, batch, out_h}),
      {batch, out_h});
  mlir::MlirOp dh_total = mlir::stablehlo::Add(dh_t, dh_rec);
  mlir::MlirOp dh_raw = is_projected ? DotGeneralAcc(dh_total, *w_hr, {1}, {0},
                                                     acc_dtype, precision)
                                     : dh_total;

  mlir::MlirOp c_curr = mlir::stablehlo::Reshape(
      mlir::stablehlo::DynamicSlice(cs, {t, z0, z0}, {1, batch, hidden}),
      {batch, hidden});
  mlir::MlirOp t_minus_1 = mlir::stablehlo::Subtract(t, one_i32);
  mlir::MlirOp prev_t = mlir::stablehlo::Max(z0, t_minus_1);
  mlir::MlirOp c_prev_cs = mlir::stablehlo::Reshape(
      mlir::stablehlo::DynamicSlice(cs, {prev_t, z0, z0}, {1, batch, hidden}),
      {batch, hidden});
  mlir::MlirOp is_t0 =
      mlir::stablehlo::Compare(t, z0, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp is_t0_bcast = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({batch, hidden}, op_builder.getI1Type()),
      is_t0, {});
  mlir::MlirOp c_prev = mlir::stablehlo::Select(is_t0_bcast, c0_acc, c_prev_cs);

  mlir::MlirOp gs_t = mlir::stablehlo::Reshape(
      mlir::stablehlo::DynamicSlice(gs, {t, z0, z0}, {1, batch, 4 * hidden}),
      {batch, 4 * hidden});
  mlir::MlirOp i_g =
      mlir::stablehlo::Slice(gs_t, {0, 0}, {batch, hidden}, {1, 1});
  mlir::MlirOp f_g =
      mlir::stablehlo::Slice(gs_t, {0, hidden}, {batch, 2 * hidden}, {1, 1});
  mlir::MlirOp g_g = mlir::stablehlo::Slice(gs_t, {0, 2 * hidden},
                                            {batch, 3 * hidden}, {1, 1});
  mlir::MlirOp o_g = mlir::stablehlo::Slice(gs_t, {0, 3 * hidden},
                                            {batch, 4 * hidden}, {1, 1});

  mlir::MlirOp one = MakeConstantLike(c_curr, 1.0);
  mlir::MlirOp tc = mlir::stablehlo::Tanh(c_curr);
  mlir::MlirOp tc_sq = mlir::stablehlo::Mul(tc, tc);
  mlir::MlirOp one_minus_tc_sq = mlir::stablehlo::Subtract(one, tc_sq);
  mlir::MlirOp dh_o = mlir::stablehlo::Mul(dh_raw, o_g);
  mlir::MlirOp dc_contrib = mlir::stablehlo::Mul(dh_o, one_minus_tc_sq);
  mlir::MlirOp dc = mlir::stablehlo::Add(dc_next, dc_contrib);

  mlir::MlirOp one_minus_i = mlir::stablehlo::Subtract(one, i_g);
  mlir::MlirOp di_act = mlir::stablehlo::Mul(i_g, one_minus_i);
  mlir::MlirOp dc_g = mlir::stablehlo::Mul(dc, g_g);
  mlir::MlirOp di = mlir::stablehlo::Mul(dc_g, di_act);

  mlir::MlirOp one_minus_f = mlir::stablehlo::Subtract(one, f_g);
  mlir::MlirOp df_act = mlir::stablehlo::Mul(f_g, one_minus_f);
  mlir::MlirOp dc_cprev = mlir::stablehlo::Mul(dc, c_prev);
  mlir::MlirOp df = mlir::stablehlo::Mul(dc_cprev, df_act);

  mlir::MlirOp g_sq = mlir::stablehlo::Mul(g_g, g_g);
  mlir::MlirOp dg_act = mlir::stablehlo::Subtract(one, g_sq);
  mlir::MlirOp dc_i = mlir::stablehlo::Mul(dc, i_g);
  mlir::MlirOp dg_c = mlir::stablehlo::Mul(dc_i, dg_act);

  mlir::MlirOp one_minus_o = mlir::stablehlo::Subtract(one, o_g);
  mlir::MlirOp do_act = mlir::stablehlo::Mul(o_g, one_minus_o);
  mlir::MlirOp dh_tc = mlir::stablehlo::Mul(dh_raw, tc);
  mlir::MlirOp do_g = mlir::stablehlo::Mul(dh_tc, do_act);

  mlir::MlirOp d_gates =
      mlir::stablehlo::Concatenate(builder, {di, df, dg_c, do_g}, 1);
  mlir::MlirOp dg_upd =
      mlir::stablehlo::Reshape(d_gates, {1, batch, 4 * hidden});
  mlir::MlirOp dg_seq_new =
      mlir::stablehlo::DynamicUpdateSlice(dg_seq, dg_upd, {t, z0, z0});
  mlir::MlirOp dh_rec_new =
      DotGeneralAcc(d_gates, w_hh, {1}, {0}, acc_dtype, precision);
  mlir::MlirOp dc_next_new = mlir::stablehlo::Mul(dc, f_g);
  mlir::MlirOp next_u = mlir::stablehlo::Add(u, one_i32);

  llvm::SmallVector<mlir::Value, 5> body_results = {
      next_u.getValue(), dh_rec_new.getValue(), dc_next_new.getValue(),
      dg_seq_new.getValue()};
  if (is_projected) {
    mlir::MlirOp dh_tot_seq(builder, body_block->getArgument(4));
    mlir::MlirOp dh_tot_upd =
        mlir::stablehlo::Reshape(dh_total, {1, batch, out_h});
    mlir::MlirOp dh_tot_new = mlir::stablehlo::DynamicUpdateSlice(
        dh_tot_seq, dh_tot_upd, {t, z0, z0});
    body_results.push_back(dh_tot_new.getValue());
  }
  mlir::stablehlo::ReturnOp::create(op_builder, loc, body_results);
  op_builder.setInsertionPointAfter(while_op);

  mlir::MlirOp dg_eff(builder, while_op.getResult(3));
  mlir::MlirOp grad_x =
      DotGeneralAcc(dg_eff, w_ih, {2}, {0}, acc_dtype, precision);
  const bool input_is_batch_first =
      (input_layout == LstmSequenceLayout::kBatchFirst);
  if (input_is_batch_first) {
    grad_x = mlir::stablehlo::Transpose(grad_x, {1, 0, 2});
  }
  const std::array<int64_t, 2> x_contract_dims =
      input_is_batch_first ? std::array<int64_t, 2>{1, 0}
                           : std::array<int64_t, 2>{0, 1};
  mlir::MlirOp grad_w_ih = DotGeneralAcc(dg_eff, x_in, {0, 1}, x_contract_dims,
                                         acc_dtype, precision);

  mlir::MlirOp dg_0 = mlir::stablehlo::Reshape(
      mlir::stablehlo::Slice(dg_eff, {0, 0, 0}, {1, batch, 4 * hidden},
                             {1, 1, 1}),
      {batch, 4 * hidden});
  mlir::MlirOp grad_w_hh =
      DotGeneralAcc(dg_0, h0, {0}, {0}, acc_dtype, precision);
  if (seq_len > 1) {
    mlir::MlirOp dg_rest = mlir::stablehlo::Slice(
        dg_eff, {1, 0, 0}, {seq_len, batch, 4 * hidden}, {1, 1, 1});
    mlir::MlirOp hs_prev = mlir::stablehlo::Slice(
        hs, {0, 0, 0}, {seq_len - 1, batch, out_h}, {1, 1, 1});
    mlir::MlirOp dw_hh_rest =
        DotGeneralAcc(dg_rest, hs_prev, {0, 1}, {0, 1}, acc_dtype, precision);
    grad_w_hh = mlir::stablehlo::Add(grad_w_hh, dw_hh_rest);
  }

  std::optional<mlir::MlirOp> grad_bias;
  if (bias_mode == LstmBiasMode::kHasBias) {
    TT_ASSIGN_OR_RETURN(grad_bias, BuildSumShlo(dg_eff, {0, 1}));
  }

  std::optional<mlir::MlirOp> grad_w_hr;
  if (is_projected) {
    mlir::MlirOp dh_tot_seq(builder, while_op.getResult(4));
    mlir::MlirOp o_seq = mlir::stablehlo::Slice(
        gs, {0, 0, 3 * hidden}, {seq_len, batch, 4 * hidden}, {1, 1, 1});
    mlir::MlirOp tanh_cs = mlir::stablehlo::Tanh(cs);
    mlir::MlirOp h_raw_seq = mlir::stablehlo::Mul(o_seq, tanh_cs);
    grad_w_hr = DotGeneralAcc(dh_tot_seq, h_raw_seq, {0, 1}, {0, 1}, acc_dtype,
                              precision);
  }

  return MosaicLstmLayerBackwardResult{
      .grad_x = grad_x,
      .grad_h0 = mlir::MlirOp(builder, while_op.getResult(1)),
      .grad_c0 = mlir::MlirOp(builder, while_op.getResult(2)),
      .grad_w_ih = grad_w_ih,
      .grad_w_hh = grad_w_hh,
      .grad_bias = grad_bias,
      .grad_w_hr = grad_w_hr,
  };
}

// =============================================================================
// Unified Multi-Layer Forward & Backward Graph Builders
// =============================================================================

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildLstmForwardGraph(
    mlir::MlirBuilder& builder, const absl::Span<mlir::MlirOp> mlir_inputs,
    const bool use_mosaic, const bool has_biases, const int64_t num_layers,
    const double dropout, const bool has_dropout, const bool bidirectional,
    const bool batch_first, const int64_t seq_len, const int64_t batch,
    const int64_t hidden, const int64_t out_h,
    const mlir::ElementType out_dtype, const mlir::ElementType acc_dtype,
    const mlir::stablehlo::Precision precision, const LstmCacheMode cache_mode,
    const int64_t vmem_limit_bytes) {
  const bool is_projected = (out_h != hidden);
  const int64_t num_directions = bidirectional ? 2 : 1;
  const size_t params_per_direction =
      has_biases ? (is_projected ? 5 : 4) : (is_projected ? 3 : 2);
  const size_t num_params =
      static_cast<size_t>(num_layers * num_directions) * params_per_direction;
  const bool save_for_bwd = (cache_mode == LstmCacheMode::kSaveForBackward);
  mlir::MlirOp current_input = mlir_inputs[0];
  mlir::MlirOp h_0_op = mlir_inputs[1];
  mlir::MlirOp c_0_op = mlir_inputs[2];
  const absl::Span<mlir::MlirOp> params_op = mlir_inputs.subspan(3, num_params);

  std::optional<mlir::MlirOp> rand_op;
  if (has_dropout) {
    mlir::MlirOp rng_input_state = mlir_inputs.back();
    const Dimensions rand_shape = {num_layers - 1, seq_len, batch,
                                   num_directions * out_h};
    TT_ASSIGN_OR_RETURN(rand_op, BuildUniformShlo(rng_input_state, 0.0, 1.0,
                                                  rand_shape, out_dtype));
  }

  std::vector<mlir::MlirOp> all_final_h;
  std::vector<mlir::MlirOp> all_final_c;
  all_final_h.reserve(num_layers * num_directions);
  all_final_c.reserve(num_layers * num_directions);
  mlir::SmallVector<mlir::MlirOp> cached_acts;

  for (int64_t l = 0; l < num_layers; ++l) {
    const bool input_is_batch_first = (l == 0) && batch_first;
    const LstmSequenceLayout input_layout =
        input_is_batch_first ? LstmSequenceLayout::kBatchFirst
                             : LstmSequenceLayout::kTimeMajor;
    if (save_for_bwd && l > 0) {
      cached_acts.push_back(current_input);
    }

    mlir::SmallVector<mlir::MlirOp, 2> dir_outs;
    for (int64_t d = 0; d < num_directions; ++d) {
      const int64_t dir_idx = l * num_directions + d;
      const size_t p_idx = static_cast<size_t>(dir_idx) * params_per_direction;
      mlir::MlirOp dir_in = current_input;
      if (d == 1) {
        dir_in = mlir::stablehlo::Reverse(
            dir_in, {/*dimensions=*/input_is_batch_first ? 1 : 0});
      }
      const std::optional<mlir::MlirOp> b_ih =
          has_biases ? std::make_optional(params_op[p_idx + 2]) : std::nullopt;
      const std::optional<mlir::MlirOp> b_hh =
          has_biases ? std::make_optional(params_op[p_idx + 3]) : std::nullopt;
      const std::optional<mlir::MlirOp> w_hr =
          is_projected
              ? std::make_optional(params_op[p_idx + (has_biases ? 4 : 2)])
              : std::nullopt;
      mlir::MlirOp h0_d = ExtractLayer2D(h_0_op, dir_idx, batch, out_h);
      mlir::MlirOp c0_d = ExtractLayer2D(c_0_op, dir_idx, batch, hidden);

      MosaicLstmLayerForwardResult res;
      if (use_mosaic) {
        TT_ASSIGN_OR_RETURN(
            res,
            BuildMosaicLstmLayerForward(
                builder, dir_in, h0_d, c0_d, params_op[p_idx],
                params_op[p_idx + 1], b_ih, b_hh, w_hr, seq_len, batch, hidden,
                out_h, input_layout, precision, cache_mode, vmem_limit_bytes));
      } else {
        res = BuildShloLstmLayerForward(
            builder, dir_in, h0_d, c0_d, params_op[p_idx], params_op[p_idx + 1],
            b_ih, b_hh, w_hr, seq_len, batch, hidden, out_h, input_layout,
            acc_dtype, precision, cache_mode);
      }

      all_final_h.push_back(mlir::stablehlo::Reshape(
          mlir::stablehlo::ConvertElementType(res.final_h, out_dtype),
          {1, batch, out_h}));
      all_final_c.push_back(mlir::stablehlo::Reshape(
          mlir::stablehlo::ConvertElementType(res.final_c, out_dtype),
          {1, batch, hidden}));
      if (save_for_bwd) {
        cached_acts.append({res.hs_pad, res.cs_pad, res.gs_pad});
      }
      mlir::MlirOp dir_out = res.output_seq;
      if (d == 1) {
        dir_out = mlir::stablehlo::Reverse(dir_out, {/*dimensions=*/0});
      }
      dir_outs.push_back(dir_out);
    }

    current_input = mlir::stablehlo::ConvertElementType(
        ConcatDim(builder, dir_outs, /*dim=*/2), out_dtype);
    if (rand_op.has_value() && l < num_layers - 1) {
      const int64_t layer_out_dim = num_directions * out_h;
      mlir::MlirOp rand_l = mlir::stablehlo::Reshape(
          mlir::stablehlo::Slice(*rand_op, {l, 0, 0, 0},
                                 {l + 1, seq_len, batch, layer_out_dim},
                                 {1, 1, 1, 1}),
          {seq_len, batch, layer_out_dim});
      current_input = ApplyInterLayerDropout(current_input, rand_l, dropout);
    }
  }

  mlir::MlirOp final_output =
      batch_first ? mlir::stablehlo::Transpose(current_input, {1, 0, 2})
                  : current_input;
  mlir::SmallVector<mlir::MlirOp> results = {
      final_output, ConcatDim(builder, all_final_h, /*dim=*/0),
      ConcatDim(builder, all_final_c, /*dim=*/0)};
  results.append(cached_acts.begin(), cached_acts.end());
  return results;
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildLstmBackwardGraph(
    mlir::MlirBuilder& builder, const absl::Span<mlir::MlirOp> mlir_inputs,
    const absl::Span<const mlir::ElementType> out_dtypes, const bool use_mosaic,
    const bool has_biases, const int64_t num_layers, const double dropout,
    const bool has_dropout, const bool bidirectional, const bool batch_first,
    const int64_t seq_len, const int64_t batch, const int64_t hidden,
    const int64_t out_h, const mlir::ElementType out_dtype,
    const mlir::ElementType acc_dtype,
    const mlir::stablehlo::Precision precision,
    const int64_t vmem_limit_bytes) {
  const bool is_projected = (out_h != hidden);
  const int64_t num_directions = bidirectional ? 2 : 1;
  const size_t params_per_direction =
      has_biases ? (is_projected ? 5 : 4) : (is_projected ? 3 : 2);
  const size_t num_params = out_dtypes.size() - 3;
  const LstmBiasMode bias_mode =
      has_biases ? LstmBiasMode::kHasBias : LstmBiasMode::kNoBias;

  mlir::MlirOp grad_output_op = mlir_inputs[0];
  mlir::MlirOp grad_hy_op = mlir_inputs[1];
  mlir::MlirOp grad_cy_op = mlir_inputs[2];
  mlir::MlirOp input_op = mlir_inputs[3];
  mlir::MlirOp h_0_op = mlir_inputs[4];
  mlir::MlirOp c_0_op = mlir_inputs[5];
  const absl::Span<mlir::MlirOp> params_op = mlir_inputs.subspan(6, num_params);
  const absl::Span<mlir::MlirOp> cached_acts_op =
      mlir_inputs.subspan(6 + num_params);

  std::vector<mlir::MlirOp> layer_inputs(num_layers);
  std::vector<std::array<mlir::MlirOp, 3>> saved(num_layers * num_directions);
  size_t act_idx = 0;
  for (int64_t l = 0; l < num_layers; ++l) {
    layer_inputs[l] = (l == 0) ? input_op : cached_acts_op[act_idx++];
    for (int64_t d = 0; d < num_directions; ++d) {
      saved[l * num_directions + d] = {cached_acts_op[act_idx],
                                       cached_acts_op[act_idx + 1],
                                       cached_acts_op[act_idx + 2]};
      act_idx += 3;
    }
  }

  std::vector<mlir::MlirOp> dropout_masks(num_layers > 1 ? num_layers - 1 : 0);
  if (has_dropout) {
    mlir::MlirOp rng_input_state = cached_acts_op.back();
    const int64_t layer_out_dim = num_directions * out_h;
    const Dimensions rand_shape = {num_layers - 1, seq_len, batch,
                                   layer_out_dim};
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp rand_op,
        BuildUniformShlo(rng_input_state, 0.0, 1.0, rand_shape, out_dtype));
    for (int64_t l = 0; l < num_layers - 1; ++l) {
      mlir::MlirOp rand_l = mlir::stablehlo::Reshape(
          mlir::stablehlo::Slice(rand_op, {l, 0, 0, 0},
                                 {l + 1, seq_len, batch, layer_out_dim},
                                 {1, 1, 1, 1}),
          {seq_len, batch, layer_out_dim});
      mlir::MlirOp p_const = MakeConstantLike(rand_l, dropout);
      dropout_masks[l] = mlir::stablehlo::Compare(
          rand_l, p_const, mlir::stablehlo::ComparisonDirection::GE);
    }
  }

  mlir::MlirOp grad_x_curr =
      mlir::stablehlo::ConvertElementType(grad_output_op, acc_dtype);
  if (batch_first) {
    grad_x_curr = mlir::stablehlo::Transpose(grad_x_curr, {1, 0, 2});
  }
  mlir::MlirOp grad_hy_acc =
      mlir::stablehlo::ConvertElementType(grad_hy_op, acc_dtype);
  mlir::MlirOp grad_cy_acc =
      mlir::stablehlo::ConvertElementType(grad_cy_op, acc_dtype);

  std::vector<mlir::MlirOp> all_grad_h0(num_layers * num_directions);
  std::vector<mlir::MlirOp> all_grad_c0(num_layers * num_directions);
  std::vector<mlir::MlirOp> grad_params_out(num_params);

  for (int64_t l = num_layers - 1; l >= 0; --l) {
    const bool input_is_batch_first = (l == 0) && batch_first;
    const LstmSequenceLayout input_layout =
        input_is_batch_first ? LstmSequenceLayout::kBatchFirst
                             : LstmSequenceLayout::kTimeMajor;
    mlir::MlirOp next_grad_x;
    for (int64_t d = 0; d < num_directions; ++d) {
      const int64_t dir_idx = l * num_directions + d;
      const size_t p_idx = static_cast<size_t>(dir_idx) * params_per_direction;
      mlir::MlirOp grad_y_dir =
          bidirectional ? mlir::stablehlo::Slice(
                              grad_x_curr, {0, 0, d * out_h},
                              {seq_len, batch, (d + 1) * out_h}, {1, 1, 1})
                        : grad_x_curr;
      mlir::MlirOp layer_in_dir = layer_inputs[l];
      if (d == 1) {
        grad_y_dir = mlir::stablehlo::Reverse(grad_y_dir, {/*dimensions=*/0});
        layer_in_dir = mlir::stablehlo::Reverse(
            layer_in_dir, {/*dimensions=*/input_is_batch_first ? 1 : 0});
      }
      const std::optional<mlir::MlirOp> w_hr =
          is_projected
              ? std::make_optional(params_op[p_idx + (has_biases ? 4 : 2)])
              : std::nullopt;
      const auto& [hs_saved, cs_saved, gs_saved] = saved[dir_idx];
      mlir::MlirOp h0_d = ExtractLayer2D(h_0_op, dir_idx, batch, out_h);
      mlir::MlirOp c0_d = ExtractLayer2D(c_0_op, dir_idx, batch, hidden);
      mlir::MlirOp grad_hy_d =
          ExtractLayer2D(grad_hy_acc, dir_idx, batch, out_h);
      mlir::MlirOp grad_cy_d =
          ExtractLayer2D(grad_cy_acc, dir_idx, batch, hidden);

      MosaicLstmLayerBackwardResult bwd;
      if (use_mosaic) {
        TT_ASSIGN_OR_RETURN(
            bwd,
            BuildMosaicLstmLayerBackward(
                builder, layer_in_dir, h0_d, c0_d, params_op[p_idx],
                params_op[p_idx + 1], w_hr, hs_saved, cs_saved, gs_saved,
                grad_y_dir, grad_hy_d, grad_cy_d, seq_len, batch, hidden, out_h,
                bias_mode, input_layout, precision, vmem_limit_bytes));
      } else {
        TT_ASSIGN_OR_RETURN(
            bwd, BuildShloLstmLayerBackward(
                     builder, layer_in_dir, h0_d, c0_d, params_op[p_idx],
                     params_op[p_idx + 1], w_hr, hs_saved, cs_saved, gs_saved,
                     grad_y_dir, grad_hy_d, grad_cy_d, seq_len, batch, hidden,
                     out_h, bias_mode, input_layout, acc_dtype, precision));
      }

      all_grad_h0[dir_idx] =
          mlir::stablehlo::Reshape(bwd.grad_h0, {1, batch, out_h});
      all_grad_c0[dir_idx] =
          mlir::stablehlo::Reshape(bwd.grad_c0, {1, batch, hidden});
      grad_params_out[p_idx] = bwd.grad_w_ih;
      grad_params_out[p_idx + 1] = bwd.grad_w_hh;
      if (has_biases && bwd.grad_bias.has_value()) {
        grad_params_out[p_idx + 2] = *bwd.grad_bias;
        grad_params_out[p_idx + 3] = *bwd.grad_bias;
      }
      if (is_projected && bwd.grad_w_hr.has_value()) {
        grad_params_out[p_idx + (has_biases ? 4 : 2)] = *bwd.grad_w_hr;
      }
      mlir::MlirOp gx = bwd.grad_x;
      if (d == 1) {
        gx = mlir::stablehlo::Reverse(
            gx, {/*dimensions=*/input_is_batch_first ? 1 : 0});
      }
      next_grad_x = (d == 0) ? gx : mlir::stablehlo::Add(next_grad_x, gx);
    }
    grad_x_curr = next_grad_x;
    if (has_dropout && l > 0) {
      grad_x_curr =
          ApplyDropoutBackward(grad_x_curr, dropout_masks[l - 1], dropout);
    }
  }

  mlir::SmallVector<mlir::MlirOp> results;
  results.reserve(3 + num_params);
  results.push_back(
      mlir::stablehlo::ConvertElementType(grad_x_curr, out_dtypes[0]));
  results.push_back(mlir::stablehlo::ConvertElementType(
      ConcatDim(builder, all_grad_h0, /*dim=*/0), out_dtypes[1]));
  results.push_back(mlir::stablehlo::ConvertElementType(
      ConcatDim(builder, all_grad_c0, /*dim=*/0), out_dtypes[2]));
  for (size_t i = 0; i < num_params; ++i) {
    results.push_back(mlir::stablehlo::ConvertElementType(grad_params_out[i],
                                                          out_dtypes[3 + i]));
  }
  return results;
}

// =============================================================================
// Dispatch Implementations (Forward, ForwardCached, Backward)
// =============================================================================

absl::StatusOr<DeviceBufferRefArray<3>> LstmInputImpl(
    const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first,
    OpParamCacheKeys param_keys,
    std::optional<at::Tensor> rng_state = std::nullopt) {
  TT_RETURN_IF_ERROR(ValidateLstmInputs(input, hx, params, has_biases,
                                        num_layers, dropout, train,
                                        bidirectional, batch_first));
  const auto current_precision = GetAndAddPrecisionTo(param_keys);
  const bool has_dropout = (dropout > 0.0 && train && num_layers > 1);
  const int64_t batch = batch_first ? input.size(0) : input.size(1);
  const int64_t seq_len = batch_first ? input.size(1) : input.size(0);
  const int64_t out_h = hx[0].size(2);
  const int64_t hidden = hx[1].size(2);
  const int64_t num_directions = bidirectional ? 2 : 1;

  std::vector<at::Tensor> inputs;
  inputs.reserve(3 + params.size() + (has_dropout ? 1 : 0));
  inputs.push_back(input);
  inputs.push_back(hx[0]);
  inputs.push_back(hx[1]);
  for (const at::Tensor& p : params) {
    inputs.push_back(p);
  }
  if (has_dropout && rng_state.has_value()) {
    inputs.push_back(*rng_state);
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType out_dtype,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  TT_ASSIGN_OR_RETURN(
      const mlir::ElementType acc_dtype,
      ConvertTo<mlir::ElementType>(ToAccumulateType(input.scalar_type())));

  const std::array<int64_t, 3> out_dims_arr =
      batch_first
          ? std::array<int64_t, 3>{batch, seq_len, num_directions * out_h}
          : std::array<int64_t, 3>{seq_len, batch, num_directions * out_h};
  const std::array<int64_t, 3> h_dims_arr = {num_layers * num_directions, batch,
                                             out_h};
  const std::array<int64_t, 3> c_dims_arr = {num_layers * num_directions, batch,
                                             hidden};
  const std::array<mlir::ElementType, 3> out_dtypes = {out_dtype, out_dtype,
                                                       out_dtype};
  const std::array<absl::Span<const int64_t>, 3> out_dims_list = {
      out_dims_arr, h_dims_arr, c_dims_arr};

  const bool use_mosaic =
      ShouldUseMosaicLstm(seq_len, batch, hidden, out_h, input.scalar_type());
  TT_RETURN_IF_ERROR(param_keys.SetParam("lstm_mosaic", use_mosaic));
  const int64_t vmem_limit_bytes =
      use_mosaic ? GetDeviceVmemCapacityBytes() / 2 : 0;
  if (use_mosaic) {
    TT_RETURN_IF_ERROR(
        param_keys.SetParam("lstm_mosaic_vmem_limit", vmem_limit_bytes));
  }

  auto op_builder = [use_mosaic, has_biases, num_layers, dropout, has_dropout,
                     bidirectional, batch_first, seq_len, batch, hidden, out_h,
                     out_dtype, acc_dtype, current_precision, vmem_limit_bytes](
                        const absl::Span<mlir::MlirOp> builder_inputs,
                        mlir::MlirBuilder& builder)
      -> absl::StatusOr<std::array<mlir::MlirOp, 3>> {
    TT_ASSIGN_OR_RETURN(
        mlir::SmallVector<mlir::MlirOp> res,
        BuildLstmForwardGraph(builder, builder_inputs, use_mosaic, has_biases,
                              num_layers, dropout, has_dropout, bidirectional,
                              batch_first, seq_len, batch, hidden, out_h,
                              out_dtype, acc_dtype, current_precision,
                              LstmCacheMode::kInference, vmem_limit_bytes));
    return std::array<mlir::MlirOp, 3>{res[0], res[1], res[2]};
  };
  return DispatchOp<kDynamicSize, 3>(
      std::move(op_builder), inputs,
      {.out_dtypes = out_dtypes,
       .out_dims_list = out_dims_list,
       .op_param_cache_keys = std::move(param_keys)});
}

absl::StatusOr<std::vector<DeviceBufferRef>> LstmInputForwardCachedImpl(
    const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first,
    OpParamCacheKeys param_keys,
    std::optional<at::Tensor> rng_state = std::nullopt) {
  TT_RETURN_IF_ERROR(ValidateLstmInputs(input, hx, params, has_biases,
                                        num_layers, dropout, train,
                                        bidirectional, batch_first));
  const auto current_precision = GetAndAddPrecisionTo(param_keys);
  const int64_t batch = batch_first ? input.size(0) : input.size(1);
  const int64_t seq_len = batch_first ? input.size(1) : input.size(0);
  const int64_t out_h = hx[0].size(2);
  const int64_t hidden = hx[1].size(2);
  const int64_t num_directions = bidirectional ? 2 : 1;
  const bool has_dropout = (dropout > 0.0 && train && num_layers > 1);

  std::vector<at::Tensor> inputs;
  inputs.reserve(3 + params.size() + (has_dropout ? 1 : 0));
  inputs.push_back(input);
  inputs.push_back(hx[0]);
  inputs.push_back(hx[1]);
  for (const at::Tensor& param : params) {
    inputs.push_back(param);
  }
  if (has_dropout && rng_state.has_value()) {
    inputs.push_back(*rng_state);
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType out_dtype,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  TT_ASSIGN_OR_RETURN(
      const mlir::ElementType acc_dtype,
      ConvertTo<mlir::ElementType>(ToAccumulateType(input.scalar_type())));

  const Dimensions output_shape =
      batch_first ? Dimensions{batch, seq_len, out_h * num_directions}
                  : Dimensions{seq_len, batch, out_h * num_directions};
  const Dimensions hy_shape = {num_layers * num_directions, batch, out_h};
  const Dimensions cy_shape = {num_layers * num_directions, batch, hidden};

  std::vector<mlir::ElementType> out_dtypes = {out_dtype, out_dtype, out_dtype};
  std::vector<Dimensions> out_dims_list = {output_shape, hy_shape, cy_shape};

  const bool use_mosaic =
      ShouldUseMosaicLstm(seq_len, batch, hidden, out_h, input.scalar_type());
  TT_RETURN_IF_ERROR(param_keys.SetParam("lstm_mosaic", use_mosaic));
  const int64_t vmem_limit_bytes =
      use_mosaic ? GetDeviceVmemCapacityBytes() / 2 : 0;
  if (use_mosaic) {
    TT_RETURN_IF_ERROR(
        param_keys.SetParam("lstm_mosaic_vmem_limit", vmem_limit_bytes));
  }

  const int64_t cache_b = use_mosaic ? RoundUpLstmBatch(batch) : batch;
  const int64_t cache_h = use_mosaic ? RoundUpLstmHidden(hidden) : hidden;
  const int64_t cache_o = use_mosaic ? RoundUpLstmHidden(out_h) : out_h;
  const mlir::ElementType cache_dtype =
      use_mosaic ? mlir::ElementType::F32 : acc_dtype;
  const Dimensions hs_shape = {seq_len, cache_b, cache_o};
  const Dimensions cs_shape = {seq_len, cache_b, cache_h};
  const Dimensions gs_shape = {seq_len, cache_b, 4 * cache_h};
  for (int64_t l = 0; l < num_layers; ++l) {
    if (l > 0) {
      out_dtypes.push_back(out_dtype);
      out_dims_list.push_back(
          Dimensions{seq_len, batch, out_h * num_directions});
    }
    for (int64_t d = 0; d < num_directions; ++d) {
      out_dtypes.push_back(cache_dtype);
      out_dims_list.push_back(hs_shape);
      out_dtypes.push_back(cache_dtype);
      out_dims_list.push_back(cs_shape);
      out_dtypes.push_back(cache_dtype);
      out_dims_list.push_back(gs_shape);
    }
  }

  auto op_builder = [use_mosaic, has_biases, num_layers, dropout, has_dropout,
                     bidirectional, batch_first, seq_len, batch, hidden, out_h,
                     out_dtype, acc_dtype, current_precision, vmem_limit_bytes](
                        const absl::Span<mlir::MlirOp> mlir_inputs,
                        mlir::MlirBuilder& builder)
      -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
    return BuildLstmForwardGraph(
        builder, mlir_inputs, use_mosaic, has_biases, num_layers, dropout,
        has_dropout, bidirectional, batch_first, seq_len, batch, hidden, out_h,
        out_dtype, acc_dtype, current_precision,
        LstmCacheMode::kSaveForBackward, vmem_limit_bytes);
  };
  std::vector<absl::Span<const int64_t>> out_dims_spans;
  out_dims_spans.reserve(out_dims_list.size());
  for (const Dimensions& d : out_dims_list) {
    out_dims_spans.push_back(d);
  }
  return DispatchOp<kDynamicSize, kDynamicSize>(
      std::move(op_builder), inputs,
      {.out_dtypes = out_dtypes,
       .out_dims_list = out_dims_spans,
       .op_param_cache_keys = std::move(param_keys)});
}

absl::StatusOr<std::vector<DeviceBufferRef>> LstmInputBackwardImpl(
    const at::Tensor& grad_output, const at::Tensor& grad_hy,
    const at::Tensor& grad_cy, const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const at::TensorList cached_activations,
    const bool has_biases, const int64_t num_layers, const double dropout,
    const bool train, const bool bidirectional, const bool batch_first,
    OpParamCacheKeys param_keys) {
  TT_RETURN_IF_ERROR(ValidateLstmInputs(input, hx, params, has_biases,
                                        num_layers, dropout, train,
                                        bidirectional, batch_first));
  const auto current_precision = GetAndAddPrecisionTo(param_keys);

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=enforced by PyTorch autograd engine
      grad_hy.sizes() == hx[0].sizes(), error::kInvalidArgument)
      << "grad_hy sizes (" << ToString(grad_hy.sizes())
      << ") must match h_0 sizes (" << ToString(hx[0].sizes()) << ")";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=enforced by PyTorch autograd engine
      grad_cy.sizes() == hx[1].sizes(), error::kInvalidArgument)
      << "grad_cy sizes (" << ToString(grad_cy.sizes())
      << ") must match c_0 sizes (" << ToString(hx[1].sizes()) << ")";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=enforced by autograd forward state
      !cached_activations.empty(), error::kInvalidArgument)
      << "lstm backward requires cached forward activations";

  const bool has_dropout = (dropout > 0.0 && train && num_layers > 1);
  const int64_t batch = batch_first ? input.size(0) : input.size(1);
  const int64_t seq_len = batch_first ? input.size(1) : input.size(0);
  const int64_t out_h = hx[0].size(2);
  const int64_t hidden = hx[1].size(2);

  std::vector<at::Tensor> input_tensors;
  input_tensors.reserve(6 + params.size() + cached_activations.size());
  input_tensors.push_back(grad_output);
  input_tensors.push_back(grad_hy);
  input_tensors.push_back(grad_cy);
  input_tensors.push_back(input);
  input_tensors.push_back(hx[0]);
  input_tensors.push_back(hx[1]);
  for (const at::Tensor& param : params) {
    input_tensors.push_back(param);
  }
  for (const at::Tensor& act : cached_activations) {
    input_tensors.push_back(act);
  }

  const size_t total_outputs = 3 + params.size();
  std::vector<mlir::ElementType> out_dtypes;
  out_dtypes.reserve(total_outputs);
  std::vector<absl::Span<const int64_t>> out_dims_spans;
  out_dims_spans.reserve(total_outputs);

  TT_ASSIGN_OR_RETURN(const mlir::ElementType out_dtype,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  TT_ASSIGN_OR_RETURN(
      const mlir::ElementType acc_dtype,
      ConvertTo<mlir::ElementType>(ToAccumulateType(input.scalar_type())));
  out_dtypes.push_back(out_dtype);
  out_dims_spans.push_back(input.sizes());

  TT_ASSIGN_OR_RETURN(const mlir::ElementType h_dtype,
                      ConvertTo<mlir::ElementType>(hx[0].scalar_type()));
  out_dtypes.push_back(h_dtype);
  out_dims_spans.push_back(hx[0].sizes());

  TT_ASSIGN_OR_RETURN(const mlir::ElementType c_dtype,
                      ConvertTo<mlir::ElementType>(hx[1].scalar_type()));
  out_dtypes.push_back(c_dtype);
  out_dims_spans.push_back(hx[1].sizes());

  for (const at::Tensor& param : params) {
    TT_ASSIGN_OR_RETURN(const mlir::ElementType p_dtype,
                        ConvertTo<mlir::ElementType>(param.scalar_type()));
    out_dtypes.push_back(p_dtype);
    out_dims_spans.push_back(param.sizes());
  }

  const bool use_mosaic =
      ShouldUseMosaicLstm(seq_len, batch, hidden, out_h, input.scalar_type());
  TT_RETURN_IF_ERROR(param_keys.SetParam("lstm_mosaic", use_mosaic));
  const int64_t vmem_limit_bytes =
      use_mosaic ? GetDeviceVmemCapacityBytes() / 2 : 0;
  if (use_mosaic) {
    TT_RETURN_IF_ERROR(
        param_keys.SetParam("lstm_mosaic_vmem_limit", vmem_limit_bytes));
  }

  auto op_builder = [out_dtypes, use_mosaic, has_biases, num_layers, dropout,
                     has_dropout, bidirectional, batch_first, seq_len, batch,
                     hidden, out_h, out_dtype, acc_dtype, current_precision,
                     vmem_limit_bytes](
                        const absl::Span<mlir::MlirOp> mlir_inputs,
                        mlir::MlirBuilder& builder)
      -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
    return BuildLstmBackwardGraph(builder, mlir_inputs, out_dtypes, use_mosaic,
                                  has_biases, num_layers, dropout, has_dropout,
                                  bidirectional, batch_first, seq_len, batch,
                                  hidden, out_h, out_dtype, acc_dtype,
                                  current_precision, vmem_limit_bytes);
  };
  return DispatchOp<kDynamicSize, kDynamicSize>(
      std::move(op_builder), input_tensors,
      {.out_dtypes = out_dtypes,
       .out_dims_list = out_dims_spans,
       .op_param_cache_keys = std::move(param_keys)});
}

// =============================================================================
// TT_KERNEL Entry Points & Autograd Bridge
// =============================================================================

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenLstmInputForward(
    const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first) {
  const bool has_dropout = (dropout > 0.0 && train && num_layers > 1);
  if (has_dropout) {
    const int64_t batch = batch_first ? input.size(0) : input.size(1);
    const int64_t seq_len = batch_first ? input.size(1) : input.size(0);
    const int64_t out_h = hx[0].size(2);
    const int64_t num_directions = bidirectional ? 2 : 1;
    const int64_t num_elements =
        (num_layers - 1) * seq_len * batch * (num_directions * out_h);
    TT_ASSIGN_OR_THROW(const mlir::ElementType in_dtype,
                       ConvertTo<mlir::ElementType>(input.scalar_type()));
    const int64_t bit_width = TorchEquivalentBitwidth(in_dtype);
    TT_KERNEL(OpName::kLstmInput, param_keys,
              (input, hx, params, has_biases, num_layers, dropout, train,
               bidirectional, batch_first),
              {
                TT_ASSIGN_OR_THROW(
                    const std::vector<DeviceBufferRef> result_buffers,
                    DispatchRngOpGeneral(
                        /*generator=*/std::nullopt,
                        [&]  // REF_CAPTURE_OK=called synchronously
                        (at::Tensor rng_state)
                            -> absl::StatusOr<std::vector<DeviceBufferRef>> {
                          TT_ASSIGN_OR_RETURN(
                              DeviceBufferRefArray<3> bufs,
                              LstmInputImpl(input, hx, params, has_biases,
                                            num_layers, dropout, train,
                                            bidirectional, batch_first,
                                            std::move(param_keys), rng_state));
                          return std::vector<DeviceBufferRef>(bufs.begin(),
                                                              bufs.end());
                        },
                        RngUsage{num_elements, bit_width}));
                return {MakeTensor(result_buffers[0]),
                        MakeTensor(result_buffers[1]),
                        MakeTensor(result_buffers[2])};
              });
  } else {
    TT_KERNEL(
        OpName::kLstmInput, param_keys,
        (input, hx, params, has_biases, num_layers, dropout, train,
         bidirectional, batch_first),
        {
          TT_ASSIGN_OR_THROW(
              const DeviceBufferRefArray<3> result_buffers,
              LstmInputImpl(input, hx, params, has_biases, num_layers, dropout,
                            train, bidirectional, batch_first,
                            std::move(param_keys), /*rng_state=*/std::nullopt));
          return {MakeTensor(result_buffers[0]), MakeTensor(result_buffers[1]),
                  MakeTensor(result_buffers[2])};
        });
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, std::vector<at::Tensor>>
AtenLstmInputForwardCached(const at::Tensor& input, const at::TensorList hx,
                           const at::TensorList params, const bool has_biases,
                           const int64_t num_layers, const double dropout,
                           const bool train, const bool bidirectional,
                           const bool batch_first) {
  const bool has_dropout = (dropout > 0.0 && train && num_layers > 1);
  if (has_dropout) {
    const int64_t batch = batch_first ? input.size(0) : input.size(1);
    const int64_t seq_len = batch_first ? input.size(1) : input.size(0);
    const int64_t out_h = hx[0].size(2);
    const int64_t num_directions = bidirectional ? 2 : 1;
    const int64_t num_elements =
        (num_layers - 1) * seq_len * batch * (num_directions * out_h);
    TT_ASSIGN_OR_THROW(const mlir::ElementType in_dtype,
                       ConvertTo<mlir::ElementType>(input.scalar_type()));
    const int64_t bit_width = TorchEquivalentBitwidth(in_dtype);
    TT_KERNEL(OpName::kLstmInputForwardCached, param_keys,
              (input, hx, params, has_biases, num_layers, dropout, train,
               bidirectional, batch_first),
              {
                std::optional<at::Tensor> saved_rng_state;
                TT_ASSIGN_OR_THROW(
                    const std::vector<DeviceBufferRef> result_buffers,
                    DispatchRngOpGeneral(
                        /*generator=*/std::nullopt,
                        [&]  // REF_CAPTURE_OK=called synchronously
                        (at::Tensor rng_state)
                            -> absl::StatusOr<std::vector<DeviceBufferRef>> {
                          TT_ASSIGN_OR_RETURN(
                              saved_rng_state,
                              SnapshotRngStateForBackward(rng_state));
                          return LstmInputForwardCachedImpl(
                              input, hx, params, has_biases, num_layers,
                              dropout, train, bidirectional, batch_first,
                              std::move(param_keys), rng_state);
                        },
                        RngUsage{num_elements, bit_width}));
                at::Tensor output = MakeTensor(result_buffers[0]);
                at::Tensor hy = MakeTensor(result_buffers[1]);
                at::Tensor cy = MakeTensor(result_buffers[2]);
                std::vector<at::Tensor> cached_acts;
                cached_acts.reserve(result_buffers.size() - 3 + 1);
                for (size_t i = 3; i < result_buffers.size(); ++i) {
                  cached_acts.push_back(MakeTensor(result_buffers[i]));
                }
                if (saved_rng_state.has_value()) {
                  cached_acts.push_back(std::move(*saved_rng_state));
                }
                return {std::move(output), std::move(hy), std::move(cy),
                        std::move(cached_acts)};
              });
  } else {
    TT_KERNEL(OpName::kLstmInputForwardCached, param_keys,
              (input, hx, params, has_biases, num_layers, dropout, train,
               bidirectional, batch_first),
              {
                TT_ASSIGN_OR_THROW(
                    const std::vector<DeviceBufferRef> result_buffers,
                    LstmInputForwardCachedImpl(input, hx, params, has_biases,
                                               num_layers, dropout, train,
                                               bidirectional, batch_first,
                                               std::move(param_keys),
                                               /*rng_state=*/std::nullopt));
                at::Tensor output = MakeTensor(result_buffers[0]);
                at::Tensor hy = MakeTensor(result_buffers[1]);
                at::Tensor cy = MakeTensor(result_buffers[2]);
                std::vector<at::Tensor> cached_acts;
                cached_acts.reserve(result_buffers.size() - 3);
                for (size_t i = 3; i < result_buffers.size(); ++i) {
                  cached_acts.push_back(MakeTensor(result_buffers[i]));
                }
                return {std::move(output), std::move(hy), std::move(cy),
                        std::move(cached_acts)};
              });
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, std::vector<at::Tensor>>
AtenLstmInputBackward(const at::Tensor& grad_output, const at::Tensor& grad_hy,
                      const at::Tensor& grad_cy, const at::Tensor& input,
                      const at::TensorList hx, const at::TensorList params,
                      const bool has_biases, const int64_t num_layers,
                      const double dropout, const bool train,
                      const bool bidirectional, const bool batch_first,
                      const at::TensorList cached_activations) {
  TT_KERNEL(
      OpName::kLstmInputBackward, param_keys,
      (grad_output, grad_hy, grad_cy, input, hx, params, has_biases, num_layers,
       dropout, train, bidirectional, batch_first, cached_activations),
      {
        TT_ASSIGN_OR_THROW(
            const std::vector<DeviceBufferRef> result_buffers,
            LstmInputBackwardImpl(grad_output, grad_hy, grad_cy, input, hx,
                                  params, cached_activations, has_biases,
                                  num_layers, dropout, train, bidirectional,
                                  batch_first, std::move(param_keys)));
        at::Tensor grad_input = MakeTensor(result_buffers[0]);
        at::Tensor grad_h0 = MakeTensor(result_buffers[1]);
        at::Tensor grad_c0 = MakeTensor(result_buffers[2]);
        std::vector<at::Tensor> grad_params;
        grad_params.reserve(result_buffers.size() - 3);
        for (size_t i = 3; i < result_buffers.size(); ++i) {
          grad_params.push_back(MakeTensor(result_buffers[i]));
        }
        return {std::move(grad_input), std::move(grad_h0), std::move(grad_c0),
                std::move(grad_params)};
      });
}

// NOLINTBEGIN(misc-include-cleaner)
struct AtenLstmInputAutograd
    : public torch::autograd::Function<AtenLstmInputAutograd> {
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx, const at::Tensor& input,
      at::TensorList hx, at::TensorList params, bool has_biases,
      int64_t num_layers, double dropout, bool train, bool bidirectional,
      bool batch_first);

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs);
};

torch::autograd::variable_list AtenLstmInputAutograd::forward(
    torch::autograd::AutogradContext* ctx, const at::Tensor& input,
    const at::TensorList hx, const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first) {
  static const absl::NoDestructor op(
      at::Dispatcher::singleton()
          .findSchemaOrThrow("tpu::_lstm_input_forward_cached", "")
          .typed<std::vector<at::Tensor>(const at::Tensor&, at::TensorList,
                                         at::TensorList, bool, int64_t, double,
                                         bool, bool, bool)>());
  std::vector<at::Tensor> results;
  {
    at::AutoDispatchBelowADInplaceOrView guard;
    results = op->call(input, hx, params, has_biases, num_layers, dropout,
                       train, bidirectional, batch_first);
  }
  ABSL_CHECK_GE(  // CRASH_OK=internal custom op contract
      results.size(), size_t{3});

  std::vector<at::Tensor> to_save;
  to_save.reserve(3 + params.size() + (results.size() - 3));
  to_save.push_back(input);
  to_save.push_back(hx[0]);
  to_save.push_back(hx[1]);
  for (const at::Tensor& p : params) {
    to_save.push_back(p);
  }
  for (size_t i = 3; i < results.size(); ++i) {
    to_save.push_back(results[i]);
  }
  ctx->save_for_backward(to_save);

  ctx->saved_data["has_biases"] = has_biases;
  ctx->saved_data["num_layers"] = num_layers;
  ctx->saved_data["dropout"] = dropout;
  ctx->saved_data["train"] = train;
  ctx->saved_data["bidirectional"] = bidirectional;
  ctx->saved_data["batch_first"] = batch_first;
  ctx->saved_data["params_count"] = static_cast<int64_t>(params.size());

  return {std::move(results[0]), std::move(results[1]), std::move(results[2])};
}

torch::autograd::variable_list AtenLstmInputAutograd::backward(
    torch::autograd::AutogradContext* ctx,
    torch::autograd::variable_list grad_outputs) {
  const auto saved = ctx->get_saved_variables();
  const at::Tensor& input = saved[0];
  const at::Tensor& h_0 = saved[1];
  const at::Tensor& c_0 = saved[2];
  const int64_t params_count = ctx->saved_data["params_count"].toInt();
  std::vector<at::Tensor> params(saved.begin() + 3,
                                 saved.begin() + 3 + params_count);
  std::vector<at::Tensor> cached_acts(saved.begin() + 3 + params_count,
                                      saved.end());

  const bool has_biases = ctx->saved_data["has_biases"].toBool();
  const int64_t num_layers = ctx->saved_data["num_layers"].toInt();
  const double dropout = ctx->saved_data["dropout"].toDouble();
  const bool train = ctx->saved_data["train"].toBool();
  const bool bidirectional = ctx->saved_data["bidirectional"].toBool();
  const bool batch_first = ctx->saved_data["batch_first"].toBool();

  const c10::SymInt batch = batch_first ? input.sym_size(0) : input.sym_size(1);
  const c10::SymInt seq_len =
      batch_first ? input.sym_size(1) : input.sym_size(0);
  const c10::SymInt out_h = h_0.sym_size(2);
  const c10::SymInt hidden = c_0.sym_size(2);
  const int64_t num_directions = bidirectional ? 2 : 1;

  at::Tensor grad_output = grad_outputs[0];
  if (!grad_output.defined()) {
    const c10::SymDimVector out_shape =
        batch_first ? c10::SymDimVector{batch, seq_len, out_h * num_directions}
                    : c10::SymDimVector{seq_len, batch, out_h * num_directions};
    grad_output = at::zeros_symint(out_shape, input.options());
  }

  at::Tensor grad_hy = grad_outputs[1];
  if (!grad_hy.defined()) {
    grad_hy = at::zeros_symint({num_layers * num_directions, batch, out_h},
                               input.options());
  }

  at::Tensor grad_cy = grad_outputs[2];
  if (!grad_cy.defined()) {
    grad_cy = at::zeros_symint({num_layers * num_directions, batch, hidden},
                               input.options());
  }

  static const absl::NoDestructor op(
      at::Dispatcher::singleton()
          .findSchemaOrThrow("tpu::_lstm_input_backward", "")
          .typed<std::vector<at::Tensor>(
              const at::Tensor&, const at::Tensor&, const at::Tensor&,
              const at::Tensor&, at::TensorList, at::TensorList, bool, int64_t,
              double, bool, bool, bool, at::TensorList)>());
  std::vector<at::Tensor> grads;
  {
    at::AutoDispatchBelowADInplaceOrView guard;
    grads = op->call(grad_output, grad_hy, grad_cy, input, {h_0, c_0}, params,
                     has_biases, num_layers, dropout, train, bidirectional,
                     batch_first, cached_acts);
  }
  ABSL_CHECK_EQ(  // CRASH_OK=internal custom op contract
      grads.size(), static_cast<size_t>(3 + params_count));

  torch::autograd::variable_list result;
  result.reserve(9 + params_count);
  for (at::Tensor& grad : grads) {
    result.push_back(std::move(grad));
  }
  result.push_back(at::Tensor());  // has_biases
  result.push_back(at::Tensor());  // num_layers
  result.push_back(at::Tensor());  // dropout
  result.push_back(at::Tensor());  // train
  result.push_back(at::Tensor());  // bidirectional
  result.push_back(at::Tensor());  // batch_first

  return result;
}
// NOLINTEND(misc-include-cleaner)

void ValidateLstmInputsOrThrow(const at::Tensor& input, const at::TensorList hx,
                               const at::TensorList params,
                               const bool has_biases, const int64_t num_layers,
                               const double dropout, const bool train,
                               const bool bidirectional,
                               const bool batch_first) {
  internal::ScopedOpName scoped_op_name(OpName::kLstmInput);
  ScopedPythonContextCapturer capturer(OpName::kLstmInput);
  try {
    TT_THROW_IF_ERROR(ValidateLstmInputs(input, hx, params, has_biases,
                                         num_layers, dropout, train,
                                         bidirectional, batch_first));
  } catch (const TtError& e) {
    TranslateToC10ErrorAndThrow(e);
  }
}

// Returns true if `aten::lstm.input` must run PyTorch's composite
// `at::native::lstm`: `functorch` transforms (e.g. `torch.func.grad`) and
// forward-mode AD don't support the C++ `AtenLstmInputAutograd`, and Python
// wrapper subclasses (e.g. `DTensor`) must see the composite's ATen ops.
bool ShouldFallbackToNativeLstm(const at::Tensor& input,
                                const at::TensorList hx,
                                const at::TensorList params) {
  if (IsFunctorchActive() || IsPythonWrapperSubclass(input) ||
      torch::autograd::isFwGradDefined(input) ||
      torch::autograd::isFwGradDefinedTensorList(hx) ||
      torch::autograd::isFwGradDefinedTensorList(params)) {
    return true;
  }
  for (const at::Tensor& h : hx) {
    if (IsPythonWrapperSubclass(h)) {
      return true;
    }
  }
  for (const at::Tensor& p : params) {
    if (IsPythonWrapperSubclass(p)) {
      return true;
    }
  }
  return false;
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> TpuLstmInput(
    const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first) {
  return AtenLstmInputForward(input, hx, params, has_biases, num_layers,
                              dropout, train, bidirectional, batch_first);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> MetaTpuLstmInput(
    const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first) {
  ValidateLstmInputsOrThrow(input, hx, params, has_biases, num_layers, dropout,
                            train, bidirectional, batch_first);
  const c10::SymInt batch = batch_first ? input.sym_size(0) : input.sym_size(1);
  const c10::SymInt seq_len =
      batch_first ? input.sym_size(1) : input.sym_size(0);
  const c10::SymInt out_h = hx[0].sym_size(2);
  const c10::SymInt hidden = hx[1].sym_size(2);
  const int64_t num_directions = bidirectional ? 2 : 1;
  const c10::SymDimVector output_shape =
      batch_first ? c10::SymDimVector{batch, seq_len, out_h * num_directions}
                  : c10::SymDimVector{seq_len, batch, out_h * num_directions};
  return {at::empty_symint(output_shape, input.options()),
          at::empty_symint({num_layers * num_directions, batch, out_h},
                           input.options()),
          at::empty_symint({num_layers * num_directions, batch, hidden},
                           input.options())};
}

std::vector<at::Tensor> TpuLstmInputForwardCached(
    const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first) {
  auto [output, hy, cy, cached_acts] =
      AtenLstmInputForwardCached(input, hx, params, has_biases, num_layers,
                                 dropout, train, bidirectional, batch_first);
  std::vector<at::Tensor> results;
  results.reserve(3 + cached_acts.size());
  results.push_back(std::move(output));
  results.push_back(std::move(hy));
  results.push_back(std::move(cy));
  for (at::Tensor& act : cached_acts) {
    results.push_back(std::move(act));
  }
  return results;
}

std::vector<at::Tensor> MetaTpuLstmInputForwardCached(
    const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first) {
  ValidateLstmInputsOrThrow(input, hx, params, has_biases, num_layers, dropout,
                            train, bidirectional, batch_first);
  const c10::SymInt batch = batch_first ? input.sym_size(0) : input.sym_size(1);
  const c10::SymInt seq_len =
      batch_first ? input.sym_size(1) : input.sym_size(0);
  const c10::SymInt out_h = hx[0].sym_size(2);
  const c10::SymInt hidden = hx[1].sym_size(2);
  const int64_t num_directions = bidirectional ? 2 : 1;
  const bool has_dropout = (dropout > 0.0 && train && num_layers > 1);

  const int64_t batch_int = batch.guard_int(__FILE__, __LINE__);
  const int64_t seq_len_int = seq_len.guard_int(__FILE__, __LINE__);
  const int64_t out_h_int = out_h.guard_int(__FILE__, __LINE__);
  const int64_t hidden_int = hidden.guard_int(__FILE__, __LINE__);
  const bool use_mosaic = ShouldUseMosaicLstm(
      seq_len_int, batch_int, hidden_int, out_h_int, input.scalar_type());

  const c10::SymDimVector output_shape =
      batch_first ? c10::SymDimVector{batch, seq_len, out_h * num_directions}
                  : c10::SymDimVector{seq_len, batch, out_h * num_directions};

  std::vector<at::Tensor> results;
  results.push_back(at::empty_symint(output_shape, input.options()));
  results.push_back(at::empty_symint(
      {num_layers * num_directions, batch, out_h}, input.options()));
  results.push_back(at::empty_symint(
      {num_layers * num_directions, batch, hidden}, input.options()));

  const int64_t cache_b = use_mosaic ? RoundUpLstmBatch(batch_int) : batch_int;
  const int64_t cache_h =
      use_mosaic ? RoundUpLstmHidden(hidden_int) : hidden_int;
  const int64_t cache_o = use_mosaic ? RoundUpLstmHidden(out_h_int) : out_h_int;
  const at::TensorOptions cache_opts =
      use_mosaic ? input.options().dtype(at::kFloat)
                 : input.options().dtype(ToAccumulateType(input.scalar_type()));
  for (int64_t l = 0; l < num_layers; ++l) {
    if (l > 0) {
      results.push_back(
          at::empty({seq_len_int, batch_int, out_h_int * num_directions},
                    input.options()));
    }
    for (int64_t d = 0; d < num_directions; ++d) {
      results.push_back(at::empty({seq_len_int, cache_b, cache_o}, cache_opts));
      results.push_back(at::empty({seq_len_int, cache_b, cache_h}, cache_opts));
      results.push_back(
          at::empty({seq_len_int, cache_b, 4 * cache_h}, cache_opts));
    }
  }
  if (has_dropout) {
    results.push_back(at::empty({2}, input.options().dtype(at::kUInt64)));
  }
  return results;
}

std::vector<at::Tensor> TpuLstmInputBackward(
    const at::Tensor& grad_output, const at::Tensor& grad_hy,
    const at::Tensor& grad_cy, const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first,
    const at::TensorList cached_activations) {
  auto [grad_input, grad_h0, grad_c0, grad_params] = AtenLstmInputBackward(
      grad_output, grad_hy, grad_cy, input, hx, params, has_biases, num_layers,
      dropout, train, bidirectional, batch_first, cached_activations);
  std::vector<at::Tensor> results;
  results.reserve(3 + grad_params.size());
  results.push_back(std::move(grad_input));
  results.push_back(std::move(grad_h0));
  results.push_back(std::move(grad_c0));
  for (at::Tensor& grad_param : grad_params) {
    results.push_back(std::move(grad_param));
  }
  return results;
}

std::vector<at::Tensor> MetaTpuLstmInputBackward(
    const at::Tensor& /*grad_output*/, const at::Tensor& /*grad_hy*/,
    const at::Tensor& /*grad_cy*/, const at::Tensor& input,
    const at::TensorList hx, const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first,
    const at::TensorList cached_activations) {
  ValidateLstmInputsOrThrow(input, hx, params, has_biases, num_layers, dropout,
                            train, bidirectional, batch_first);
  const int64_t num_directions = bidirectional ? 2 : 1;
  const bool has_dropout = (dropout > 0.0 && train && num_layers > 1);
  const size_t expected_cached_acts = static_cast<size_t>(
      num_layers * (3 * num_directions) +
      (num_layers > 1 ? (num_layers - 1) : 0) + (has_dropout ? 1 : 0));
  ABSL_CHECK_EQ(  // CRASH_OK=internal custom op contract
      cached_activations.size(), expected_cached_acts);
  std::vector<at::Tensor> results;
  results.reserve(3 + params.size());
  results.push_back(at::empty_symint(input.sym_sizes(), input.options()));
  results.push_back(at::empty_symint(hx[0].sym_sizes(), hx[0].options()));
  results.push_back(at::empty_symint(hx[1].sym_sizes(), hx[1].options()));
  for (const at::Tensor& param : params) {
    results.push_back(at::empty_symint(param.sym_sizes(), param.options()));
  }
  return results;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenLstmInputAutogradKernel(
    const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first) {
  if (ShouldFallbackToNativeLstm(input, hx, params)) {
    return at::native::lstm(input, hx, params, has_biases, num_layers, dropout,
                            train, bidirectional, batch_first);
  }
  if (torch::autograd::compute_requires_grad(input, hx, params)) {
    auto results = AtenLstmInputAutograd::apply(input, hx, params, has_biases,
                                                num_layers, dropout, train,
                                                bidirectional, batch_first);
    return {results[0], results[1], results[2]};
  }
  static const absl::NoDestructor op(
      at::Dispatcher::singleton()
          .findSchemaOrThrow("tpu::_lstm_input", "")
          .typed<std::tuple<at::Tensor, at::Tensor, at::Tensor>(
              const at::Tensor&, at::TensorList, at::TensorList, bool, int64_t,
              double, bool, bool, bool)>());
  at::AutoDispatchBelowADInplaceOrView guard;
  return op->call(input, hx, params, has_biases, num_layers, dropout, train,
                  bidirectional, batch_first);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> AtenLstmInput(
    const at::Tensor& input, const at::TensorList hx,
    const at::TensorList params, const bool has_biases,
    const int64_t num_layers, const double dropout, const bool train,
    const bool bidirectional, const bool batch_first) {
  return AtenLstmInputForward(input, hx, params, has_biases, num_layers,
                              dropout, train, bidirectional, batch_first);
}

}  // namespace torch_tpu
