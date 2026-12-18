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

#include "csrc/ops/linear_cross_entropy/tpu_linear_cross_entropy_aten_kernels.h"

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/LegacyTypeDispatch.h"
#include "ATen/core/TensorBody.h"
#include "ATen/core/dispatch/Dispatcher.h"
#include "ATen/core/ivalue.h"
#include "ATen/ops/empty.h"
#include "absl/base/no_destructor.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/SymInt.h"
#include "c10/core/TensorOptions.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/linear_cross_entropy/chunked_linear_utils.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/precision_context.h"
#include "csrc/ops/reductions/reductions.h"
#include "csrc/ops/reductions/sum.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/csrc/autograd/custom_function.h"
#include "torch/csrc/autograd/function_hook.h"
#include "torch/csrc/autograd/functions/utils.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

struct TpuLceInputSlots {
  std::optional<int> bias;
  std::optional<int> grad_loss;
  std::optional<int> grad_entropy;
  std::optional<int> grad_lse;
};

struct TpuLceBuildConfig {
  bool is_backward = false;
  mlir::ElementType in_dtype = mlir::ElementType::F32;
  mlir::ElementType acc_dtype = mlir::ElementType::F32;
  mlir::ElementType reduce_dtype = mlir::ElementType::F32;
  mlir::stablehlo::Precision precision{};
  double temperature = 1.0;
  std::optional<double> logit_softcap;
  int64_t ignore_index = -100;
  bool return_entropy = false;
  bool return_lse = false;
  int64_t chunk_size = 1;
  ChunkedLinearGradMask grad_mask;
  TpuLceInputSlots slots;
};

struct SanitizedTpuLceInputs {
  mlir::MlirOp input;
  mlir::MlirOp weight;
  mlir::MlirOp target;
  std::optional<mlir::MlirOp> bias;
  std::optional<mlir::MlirOp> grad_loss;
  std::optional<mlir::MlirOp> grad_entropy;
  std::optional<mlir::MlirOp> grad_lse;
  std::optional<mlir::MlirOp> n_runtime;
  std::optional<mlir::MlirOp> c_runtime;
  ChunkedLinearGradFinalizeSpec grad_spec;
};

struct TpuLceLoopInvariants {
  mlir::MlirOp x_pad;
  mlir::MlirOp weight;
  std::optional<mlir::MlirOp> bias_logits;
  mlir::MlirOp target_pad;
  mlir::MlirOp active;
  std::optional<mlir::MlirOp> grad_loss_pad;
  std::optional<mlir::MlirOp> grad_ent_pad;
  std::optional<mlir::MlirOp> grad_lse_pad;
  mlir::MlirOp n_runtime_i32;
  std::optional<mlir::MlirOp> c_runtime;
  int64_t d_bound = 0;
  int64_t c_bound = 0;
  int64_t chunk_size = 1;
  int64_t num_chunks = 1;
  int64_t n_pad = 0;
  bool need_row_valid = false;
};

struct TpuLceLoopState {
  std::optional<mlir::MlirOp> loss;
  std::optional<mlir::MlirOp> entropy;
  std::optional<mlir::MlirOp> lse;
  ChunkedLinearGradAccumulators grads;
};

// -----------------------------------------------------------------------------
// Validation
// -----------------------------------------------------------------------------

absl::Status ValidateTpuLceInputs(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& target,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& grad_loss,
    const std::optional<at::Tensor>& grad_entropy,
    const std::optional<at::Tensor>& grad_lse, const double temperature,
    const std::optional<double> logit_softcap, const int64_t chunk_size,
    const at::ScalarType acc_dtype) {
  TT_RETURN_IF_ERROR(ValidateOnTpu(input));
  TT_RETURN_IF_ERROR(ValidateOnTpu(weight));
  TT_RETURN_IF_ERROR(ValidateOnTpu(target));
  if (bias.has_value()) {
    TT_RETURN_IF_ERROR(ValidateOnTpu(*bias));
  }
  const at::ScalarType in_dtype = input.scalar_type();
  TT_RETURN_IF_ERROR(ValidateFloatingNonLowPrecision(input, "input"));
  TT_RETURN_IF_ERROR(ValidateDtypeMatches(weight, "weight", in_dtype));
  if (bias.has_value()) {
    TT_RETURN_IF_ERROR(ValidateDtypeMatches(*bias, "bias", in_dtype));
  }
  TT_RETURN_IF_ERROR(ValidateLinearAccDtype(in_dtype, acc_dtype));
  const at::ScalarType target_dtype = target.scalar_type();
  TT_RET_CHECK(target_dtype == at::ScalarType::Int ||
                   target_dtype == at::ScalarType::Long,
               error::kInvalidArgument)
      << "expected target dtype to be int32 or int64, got "
      << ToString(target_dtype);

  TT_RET_CHECK(std::isfinite(temperature) && temperature > 0.0,
               error::kInvalidArgument)
      << "expected temperature to be finite and > 0, got " << temperature;
  if (logit_softcap.has_value()) {
    TT_RET_CHECK(std::isfinite(*logit_softcap) && *logit_softcap > 0.0,
                 error::kInvalidArgument)
        << "expected logit_softcap to be finite and > 0, got "
        << *logit_softcap;
  }
  TT_RET_CHECK(chunk_size >= 1, error::kInvalidArgument)
      << "expected chunk_size >= 1, got " << chunk_size;
  TT_RETURN_IF_ERROR(ValidateIsMatrix(input, "input"));
  TT_RETURN_IF_ERROR(ValidateIsMatrix(weight, "weight"));

  const bool compiling_fx =
      GetEagerMode() == EagerMode::kInternalCompileFxGraph;
  const bool input_dyn = compiling_fx && HasDynamicTensor(input);
  const bool weight_dyn = compiling_fx && HasDynamicTensor(weight);
  const bool target_dyn = compiling_fx && HasDynamicTensor(target);
  const bool bias_dyn =
      compiling_fx && bias.has_value() && HasDynamicTensor(*bias);

  const int64_t num_batches = input.size(0);
  const int64_t in_features = input.size(1);
  const int64_t vocab_size = weight.size(0);
  const int64_t weight_in_features = weight.size(1);
  TT_RET_CHECK((input_dyn || weight_dyn) || in_features == weight_in_features,
               error::kInvalidArgument)
      << "expected input and weight to have equal last dimension, got "
      << in_features << " and " << weight_in_features;
  TT_RET_CHECK(num_batches == 0 || vocab_size > 0, error::kPythonIndexError)
      << "expected non-zero vocab dimension when batch size > 0, got 0";
  if (num_batches > 0) {
    TT_RETURN_IF_ERROR(
        ComputeValidatedPaddedBatchSize(num_batches, chunk_size).status());
  }

  TT_RETURN_IF_ERROR(
      ValidateShape(target, "target", {num_batches}, input_dyn || target_dyn));
  if (bias.has_value()) {
    TT_RETURN_IF_ERROR(
        ValidateShape(*bias, "bias", {vocab_size}, weight_dyn || bias_dyn));
  }
  struct NamedOptGrad {
    const std::optional<at::Tensor>& tensor;
    std::string_view name;
  };
  for (const NamedOptGrad& g : {NamedOptGrad{grad_loss, "grad_loss"},
                                NamedOptGrad{grad_entropy, "grad_entropy"},
                                NamedOptGrad{grad_lse, "grad_lse"}}) {
    if (!g.tensor.has_value()) continue;
    TT_RETURN_IF_ERROR(ValidateOnTpu(*g.tensor));
    TT_RET_CHECK(g.tensor->scalar_type() == acc_dtype, error::kInvalidArgument)
        << "expected " << g.name << " dtype to match acc_dtype "
        << ToString(acc_dtype) << ", got " << ToString(g.tensor->scalar_type());
    TT_RETURN_IF_ERROR(ValidateShape(
        *g.tensor, g.name, {num_batches},
        input_dyn || (compiling_fx && HasDynamicTensor(*g.tensor))));
  }
  return absl::OkStatus();
}

// -----------------------------------------------------------------------------
// Bounded-Dynamic Sanitization & Pre-Loop Preparation
// -----------------------------------------------------------------------------

[[nodiscard]] TpuLceLoopInvariants RebindInvariants(
    mlir::MlirBuilder& builder, const TpuLceLoopInvariants& inv) {
  TpuLceLoopInvariants rebound = inv;
  rebound.x_pad = RebindOp(builder, inv.x_pad);
  rebound.weight = RebindOp(builder, inv.weight);
  rebound.bias_logits = RebindOptionalOp(builder, inv.bias_logits);
  rebound.target_pad = RebindOp(builder, inv.target_pad);
  rebound.active = RebindOp(builder, inv.active);
  rebound.grad_loss_pad = RebindOptionalOp(builder, inv.grad_loss_pad);
  rebound.grad_ent_pad = RebindOptionalOp(builder, inv.grad_ent_pad);
  rebound.grad_lse_pad = RebindOptionalOp(builder, inv.grad_lse_pad);
  rebound.n_runtime_i32 = RebindOp(builder, inv.n_runtime_i32);
  rebound.c_runtime = RebindOptionalOp(builder, inv.c_runtime);
  return rebound;
}

absl::StatusOr<SanitizedTpuLceInputs> SanitizeDynamicInputs(
    mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> raw_inputs,
    const TpuLceBuildConfig& config) {
  const StaticAtBounds static_input = MakeStaticAtBounds(raw_inputs[0]);
  const StaticAtBounds static_weight = MakeStaticAtBounds(raw_inputs[1]);
  const StaticAtBounds static_target = MakeStaticAtBounds(raw_inputs[2]);

  auto static_opt =
      [raw_inputs](
          const std::optional<int> slot) -> std::optional<StaticAtBounds> {
    return slot.has_value() ? std::optional<StaticAtBounds>(
                                  MakeStaticAtBounds(raw_inputs[*slot]))
                            : std::nullopt;
  };
  const std::optional<StaticAtBounds> static_bias =
      static_opt(config.slots.bias);
  const std::optional<StaticAtBounds> static_gloss =
      static_opt(config.slots.grad_loss);
  const std::optional<StaticAtBounds> static_gent =
      static_opt(config.slots.grad_entropy);
  const std::optional<StaticAtBounds> static_glse =
      static_opt(config.slots.grad_lse);

  mlir::SmallVector<AxisBound, 5> n_bounds{
      MakeAxisBound(static_input, 0),
      MakeAxisBound(static_target, 0),
  };
  for (const std::optional<StaticAtBounds>* opt_g :
       {&static_gloss, &static_gent, &static_glse}) {
    if (opt_g->has_value()) n_bounds.push_back(MakeAxisBound(**opt_g, 0));
  }
  TT_RETURN_IF_ERROR(ValidateAxisCompatibility("batch", n_bounds));

  const std::array<AxisBound, 2> d_bounds{
      MakeAxisBound(static_input, 1),
      MakeAxisBound(static_weight, 1),
  };
  TT_RETURN_IF_ERROR(ValidateAxisCompatibility("in_features", d_bounds));

  mlir::SmallVector<AxisBound, 2> c_bounds{MakeAxisBound(static_weight, 0)};
  if (static_bias.has_value()) {
    c_bounds.push_back(MakeAxisBound(*static_bias, 0));
  }
  TT_RETURN_IF_ERROR(ValidateAxisCompatibility("vocab_size", c_bounds));

  std::optional<mlir::MlirOp> n_runtime = FirstRuntimeSize({
      static_input.runtime_sizes[0],
      static_target.runtime_sizes[0],
      static_gloss.has_value() ? static_gloss->runtime_sizes[0] : std::nullopt,
      static_gent.has_value() ? static_gent->runtime_sizes[0] : std::nullopt,
      static_glse.has_value() ? static_glse->runtime_sizes[0] : std::nullopt,
  });
  std::optional<mlir::MlirOp> d_runtime = FirstRuntimeSize({
      static_input.runtime_sizes[1],
      static_weight.runtime_sizes[1],
  });
  std::optional<mlir::MlirOp> c_runtime = FirstRuntimeSize({
      static_weight.runtime_sizes[0],
      static_bias.has_value() ? static_bias->runtime_sizes[0] : std::nullopt,
  });

  const Dimensions input_shape = GetStaticShape(static_input.op);
  const Dimensions weight_shape = GetStaticShape(static_weight.op);
  const int64_t n_bound = input_shape[0];
  const int64_t d_bound = input_shape[1];
  const int64_t c_bound = weight_shape[0];
  const int64_t lw_d_bound = weight_shape[1];

  mlir::MlirOp zero_in = MakeScalarConstant(builder, 0.0, config.in_dtype);
  mlir::MlirOp clean_input =
      FillPastRuntimeSizes(static_input.op, zero_in, {n_runtime, d_runtime});
  mlir::MlirOp aligned_weight =
      AlignStaticDim(static_weight.op, 1, d_bound, zero_in);
  mlir::MlirOp clean_weight =
      FillPastRuntimeSizes(aligned_weight, zero_in, {c_runtime, d_runtime});

  // Sign-extend int32 targets to int64 once pre-loop so out-of-int32-range
  // ignore_index values compare cleanly; PrepareChunkedTargetMaskAndSafeIndices
  // narrows safe targets back to i32 inside the loop when c_bound <= INT32_MAX.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp target_i64,
                      CastIfNeeded(static_target.op, mlir::ElementType::I64));
  mlir::MlirOp ignore_i64 =
      MakeScalarConstant(builder, config.ignore_index, mlir::ElementType::I64);
  mlir::MlirOp clean_target =
      FillPastRuntimeSizes(AlignStaticDim(target_i64, 0, n_bound, ignore_i64),
                           ignore_i64, {n_runtime});

  return SanitizedTpuLceInputs{
      .input = clean_input,
      .weight = clean_weight,
      .target = clean_target,
      .bias = SanitizeOptional1DInput(builder, static_bias, c_bound, c_runtime),
      .grad_loss =
          SanitizeOptional1DInput(builder, static_gloss, n_bound, n_runtime),
      .grad_entropy =
          SanitizeOptional1DInput(builder, static_gent, n_bound, n_runtime),
      .grad_lse =
          SanitizeOptional1DInput(builder, static_glse, n_bound, n_runtime),
      .n_runtime = n_runtime,
      .c_runtime = c_runtime,
      .grad_spec = {
          .grad_mask = config.grad_mask,
          .in_dtype = config.in_dtype,
          .n_bound = n_bound,
          .d_bound = d_bound,
          .c_bound = c_bound,
          .lw_d_bound = lw_d_bound,
          .n_pad = 0,
          .input_n_runtime = static_input.runtime_sizes[0],
          .input_d_runtime = static_input.runtime_sizes[1],
          .lw_c_runtime = static_weight.runtime_sizes[0],
          .lw_d_runtime = static_weight.runtime_sizes[1],
      },
  };
}

absl::StatusOr<TpuLceLoopInvariants> PrepareLoopInvariants(
    mlir::MlirBuilder& builder, const TpuLceBuildConfig& config,
    const SanitizedTpuLceInputs& in) {
  const int64_t n_bound = in.grad_spec.n_bound;
  const int64_t c_bound = in.grad_spec.c_bound;
  TT_ASSIGN_OR_RETURN(
      const PaddedBatchDims padded,
      ComputeValidatedPaddedBatchSize(n_bound, config.chunk_size));
  const int64_t n_pad = padded.n_pad;

  mlir::MlirOp zero_in = MakeScalarConstant(builder, 0.0, config.in_dtype);
  mlir::MlirOp x_pad = AlignStaticDim(in.input, 0, n_pad, zero_in);
  mlir::MlirOp zero_acc = MakeScalarConstant(builder, 0.0, config.acc_dtype);
  auto pad_opt_grad =
      [n_pad,
       zero_acc](std::optional<mlir::MlirOp> g) -> std::optional<mlir::MlirOp> {
    if (!g.has_value()) return std::nullopt;
    return AlignStaticDim(*g, 0, n_pad, zero_acc);
  };
  std::optional<mlir::MlirOp> bias_logits;
  if (in.bias.has_value()) {
    TT_ASSIGN_OR_RETURN(bias_logits,
                        CastIfNeeded(*in.bias, config.reduce_dtype));
  }
  mlir::MlirOp n_runtime_i32 =
      in.n_runtime.has_value()
          ? *in.n_runtime
          : MakeScalarConstant(builder, static_cast<int32_t>(n_bound),
                               mlir::ElementType::I32);
  const bool need_row_valid = (n_pad > n_bound) || in.n_runtime.has_value();
  const ChunkedTargetMaskResult target_mask =
      PrepareChunkedTargetMaskAndSafeIndices(builder, in.target, n_pad, c_bound,
                                             config.ignore_index, n_runtime_i32,
                                             need_row_valid);

  return TpuLceLoopInvariants{
      .x_pad = x_pad,
      .weight = in.weight,
      .bias_logits = bias_logits,
      .target_pad = target_mask.target_pad,
      .active = target_mask.active,
      .grad_loss_pad = pad_opt_grad(in.grad_loss),
      .grad_ent_pad = pad_opt_grad(in.grad_entropy),
      .grad_lse_pad = pad_opt_grad(in.grad_lse),
      .n_runtime_i32 = n_runtime_i32,
      .c_runtime = in.c_runtime,
      .d_bound = in.grad_spec.d_bound,
      .c_bound = c_bound,
      .chunk_size = padded.chunk_size,
      .num_chunks = padded.num_chunks,
      .n_pad = n_pad,
      .need_row_valid = need_row_valid,
  };
}

// -----------------------------------------------------------------------------
// Chunk Body Builders (Post-Cap Temperature Ordering)
// -----------------------------------------------------------------------------

// Computes `s_bar = sum_v select(p == 0, 0, p * s)` (<= 0) without 0 * -inf.
absl::StatusOr<mlir::MlirOp> BuildExpectedShifted(
    mlir::MlirOp probs, mlir::MlirOp shifted, mlir::MlirOp p_is_zero,
    const mlir::ElementType reduce_dtype) {
  mlir::MlirOp zero_2d = MakeConstantLike(probs, 0.0);
  mlir::MlirOp p_s = mlir::stablehlo::Mul(probs, shifted);
  mlir::MlirOp p_times_s = mlir::stablehlo::Select(p_is_zero, zero_2d, p_s);
  return BuildSumShlo(p_times_s, {1}, ReductionMode::kDropDims, reduce_dtype);
}

absl::StatusOr<TpuLceLoopState> ExecuteForwardChunk(
    mlir::MlirBuilder& builder, const TpuLceBuildConfig& config,
    const TpuLceLoopInvariants& inv, TpuLceLoopState state,
    ChunkSoftmaxStats stats, mlir::MlirOp offset, mlir::MlirOp zero_i32,
    const ChunkAccessMode mode) {
  auto store_1d = [&config, offset, mode](
                      std::optional<mlir::MlirOp>& dst, mlir::MlirOp val,
                      std::optional<mlir::MlirOp> mask) -> absl::Status {
    if (mask.has_value()) {
      mlir::MlirOp zero_val = MakeConstantLike(val, 0.0);
      val = mlir::stablehlo::Select(*mask, val, zero_val);
    }
    TT_ASSIGN_OR_RETURN(mlir::MlirOp out, CastIfNeeded(val, config.acc_dtype));
    dst = (mode == ChunkAccessMode::kDirect)
              ? out
              : mlir::stablehlo::DynamicUpdateSlice(*dst, out, {offset});
    return absl::OkStatus();
  };

  mlir::MlirOp t_chunk =
      SliceChunk(inv.target_pad, offset, zero_i32, inv.chunk_size, mode);
  mlir::MlirOp active_chunk =
      SliceChunk(inv.active, offset, zero_i32, inv.chunk_size, mode);
  mlir::MlirOp is_target_col =
      BuildTargetColumnMask(builder, t_chunk, inv.c_bound);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp target_shifted,
                      GatherChunkTargetColumn(is_target_col, stats.shifted,
                                              config.reduce_dtype));
  TT_RETURN_IF_ERROR(store_1d(
      state.loss, mlir::stablehlo::Subtract(*stats.log_denom, target_shifted),
      active_chunk));

  std::optional<mlir::MlirOp> row_valid;
  if (config.return_entropy || config.return_lse) {
    row_valid = BuildChunkRowValid(builder, offset, inv.n_runtime_i32,
                                   inv.chunk_size, inv.need_row_valid);
  }
  if (config.return_entropy) {
    mlir::MlirOp probs = *stats.probs;
    mlir::MlirOp zero_2d = MakeConstantLike(probs, 0.0);
    mlir::MlirOp p_is_zero = mlir::stablehlo::Compare(
        probs, zero_2d, mlir::stablehlo::ComparisonDirection::EQ);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp s_bar,
                        BuildExpectedShifted(probs, stats.shifted, p_is_zero,
                                             config.reduce_dtype));
    TT_RETURN_IF_ERROR(store_1d(
        state.entropy, mlir::stablehlo::Subtract(*stats.log_denom, s_bar),
        row_valid));
  }
  if (config.return_lse) {
    TT_RETURN_IF_ERROR(store_1d(
        state.lse, mlir::stablehlo::Add(stats.row_max, *stats.log_denom),
        row_valid));
  }
  return state;
}

absl::StatusOr<TpuLceLoopState> ExecuteBackwardChunk(
    mlir::MlirBuilder& builder, const TpuLceBuildConfig& config,
    const TpuLceLoopInvariants& inv, TpuLceLoopState state,
    ChunkSoftmaxStats stats, std::optional<mlir::MlirOp> tanh_val,
    mlir::MlirOp offset, mlir::MlirOp zero_i32,
    std::optional<mlir::MlirOp> x_chunk, const ChunkAccessMode mode) {
  mlir::MlirOp probs = *stats.probs;
  const mlir::RankedTensorType mat_type = GetTensorTypeOrDie(probs);
  std::optional<mlir::MlirOp> row_valid = BuildChunkRowValid(
      builder, offset, inv.n_runtime_i32, inv.chunk_size, inv.need_row_valid);

  auto load_cotangent = [&config, &inv, offset, zero_i32, mode, mat_type](
                            mlir::MlirOp padded_grad,
                            std::optional<mlir::MlirOp> mask =
                                std::nullopt) -> absl::StatusOr<mlir::MlirOp> {
    mlir::MlirOp raw =
        SliceChunk(padded_grad, offset, zero_i32, inv.chunk_size, mode);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp g, CastIfNeeded(raw, config.reduce_dtype));
    if (mask.has_value()) {
      mlir::MlirOp zero_g = MakeConstantLike(g, 0.0);
      g = mlir::stablehlo::Select(*mask, g, zero_g);
    }
    return mlir::stablehlo::BroadcastInDim(mat_type, g, {0});
  };

  std::optional<mlir::MlirOp> dz;
  auto add_dz = [&dz](mlir::MlirOp term) {
    dz = dz.has_value() ? mlir::stablehlo::Add(*dz, term) : term;
  };

  if (inv.grad_loss_pad.has_value()) {
    mlir::MlirOp t_chunk =
        SliceChunk(inv.target_pad, offset, zero_i32, inv.chunk_size, mode);
    mlir::MlirOp active_chunk =
        SliceChunk(inv.active, offset, zero_i32, inv.chunk_size, mode);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp g_loss_bcast,
                        load_cotangent(*inv.grad_loss_pad, active_chunk));
    mlir::MlirOp is_target_col =
        BuildTargetColumnMask(builder, t_chunk, inv.c_bound);
    mlir::MlirOp one_2d = MakeConstantLike(probs, 1.0);
    mlir::MlirOp p_minus_one = mlir::stablehlo::Subtract(probs, one_2d);
    mlir::MlirOp d_loss =
        mlir::stablehlo::Select(is_target_col, p_minus_one, probs);
    // MaskRows2D prevents 0 * Inf -> NaN on ignored rows.
    add_dz(MaskRows2D(builder, mlir::stablehlo::Mul(g_loss_bcast, d_loss),
                      active_chunk));
  }

  if (inv.grad_lse_pad.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp g_lse_bcast,
                        load_cotangent(*inv.grad_lse_pad));
    add_dz(mlir::stablehlo::Mul(g_lse_bcast, probs));
  }

  if (inv.grad_ent_pad.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp g_ent_bcast,
                        load_cotangent(*inv.grad_ent_pad));
    mlir::MlirOp zero_2d = MakeConstantLike(probs, 0.0);
    mlir::MlirOp p_is_zero = mlir::stablehlo::Compare(
        probs, zero_2d, mlir::stablehlo::ComparisonDirection::EQ);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp s_bar,
                        BuildExpectedShifted(probs, stats.shifted, p_is_zero,
                                             config.reduce_dtype));
    mlir::MlirOp s_bar_bcast =
        mlir::stablehlo::BroadcastInDim(mat_type, s_bar, {0});
    mlir::MlirOp s_bar_minus_s =
        mlir::stablehlo::Subtract(s_bar_bcast, stats.shifted);
    mlir::MlirOp p_s_diff = mlir::stablehlo::Mul(probs, s_bar_minus_s);
    mlir::MlirOp d_ent_unit =
        mlir::stablehlo::Select(p_is_zero, zero_2d, p_s_diff);
    add_dz(mlir::stablehlo::Mul(g_ent_bcast, d_ent_unit));
  }

  mlir::MlirOp dh = *dz;
  if (row_valid.has_value()) {
    dh = MaskRows2D(builder, dh, *row_valid);
  }
  // Post-Cap chain rule: dz_cap = dz / temperature; dh = dz_cap * (1 - t^2).
  if (config.temperature != 1.0) {
    mlir::MlirOp temp = MakeConstantLike(dh, config.temperature);
    dh = mlir::stablehlo::Div(dh, temp);
  }
  if (tanh_val.has_value()) {
    mlir::MlirOp t = *tanh_val;
    mlir::MlirOp one_2d = MakeConstantLike(t, 1.0);
    mlir::MlirOp t2 = mlir::stablehlo::Mul(t, t);
    mlir::MlirOp one_minus_t2 = mlir::stablehlo::Subtract(one_2d, t2);
    dh = mlir::stablehlo::Mul(dh, one_minus_t2);
  }
  dh = ZeroPastColRuntime(builder, dh, inv.c_runtime);

  const ChunkedLinearBackwardMatmulConfig matmul_config{
      .grad_mask = config.grad_mask,
      .in_dtype = config.in_dtype,
      .bwd_mm_dtype = config.in_dtype,
      .reduce_dtype = config.reduce_dtype,
      .grad_weight_acc_dtype = config.in_dtype,
      .precision = config.precision,
      .d_bound = inv.d_bound,
  };
  TT_RETURN_IF_ERROR(BuildChunkBackwardMatmuls(matmul_config, inv.weight, dh,
                                               x_chunk, offset, zero_i32, mode,
                                               state.grads));
  return state;
}

absl::StatusOr<TpuLceLoopState> ExecuteChunkStep(
    mlir::MlirBuilder& builder, const TpuLceBuildConfig& config,
    const TpuLceLoopInvariants& inv, TpuLceLoopState state, mlir::MlirOp offset,
    const ChunkAccessMode mode) {
  mlir::MlirOp zero_i32 =
      MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
  std::optional<mlir::MlirOp> x_chunk;
  if (inv.d_bound > 0) {
    x_chunk = SliceChunk(inv.x_pad, offset, zero_i32, inv.chunk_size, mode);
  }
  mlir::MlirOp z = BuildChunkLinearLogits(
      builder, x_chunk, inv.weight, inv.bias_logits, inv.chunk_size,
      inv.d_bound, inv.c_bound, config.reduce_dtype, config.precision);
  // Post-Cap ordering: apply logit_softcap first, then divide by temperature.
  std::optional<mlir::MlirOp> tanh_val;
  if (config.logit_softcap.has_value()) {
    mlir::MlirOp cap = MakeConstantLike(z, *config.logit_softcap);
    mlir::MlirOp scaled = mlir::stablehlo::Div(z, cap);
    mlir::MlirOp t = mlir::stablehlo::Tanh(scaled);
    z = mlir::stablehlo::Mul(cap, t);
    tanh_val = t;
  }
  if (config.temperature != 1.0) {
    mlir::MlirOp temp = MakeConstantLike(z, config.temperature);
    z = mlir::stablehlo::Div(z, temp);
  }
  TT_ASSIGN_OR_RETURN(
      ChunkSoftmaxStats stats,
      BuildChunkSoftmaxStats(
          builder, z, inv.c_runtime, config.reduce_dtype,
          /*compute_log_denom=*/!config.is_backward,
          /*compute_probs=*/config.is_backward || config.return_entropy));
  if (!config.is_backward) {
    return ExecuteForwardChunk(builder, config, inv, std::move(state), stats,
                               offset, zero_i32, mode);
  }
  return ExecuteBackwardChunk(builder, config, inv, std::move(state), stats,
                              tanh_val, offset, zero_i32, x_chunk, mode);
}

// -----------------------------------------------------------------------------
// Loop Driver & Output Finalization
// -----------------------------------------------------------------------------

TpuLceLoopState InitLoopState(mlir::MlirBuilder& builder,
                              const TpuLceBuildConfig& config,
                              const TpuLceLoopInvariants& inv) {
  TpuLceLoopState state;
  if (!config.is_backward) {
    state.loss = MakeZeroTensor(builder, config.acc_dtype, {inv.n_pad});
    if (config.return_entropy) {
      state.entropy = MakeZeroTensor(builder, config.acc_dtype, {inv.n_pad});
    }
    if (config.return_lse) {
      state.lse = MakeZeroTensor(builder, config.acc_dtype, {inv.n_pad});
    }
    return state;
  }
  if (config.grad_mask.input && inv.d_bound > 0) {
    state.grads.grad_input =
        MakeZeroTensor(builder, config.in_dtype, {inv.n_pad, inv.d_bound});
  }
  if (config.grad_mask.weight && inv.d_bound > 0) {
    state.grads.grad_weight =
        MakeZeroTensor(builder, config.in_dtype, {inv.c_bound, inv.d_bound});
  }
  if (config.grad_mask.bias) {
    state.grads.grad_bias =
        MakeZeroTensor(builder, config.reduce_dtype, {inv.c_bound});
  }
  return state;
}

[[nodiscard]] mlir::SmallVector<mlir::MlirOp> PackLoopState(
    const TpuLceLoopState& state) {
  mlir::SmallVector<mlir::MlirOp> args;
  for (const std::optional<mlir::MlirOp>* field :
       {&state.loss, &state.entropy, &state.lse, &state.grads.grad_input,
        &state.grads.grad_weight, &state.grads.grad_bias}) {
    if (field->has_value()) args.push_back(**field);
  }
  return args;
}

[[nodiscard]] TpuLceLoopState UnpackLoopState(
    absl::Span<const mlir::MlirOp> args, TpuLceLoopState state) {
  size_t idx = 0;
  for (std::optional<mlir::MlirOp>* field :
       {&state.loss, &state.entropy, &state.lse, &state.grads.grad_input,
        &state.grads.grad_weight, &state.grads.grad_bias}) {
    if (field->has_value()) *field = args[idx++];
  }
  return state;
}

absl::StatusOr<TpuLceLoopState> RunTpuLceChunkLoop(
    mlir::MlirBuilder& builder, const TpuLceBuildConfig& config,
    const SanitizedTpuLceInputs& in, const TpuLceLoopInvariants& inv) {
  if (inv.num_chunks == 1) {
    mlir::MlirOp zero_i32 =
        MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
    return ExecuteChunkStep(builder, config, inv, TpuLceLoopState{}, zero_i32,
                            ChunkAccessMode::kDirect);
  }
  const TpuLceLoopState init_state = InitLoopState(builder, config, inv);
  TT_ASSIGN_OR_RETURN(
      mlir::SmallVector<mlir::MlirOp> loop_results,
      RunChunkedWhile(
          builder, PackLoopState(init_state), inv.num_chunks, inv.chunk_size,
          in.n_runtime,
          [&config, &inv, &init_state](  // REF_CAPTURE_OK=called synchronously
              mlir::RegionBuilder& body,
              mlir::SmallVector<mlir::MlirOp> curr_state_args,
              mlir::MlirOp offset)
              -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
            const TpuLceLoopInvariants body_inv = RebindInvariants(body, inv);
            const TpuLceLoopState curr_state =
                UnpackLoopState(curr_state_args, init_state);
            TT_ASSIGN_OR_RETURN(
                const TpuLceLoopState next_state,
                ExecuteChunkStep(body, config, body_inv, curr_state, offset,
                                 ChunkAccessMode::kDynamicSlice));
            return PackLoopState(next_state);
          }));
  return UnpackLoopState(loop_results, init_state);
}

mlir::MlirOp Finalize1DOutput(mlir::MlirBuilder& builder,
                              const TpuLceBuildConfig& config,
                              const SanitizedTpuLceInputs& in,
                              const std::optional<mlir::MlirOp>& opt,
                              const bool enabled) {
  if (!enabled) return MakeZeroTensor(builder, config.acc_dtype, {0});
  mlir::MlirOp out =
      opt.has_value() ? *opt : MakeZeroTensor(builder, config.acc_dtype, {0});
  if (in.grad_spec.n_pad > in.grad_spec.n_bound) {
    out = mlir::stablehlo::Slice(out, {0}, {in.grad_spec.n_bound}, {1});
  }
  return RestoreDynamicDimSizes(out, {in.grad_spec.input_n_runtime});
}

absl::StatusOr<MlirOpResults<3>> BuildTpuLceChunkedShlo(
    absl::Span<mlir::MlirOp> raw_inputs, mlir::MlirBuilder& builder,
    const TpuLceBuildConfig& config) {
  for (mlir::MlirOp raw_input : raw_inputs) {
    TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(raw_input));
  }
  TT_ASSIGN_OR_RETURN(SanitizedTpuLceInputs in,
                      SanitizeDynamicInputs(builder, raw_inputs, config));

  const bool has_any_grad_out = in.grad_loss.has_value() ||
                                in.grad_entropy.has_value() ||
                                in.grad_lse.has_value();
  const bool skip_loop =
      in.grad_spec.n_bound == 0 ||
      (config.is_backward && (!has_any_grad_out || !config.grad_mask.Any()));

  TpuLceLoopState final_state;
  if (!skip_loop) {
    TT_ASSIGN_OR_RETURN(const TpuLceLoopInvariants inv,
                        PrepareLoopInvariants(builder, config, in));
    in.grad_spec.n_pad = inv.n_pad;
    TT_ASSIGN_OR_RETURN(final_state,
                        RunTpuLceChunkLoop(builder, config, in, inv));
  }

  if (!config.is_backward) {
    return MlirOpResults<3>{
        Finalize1DOutput(builder, config, in, final_state.loss,
                         /*enabled=*/true),
        Finalize1DOutput(builder, config, in, final_state.entropy,
                         config.return_entropy),
        Finalize1DOutput(builder, config, in, final_state.lse,
                         config.return_lse),
    };
  }

  TT_ASSIGN_OR_RETURN(
      const ChunkedLinearGradOutputs grads,
      FinalizeLinearGradOutputs(builder, in.grad_spec, final_state.grads));
  return MlirOpResults<3>{grads.grad_input, grads.grad_weight, grads.grad_bias};
}

// -----------------------------------------------------------------------------
// Dispatch & AutogradPrivateUse1
// -----------------------------------------------------------------------------

struct PackedTpuLceInputs {
  std::vector<at::Tensor> tensors;
  TpuLceInputSlots slots;
};

void AppendOptionalInput(const std::optional<at::Tensor>& tensor,
                         std::vector<at::Tensor>& tensors,
                         std::optional<int>& slot) {
  if (tensor.has_value()) {
    slot = static_cast<int>(tensors.size());
    tensors.push_back(*tensor);
  }
}

PackedTpuLceInputs PackTpuLceInputs(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& target,
    const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& grad_loss,
    const std::optional<at::Tensor>& grad_entropy,
    const std::optional<at::Tensor>& grad_lse) {
  PackedTpuLceInputs packed;
  packed.tensors.reserve(7);
  packed.tensors.push_back(input);
  packed.tensors.push_back(weight);
  packed.tensors.push_back(target);
  AppendOptionalInput(bias, packed.tensors, packed.slots.bias);
  AppendOptionalInput(grad_loss, packed.tensors, packed.slots.grad_loss);
  AppendOptionalInput(grad_entropy, packed.tensors, packed.slots.grad_entropy);
  AppendOptionalInput(grad_lse, packed.tensors, packed.slots.grad_lse);
  return packed;
}

struct TpuLceOutputSpec {
  std::array<mlir::ElementType, 3> out_dtypes;
  std::array<Dimensions, 3> out_dims;
};

TpuLceOutputSpec BuildTpuLceOutputSpec(
    const bool is_backward, const at::Tensor& input, const at::Tensor& weight,
    const mlir::ElementType in_dtype_mlir,
    const mlir::ElementType acc_dtype_mlir, const bool return_entropy,
    const bool return_lse, const ChunkedLinearGradMask grad_mask) {
  const int64_t num_batches = input.size(0);
  const int64_t vocab_size = weight.size(0);
  TpuLceOutputSpec spec;
  if (!is_backward) {
    spec.out_dtypes.fill(acc_dtype_mlir);
    spec.out_dims = {
        Dimensions{num_batches},
        return_entropy ? Dimensions{num_batches} : Dimensions{0},
        return_lse ? Dimensions{num_batches} : Dimensions{0},
    };
    return spec;
  }
  spec.out_dtypes.fill(in_dtype_mlir);
  spec.out_dims = {
      grad_mask.input ? Dimensions{num_batches, input.size(1)}
                      : Dimensions{0, 0},
      grad_mask.weight ? Dimensions{vocab_size, weight.size(1)}
                       : Dimensions{0, 0},
      grad_mask.bias ? Dimensions{vocab_size} : Dimensions{0},
  };
  return spec;
}

absl::StatusOr<std::tuple<at::Tensor, at::Tensor, at::Tensor>> DispatchTpuLce(
    const bool is_backward, const at::Tensor& input, const at::Tensor& weight,
    const at::Tensor& target, const std::optional<at::Tensor>& bias,
    const std::optional<at::Tensor>& grad_loss,
    const std::optional<at::Tensor>& grad_entropy,
    const std::optional<at::Tensor>& grad_lse, const double temperature,
    const std::optional<double> logit_softcap, const c10::SymInt ignore_index,
    const bool return_entropy, const bool return_lse,
    const c10::SymInt chunk_size, const at::ScalarType acc_dtype,
    const ChunkedLinearGradMask grad_mask, OpParamCacheKeys param_keys) {
  const std::optional<at::Tensor> sanitized_bias = SanitizeOptionalTensor(bias);
  const std::optional<at::Tensor> sanitized_gloss =
      SanitizeOptionalTensor(grad_loss);
  const std::optional<at::Tensor> sanitized_gent =
      SanitizeOptionalTensor(grad_entropy);
  const std::optional<at::Tensor> sanitized_glse =
      SanitizeOptionalTensor(grad_lse);

  const int64_t chunk_size_val = chunk_size.expect_int();
  TT_RETURN_IF_ERROR(ValidateTpuLceInputs(
      input, weight, target, sanitized_bias, sanitized_gloss, sanitized_gent,
      sanitized_glse, temperature, logit_softcap, chunk_size_val, acc_dtype));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType in_dtype_mlir,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType acc_dtype_mlir,
                      ConvertTo<mlir::ElementType>(acc_dtype));
  const mlir::stablehlo::Precision precision = GetAndAddPrecisionTo(param_keys);

  PackedTpuLceInputs packed =
      PackTpuLceInputs(input, weight, target, sanitized_bias, sanitized_gloss,
                       sanitized_gent, sanitized_glse);

  const TpuLceBuildConfig config{
      .is_backward = is_backward,
      .in_dtype = in_dtype_mlir,
      .acc_dtype = acc_dtype_mlir,
      .reduce_dtype = (in_dtype_mlir == mlir::ElementType::F16)
                          ? mlir::ElementType::F32
                          : acc_dtype_mlir,
      .precision = precision,
      .temperature = temperature,
      .logit_softcap = logit_softcap,
      .ignore_index = ignore_index.expect_int(),
      .return_entropy = return_entropy,
      .return_lse = return_lse,
      .chunk_size = chunk_size_val,
      .grad_mask = grad_mask,
      .slots = packed.slots,
  };

  const TpuLceOutputSpec out_spec = BuildTpuLceOutputSpec(
      is_backward, input, weight, in_dtype_mlir, acc_dtype_mlir, return_entropy,
      return_lse, grad_mask);
  const std::array<absl::Span<const int64_t>, 3> out_dims_list{
      out_spec.out_dims[0], out_spec.out_dims[1], out_spec.out_dims[2]};

  auto op_builder =
      [config](absl::Span<mlir::MlirOp> inputs,
               mlir::MlirBuilder& builder) -> absl::StatusOr<MlirOpResults<3>> {
    return BuildTpuLceChunkedShlo(inputs, builder, config);
  };
  TT_ASSIGN_OR_RETURN((std::array<DeviceBufferRef, 3> bufs),
                      (DispatchOp<kDynamicSize, 3>(
                          std::move(op_builder), packed.tensors,
                          {.out_dtypes = out_spec.out_dtypes,
                           .out_dims_list = out_dims_list,
                           .op_param_cache_keys = std::move(param_keys)})));
  return std::make_tuple(MakeTensor(std::move(bufs[0])),
                         MakeTensor(std::move(bufs[1])),
                         MakeTensor(std::move(bufs[2])));
}

[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor> DispatchForwardOp(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& target,
    const std::optional<at::Tensor>& bias, const double temperature,
    const std::optional<double> logit_softcap, const c10::SymInt ignore_index,
    const bool return_entropy, const bool return_lse,
    const c10::SymInt chunk_size, const at::ScalarType acc_dtype) {
  static const absl::NoDestructor op(
      at::Dispatcher::singleton()
          .findSchemaOrThrow("tpu::_linear_cross_entropy", "")
          .typed<std::tuple<at::Tensor, at::Tensor, at::Tensor>(
              const at::Tensor&, const at::Tensor&, const at::Tensor&,
              const std::optional<at::Tensor>&, double, std::optional<double>,
              c10::SymInt, bool, bool, c10::SymInt, at::ScalarType)>());
  return op->call(input, weight, target, bias, temperature, logit_softcap,
                  ignore_index, return_entropy, return_lse, chunk_size,
                  acc_dtype);
}

struct TpuLinearCrossEntropyFunction
    : public torch::autograd::Function<TpuLinearCrossEntropyFunction> {
  static torch::autograd::variable_list forward(
      torch::autograd::AutogradContext* ctx, const at::Tensor& input,
      const at::Tensor& weight, const at::Tensor& target,
      const std::optional<at::Tensor>& bias, const double temperature,
      const std::optional<double> logit_softcap, const c10::SymInt ignore_index,
      const bool return_entropy, const bool return_lse,
      const c10::SymInt chunk_size, const at::ScalarType acc_dtype) {
    // Do NOT call `mark_non_differentiable` (incompatible with
    // `compiled_autograd`). Keep unrequested outputs unmaterialized instead.
    ctx->set_materialize_grads(false);
    const std::optional<at::Tensor> sanitized_bias =
        SanitizeOptionalTensor(bias);
    std::tuple<at::Tensor, at::Tensor, at::Tensor> out;
    {
      at::AutoDispatchBelowADInplaceOrView guard;
      out = DispatchForwardOp(
          input, weight, target, sanitized_bias, temperature, logit_softcap,
          ignore_index, return_entropy, return_lse, chunk_size, acc_dtype);
    }
    ctx->save_for_backward({
        input.detach(),
        weight.detach(),
        target,
        sanitized_bias.has_value() ? sanitized_bias->detach() : at::Tensor(),
    });
    ctx->saved_data["temperature"] = temperature;
    ctx->saved_data["logit_softcap"] = logit_softcap;
    ctx->saved_data["ignore_index"] = c10::IValue(ignore_index);
    ctx->saved_data["chunk_size"] = c10::IValue(chunk_size);
    ctx->saved_data["acc_dtype"] = static_cast<int64_t>(acc_dtype);
    ctx->saved_data["has_bias"] = sanitized_bias.has_value();
    ctx->saved_data["return_entropy"] = return_entropy;
    ctx->saved_data["return_lse"] = return_lse;
    return {std::move(std::get<0>(out)), std::move(std::get<1>(out)),
            std::move(std::get<2>(out))};
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    const bool has_bias = ctx->saved_data["has_bias"].toBool();
    const bool return_entropy = ctx->saved_data["return_entropy"].toBool();
    const bool return_lse = ctx->saved_data["return_lse"].toBool();
    const bool compute_input_grad = ctx->needs_input_grad(0);
    const bool compute_weight_grad = ctx->needs_input_grad(1);
    const bool compute_bias_grad = has_bias && ctx->needs_input_grad(3);

    const std::optional<at::Tensor> grad_loss =
        SanitizeOptionalTensor(grad_outputs[0]);
    const std::optional<at::Tensor> grad_entropy =
        return_entropy ? SanitizeOptionalTensor(grad_outputs[1]) : std::nullopt;
    const std::optional<at::Tensor> grad_lse =
        return_lse ? SanitizeOptionalTensor(grad_outputs[2]) : std::nullopt;

    torch::autograd::variable_list result(11);
    if ((!grad_loss.has_value() && !grad_entropy.has_value() &&
         !grad_lse.has_value()) ||
        !(compute_input_grad || compute_weight_grad || compute_bias_grad)) {
      return result;
    }

    const torch::autograd::variable_list saved = ctx->get_saved_variables();
    const std::optional<at::Tensor> bias = SanitizeOptionalTensor(saved[3]);

    static const absl::NoDestructor bwd_op(
        at::Dispatcher::singleton()
            .findSchemaOrThrow("tpu::_linear_cross_entropy_backward", "")
            .typed<std::tuple<at::Tensor, at::Tensor, at::Tensor>(
                const std::optional<at::Tensor>&,
                const std::optional<at::Tensor>&,
                const std::optional<at::Tensor>&, const at::Tensor&,
                const at::Tensor&, const at::Tensor&,
                const std::optional<at::Tensor>&, double, std::optional<double>,
                c10::SymInt, c10::SymInt, at::ScalarType, bool, bool, bool)>());
    std::tuple<at::Tensor, at::Tensor, at::Tensor> grads;
    {
      at::AutoDispatchBelowADInplaceOrView guard;
      grads = bwd_op->call(
          grad_loss, grad_entropy, grad_lse, saved[0], saved[1], saved[2], bias,
          ctx->saved_data["temperature"].toDouble(),
          ctx->saved_data["logit_softcap"].toOptional<double>(),
          ctx->saved_data["ignore_index"].toSymInt(),
          ctx->saved_data["chunk_size"].toSymInt(),
          static_cast<at::ScalarType>(ctx->saved_data["acc_dtype"].toInt()),
          compute_input_grad, compute_weight_grad, compute_bias_grad);
    }
    if (compute_input_grad) result[0] = std::move(std::get<0>(grads));
    if (compute_weight_grad) result[1] = std::move(std::get<1>(grads));
    if (compute_bias_grad) result[3] = std::move(std::get<2>(grads));
    return result;
  }
};

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> TpuLinearCrossEntropy(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& target,
    const std::optional<at::Tensor>& bias, const double temperature,
    const std::optional<double> logit_softcap, const c10::SymInt ignore_index,
    const bool return_entropy, const bool return_lse,
    const c10::SymInt chunk_size, const at::ScalarType acc_dtype) {
  TT_KERNEL(
      OpName::kTpuLinearCrossEntropy, param_keys,
      (input, weight, target, bias, temperature, logit_softcap, ignore_index,
       return_entropy, return_lse, chunk_size, acc_dtype),
      {
        TT_ASSIGN_OR_THROW(
            (std::tuple<at::Tensor, at::Tensor, at::Tensor> out),
            DispatchTpuLce(/*is_backward=*/false, input, weight, target, bias,
                           std::nullopt, std::nullopt, std::nullopt,
                           temperature, logit_softcap, ignore_index,
                           return_entropy, return_lse, chunk_size, acc_dtype,
                           ChunkedLinearGradMask{}, std::move(param_keys)));
        return out;
      });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> TpuLinearCrossEntropyAutograd(
    const at::Tensor& input, const at::Tensor& weight, const at::Tensor& target,
    const std::optional<at::Tensor>& bias, const double temperature,
    const std::optional<double> logit_softcap, const c10::SymInt ignore_index,
    const bool return_entropy, const bool return_lse,
    const c10::SymInt chunk_size, const at::ScalarType acc_dtype) {
  const bool has_fw_grad = torch::autograd::isFwGradDefined(input) ||
                           torch::autograd::isFwGradDefined(weight) ||
                           torch::autograd::isFwGradDefined(bias);
  if (!has_fw_grad &&
      !torch::autograd::compute_requires_grad(input, weight, bias)) {
    at::AutoDispatchBelowADInplaceOrView guard;
    return DispatchForwardOp(input, weight, target, bias, temperature,
                             logit_softcap, ignore_index, return_entropy,
                             return_lse, chunk_size, acc_dtype);
  }
  torch::autograd::variable_list out = TpuLinearCrossEntropyFunction::apply(
      input, weight, target, bias, temperature, logit_softcap, ignore_index,
      return_entropy, return_lse, chunk_size, acc_dtype);
  return {std::move(out[0]), std::move(out[1]), std::move(out[2])};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> MetaTpuLinearCrossEntropy(
    const at::Tensor& input, const at::Tensor& /*weight*/,
    const at::Tensor& /*target*/, const std::optional<at::Tensor>& /*bias*/,
    const double /*temperature*/, const std::optional<double> /*logit_softcap*/,
    const c10::SymInt /*ignore_index*/, const bool return_entropy,
    const bool return_lse, const c10::SymInt /*chunk_size*/,
    const at::ScalarType acc_dtype) {
  const c10::TensorOptions out_opts = input.options().dtype(acc_dtype);
  at::Tensor loss = at::empty_symint({input.sym_size(0)}, out_opts);
  at::Tensor entropy = return_entropy
                           ? at::empty_symint({input.sym_size(0)}, out_opts)
                           : at::empty({0}, out_opts);
  at::Tensor lse = return_lse ? at::empty_symint({input.sym_size(0)}, out_opts)
                              : at::empty({0}, out_opts);
  return {std::move(loss), std::move(entropy), std::move(lse)};
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> TpuLinearCrossEntropyBackward(
    const std::optional<at::Tensor>& grad_loss,
    const std::optional<at::Tensor>& grad_entropy,
    const std::optional<at::Tensor>& grad_lse, const at::Tensor& input,
    const at::Tensor& weight, const at::Tensor& target,
    const std::optional<at::Tensor>& bias, const double temperature,
    const std::optional<double> logit_softcap, const c10::SymInt ignore_index,
    const c10::SymInt chunk_size, const at::ScalarType acc_dtype,
    const bool compute_input_grad, const bool compute_weight_grad,
    const bool compute_bias_grad) {
  TT_KERNEL(OpName::kTpuLinearCrossEntropyBackward, param_keys,
            (grad_loss, grad_entropy, grad_lse, input, weight, target, bias,
             temperature, logit_softcap, ignore_index, chunk_size, acc_dtype,
             compute_input_grad, compute_weight_grad, compute_bias_grad),
            {
              TT_ASSIGN_OR_THROW(
                  (std::tuple<at::Tensor, at::Tensor, at::Tensor> out),
                  DispatchTpuLce(/*is_backward=*/true, input, weight, target,
                                 bias, grad_loss, grad_entropy, grad_lse,
                                 temperature, logit_softcap, ignore_index,
                                 /*return_entropy=*/false,
                                 /*return_lse=*/false, chunk_size, acc_dtype,
                                 {.input = compute_input_grad,
                                  .weight = compute_weight_grad,
                                  .bias = compute_bias_grad},
                                 std::move(param_keys)));
              return out;
            });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
MetaTpuLinearCrossEntropyBackward(
    const std::optional<at::Tensor>& /*grad_loss*/,
    const std::optional<at::Tensor>& /*grad_entropy*/,
    const std::optional<at::Tensor>& /*grad_lse*/, const at::Tensor& input,
    const at::Tensor& weight, const at::Tensor& /*target*/,
    const std::optional<at::Tensor>& /*bias*/, const double /*temperature*/,
    const std::optional<double> /*logit_softcap*/,
    const c10::SymInt /*ignore_index*/, const c10::SymInt /*chunk_size*/,
    const at::ScalarType /*acc_dtype*/, const bool compute_input_grad,
    const bool compute_weight_grad, const bool compute_bias_grad) {
  return MakeMetaLinearGrads(input, weight, compute_input_grad,
                             compute_weight_grad, compute_bias_grad);
}

}  // namespace torch_tpu
