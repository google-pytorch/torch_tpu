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

#include "csrc/ops/linear_cross_entropy/linear_cross_entropy_aten_kernels.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/LegacyTypeDispatch.h"
#include "ATen/core/TensorBody.h"
#include "ATen/core/dispatch/Dispatcher.h"
#include "ATen/core/ivalue.h"
#include "ATen/ops/empty.h"
#include "absl/algorithm/container.h"
#include "absl/base/no_destructor.h"
#include "absl/log/absl_check.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/SymInt.h"
#include "c10/core/SymIntArrayRef.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/a_min_max/a_min_max.h"
#include "csrc/ops/index_select/index_select.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/precision_context.h"
#include "csrc/ops/reductions/reductions.h"
#include "csrc/ops/reductions/sum.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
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

#if TT_TORCH_VERSION_GE(2, 14)

namespace {

enum class LceMode { kScalarFwdGrad, kNoReductionFwd, kNoReductionBwd };
enum class LceReduction { kMean, kSum, kNone };
enum class LceAccPolicy { kCompact, kAccurate };
enum class LceTargetKind { kClassIndices, kProbabilities };
enum class ChunkAccessMode { kDirect, kDynamicSlice };

struct LceGradMask {
  bool input = false;
  bool linear_weight = false;
  bool linear_bias = false;

  [[nodiscard]] bool Any() const {
    return input || linear_weight || linear_bias;
  }
};

struct LceInputSlots {
  int input = 0;
  int linear_weight = 1;
  int target = 2;
  std::optional<int> linear_bias;
  std::optional<int> weight;
  std::optional<int> grad_output;
};

struct LceBuildConfig {
  LceMode mode = LceMode::kScalarFwdGrad;
  LceReduction reduction = LceReduction::kMean;
  LceAccPolicy acc_policy = LceAccPolicy::kCompact;
  LceTargetKind target_kind = LceTargetKind::kClassIndices;
  mlir::ElementType in_dtype = mlir::ElementType::F32;
  mlir::ElementType acc_dtype = mlir::ElementType::F32;
  mlir::ElementType logits_dtype = mlir::ElementType::F32;
  mlir::ElementType reduce_dtype = mlir::ElementType::F32;
  mlir::ElementType grad_weight_acc_dtype = mlir::ElementType::F32;
  bool use_acc = false;
  mlir::stablehlo::Precision precision{};
  int64_t ignore_index = -100;
  int64_t batch_chunk_size = 1;
  LceGradMask grad_mask;
  LceInputSlots slots;
};

struct ValidatedLceParams {
  LceReduction reduction = LceReduction::kMean;
  LceAccPolicy acc_policy = LceAccPolicy::kCompact;
  LceTargetKind target_kind = LceTargetKind::kClassIndices;
  int64_t num_batches = 0;
  int64_t in_features = 0;
  int64_t num_classes = 0;
  int64_t lw_in_features = 0;
  int64_t ignore_index = -100;
  int64_t batch_chunk_size = 1;
};

struct SanitizedLceInputs {
  mlir::MlirOp input;
  mlir::MlirOp linear_weight;
  mlir::MlirOp target;
  std::optional<mlir::MlirOp> linear_bias;
  std::optional<mlir::MlirOp> weight;
  std::optional<mlir::MlirOp> grad_output;
  // Pooled runtime sizes across operands sharing each logical axis, used for
  // internal sanitization, loop bounds, and masking.
  std::optional<mlir::MlirOp> n_runtime;
  std::optional<mlir::MlirOp> d_runtime;
  std::optional<mlir::MlirOp> c_runtime;
  // Per-owning-input runtime sizes used to restore output dynamic dimensions
  // without attaching dynamic sizes to statically-shaped outputs.
  std::optional<mlir::MlirOp> input_n_runtime;
  std::optional<mlir::MlirOp> input_d_runtime;
  std::optional<mlir::MlirOp> lw_c_runtime;
  std::optional<mlir::MlirOp> lw_d_runtime;
  int64_t n_bound = 0;
  int64_t d_bound = 0;
  int64_t c_bound = 0;
  int64_t lw_d_bound = 0;
};

struct LceLoopInvariants {
  mlir::MlirOp x_pad;
  mlir::MlirOp linear_weight;
  std::optional<mlir::MlirOp> linear_bias_logits;
  mlir::MlirOp target_pad;
  std::optional<mlir::MlirOp> grad_output_pad;
  std::optional<mlir::MlirOp> row_w;
  std::optional<mlir::MlirOp> active;
  std::optional<mlir::MlirOp> loss_scale;
  std::optional<mlir::MlirOp> weight_row;
  mlir::MlirOp n_runtime_i32;
  std::optional<mlir::MlirOp> c_runtime;
  int64_t n_bound = 0;
  int64_t d_bound = 0;
  int64_t c_bound = 0;
  int64_t chunk_size = 1;
  int64_t num_chunks = 1;
  int64_t n_pad = 0;
  bool need_row_valid = false;
  bool use_i32_target = true;
};

struct LceLoopState {
  std::optional<mlir::MlirOp> total_loss;
  std::optional<mlir::MlirOp> per_sample_loss;
  std::optional<mlir::MlirOp> grad_input;
  std::optional<mlir::MlirOp> grad_weight;
  std::optional<mlir::MlirOp> grad_bias;
};

struct ChunkStats {
  mlir::MlirOp shifted;
  std::optional<mlir::MlirOp> probs;
  std::optional<mlir::MlirOp> log_denom;
};

struct ChunkLossAndGrad {
  std::optional<mlir::MlirOp> per_row_loss;
  std::optional<mlir::MlirOp> grad_logits;
};

// -----------------------------------------------------------------------------
// Input Validation
// -----------------------------------------------------------------------------

absl::Status ValidateDtypeMatches(const at::Tensor& tensor,
                                  const std::string_view name,
                                  const at::ScalarType expected) {
  TT_RET_CHECK(tensor.scalar_type() == expected, error::kInvalidArgument)
      << "expected " << name << " dtype to match input dtype "
      << ToString(expected) << ", got " << ToString(tensor.scalar_type());
  return absl::OkStatus();
}

absl::Status ValidateFloatingNonLowPrecision(const at::Tensor& tensor,
                                             const std::string_view name) {
  const at::ScalarType dtype = tensor.scalar_type();
  TT_RET_CHECK(tensor.is_floating_point(), error::kInvalidArgument)
      << "expected " << name << " to have floating point dtype, got "
      << ToString(dtype);
  return ValidateNotLowPrecisionFloat(dtype);
}

absl::Status ValidateOnTpu(const at::Tensor& tensor) {
  TT_RET_CHECK(IsPrivateUse1Device(tensor), error::kInvalidArgument)
      << "expected tensor to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << tensor.device();
  return absl::OkStatus();
}

// Returns true if `tensor` (or any upstream deferred op) may have a dynamic
// on-device shape. During `kInternalCompileFxGraph` lowering, `tensor.sizes()`
// holds static upper bounds that may differ across coupled operands; exact
// per-axis compatibility is validated in `SanitizeDynamicInputs`.
[[nodiscard]] bool HasDynamicTensor(const at::Tensor& tensor) {
  if (!tensor.defined() || !tensor.is_privateuseone() ||
      !tensor.has_storage()) {
    return false;
  }
  const absl::StatusOr<DeviceBufferRef> base = PeekBaseBuffer(tensor);
  return base.ok() && base->may_have_dynamic_on_device_shape();
}

absl::Status ValidateShape(const at::Tensor& tensor,
                           const std::string_view name,
                           const absl::Span<const int64_t> expected,
                           const bool allow_bound_mismatch = false) {
  const Dimensions actual = CopyIntVector(tensor.sizes());
  const bool ok = allow_bound_mismatch ? (actual.size() == expected.size())
                                       : absl::c_equal(actual, expected);
  TT_RET_CHECK(ok, error::kInvalidArgument)
      << "expected " << name << " shape " << ToString(expected) << ", got "
      << ToString(actual);
  return absl::OkStatus();
}

absl::StatusOr<LceReduction> ParseScalarReduction(
    const std::string_view reduction) {
  if (reduction == "mean") return LceReduction::kMean;
  if (reduction == "sum") return LceReduction::kSum;
  return TT_ERROR(error::kInvalidArgument)
         << "expected reduction to be 'mean' or 'sum', got '" << reduction
         << "'";
}

absl::StatusOr<LceAccPolicy> ParseAccPolicy(const std::string_view acc_policy) {
  if (acc_policy == "compact") return LceAccPolicy::kCompact;
  if (acc_policy == "accurate") return LceAccPolicy::kAccurate;
  return TT_ERROR(error::kInvalidArgument)
         << "expected acc_policy to be 'compact' or 'accurate', got '"
         << acc_policy << "'";
}

struct PaddedBatchDims {
  int64_t chunk_size = 1;
  int64_t num_chunks = 1;
  int64_t n_pad = 0;
};

absl::StatusOr<PaddedBatchDims> ComputeValidatedPaddedBatchSize(
    const int64_t num_batches, const int64_t batch_chunk_size) {
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  const int64_t chunk_size = std::min(batch_chunk_size, num_batches);
  const int64_t num_chunks = 1 + (num_batches - 1) / chunk_size;
  const absl::int128 n_pad_128 = absl::int128{num_chunks} * chunk_size;
  TT_RET_CHECK(n_pad_128 <= kMaxInt32, error::kInvalidArgument)
      << "expected padded batch size (batch size " << num_batches
      << " rounded up to a multiple of chunk size " << chunk_size
      << ") to be <= " << kMaxInt32 << ", got " << n_pad_128;
  return PaddedBatchDims{
      .chunk_size = chunk_size,
      .num_chunks = num_chunks,
      .n_pad = static_cast<int64_t>(n_pad_128),
  };
}

absl::StatusOr<ValidatedLceParams> ValidateLinearCrossEntropyInputs(
    const LceMode mode, const at::Tensor& input,
    const at::Tensor& linear_weight, const at::Tensor& target,
    const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& grad_output,
    const std::optional<std::string_view> reduction_str,
    const c10::SymInt ignore_index, const double label_smoothing,
    const c10::SymInt batch_chunk_size, const std::string_view acc_policy_str,
    const at::ScalarType acc_dtype) {
  TT_RETURN_IF_ERROR(ValidateOnTpu(input));
  TT_RETURN_IF_ERROR(ValidateOnTpu(linear_weight));
  TT_RETURN_IF_ERROR(ValidateOnTpu(target));
  if (linear_bias.has_value()) {
    TT_RETURN_IF_ERROR(ValidateOnTpu(*linear_bias));
  }
  if (weight.has_value()) {
    TT_RETURN_IF_ERROR(ValidateOnTpu(*weight));
  }
  if (grad_output.has_value()) {
    TT_RETURN_IF_ERROR(ValidateOnTpu(*grad_output));
  }

  const at::ScalarType in_dtype = input.scalar_type();
  TT_RETURN_IF_ERROR(ValidateFloatingNonLowPrecision(input, "input"));
  TT_RETURN_IF_ERROR(
      ValidateDtypeMatches(linear_weight, "linear_weight", in_dtype));
  const bool is_valid_acc_dtype =
      (acc_dtype == in_dtype) || ((in_dtype == at::ScalarType::Half ||
                                   in_dtype == at::ScalarType::BFloat16) &&
                                  acc_dtype == at::ScalarType::Float);
  TT_RET_CHECK(is_valid_acc_dtype, error::kInvalidArgument)
      << "expected acc_dtype to match input dtype " << ToString(in_dtype)
      << " (or float32 for float16/bfloat16 input), got "
      << ToString(acc_dtype);
  const at::ScalarType target_dtype = target.scalar_type();
  const bool is_prob_target = target.is_floating_point();
  TT_RET_CHECK(is_prob_target ? (target_dtype == in_dtype)
                              : (target_dtype == at::ScalarType::Long),
               error::kInvalidArgument)
      << "expected target dtype to be int64 or " << ToString(in_dtype)
      << ", got " << ToString(target_dtype);
  if (linear_bias.has_value()) {
    TT_RETURN_IF_ERROR(
        ValidateFloatingNonLowPrecision(*linear_bias, "linear_bias"));
  }
  if (weight.has_value()) {
    TT_RETURN_IF_ERROR(ValidateFloatingNonLowPrecision(*weight, "weight"));
  }
  if (grad_output.has_value()) {
    TT_RETURN_IF_ERROR(
        ValidateDtypeMatches(*grad_output, "grad_output", in_dtype));
  }

  LceReduction reduction = LceReduction::kNone;
  if (mode == LceMode::kScalarFwdGrad) {
    ABSL_CHECK(reduction_str.has_value())  // CRASH_OK=internal invariant
        << "Expected reduction string for scalar mode. This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(reduction, ParseScalarReduction(*reduction_str));
  }
  TT_RET_CHECK(label_smoothing == 0.0, error::kPythonNotImplementedError)
      << "expected label_smoothing to be 0.0, got " << label_smoothing;

  const int64_t chunk_size_val = batch_chunk_size.expect_int();
  TT_RET_CHECK(chunk_size_val >= 1, error::kInvalidArgument)
      << "expected batch_chunk_size >= 1, got " << chunk_size_val;
  TT_ASSIGN_OR_RETURN(const LceAccPolicy acc_policy,
                      ParseAccPolicy(acc_policy_str));

  TT_RETURN_IF_ERROR(ValidateIsMatrix(input, "input"));
  TT_RETURN_IF_ERROR(ValidateIsMatrix(linear_weight, "linear_weight"));

  const bool compiling_fx =
      GetEagerMode() == EagerMode::kInternalCompileFxGraph;
  const bool input_dyn = compiling_fx && HasDynamicTensor(input);
  const bool lw_dyn = compiling_fx && HasDynamicTensor(linear_weight);
  const bool target_dyn = compiling_fx && HasDynamicTensor(target);
  const bool bias_dyn =
      compiling_fx && linear_bias.has_value() && HasDynamicTensor(*linear_bias);
  const bool weight_dyn =
      compiling_fx && weight.has_value() && HasDynamicTensor(*weight);
  const bool grad_out_dyn =
      compiling_fx && grad_output.has_value() && HasDynamicTensor(*grad_output);

  const int64_t num_batches = input.size(0);
  const int64_t in_features = input.size(1);
  const int64_t num_classes = linear_weight.size(0);
  const int64_t lw_in_features = linear_weight.size(1);
  TT_RET_CHECK((input_dyn || lw_dyn) || in_features == lw_in_features,
               error::kInvalidArgument)
      << "expected input and linear_weight to have equal last dimension, got "
      << in_features << " and " << lw_in_features;
  TT_RET_CHECK(num_batches == 0 || num_classes > 0, error::kPythonIndexError)
      << "expected non-zero class dimension when batch size > 0, got 0";
  if (num_batches > 0) {
    TT_RETURN_IF_ERROR(
        ComputeValidatedPaddedBatchSize(num_batches, chunk_size_val).status());
  }

  if (is_prob_target) {
    TT_RETURN_IF_ERROR(ValidateShape(target, "probability target",
                                     {num_batches, num_classes},
                                     input_dyn || lw_dyn || target_dyn));
  } else {
    TT_RETURN_IF_ERROR(ValidateShape(target, "target", {num_batches},
                                     input_dyn || target_dyn));
  }
  if (linear_bias.has_value()) {
    TT_RETURN_IF_ERROR(ValidateShape(*linear_bias, "linear_bias", {num_classes},
                                     lw_dyn || bias_dyn));
  }
  if (weight.has_value()) {
    TT_RETURN_IF_ERROR(
        ValidateShape(*weight, "weight", {num_classes}, lw_dyn || weight_dyn));
  }
  if (grad_output.has_value()) {
    TT_RETURN_IF_ERROR(ValidateShape(*grad_output, "grad_output", {num_batches},
                                     input_dyn || grad_out_dyn));
  }

  return ValidatedLceParams{
      .reduction = reduction,
      .acc_policy = acc_policy,
      .target_kind = is_prob_target ? LceTargetKind::kProbabilities
                                    : LceTargetKind::kClassIndices,
      .num_batches = num_batches,
      .in_features = in_features,
      .num_classes = num_classes,
      .lw_in_features = lw_in_features,
      .ignore_index = ignore_index.expect_int(),
      .batch_chunk_size = chunk_size_val,
  };
}

// -----------------------------------------------------------------------------
// StableHLO Utilities
// -----------------------------------------------------------------------------

absl::StatusOr<mlir::MlirOp> MakeZeroTensor(mlir::MlirBuilder& builder,
                                            const mlir::ElementType elem_type,
                                            const Dimensions& shape) {
  if (absl::c_linear_search(shape, 0)) {
    return MakeZeroSizedTensor(builder, elem_type, AsArrayRef<int64_t>(shape));
  }
  const mlir::RankedTensorType type = mlir::makeTensorType(
      builder.getContext(), AsArrayRef<int64_t>(shape), elem_type);
  return MakeConstant(builder, 0.0, type);
}

[[nodiscard]] mlir::MlirOp BuildLinearDot(
    mlir::MlirOp lhs, mlir::MlirOp rhs,
    const absl::Span<const int64_t> lhs_contracting,
    const absl::Span<const int64_t> rhs_contracting,
    const mlir::ElementType out_dtype,
    const mlir::stablehlo::Precision precision) {
  const mlir::stablehlo::DotDimensionNumbersAttr dim_numbers =
      mlir::stablehlo::DotDimensionNumbersAttr::get(
          &lhs.getContext(), /*lhs_batching_dimensions=*/{},
          /*rhs_batching_dimensions=*/{},
          /*lhs_contracting_dimensions=*/AsArrayRef(lhs_contracting),
          /*rhs_contracting_dimensions=*/AsArrayRef(rhs_contracting));
  const mlir::stablehlo::Precision precisions[2] = {precision, precision};
  const mlir::ArrayAttr precision_config =
      mlir::stablehlo::PrecisionConfigAttr::get(&lhs.getContext(), precisions);
  return mlir::stablehlo::DotGeneral(lhs, rhs, dim_numbers, precision_config,
                                     out_dtype);
}

[[nodiscard]] mlir::MlirOp RebindOp(mlir::MlirBuilder& builder,
                                    mlir::MlirOp op) {
  return mlir::MlirOp(builder, op.getValue());
}

[[nodiscard]] std::optional<mlir::MlirOp> RebindOptionalOp(
    mlir::MlirBuilder& builder, std::optional<mlir::MlirOp> op) {
  return op.has_value() ? std::optional<mlir::MlirOp>(RebindOp(builder, *op))
                        : std::nullopt;
}

[[nodiscard]] LceLoopInvariants RebindInvariants(mlir::MlirBuilder& builder,
                                                 const LceLoopInvariants& inv) {
  LceLoopInvariants rebound = inv;
  rebound.x_pad = RebindOp(builder, inv.x_pad);
  rebound.linear_weight = RebindOp(builder, inv.linear_weight);
  rebound.linear_bias_logits =
      RebindOptionalOp(builder, inv.linear_bias_logits);
  rebound.target_pad = RebindOp(builder, inv.target_pad);
  rebound.grad_output_pad = RebindOptionalOp(builder, inv.grad_output_pad);
  rebound.row_w = RebindOptionalOp(builder, inv.row_w);
  rebound.active = RebindOptionalOp(builder, inv.active);
  rebound.loss_scale = RebindOptionalOp(builder, inv.loss_scale);
  rebound.weight_row = RebindOptionalOp(builder, inv.weight_row);
  rebound.n_runtime_i32 = RebindOp(builder, inv.n_runtime_i32);
  rebound.c_runtime = RebindOptionalOp(builder, inv.c_runtime);
  return rebound;
}

[[nodiscard]] mlir::MlirOp AlignStaticDim(mlir::MlirOp op, const int64_t dim,
                                          const int64_t target_size,
                                          mlir::MlirOp pad_value) {
  const Dimensions shape = GetStaticShape(op);
  if (shape[dim] == target_size) return op;
  const int64_t rank = static_cast<int64_t>(shape.size());
  if (shape[dim] > target_size) {
    Dimensions starts(rank, 0);
    Dimensions limits = shape;
    limits[dim] = target_size;
    Dimensions strides(rank, 1);
    return mlir::stablehlo::Slice(op, AsArrayRef<int64_t>(starts),
                                  AsArrayRef<int64_t>(limits),
                                  AsArrayRef<int64_t>(strides));
  }
  Dimensions low(rank, 0);
  Dimensions high(rank, 0);
  Dimensions interior(rank, 0);
  high[dim] = target_size - shape[dim];
  return mlir::stablehlo::Pad(op, pad_value, low, high, interior);
}

[[nodiscard]] mlir::MlirOp PadDim0(mlir::MlirOp op, const int64_t pad_high,
                                   mlir::MlirOp pad_value) {
  if (pad_high == 0) return op;
  const int64_t rank = GetTensorTypeOrDie(op).getRank();
  Dimensions low(rank, 0), high(rank, 0), interior(rank, 0);
  high[0] = pad_high;
  return mlir::stablehlo::Pad(op, pad_value, low, high, interior);
}

[[nodiscard]] mlir::MlirOp SliceChunk(mlir::MlirOp op, mlir::MlirOp offset,
                                      mlir::MlirOp zero_i32,
                                      const int64_t chunk_size,
                                      const ChunkAccessMode mode) {
  if (mode == ChunkAccessMode::kDirect) return op;
  const Dimensions shape = GetStaticShape(op);
  if (shape.size() == 1) {
    return mlir::stablehlo::DynamicSlice(op, {offset}, {chunk_size});
  }
  return mlir::stablehlo::DynamicSlice(op, {offset, zero_i32},
                                       {chunk_size, shape[1]});
}

[[nodiscard]] mlir::MlirOp ZeroPastColRuntime(
    mlir::MlirBuilder& builder, mlir::MlirOp op,
    std::optional<mlir::MlirOp> c_runtime) {
  if (!c_runtime.has_value()) return op;
  mlir::MlirOp zero =
      MakeScalarConstant(builder, 0.0, GetTensorTypeOrDie(op).getElementType());
  return FillPastRuntimeSizes(op, zero, {std::nullopt, c_runtime});
}

[[nodiscard]] mlir::MlirOp MaskRows2D(mlir::MlirBuilder& builder,
                                      mlir::MlirOp op, mlir::MlirOp row_mask) {
  const Dimensions shape = GetStaticShape(op);
  const mlir::RankedTensorType mask_2d_type =
      mlir::makeTensorType(builder.getContext(), AsArrayRef<int64_t>(shape),
                           mlir::ElementType::PRED);
  mlir::MlirOp mask_2d =
      mlir::stablehlo::BroadcastInDim(mask_2d_type, row_mask, {0});
  mlir::MlirOp zero_2d = MakeConstantLike(op, 0.0);
  return mlir::stablehlo::Select(mask_2d, op, zero_2d);
}

[[nodiscard]] std::optional<mlir::MlirOp> FirstRuntimeSize(
    std::initializer_list<std::optional<mlir::MlirOp>> candidates) {
  for (std::optional<mlir::MlirOp> candidate : candidates) {
    if (candidate.has_value()) return candidate;
  }
  return std::nullopt;
}

// -----------------------------------------------------------------------------
// Bounded-Dynamic Input Sanitization & Empty-Batch Fast Path
// -----------------------------------------------------------------------------

struct AxisBound {
  int64_t bound = 0;
  bool is_dynamic = false;
};

[[nodiscard]] AxisBound MakeAxisBound(const StaticAtBounds& sb,
                                      const int64_t dim) {
  return AxisBound{
      .bound = GetStaticShape(sb.op)[dim],
      .is_dynamic = sb.runtime_sizes[dim].has_value(),
  };
}

absl::Status ValidateAxisCompatibility(
    const std::string_view axis_name,
    const absl::Span<const AxisBound> operands) {
  std::optional<int64_t> static_size;
  int64_t min_dynamic_bound = std::numeric_limits<int64_t>::max();
  for (const AxisBound& op : operands) {
    if (op.is_dynamic) {
      min_dynamic_bound = std::min(min_dynamic_bound, op.bound);
    } else {
      TT_RET_CHECK(!static_size.has_value() || *static_size == op.bound,
                   error::kInvalidArgument)
          << "expected matching static " << axis_name << " dimensions, got "
          << *static_size << " and " << op.bound;
      static_size = op.bound;
    }
  }
  TT_RET_CHECK(!static_size.has_value() || *static_size <= min_dynamic_bound,
               error::kInvalidArgument)
      << "expected static " << axis_name
      << " dimension <= " << min_dynamic_bound << " (dynamic upper bound), got "
      << *static_size;
  return absl::OkStatus();
}

absl::StatusOr<SanitizedLceInputs> SanitizeDynamicInputs(
    mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> raw_inputs,
    const LceBuildConfig& config) {
  const StaticAtBounds static_input =
      MakeStaticAtBounds(raw_inputs[config.slots.input]);
  const StaticAtBounds static_lw =
      MakeStaticAtBounds(raw_inputs[config.slots.linear_weight]);
  const StaticAtBounds static_target =
      MakeStaticAtBounds(raw_inputs[config.slots.target]);

  auto static_opt =
      [raw_inputs](
          const std::optional<int> slot) -> std::optional<StaticAtBounds> {
    return slot.has_value() ? std::optional<StaticAtBounds>(
                                  MakeStaticAtBounds(raw_inputs[*slot]))
                            : std::nullopt;
  };
  const std::optional<StaticAtBounds> static_bias =
      static_opt(config.slots.linear_bias);
  const std::optional<StaticAtBounds> static_weight =
      static_opt(config.slots.weight);
  const std::optional<StaticAtBounds> static_grad_out =
      static_opt(config.slots.grad_output);

  mlir::SmallVector<AxisBound, 3> n_bounds{
      MakeAxisBound(static_input, 0),
      MakeAxisBound(static_target, 0),
  };
  if (static_grad_out.has_value()) {
    n_bounds.push_back(MakeAxisBound(*static_grad_out, 0));
  }
  TT_RETURN_IF_ERROR(ValidateAxisCompatibility("batch", n_bounds));

  const std::array<AxisBound, 2> d_bounds{
      MakeAxisBound(static_input, 1),
      MakeAxisBound(static_lw, 1),
  };
  TT_RETURN_IF_ERROR(ValidateAxisCompatibility("in_features", d_bounds));

  mlir::SmallVector<AxisBound, 4> c_bounds{MakeAxisBound(static_lw, 0)};
  if (static_bias.has_value()) {
    c_bounds.push_back(MakeAxisBound(*static_bias, 0));
  }
  if (static_weight.has_value()) {
    c_bounds.push_back(MakeAxisBound(*static_weight, 0));
  }
  if (config.target_kind == LceTargetKind::kProbabilities) {
    c_bounds.push_back(MakeAxisBound(static_target, 1));
  }
  TT_RETURN_IF_ERROR(ValidateAxisCompatibility("num_classes", c_bounds));

  std::optional<mlir::MlirOp> n_runtime = FirstRuntimeSize({
      static_input.runtime_sizes[0],
      static_target.runtime_sizes[0],
      static_grad_out.has_value() ? static_grad_out->runtime_sizes[0]
                                  : std::nullopt,
  });
  std::optional<mlir::MlirOp> d_runtime = FirstRuntimeSize({
      static_input.runtime_sizes[1],
      static_lw.runtime_sizes[1],
  });
  std::optional<mlir::MlirOp> c_runtime = FirstRuntimeSize({
      static_lw.runtime_sizes[0],
      static_bias.has_value() ? static_bias->runtime_sizes[0] : std::nullopt,
      static_weight.has_value() ? static_weight->runtime_sizes[0]
                                : std::nullopt,
      config.target_kind == LceTargetKind::kProbabilities
          ? static_target.runtime_sizes[1]
          : std::nullopt,
  });

  const Dimensions input_shape = GetStaticShape(static_input.op);
  const Dimensions lw_shape = GetStaticShape(static_lw.op);
  const int64_t n_bound = input_shape[0];
  const int64_t d_bound = input_shape[1];
  const int64_t c_bound = lw_shape[0];
  const int64_t lw_d_bound = lw_shape[1];

  mlir::MlirOp zero_in = MakeScalarConstant(builder, 0.0, config.in_dtype);
  mlir::MlirOp clean_input =
      FillPastRuntimeSizes(static_input.op, zero_in, {n_runtime, d_runtime});
  mlir::MlirOp aligned_lw = AlignStaticDim(static_lw.op, 1, d_bound, zero_in);
  mlir::MlirOp clean_lw =
      FillPastRuntimeSizes(aligned_lw, zero_in, {c_runtime, d_runtime});
  mlir::MlirOp clean_target = static_target.op;
  if (config.target_kind == LceTargetKind::kProbabilities) {
    clean_target = AlignStaticDim(clean_target, 0, n_bound, zero_in);
    clean_target = AlignStaticDim(clean_target, 1, c_bound, zero_in);
    clean_target =
        FillPastRuntimeSizes(clean_target, zero_in, {n_runtime, c_runtime});
  } else {
    mlir::MlirOp ignore_i64 = MakeScalarConstant(builder, config.ignore_index,
                                                 mlir::ElementType::I64);
    clean_target = AlignStaticDim(clean_target, 0, n_bound, ignore_i64);
    clean_target = FillPastRuntimeSizes(clean_target, ignore_i64, {n_runtime});
  }

  auto clean_1d_opt =
      [&builder](
          const std::optional<StaticAtBounds>& sb, const int64_t target_bound,
          std::optional<mlir::MlirOp> rt) -> std::optional<mlir::MlirOp> {
    if (!sb.has_value()) return std::nullopt;
    mlir::MlirOp zero_opt = MakeScalarConstant(
        builder, 0.0, GetTensorTypeOrDie(sb->op).getElementType());
    mlir::MlirOp aligned = AlignStaticDim(sb->op, 0, target_bound, zero_opt);
    return FillPastRuntimeSizes(aligned, zero_opt, {rt});
  };
  return SanitizedLceInputs{
      .input = clean_input,
      .linear_weight = clean_lw,
      .target = clean_target,
      .linear_bias = clean_1d_opt(static_bias, c_bound, c_runtime),
      .weight = clean_1d_opt(static_weight, c_bound, c_runtime),
      .grad_output = clean_1d_opt(static_grad_out, n_bound, n_runtime),
      .n_runtime = n_runtime,
      .d_runtime = d_runtime,
      .c_runtime = c_runtime,
      .input_n_runtime = static_input.runtime_sizes[0],
      .input_d_runtime = static_input.runtime_sizes[1],
      .lw_c_runtime = static_lw.runtime_sizes[0],
      .lw_d_runtime = static_lw.runtime_sizes[1],
      .n_bound = n_bound,
      .d_bound = d_bound,
      .c_bound = c_bound,
      .lw_d_bound = lw_d_bound,
  };
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildEmptyBatchOutputs(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const SanitizedLceInputs& in) {
  if (config.mode == LceMode::kNoReductionFwd) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp empty_loss,
                        MakeZeroTensor(builder, config.in_dtype, {0}));
    return mlir::SmallVector<mlir::MlirOp>{
        RestoreDynamicDimSizes(empty_loss, {in.input_n_runtime})};
  }

  auto make_empty_grad =
      [&builder, &config](
          const bool active, const Dimensions& active_shape,
          const Dimensions& inactive_shape,
          absl::Span<const std::optional<mlir::MlirOp>> rt_sizes)
      -> absl::StatusOr<mlir::MlirOp> {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp out,
                        MakeZeroTensor(builder, config.in_dtype,
                                       active ? active_shape : inactive_shape));
    return active ? RestoreDynamicDimSizes(out, rt_sizes) : out;
  };
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp grad_input,
      make_empty_grad(config.grad_mask.input, {0, in.d_bound}, {0, 0},
                      {in.input_n_runtime, in.input_d_runtime}));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_weight,
                      make_empty_grad(config.grad_mask.linear_weight,
                                      {in.c_bound, in.lw_d_bound}, {0, 0},
                                      {in.lw_c_runtime, in.lw_d_runtime}));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_bias,
                      make_empty_grad(config.grad_mask.linear_bias,
                                      {in.c_bound}, {0}, {in.lw_c_runtime}));

  if (config.mode == LceMode::kNoReductionBwd) {
    return mlir::SmallVector<mlir::MlirOp>{grad_input, grad_weight, grad_bias};
  }
  const double loss_val = (config.reduction == LceReduction::kMean)
                              ? std::numeric_limits<double>::quiet_NaN()
                              : 0.0;
  mlir::MlirOp loss = MakeScalarConstant(builder, loss_val, config.in_dtype);
  return mlir::SmallVector<mlir::MlirOp>{loss, grad_input, grad_weight,
                                         grad_bias};
}

// -----------------------------------------------------------------------------
// Pre-Loop Preparation
// -----------------------------------------------------------------------------

absl::Status PrepareIndexTargetPreLoop(mlir::MlirBuilder& builder,
                                       const LceBuildConfig& config,
                                       const SanitizedLceInputs& in,
                                       LceLoopInvariants& inv) {
  mlir::MLIRContext& ctx = builder.getContext();
  const int64_t pad_n = inv.n_pad - inv.n_bound;
  mlir::MlirOp ignore_i64 =
      MakeScalarConstant(builder, config.ignore_index, mlir::ElementType::I64);
  mlir::MlirOp target_i64 = PadDim0(in.target, pad_n, ignore_i64);
  const mlir::RankedTensorType target_i64_type =
      mlir::makeTensorType(ctx, {inv.n_pad}, mlir::ElementType::I64);
  mlir::MlirOp ignore_bcast =
      mlir::stablehlo::BroadcastInDim(target_i64_type, ignore_i64, {});
  mlir::MlirOp is_ignored = mlir::stablehlo::Compare(
      target_i64, ignore_bcast, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp active = mlir::stablehlo::Not(is_ignored);

  std::optional<mlir::MlirOp> global_row_valid;
  if (inv.need_row_valid) {
    const mlir::RankedTensorType i32_pad_type =
        mlir::makeTensorType(ctx, {inv.n_pad}, mlir::ElementType::I32);
    mlir::MlirOp row_iota = mlir::stablehlo::Iota(builder, i32_pad_type, 0);
    mlir::MlirOp n_rt_bcast =
        mlir::stablehlo::BroadcastInDim(i32_pad_type, inv.n_runtime_i32, {});
    global_row_valid = mlir::stablehlo::Compare(
        row_iota, n_rt_bcast, mlir::stablehlo::ComparisonDirection::LT);
    active = mlir::stablehlo::And(active, *global_row_valid);
  }

  // Range-check class indices in i64 before any i32 narrowing so out-of-range
  // 64-bit targets (e.g. 2^32) cannot wrap modulo 2^32 onto valid classes.
  mlir::MlirOp zero_i64_pad =
      MakeConstant(builder, int64_t{0}, target_i64_type);
  mlir::MlirOp c_limit_i64 =
      inv.c_runtime.has_value()
          ? mlir::stablehlo::ConvertElementType(*inv.c_runtime,
                                                mlir::ElementType::I64)
          : MakeScalarConstant(builder, inv.c_bound, mlir::ElementType::I64);
  mlir::MlirOp c_limit_bcast =
      mlir::stablehlo::BroadcastInDim(target_i64_type, c_limit_i64, {});
  mlir::MlirOp ge_zero = mlir::stablehlo::Compare(
      target_i64, zero_i64_pad, mlir::stablehlo::ComparisonDirection::GE);
  mlir::MlirOp lt_c = mlir::stablehlo::Compare(
      target_i64, c_limit_bcast, mlir::stablehlo::ComparisonDirection::LT);
  mlir::MlirOp in_range = mlir::stablehlo::And(ge_zero, lt_c);
  active = mlir::stablehlo::And(active, in_range);
  mlir::MlirOp neg_one_i64_pad =
      MakeConstant(builder, int64_t{-1}, target_i64_type);
  mlir::MlirOp safe_target_i64 =
      mlir::stablehlo::Select(active, target_i64, neg_one_i64_pad);
  inv.use_i32_target = (inv.c_bound <= std::numeric_limits<int32_t>::max());
  inv.target_pad = inv.use_i32_target
                       ? mlir::stablehlo::ConvertElementType(
                             safe_target_i64, mlir::ElementType::I32)
                       : safe_target_i64;

  const mlir::RankedTensorType w_pad_type =
      mlir::makeTensorType(ctx, {inv.n_pad}, config.reduce_dtype);
  mlir::MlirOp zero_w_pad = MakeConstant(builder, 0.0, w_pad_type);
  mlir::MlirOp raw_w;
  if (in.weight.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp w_cast,
                        CastIfNeeded(*in.weight, config.reduce_dtype));
    mlir::MlirOp gathered_w = BuildIndexSelectShlo(w_cast, 0, inv.target_pad);
    raw_w = mlir::stablehlo::Select(active, gathered_w, zero_w_pad);
  } else {
    mlir::MlirOp one_w_pad = MakeConstant(builder, 1.0, w_pad_type);
    raw_w = mlir::stablehlo::Select(active, one_w_pad, zero_w_pad);
  }

  mlir::MlirOp effective_active = active;
  if (config.mode == LceMode::kScalarFwdGrad &&
      config.reduction == LceReduction::kMean) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp d,
                        BuildSumShlo(raw_w, {0}, ReductionMode::kDropDims,
                                     config.reduce_dtype));
    mlir::MlirOp zero_w_scalar =
        MakeScalarConstant(builder, 0.0, config.reduce_dtype);
    mlir::MlirOp d_is_zero = mlir::stablehlo::Compare(
        d, zero_w_scalar, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp nan_w_scalar = MakeScalarConstant(
        builder, std::numeric_limits<double>::quiet_NaN(), config.reduce_dtype);
    mlir::MlirOp denom = mlir::stablehlo::Select(d_is_zero, nan_w_scalar, d);
    mlir::MlirOp denom_bcast =
        mlir::stablehlo::BroadcastInDim(w_pad_type, denom, {});
    mlir::MlirOp row_w = mlir::stablehlo::Div(raw_w, denom_bcast);
    // When all weights sum to 0, unmask valid rows so NaN propagates to loss
    // and gradients while keeping padded tail rows masked out.
    mlir::MlirOp d_zero_bcast = mlir::stablehlo::BroadcastInDim(
        GetTensorTypeOrDie(active), d_is_zero, {});
    effective_active = mlir::stablehlo::Or(active, d_zero_bcast);
    if (global_row_valid.has_value()) {
      row_w = mlir::stablehlo::Select(*global_row_valid, row_w, zero_w_pad);
      effective_active =
          mlir::stablehlo::And(*global_row_valid, effective_active);
    }
    inv.row_w = row_w;
  } else if (config.mode == LceMode::kNoReductionBwd) {
    ABSL_CHECK(inv.grad_output_pad.has_value())  // CRASH_OK=internal invariant
        << "Expected grad_output_pad in backward mode. This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp go_cast,
        CastIfNeeded(*inv.grad_output_pad, config.reduce_dtype));
    mlir::MlirOp scaled_w = mlir::stablehlo::Mul(raw_w, go_cast);
    // Select avoids 0.0 * Inf -> NaN when grad_output is Inf on ignored rows.
    inv.row_w = mlir::stablehlo::Select(active, scaled_w, zero_w_pad);
  } else {
    inv.row_w = raw_w;
  }
  inv.active = effective_active;
  return absl::OkStatus();
}

absl::Status PrepareProbTargetPreLoop(mlir::MlirBuilder& builder,
                                      const LceBuildConfig& config,
                                      const SanitizedLceInputs& in,
                                      LceLoopInvariants& inv) {
  const int64_t pad_n = inv.n_pad - inv.n_bound;
  mlir::MlirOp zero_in = MakeScalarConstant(builder, 0.0, config.in_dtype);
  inv.target_pad = PadDim0(in.target, pad_n, zero_in);

  if (in.weight.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp w_cast,
                        CastIfNeeded(*in.weight, config.reduce_dtype));
    inv.weight_row = mlir::stablehlo::Reshape(w_cast, {1, inv.c_bound});
  }
  if (config.mode == LceMode::kScalarFwdGrad &&
      config.reduction == LceReduction::kMean) {
    mlir::MlirOp n_rt_f = mlir::stablehlo::ConvertElementType(
        inv.n_runtime_i32, config.reduce_dtype);
    mlir::MlirOp zero_i32 =
        MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
    mlir::MlirOp n_is_zero = mlir::stablehlo::Compare(
        inv.n_runtime_i32, zero_i32, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp one_w = MakeScalarConstant(builder, 1.0, config.reduce_dtype);
    mlir::MlirOp nan_w = MakeScalarConstant(
        builder, std::numeric_limits<double>::quiet_NaN(), config.reduce_dtype);
    mlir::MlirOp inv_n = mlir::stablehlo::Div(one_w, n_rt_f);
    inv.loss_scale = mlir::stablehlo::Select(n_is_zero, nan_w, inv_n);
  }
  return absl::OkStatus();
}

absl::StatusOr<LceLoopInvariants> PrepareLoopInvariants(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const SanitizedLceInputs& in) {
  TT_ASSIGN_OR_RETURN(
      const PaddedBatchDims padded,
      ComputeValidatedPaddedBatchSize(in.n_bound, config.batch_chunk_size));
  const int64_t chunk_size = padded.chunk_size;
  const int64_t num_chunks = padded.num_chunks;
  const int64_t n_pad = padded.n_pad;
  const int64_t pad_n = n_pad - in.n_bound;

  mlir::MlirOp zero_in = MakeScalarConstant(builder, 0.0, config.in_dtype);
  mlir::MlirOp x_pad = PadDim0(in.input, pad_n, zero_in);
  std::optional<mlir::MlirOp> grad_out_pad;
  if (in.grad_output.has_value()) {
    grad_out_pad = PadDim0(*in.grad_output, pad_n, zero_in);
  }
  std::optional<mlir::MlirOp> linear_bias_logits;
  if (in.linear_bias.has_value()) {
    TT_ASSIGN_OR_RETURN(linear_bias_logits,
                        CastIfNeeded(*in.linear_bias, config.logits_dtype));
  }
  mlir::MlirOp n_runtime_i32 =
      in.n_runtime.has_value()
          ? *in.n_runtime
          : MakeScalarConstant(builder, static_cast<int32_t>(in.n_bound),
                               mlir::ElementType::I32);

  LceLoopInvariants inv{
      .x_pad = x_pad,
      .linear_weight = in.linear_weight,
      .linear_bias_logits = linear_bias_logits,
      .grad_output_pad = grad_out_pad,
      .n_runtime_i32 = n_runtime_i32,
      .c_runtime = in.c_runtime,
      .n_bound = in.n_bound,
      .d_bound = in.d_bound,
      .c_bound = in.c_bound,
      .chunk_size = chunk_size,
      .num_chunks = num_chunks,
      .n_pad = n_pad,
      .need_row_valid = (pad_n > 0) || in.n_runtime.has_value(),
  };

  if (config.target_kind == LceTargetKind::kClassIndices) {
    TT_RETURN_IF_ERROR(PrepareIndexTargetPreLoop(builder, config, in, inv));
  } else {
    TT_RETURN_IF_ERROR(PrepareProbTargetPreLoop(builder, config, in, inv));
  }
  return inv;
}

// -----------------------------------------------------------------------------
// Chunk Body Builders
// -----------------------------------------------------------------------------

[[nodiscard]] std::optional<mlir::MlirOp> BuildChunkRowValid(
    mlir::MlirBuilder& builder, mlir::MlirOp offset,
    const LceLoopInvariants& inv) {
  if (!inv.need_row_valid) return std::nullopt;
  const mlir::RankedTensorType i32_chunk_type = mlir::makeTensorType(
      builder.getContext(), {inv.chunk_size}, mlir::ElementType::I32);
  mlir::MlirOp iota = mlir::stablehlo::Iota(builder, i32_chunk_type, 0);
  mlir::MlirOp offset_bcast =
      mlir::stablehlo::BroadcastInDim(i32_chunk_type, offset, {});
  mlir::MlirOp row_indices = mlir::stablehlo::Add(iota, offset_bcast);
  mlir::MlirOp n_rt = inv.n_runtime_i32;
  mlir::MlirOp n_rt_bcast =
      mlir::stablehlo::BroadcastInDim(i32_chunk_type, n_rt, {});
  return mlir::stablehlo::Compare(row_indices, n_rt_bcast,
                                  mlir::stablehlo::ComparisonDirection::LT);
}

absl::StatusOr<ChunkStats> BuildChunkLogitsAndStats(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LceLoopInvariants& inv, std::optional<mlir::MlirOp> x_chunk) {
  const mlir::RankedTensorType logits_type = mlir::makeTensorType(
      builder.getContext(), {inv.chunk_size, inv.c_bound}, config.logits_dtype);
  mlir::MlirOp logits;
  if (inv.d_bound == 0) {
    if (inv.linear_bias_logits.has_value()) {
      mlir::MlirOp bias = *inv.linear_bias_logits;
      logits = mlir::stablehlo::BroadcastInDim(logits_type, bias, {1});
    } else {
      logits = MakeConstant(builder, 0.0, logits_type);
    }
  } else {
    ABSL_CHECK(x_chunk.has_value())  // CRASH_OK=internal invariant
        << "Expected x_chunk when d_bound > 0. This is a TorchTPU bug.";
    logits = BuildLinearDot(*x_chunk, inv.linear_weight, {1}, {1},
                            config.logits_dtype, config.precision);
    if (inv.linear_bias_logits.has_value()) {
      mlir::MlirOp bias = *inv.linear_bias_logits;
      mlir::MlirOp bias_bcast =
          mlir::stablehlo::BroadcastInDim(logits_type, bias, {1});
      logits = mlir::stablehlo::Add(logits, bias_bcast);
    }
  }

  if (inv.c_runtime.has_value()) {
    mlir::MlirOp neg_inf = MakeScalarConstant(
        builder, -std::numeric_limits<double>::infinity(), config.logits_dtype);
    logits =
        FillPastRuntimeSizes(logits, neg_inf, {std::nullopt, inv.c_runtime});
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp row_max,
                      BuildAMinMaxShlo(Dimensions{1}, ReductionMode::kDropDims,
                                       AMinMaxOp::kAmax, logits));
  mlir::MlirOp row_max_bcast =
      mlir::stablehlo::BroadcastInDim(logits_type, row_max, {0});
  mlir::MlirOp shifted = mlir::stablehlo::Subtract(logits, row_max_bcast);
  mlir::MlirOp exp_shifted = mlir::stablehlo::Exp(shifted);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp exp_shifted_sum,
                      CastIfNeeded(exp_shifted, config.reduce_dtype));
  exp_shifted_sum = ZeroPastColRuntime(builder, exp_shifted_sum, inv.c_runtime);
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp sumexp,
      BuildSumShlo(exp_shifted_sum, {1}, ReductionMode::kDropDims,
                   config.reduce_dtype));

  ChunkStats stats{.shifted = shifted};
  if (config.mode != LceMode::kNoReductionBwd) {
    stats.log_denom = mlir::stablehlo::Log(sumexp);
  }
  if (config.grad_mask.Any()) {
    mlir::MlirOp sumexp_bcast = mlir::stablehlo::BroadcastInDim(
        GetTensorTypeOrDie(exp_shifted_sum), sumexp, {0});
    stats.probs = mlir::stablehlo::Div(exp_shifted_sum, sumexp_bcast);
  }
  return stats;
}

absl::StatusOr<ChunkLossAndGrad> BuildChunkIndexLossAndGrad(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LceLoopInvariants& inv, ChunkStats stats, mlir::MlirOp offset,
    mlir::MlirOp zero_i32, const ChunkAccessMode mode) {
  mlir::MLIRContext& ctx = builder.getContext();
  mlir::MlirOp t_chunk =
      SliceChunk(inv.target_pad, offset, zero_i32, inv.chunk_size, mode);
  mlir::MlirOp w_chunk =
      SliceChunk(*inv.row_w, offset, zero_i32, inv.chunk_size, mode);
  mlir::MlirOp effective_mask =
      SliceChunk(*inv.active, offset, zero_i32, inv.chunk_size, mode);

  const mlir::ElementType idx_dtype =
      inv.use_i32_target ? mlir::ElementType::I32 : mlir::ElementType::I64;
  const mlir::RankedTensorType iota_type =
      mlir::makeTensorType(ctx, {inv.chunk_size, inv.c_bound}, idx_dtype);
  mlir::MlirOp col_iota = mlir::stablehlo::Iota(builder, iota_type, 1);
  mlir::MlirOp t_bcast =
      mlir::stablehlo::BroadcastInDim(iota_type, t_chunk, {0});
  mlir::MlirOp is_target_col = mlir::stablehlo::Compare(
      col_iota, t_bcast, mlir::stablehlo::ComparisonDirection::EQ);

  ChunkLossAndGrad out;
  if (stats.log_denom.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp shifted_loss,
                        CastIfNeeded(stats.shifted, config.reduce_dtype));
    mlir::MlirOp zero_2d = MakeConstantLike(shifted_loss, 0.0);
    mlir::MlirOp target_masked =
        mlir::stablehlo::Select(is_target_col, shifted_loss, zero_2d);
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp target_logit,
        BuildSumShlo(target_masked, {1}, ReductionMode::kDropDims,
                     config.reduce_dtype));
    mlir::MlirOp nll =
        mlir::stablehlo::Subtract(*stats.log_denom, target_logit);
    mlir::MlirOp per_row = mlir::stablehlo::Mul(nll, w_chunk);
    mlir::MlirOp zero_1d = MakeConstantLike(per_row, 0.0);
    out.per_row_loss =
        mlir::stablehlo::Select(effective_mask, per_row, zero_1d);
  }

  if (stats.probs.has_value()) {
    mlir::MlirOp probs = *stats.probs;
    mlir::MlirOp one_2d = MakeConstantLike(probs, 1.0);
    mlir::MlirOp probs_minus_one = mlir::stablehlo::Subtract(probs, one_2d);
    mlir::MlirOp raw_gl =
        mlir::stablehlo::Select(is_target_col, probs_minus_one, probs);
    mlir::MlirOp w_bcast = mlir::stablehlo::BroadcastInDim(
        GetTensorTypeOrDie(probs), w_chunk, {0});
    mlir::MlirOp grad_logits = mlir::stablehlo::Mul(raw_gl, w_bcast);
    grad_logits = MaskRows2D(builder, grad_logits, effective_mask);
    out.grad_logits = ZeroPastColRuntime(builder, grad_logits, inv.c_runtime);
  }
  return out;
}

absl::StatusOr<ChunkLossAndGrad> BuildChunkProbLossAndGrad(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LceLoopInvariants& inv, ChunkStats stats, mlir::MlirOp offset,
    mlir::MlirOp zero_i32, std::optional<mlir::MlirOp> row_valid,
    const ChunkAccessMode mode) {
  mlir::MLIRContext& ctx = builder.getContext();
  const mlir::RankedTensorType vec_type =
      mlir::makeTensorType(ctx, {inv.chunk_size}, config.reduce_dtype);
  const mlir::RankedTensorType mat_type = mlir::makeTensorType(
      ctx, {inv.chunk_size, inv.c_bound}, config.reduce_dtype);

  mlir::MlirOp pt_chunk =
      SliceChunk(inv.target_pad, offset, zero_i32, inv.chunk_size, mode);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp wt_chunk,
                      CastIfNeeded(pt_chunk, config.reduce_dtype));
  if (inv.weight_row.has_value()) {
    mlir::MlirOp weight_row = *inv.weight_row;
    mlir::MlirOp w_bcast =
        mlir::stablehlo::BroadcastInDim(mat_type, weight_row, {0, 1});
    wt_chunk = mlir::stablehlo::Mul(wt_chunk, w_bcast);
  }
  if (config.mode == LceMode::kNoReductionBwd) {
    mlir::MlirOp go_chunk = SliceChunk(*inv.grad_output_pad, offset, zero_i32,
                                       inv.chunk_size, mode);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp go_cast,
                        CastIfNeeded(go_chunk, config.reduce_dtype));
    mlir::MlirOp go_bcast =
        mlir::stablehlo::BroadcastInDim(mat_type, go_cast, {0});
    wt_chunk = mlir::stablehlo::Mul(wt_chunk, go_bcast);
  }
  wt_chunk = ZeroPastColRuntime(builder, wt_chunk, inv.c_runtime);
  if (row_valid.has_value()) {
    wt_chunk = MaskRows2D(builder, wt_chunk, *row_valid);
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp s,
                      BuildSumShlo(wt_chunk, {1}, ReductionMode::kDropDims,
                                   config.reduce_dtype));

  ChunkLossAndGrad out;
  if (stats.log_denom.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp shifted_sum,
                        CastIfNeeded(stats.shifted, config.reduce_dtype));
    // Mask -inf padded columns to 0.0 before multiplying by wt_chunk == 0.0
    // so 0.0 * (-inf) cannot produce NaN.
    shifted_sum = ZeroPastColRuntime(builder, shifted_sum, inv.c_runtime);
    mlir::MlirOp wt_shifted = mlir::stablehlo::Mul(wt_chunk, shifted_sum);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp target_term,
                        BuildSumShlo(wt_shifted, {1}, ReductionMode::kDropDims,
                                     config.reduce_dtype));
    mlir::MlirOp s_log_denom = mlir::stablehlo::Mul(s, *stats.log_denom);
    mlir::MlirOp per_row = mlir::stablehlo::Subtract(s_log_denom, target_term);
    if (inv.loss_scale.has_value()) {
      mlir::MlirOp loss_scale = *inv.loss_scale;
      mlir::MlirOp scale_bcast =
          mlir::stablehlo::BroadcastInDim(vec_type, loss_scale, {});
      per_row = mlir::stablehlo::Mul(per_row, scale_bcast);
    }
    if (row_valid.has_value()) {
      mlir::MlirOp zero_vec = MakeConstantLike(per_row, 0.0);
      per_row = mlir::stablehlo::Select(*row_valid, per_row, zero_vec);
    }
    out.per_row_loss = per_row;
  }

  if (stats.probs.has_value()) {
    mlir::MlirOp s_eff = s;
    mlir::MlirOp wt_eff = wt_chunk;
    if (inv.loss_scale.has_value()) {
      mlir::MlirOp loss_scale = *inv.loss_scale;
      mlir::MlirOp scale_vec =
          mlir::stablehlo::BroadcastInDim(vec_type, loss_scale, {});
      mlir::MlirOp scale_mat =
          mlir::stablehlo::BroadcastInDim(mat_type, loss_scale, {});
      s_eff = mlir::stablehlo::Mul(s, scale_vec);
      wt_eff = mlir::stablehlo::Mul(wt_chunk, scale_mat);
    }
    mlir::MlirOp s_bcast =
        mlir::stablehlo::BroadcastInDim(mat_type, s_eff, {0});
    mlir::MlirOp probs_s = mlir::stablehlo::Mul(*stats.probs, s_bcast);
    mlir::MlirOp grad_logits = mlir::stablehlo::Subtract(probs_s, wt_eff);
    if (row_valid.has_value()) {
      grad_logits = MaskRows2D(builder, grad_logits, *row_valid);
    }
    out.grad_logits = ZeroPastColRuntime(builder, grad_logits, inv.c_runtime);
  }
  return out;
}

absl::Status BuildChunkBackwardMatmuls(
    const LceBuildConfig& config, const LceLoopInvariants& inv,
    mlir::MlirOp grad_logits, std::optional<mlir::MlirOp> x_chunk,
    mlir::MlirOp offset, mlir::MlirOp zero_i32, const ChunkAccessMode mode,
    LceLoopState& state) {
  if (config.grad_mask.linear_bias) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp db_chunk,
                        BuildSumShlo(grad_logits, {0}, ReductionMode::kDropDims,
                                     config.reduce_dtype));
    state.grad_bias = (mode == ChunkAccessMode::kDirect)
                          ? db_chunk
                          : mlir::stablehlo::Add(*state.grad_bias, db_chunk);
  }
  if (inv.d_bound == 0 ||
      (!config.grad_mask.input && !config.grad_mask.linear_weight)) {
    return absl::OkStatus();
  }

  const mlir::ElementType bwd_mm_dtype =
      (config.acc_policy == LceAccPolicy::kAccurate && config.use_acc)
          ? config.acc_dtype
          : config.in_dtype;
  TT_ASSIGN_OR_RETURN(mlir::MlirOp gl_mm,
                      CastIfNeeded(grad_logits, bwd_mm_dtype));

  if (config.grad_mask.input) {
    mlir::MlirOp dx_acc = BuildLinearDot(gl_mm, inv.linear_weight, {1}, {0},
                                         config.reduce_dtype, config.precision);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp dx_chunk,
                        CastIfNeeded(dx_acc, config.in_dtype));
    state.grad_input =
        (mode == ChunkAccessMode::kDirect)
            ? dx_chunk
            : mlir::stablehlo::DynamicUpdateSlice(*state.grad_input, dx_chunk,
                                                  {offset, zero_i32});
  }
  if (config.grad_mask.linear_weight) {
    ABSL_CHECK(x_chunk.has_value())  // CRASH_OK=internal invariant
        << "Expected x_chunk when d_bound > 0. This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(mlir::MlirOp x_mm,
                        CastIfNeeded(*x_chunk, bwd_mm_dtype));
    mlir::MlirOp dw_acc = BuildLinearDot(gl_mm, x_mm, {0}, {0},
                                         config.reduce_dtype, config.precision);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp dw_chunk,
                        CastIfNeeded(dw_acc, config.grad_weight_acc_dtype));
    state.grad_weight =
        (mode == ChunkAccessMode::kDirect)
            ? dw_chunk
            : mlir::stablehlo::Add(*state.grad_weight, dw_chunk);
  }
  return absl::OkStatus();
}

absl::StatusOr<LceLoopState> ExecuteChunkStep(mlir::MlirBuilder& builder,
                                              const LceBuildConfig& config,
                                              const LceLoopInvariants& inv,
                                              LceLoopState state,
                                              mlir::MlirOp offset,
                                              const ChunkAccessMode mode) {
  mlir::MlirOp zero_i32 =
      MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
  std::optional<mlir::MlirOp> x_chunk;
  if (inv.d_bound > 0) {
    x_chunk = SliceChunk(inv.x_pad, offset, zero_i32, inv.chunk_size, mode);
  }

  TT_ASSIGN_OR_RETURN(const ChunkStats stats,
                      BuildChunkLogitsAndStats(builder, config, inv, x_chunk));

  ChunkLossAndGrad lg;
  if (config.target_kind == LceTargetKind::kClassIndices) {
    TT_ASSIGN_OR_RETURN(
        lg, BuildChunkIndexLossAndGrad(builder, config, inv, stats, offset,
                                       zero_i32, mode));
  } else {
    std::optional<mlir::MlirOp> row_valid =
        BuildChunkRowValid(builder, offset, inv);
    TT_ASSIGN_OR_RETURN(
        lg, BuildChunkProbLossAndGrad(builder, config, inv, stats, offset,
                                      zero_i32, row_valid, mode));
  }

  if (config.mode == LceMode::kScalarFwdGrad) {
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp chunk_loss,
        BuildSumShlo(*lg.per_row_loss, {0}, ReductionMode::kDropDims,
                     config.reduce_dtype));
    state.total_loss =
        (mode == ChunkAccessMode::kDirect)
            ? chunk_loss
            : mlir::stablehlo::Add(*state.total_loss, chunk_loss);
  } else if (config.mode == LceMode::kNoReductionFwd) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp row_loss_out,
                        CastIfNeeded(*lg.per_row_loss, config.in_dtype));
    state.per_sample_loss =
        (mode == ChunkAccessMode::kDirect)
            ? row_loss_out
            : mlir::stablehlo::DynamicUpdateSlice(*state.per_sample_loss,
                                                  row_loss_out, {offset});
  }

  if (lg.grad_logits.has_value()) {
    TT_RETURN_IF_ERROR(BuildChunkBackwardMatmuls(
        config, inv, *lg.grad_logits, x_chunk, offset, zero_i32, mode, state));
  }
  return state;
}

// -----------------------------------------------------------------------------
// While Loop Packaging & Output Finalization
// -----------------------------------------------------------------------------

absl::StatusOr<mlir::MlirOp> InitWriteOnlyBuffer(
    mlir::MlirBuilder& builder, const mlir::ElementType elem_type,
    const Dimensions& shape, const bool is_dynamic_batch) {
  if (!is_dynamic_batch) {
    return MakeUninitializedBuffer(
        builder, mlir::makeTensorType(builder.getContext(),
                                      AsArrayRef<int64_t>(shape), elem_type));
  }
  return MakeZeroTensor(builder, elem_type, shape);
}

absl::StatusOr<LceLoopState> InitLoopState(mlir::MlirBuilder& builder,
                                           const LceBuildConfig& config,
                                           const LceLoopInvariants& inv,
                                           const bool is_dynamic_batch) {
  LceLoopState state;
  // Static-batch runs overwrite every chunk of `per_sample_loss` and
  // `grad_input` via `DynamicUpdateSlice`; dynamic-batch runs keep zero
  // initialization so padding tail rows past `ceil(n_runtime / chunk) * chunk`
  // stay zero. Accumulators (`total_loss`, `grad_weight`, `grad_bias`) must
  // always start at zero.
  if (config.mode == LceMode::kScalarFwdGrad) {
    state.total_loss = MakeScalarConstant(builder, 0.0, config.reduce_dtype);
  } else if (config.mode == LceMode::kNoReductionFwd) {
    TT_ASSIGN_OR_RETURN(state.per_sample_loss,
                        InitWriteOnlyBuffer(builder, config.in_dtype,
                                            {inv.n_pad}, is_dynamic_batch));
  }
  if (config.grad_mask.input && inv.d_bound > 0) {
    TT_ASSIGN_OR_RETURN(
        state.grad_input,
        InitWriteOnlyBuffer(builder, config.in_dtype, {inv.n_pad, inv.d_bound},
                            is_dynamic_batch));
  }
  if (config.grad_mask.linear_weight && inv.d_bound > 0) {
    TT_ASSIGN_OR_RETURN(state.grad_weight,
                        MakeZeroTensor(builder, config.grad_weight_acc_dtype,
                                       {inv.c_bound, inv.d_bound}));
  }
  if (config.grad_mask.linear_bias) {
    TT_ASSIGN_OR_RETURN(
        state.grad_bias,
        MakeZeroTensor(builder, config.reduce_dtype, {inv.c_bound}));
  }
  return state;
}

[[nodiscard]] mlir::SmallVector<mlir::MlirOp> PackLoopArgs(
    mlir::MlirOp iter, const LceLoopState& state) {
  mlir::SmallVector<mlir::MlirOp> args{iter};
  for (const std::optional<mlir::MlirOp>* field :
       {&state.total_loss, &state.per_sample_loss, &state.grad_input,
        &state.grad_weight, &state.grad_bias}) {
    if (field->has_value()) args.push_back(**field);
  }
  return args;
}

[[nodiscard]] LceLoopState UnpackLoopArgs(
    mlir::SmallVectorImpl<mlir::MlirOp>& args,
    const LceLoopState& template_state) {
  LceLoopState out;
  size_t idx = 1;
  if (template_state.total_loss.has_value()) out.total_loss = args[idx++];
  if (template_state.per_sample_loss.has_value()) {
    out.per_sample_loss = args[idx++];
  }
  if (template_state.grad_input.has_value()) out.grad_input = args[idx++];
  if (template_state.grad_weight.has_value()) out.grad_weight = args[idx++];
  if (template_state.grad_bias.has_value()) out.grad_bias = args[idx++];
  return out;
}

absl::StatusOr<LceLoopState> RunChunkedLoop(mlir::MlirBuilder& builder,
                                            const LceBuildConfig& config,
                                            const LceLoopInvariants& inv,
                                            const bool is_dynamic_batch) {
  if (inv.num_chunks == 1) {
    mlir::MlirOp zero_i32 =
        MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
    return ExecuteChunkStep(builder, config, inv, LceLoopState{}, zero_i32,
                            ChunkAccessMode::kDirect);
  }

  TT_ASSIGN_OR_RETURN(const LceLoopState init_state,
                      InitLoopState(builder, config, inv, is_dynamic_batch));
  mlir::MlirOp init_iter =
      MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
  mlir::SmallVector<mlir::MlirOp> init_args =
      PackLoopArgs(init_iter, init_state);

  absl::Status body_status = absl::OkStatus();
  mlir::SmallVector<mlir::MlirOp> loop_results = mlir::stablehlo::While(
      builder, init_args,
      [&inv, is_dynamic_batch](
          mlir::RegionBuilder& cond) {  // REF_CAPTURE_OK=called synchronously
        mlir::SmallVector<mlir::MlirOp> args = mlir::stablehlo::Arguments(
            cond, cond.getOp<mlir::stablehlo::WhileOp>());
        mlir::MlirOp limit = MakeScalarConstant(
            cond, static_cast<int32_t>(inv.num_chunks), mlir::ElementType::I32);
        mlir::MlirOp cond_val = mlir::stablehlo::Compare(
            args[0], limit, mlir::stablehlo::ComparisonDirection::LT);
        if (is_dynamic_batch) {
          mlir::MlirOp chunk_i32 =
              MakeScalarConstant(cond, static_cast<int32_t>(inv.chunk_size),
                                 mlir::ElementType::I32);
          mlir::MlirOp offset = mlir::stablehlo::Mul(args[0], chunk_i32);
          mlir::MlirOp n_rt = RebindOp(cond, inv.n_runtime_i32);
          mlir::MlirOp cond_n = mlir::stablehlo::Compare(
              offset, n_rt, mlir::stablehlo::ComparisonDirection::LT);
          cond_val = mlir::stablehlo::And(cond_val, cond_n);
        }
        mlir::stablehlo::Return(cond, cond_val);
      },
      [&config, &inv, &init_state,
       &body_status](  // REF_CAPTURE_OK=called synchronously
          mlir::RegionBuilder& body) {
        mlir::SmallVector<mlir::MlirOp> args = mlir::stablehlo::Arguments(
            body, body.getOp<mlir::stablehlo::WhileOp>());
        mlir::MlirOp iter = args[0];
        mlir::MlirOp chunk_i32 = MakeScalarConstant(
            body, static_cast<int32_t>(inv.chunk_size), mlir::ElementType::I32);
        mlir::MlirOp offset = mlir::stablehlo::Mul(iter, chunk_i32);
        mlir::MlirOp one_i32 =
            MakeScalarConstant(body, int32_t{1}, mlir::ElementType::I32);
        mlir::MlirOp next_iter = mlir::stablehlo::Add(iter, one_i32);

        const LceLoopInvariants body_inv = RebindInvariants(body, inv);
        const LceLoopState curr_state = UnpackLoopArgs(args, init_state);
        absl::StatusOr<LceLoopState> next_state =
            ExecuteChunkStep(body, config, body_inv, curr_state, offset,
                             ChunkAccessMode::kDynamicSlice);
        if (!next_state.ok()) {
          body_status = next_state.status();
          mlir::stablehlo::Return(body, args);
          return;
        }
        mlir::stablehlo::Return(body, PackLoopArgs(next_iter, *next_state));
      });
  TT_RETURN_IF_ERROR(body_status);
  return UnpackLoopArgs(loop_results, init_state);
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> FinalizeLceOutputs(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const SanitizedLceInputs& in, const LceLoopInvariants& inv,
    const LceLoopState& state) {
  if (config.mode == LceMode::kNoReductionFwd) {
    mlir::MlirOp loss = *state.per_sample_loss;
    if (inv.n_pad > inv.n_bound) {
      loss = mlir::stablehlo::Slice(loss, {0}, {inv.n_bound}, {1});
    }
    return mlir::SmallVector<mlir::MlirOp>{
        RestoreDynamicDimSizes(loss, {in.input_n_runtime})};
  }

  mlir::MlirOp grad_input;
  if (!config.grad_mask.input) {
    TT_ASSIGN_OR_RETURN(grad_input,
                        MakeZeroTensor(builder, config.in_dtype, {0, 0}));
  } else if (inv.d_bound == 0) {
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp empty_gi,
        MakeZeroTensor(builder, config.in_dtype, {inv.n_bound, 0}));
    grad_input = RestoreDynamicDimSizes(
        empty_gi, {in.input_n_runtime, in.input_d_runtime});
  } else {
    grad_input = *state.grad_input;
    if (inv.n_pad > inv.n_bound) {
      grad_input = mlir::stablehlo::Slice(grad_input, {0, 0},
                                          {inv.n_bound, inv.d_bound}, {1, 1});
    }
    grad_input = RestoreDynamicDimSizes(
        grad_input, {in.input_n_runtime, in.input_d_runtime});
  }

  mlir::MlirOp grad_weight;
  if (!config.grad_mask.linear_weight) {
    TT_ASSIGN_OR_RETURN(grad_weight,
                        MakeZeroTensor(builder, config.in_dtype, {0, 0}));
  } else if (inv.d_bound == 0) {
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp empty_gw,
        MakeZeroTensor(builder, config.in_dtype, {inv.c_bound, in.lw_d_bound}));
    grad_weight =
        RestoreDynamicDimSizes(empty_gw, {in.lw_c_runtime, in.lw_d_runtime});
  } else {
    TT_ASSIGN_OR_RETURN(grad_weight,
                        CastIfNeeded(*state.grad_weight, config.in_dtype));
    if (in.lw_d_bound != inv.d_bound) {
      mlir::MlirOp zero_in = MakeScalarConstant(builder, 0.0, config.in_dtype);
      grad_weight = AlignStaticDim(grad_weight, 1, in.lw_d_bound, zero_in);
    }
    grad_weight =
        RestoreDynamicDimSizes(grad_weight, {in.lw_c_runtime, in.lw_d_runtime});
  }

  mlir::MlirOp grad_bias;
  if (!config.grad_mask.linear_bias) {
    TT_ASSIGN_OR_RETURN(grad_bias,
                        MakeZeroTensor(builder, config.in_dtype, {0}));
  } else {
    TT_ASSIGN_OR_RETURN(grad_bias,
                        CastIfNeeded(*state.grad_bias, config.in_dtype));
    grad_bias = RestoreDynamicDimSizes(grad_bias, {in.lw_c_runtime});
  }

  if (config.mode == LceMode::kNoReductionBwd) {
    return mlir::SmallVector<mlir::MlirOp>{grad_input, grad_weight, grad_bias};
  }

  mlir::MlirOp total_loss = *state.total_loss;
  if (config.reduction == LceReduction::kMean && in.n_runtime.has_value()) {
    mlir::MlirOp n_rt = *in.n_runtime;
    mlir::MlirOp zero_i32 =
        MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
    mlir::MlirOp n_is_zero = mlir::stablehlo::Compare(
        n_rt, zero_i32, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp nan_loss = MakeScalarConstant(
        builder, std::numeric_limits<double>::quiet_NaN(), config.reduce_dtype);
    total_loss = mlir::stablehlo::Select(n_is_zero, nan_loss, total_loss);
  }
  TT_ASSIGN_OR_RETURN(mlir::MlirOp loss_out,
                      CastIfNeeded(total_loss, config.in_dtype));
  return mlir::SmallVector<mlir::MlirOp>{loss_out, grad_input, grad_weight,
                                         grad_bias};
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>>
BuildLinearCrossEntropyChunkedShlo(absl::Span<mlir::MlirOp> raw_inputs,
                                   mlir::MlirBuilder& builder,
                                   const LceBuildConfig& config) {
  for (mlir::MlirOp raw_input : raw_inputs) {
    TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(raw_input));
  }
  TT_ASSIGN_OR_RETURN(const SanitizedLceInputs in,
                      SanitizeDynamicInputs(builder, raw_inputs, config));
  if (in.n_bound == 0) {
    return BuildEmptyBatchOutputs(builder, config, in);
  }
  TT_ASSIGN_OR_RETURN(const LceLoopInvariants inv,
                      PrepareLoopInvariants(builder, config, in));
  TT_ASSIGN_OR_RETURN(
      const LceLoopState final_state,
      RunChunkedLoop(builder, config, inv, in.n_runtime.has_value()));
  return FinalizeLceOutputs(builder, config, in, inv, final_state);
}

// -----------------------------------------------------------------------------
// Dispatch Helpers & AutogradPrivateUse1
// -----------------------------------------------------------------------------

template <size_t kNumOutputs>
absl::StatusOr<std::array<at::Tensor, kNumOutputs>> DispatchLce(
    const LceMode mode, const at::Tensor& input,
    const at::Tensor& linear_weight, const at::Tensor& target,
    const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& grad_output,
    const std::optional<std::string_view> reduction_str,
    const c10::SymInt ignore_index, const double label_smoothing,
    const c10::SymInt batch_chunk_size, const std::string_view acc_policy,
    const at::ScalarType acc_dtype, const LceGradMask grad_mask,
    OpParamCacheKeys param_keys) {
  const std::optional<at::Tensor> sanitized_bias =
      SanitizeOptionalTensor(linear_bias);
  const std::optional<at::Tensor> sanitized_weight =
      SanitizeOptionalTensor(weight);
  TT_ASSIGN_OR_RETURN(
      const ValidatedLceParams validated,
      ValidateLinearCrossEntropyInputs(
          mode, input, linear_weight, target, sanitized_bias, sanitized_weight,
          grad_output, reduction_str, ignore_index, label_smoothing,
          batch_chunk_size, acc_policy, acc_dtype));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType in_dtype_mlir,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType acc_dtype_mlir,
                      ConvertTo<mlir::ElementType>(acc_dtype));
  const mlir::stablehlo::Precision precision = GetAndAddPrecisionTo(param_keys);

  std::vector<at::Tensor> tensors;
  tensors.reserve(6);
  tensors.push_back(input);
  tensors.push_back(linear_weight);
  tensors.push_back(target);
  LceInputSlots slots;
  if (sanitized_bias.has_value()) {
    slots.linear_bias = static_cast<int>(tensors.size());
    tensors.push_back(*sanitized_bias);
  }
  if (sanitized_weight.has_value()) {
    slots.weight = static_cast<int>(tensors.size());
    tensors.push_back(*sanitized_weight);
  }
  if (grad_output.has_value()) {
    slots.grad_output = static_cast<int>(tensors.size());
    tensors.push_back(*grad_output);
  }

  const bool use_acc = (acc_dtype_mlir != in_dtype_mlir);
  const LceBuildConfig config{
      .mode = mode,
      .reduction = validated.reduction,
      .acc_policy = validated.acc_policy,
      .target_kind = validated.target_kind,
      .in_dtype = in_dtype_mlir,
      .acc_dtype = acc_dtype_mlir,
      .logits_dtype =
          (use_acc && !(in_dtype_mlir == mlir::ElementType::F16 &&
                        validated.acc_policy == LceAccPolicy::kCompact))
              ? acc_dtype_mlir
              : in_dtype_mlir,
      // Floor fp16 reductions and softmax normalization to f32 even when
      // acc_dtype == f16 to prevent fp16 overflow (> 65504) on large
      // vocabularies and large batches.
      .reduce_dtype = (in_dtype_mlir == mlir::ElementType::F16)
                          ? mlir::ElementType::F32
                          : acc_dtype_mlir,
      .grad_weight_acc_dtype =
          (use_acc && validated.acc_policy == LceAccPolicy::kAccurate)
              ? acc_dtype_mlir
              : in_dtype_mlir,
      .use_acc = use_acc,
      .precision = precision,
      .ignore_index = validated.ignore_index,
      .batch_chunk_size = validated.batch_chunk_size,
      .grad_mask = grad_mask,
      .slots = slots,
  };

  if constexpr (kNumOutputs == 1) {
    const Dimensions out_dims = {validated.num_batches};
    auto op_builder =
        [config](absl::Span<mlir::MlirOp> inputs,
                 mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
      TT_ASSIGN_OR_RETURN(
          mlir::SmallVector<mlir::MlirOp> res,
          BuildLinearCrossEntropyChunkedShlo(inputs, builder, config));
      return res[0];
    };
    TT_ASSIGN_OR_RETURN(DeviceBufferRef buf,
                        (DispatchOp<kDynamicSize, 1>(
                            std::move(op_builder), tensors,
                            {.out_dtype = in_dtype_mlir,
                             .out_dims = out_dims,
                             .op_param_cache_keys = std::move(param_keys)})));
    return std::array<at::Tensor, 1>{MakeTensor(std::move(buf))};
  } else {
    const Dimensions gi_dims =
        grad_mask.input
            ? Dimensions{validated.num_batches, validated.in_features}
            : Dimensions{0, 0};
    const Dimensions gw_dims =
        grad_mask.linear_weight
            ? Dimensions{validated.num_classes, validated.lw_in_features}
            : Dimensions{0, 0};
    const Dimensions gb_dims = grad_mask.linear_bias
                                   ? Dimensions{validated.num_classes}
                                   : Dimensions{0};
    const Dimensions loss_dims = {};

    std::array<mlir::ElementType, kNumOutputs> out_dtypes;
    out_dtypes.fill(in_dtype_mlir);
    std::array<absl::Span<const int64_t>, kNumOutputs> out_dims_list;
    if constexpr (kNumOutputs == 4) {
      out_dims_list = {loss_dims, gi_dims, gw_dims, gb_dims};
    } else {
      out_dims_list = {gi_dims, gw_dims, gb_dims};
    }

    auto op_builder = [config](absl::Span<mlir::MlirOp> inputs,
                               mlir::MlirBuilder& builder)
        -> absl::StatusOr<MlirOpResults<kNumOutputs>> {
      TT_ASSIGN_OR_RETURN(
          mlir::SmallVector<mlir::MlirOp> res,
          BuildLinearCrossEntropyChunkedShlo(inputs, builder, config));
      MlirOpResults<kNumOutputs> out;
      for (size_t i = 0; i < kNumOutputs; ++i) {
        out[i] = res[i];
      }
      return out;
    };
    TT_ASSIGN_OR_RETURN((std::array<DeviceBufferRef, kNumOutputs> bufs),
                        (DispatchOp<kDynamicSize, kNumOutputs>(
                            std::move(op_builder), tensors,
                            {.out_dtypes = out_dtypes,
                             .out_dims_list = out_dims_list,
                             .op_param_cache_keys = std::move(param_keys)})));
    std::array<at::Tensor, kNumOutputs> out;
    for (size_t i = 0; i < kNumOutputs; ++i) {
      out[i] = MakeTensor(std::move(bufs[i]));
    }
    return out;
  }
}

[[nodiscard]] at::Tensor DispatchNoReductionForwardOp(
    const at::Tensor& input, const at::Tensor& linear_weight,
    const at::Tensor& target, const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, const c10::SymInt ignore_index,
    const c10::SymInt batch_chunk_size, const std::string_view acc_policy,
    const at::ScalarType acc_dtype) {
  static const absl::NoDestructor op(
      at::Dispatcher::singleton()
          .findSchemaOrThrow(
              "torch_nn::_linear_cross_entropy_batch_chunked_no_reduction", "")
          .typed<at::Tensor(const at::Tensor&, const at::Tensor&,
                            const at::Tensor&, const std::optional<at::Tensor>&,
                            const std::optional<at::Tensor>&, c10::SymInt,
                            c10::SymInt, std::string_view, at::ScalarType)>());
  return op->call(input, linear_weight, target, linear_bias, weight,
                  ignore_index, batch_chunk_size, acc_policy, acc_dtype);
}

void ThrowUnsupportedTargetGrad() {
  TT_KERNEL(OpName::kLinearCrossEntropyBatchChunkedNoReduction, _, (), {
    TT_CHECK_THROW(false, error::kInvalidArgument)
        << "target gradient is not supported in chunked linear_cross_entropy";
  });
}

struct LinearCrossEntropyNoReductionFunction
    : public torch::autograd::Function<LinearCrossEntropyNoReductionFunction> {
  static at::Tensor forward(
      torch::autograd::AutogradContext* ctx, const at::Tensor& input,
      const at::Tensor& linear_weight, const at::Tensor& target,
      const std::optional<at::Tensor>& linear_bias,
      const std::optional<at::Tensor>& weight, const c10::SymInt ignore_index,
      const c10::SymInt batch_chunk_size, const std::string_view acc_policy,
      const at::ScalarType acc_dtype) {
    const std::optional<at::Tensor> sanitized_bias =
        SanitizeOptionalTensor(linear_bias);
    const std::optional<at::Tensor> sanitized_weight =
        SanitizeOptionalTensor(weight);
    at::Tensor loss;  // UNINITIALIZED_TENSOR_OK=assigned immediately below.
    {
      at::AutoDispatchBelowADInplaceOrView guard;
      loss = DispatchNoReductionForwardOp(
          input, linear_weight, target, sanitized_bias, sanitized_weight,
          ignore_index, batch_chunk_size, acc_policy, acc_dtype);
    }
    ctx->save_for_backward({
        input.detach(),
        linear_weight.detach(),
        target,
        sanitized_bias.has_value() ? sanitized_bias->detach() : at::Tensor(),
        sanitized_weight.has_value() ? sanitized_weight->detach()
                                     : at::Tensor(),
    });
    ctx->saved_data["ignore_index"] = c10::IValue(ignore_index);
    ctx->saved_data["batch_chunk_size"] = c10::IValue(batch_chunk_size);
    ctx->saved_data["acc_policy"] = std::string(acc_policy);
    ctx->saved_data["acc_dtype"] = static_cast<int64_t>(acc_dtype);
    ctx->saved_data["has_linear_bias"] = sanitized_bias.has_value();
    ctx->saved_data["has_weight"] = sanitized_weight.has_value();
    return loss;
  }

  static torch::autograd::variable_list backward(
      torch::autograd::AutogradContext* ctx,
      torch::autograd::variable_list grad_outputs) {
    if (ctx->needs_input_grad(2)) {
      ThrowUnsupportedTargetGrad();
    }
    const bool has_linear_bias = ctx->saved_data["has_linear_bias"].toBool();
    const bool has_weight = ctx->saved_data["has_weight"].toBool();
    const bool compute_input_grad = ctx->needs_input_grad(0);
    const bool compute_weight_grad = ctx->needs_input_grad(1);
    const bool compute_bias_grad = has_linear_bias && ctx->needs_input_grad(3);

    torch::autograd::variable_list result(9);
    if (grad_outputs.empty() || !grad_outputs[0].defined() ||
        !(compute_input_grad || compute_weight_grad || compute_bias_grad)) {
      return result;
    }

    const torch::autograd::variable_list saved = ctx->get_saved_variables();
    const std::optional<at::Tensor> linear_bias =
        has_linear_bias ? std::optional<at::Tensor>(saved[3]) : std::nullopt;
    const std::optional<at::Tensor> weight =
        has_weight ? std::optional<at::Tensor>(saved[4]) : std::nullopt;

    static const absl::NoDestructor bwd_op(
        at::Dispatcher::singleton()
            .findSchemaOrThrow(
                "tpu::_linear_cross_entropy_batch_chunked_no_reduction_"
                "backward",
                "")
            .typed<std::tuple<at::Tensor, at::Tensor, at::Tensor>(
                const at::Tensor&, const at::Tensor&, const at::Tensor&,
                const at::Tensor&, const std::optional<at::Tensor>&,
                const std::optional<at::Tensor>&, c10::SymInt, c10::SymInt,
                std::string_view, at::ScalarType, bool, bool, bool)>());
    std::tuple<at::Tensor, at::Tensor, at::Tensor> grads;
    {
      at::AutoDispatchBelowADInplaceOrView guard;
      grads = bwd_op->call(
          grad_outputs[0], saved[0], saved[1], saved[2], linear_bias, weight,
          ctx->saved_data["ignore_index"].toSymInt(),
          ctx->saved_data["batch_chunk_size"].toSymInt(),
          ctx->saved_data["acc_policy"].toStringRef(),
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

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
TorchNnLinearCrossEntropyBatchChunked(
    const at::Tensor& input, const at::Tensor& linear_weight,
    const at::Tensor& target, const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, const std::string_view reduction,
    const c10::SymInt ignore_index, const double label_smoothing,
    const c10::SymInt batch_chunk_size, const std::string_view acc_policy,
    const at::ScalarType acc_dtype, const bool allow_retain_graph,
    const bool compute_input_grad, const bool compute_linear_weight_grad,
    const bool compute_linear_bias_grad) {
  TT_KERNEL(
      OpName::kLinearCrossEntropyBatchChunked, param_keys,
      (input, linear_weight, target, linear_bias, weight, reduction,
       ignore_index, IgnoreInCacheKey(label_smoothing, "Doesn't affect SHLO"),
       batch_chunk_size, acc_policy, acc_dtype,
       IgnoreInCacheKey(allow_retain_graph, "Doesn't affect SHLO"),
       compute_input_grad, compute_linear_weight_grad,
       compute_linear_bias_grad),
      {
        TT_ASSIGN_OR_THROW(
            (std::array<at::Tensor, 4> out),
            DispatchLce<4>(LceMode::kScalarFwdGrad, input, linear_weight,
                           target, linear_bias, weight, std::nullopt, reduction,
                           ignore_index, label_smoothing, batch_chunk_size,
                           acc_policy, acc_dtype,
                           {.input = compute_input_grad,
                            .linear_weight = compute_linear_weight_grad,
                            .linear_bias = compute_linear_bias_grad},
                           std::move(param_keys)));
        return {std::move(out[0]), std::move(out[1]), std::move(out[2]),
                std::move(out[3])};
      });
}

at::Tensor TorchNnLinearCrossEntropyBatchChunkedNoReduction(
    const at::Tensor& input, const at::Tensor& linear_weight,
    const at::Tensor& target, const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, const c10::SymInt ignore_index,
    const c10::SymInt batch_chunk_size, const std::string_view acc_policy,
    const at::ScalarType acc_dtype) {
  TT_KERNEL(OpName::kLinearCrossEntropyBatchChunkedNoReduction, param_keys,
            (input, linear_weight, target, linear_bias, weight, ignore_index,
             batch_chunk_size, acc_policy, acc_dtype),
            {
              TT_ASSIGN_OR_THROW(
                  (std::array<at::Tensor, 1> out),
                  DispatchLce<1>(LceMode::kNoReductionFwd, input, linear_weight,
                                 target, linear_bias, weight, std::nullopt,
                                 std::nullopt, ignore_index, 0.0,
                                 batch_chunk_size, acc_policy, acc_dtype,
                                 LceGradMask{}, std::move(param_keys)));
              return std::move(out[0]);
            });
}

at::Tensor TorchNnLinearCrossEntropyBatchChunkedNoReductionAutograd(
    const at::Tensor& input, const at::Tensor& linear_weight,
    const at::Tensor& target, const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, const c10::SymInt ignore_index,
    const c10::SymInt batch_chunk_size, const std::string_view acc_policy,
    const at::ScalarType acc_dtype) {
  const bool has_fw_grad = torch::autograd::isFwGradDefined(input) ||
                           torch::autograd::isFwGradDefined(linear_weight) ||
                           torch::autograd::isFwGradDefined(target) ||
                           torch::autograd::isFwGradDefined(linear_bias) ||
                           torch::autograd::isFwGradDefined(weight);
  if (!has_fw_grad && !torch::autograd::compute_requires_grad(
                          input, linear_weight, target, linear_bias, weight)) {
    at::AutoDispatchBelowADInplaceOrView guard;
    return DispatchNoReductionForwardOp(
        input, linear_weight, target, linear_bias, weight, ignore_index,
        batch_chunk_size, acc_policy, acc_dtype);
  }
  return LinearCrossEntropyNoReductionFunction::apply(
      input, linear_weight, target, linear_bias, weight, ignore_index,
      batch_chunk_size, acc_policy, acc_dtype);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
TpuLinearCrossEntropyBatchChunkedNoReductionBackward(
    const at::Tensor& grad_output, const at::Tensor& input,
    const at::Tensor& linear_weight, const at::Tensor& target,
    const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, const c10::SymInt ignore_index,
    const c10::SymInt batch_chunk_size, const std::string_view acc_policy,
    const at::ScalarType acc_dtype, const bool compute_input_grad,
    const bool compute_linear_weight_grad,
    const bool compute_linear_bias_grad) {
  TT_KERNEL(OpName::kTpuLinearCrossEntropyBatchChunkedNoReductionBackward,
            param_keys,
            (grad_output, input, linear_weight, target, linear_bias, weight,
             ignore_index, batch_chunk_size, acc_policy, acc_dtype,
             compute_input_grad, compute_linear_weight_grad,
             compute_linear_bias_grad),
            {
              TT_ASSIGN_OR_THROW(
                  (std::array<at::Tensor, 3> out),
                  DispatchLce<3>(LceMode::kNoReductionBwd, input, linear_weight,
                                 target, linear_bias, weight, grad_output,
                                 std::nullopt, ignore_index, 0.0,
                                 batch_chunk_size, acc_policy, acc_dtype,
                                 {.input = compute_input_grad,
                                  .linear_weight = compute_linear_weight_grad,
                                  .linear_bias = compute_linear_bias_grad},
                                 std::move(param_keys)));
              return {std::move(out[0]), std::move(out[1]), std::move(out[2])};
            });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor>
MetaTpuLinearCrossEntropyBatchChunkedNoReductionBackward(
    const at::Tensor& /*grad_output*/, const at::Tensor& input,
    const at::Tensor& linear_weight, const at::Tensor& /*target*/,
    const std::optional<at::Tensor>& /*linear_bias*/,
    const std::optional<at::Tensor>& /*weight*/,
    const c10::SymInt /*ignore_index*/, const c10::SymInt /*batch_chunk_size*/,
    const std::string_view /*acc_policy*/, const at::ScalarType /*acc_dtype*/,
    const bool compute_input_grad, const bool compute_linear_weight_grad,
    const bool compute_linear_bias_grad) {
  at::Tensor grad_input =
      compute_input_grad ? at::empty_symint(input.sym_sizes(), input.options())
                         : at::empty({0, 0}, input.options());
  at::Tensor grad_linear_weight =
      compute_linear_weight_grad
          ? at::empty_symint(linear_weight.sym_sizes(), input.options())
          : at::empty({0, 0}, input.options());
  at::Tensor grad_linear_bias =
      compute_linear_bias_grad
          ? at::empty_symint({linear_weight.sym_size(0)}, input.options())
          : at::empty({0}, input.options());
  return {std::move(grad_input), std::move(grad_linear_weight),
          std::move(grad_linear_bias)};
}

#endif  // TT_TORCH_VERSION_GE(2, 14)

}  // namespace torch_tpu
