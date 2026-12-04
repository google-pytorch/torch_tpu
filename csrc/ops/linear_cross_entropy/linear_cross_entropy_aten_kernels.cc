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
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/SymInt.h"
#include "c10/core/SymIntArrayRef.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/const_tensor.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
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
namespace {

enum class LceMode { kScalarFwdGrad, kNoReductionFwd, kNoReductionBwd };
enum class LceReduction { kMean, kSum, kNone };
enum class LceAccPolicy { kCompact, kAccurate };
enum class LceTargetKind { kClassIndices, kProbabilities };
enum class ChunkAccessMode { kDirect, kDynamicSlice };
enum class BatchSizeKind { kStatic, kDynamic };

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
  mlir::stablehlo::Precision precision{};
  int64_t ignore_index = -100;
  int64_t batch_chunk_size = 1;
  LceGradMask grad_mask;
  LceInputSlots slots;
};

struct LcePrecisionLayout {
  mlir::ElementType in_dtype = mlir::ElementType::F32;
  mlir::ElementType acc_dtype = mlir::ElementType::F32;
  mlir::ElementType logits_dtype = mlir::ElementType::F32;
  mlir::ElementType reduce_dtype = mlir::ElementType::F32;
  mlir::ElementType grad_weight_acc_dtype = mlir::ElementType::F32;
  bool use_acc = false;
};

struct ValidatedLceParams {
  LceReduction reduction = LceReduction::kMean;
  LceAccPolicy acc_policy = LceAccPolicy::kCompact;
  LceTargetKind target_kind = LceTargetKind::kClassIndices;
  int64_t num_batches = 0;
  int64_t in_features = 0;
  int64_t num_classes = 0;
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
  std::optional<mlir::MlirOp> n_runtime;
  std::optional<mlir::MlirOp> d_runtime;
  std::optional<mlir::MlirOp> c_runtime;
  int64_t n_bound = 0;
  int64_t d_bound = 0;
  int64_t c_bound = 0;
};

struct LceLoopInvariants {
  mlir::MlirOp x_pad;
  mlir::MlirOp linear_weight;
  std::optional<mlir::MlirOp> linear_bias_logits;
  mlir::MlirOp target_pad;
  std::optional<mlir::MlirOp> grad_output_pad;
  std::optional<mlir::MlirOp> row_w;
  std::optional<mlir::MlirOp> active;
  std::optional<mlir::MlirOp> d_is_zero;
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
  mlir::MlirOp exp_shifted_sum;
  mlir::MlirOp sumexp;
  std::optional<mlir::MlirOp> log_denom;
};

struct ChunkLossAndGrad {
  std::optional<mlir::MlirOp> per_row_loss;
  std::optional<mlir::MlirOp> grad_logits;
};

// -----------------------------------------------------------------------------
// Input Validation
// -----------------------------------------------------------------------------

absl::Status ValidateTpuDevice(const ConstTensor& tensor) {
  const std::optional<c10::Device> device = tensor.device();
  TT_RET_CHECK(
      device.has_value() && device->type() == GetPrivateUse1DeviceType(),
      error::kInvalidArgument)
      << "expected tensor to be on " << GetPrivateUse1DeviceDebugName()
      << ", got " << (device.has_value() ? device->str() : "undefined");
  return absl::OkStatus();
}

absl::Status ValidateLceDevices(const ConstTensor& input,
                                const ConstTensor& linear_weight,
                                const ConstTensor& target,
                                const std::optional<ConstTensor>& linear_bias,
                                const std::optional<ConstTensor>& weight,
                                const std::optional<ConstTensor>& grad_output) {
  TT_RETURN_IF_ERROR(ValidateTpuDevice(input));
  TT_RETURN_IF_ERROR(ValidateTpuDevice(linear_weight));
  TT_RETURN_IF_ERROR(ValidateTpuDevice(target));
  if (linear_bias.has_value()) {
    TT_RETURN_IF_ERROR(ValidateTpuDevice(*linear_bias));
  }
  if (weight.has_value()) {
    TT_RETURN_IF_ERROR(ValidateTpuDevice(*weight));
  }
  if (grad_output.has_value()) {
    TT_RETURN_IF_ERROR(ValidateTpuDevice(*grad_output));
  }
  return absl::OkStatus();
}

absl::Status ValidateOptionalTensorDtypes(
    const at::ScalarType in_dtype,
    const std::optional<ConstTensor>& linear_bias,
    const std::optional<ConstTensor>& weight,
    const std::optional<ConstTensor>& grad_output) {
  if (linear_bias.has_value()) {
    TT_RET_CHECK(linear_bias->scalar_type() == in_dtype,
                 error::kInvalidArgument)
        << "expected linear_bias dtype to match input dtype "
        << ToString(in_dtype) << ", got "
        << ToString(linear_bias->scalar_type());
  }
  if (weight.has_value()) {
    TT_RET_CHECK(weight->scalar_type() == in_dtype, error::kInvalidArgument)
        << "expected weight dtype to match input dtype " << ToString(in_dtype)
        << ", got " << ToString(weight->scalar_type());
  }
  if (grad_output.has_value()) {
    TT_RET_CHECK(grad_output->scalar_type() == in_dtype,
                 error::kInvalidArgument)
        << "expected grad_output dtype to match input dtype "
        << ToString(in_dtype) << ", got "
        << ToString(grad_output->scalar_type());
  }
  return absl::OkStatus();
}

absl::StatusOr<LceTargetKind> ValidateLceDtypes(
    const ConstTensor& input, const ConstTensor& linear_weight,
    const ConstTensor& target, const std::optional<ConstTensor>& linear_bias,
    const std::optional<ConstTensor>& weight,
    const std::optional<ConstTensor>& grad_output,
    const at::ScalarType acc_dtype) {
  const at::ScalarType in_dtype = input.scalar_type();
  TT_RET_CHECK(input.is_floating_point(), error::kInvalidArgument)
      << "expected input to have floating point dtype, got "
      << ToString(in_dtype);
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(in_dtype));
  TT_RET_CHECK(linear_weight.scalar_type() == in_dtype, error::kInvalidArgument)
      << "expected linear_weight dtype to match input dtype "
      << ToString(in_dtype) << ", got "
      << ToString(linear_weight.scalar_type());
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
  TT_RETURN_IF_ERROR(
      ValidateOptionalTensorDtypes(in_dtype, linear_bias, weight, grad_output));
  return is_prob_target ? LceTargetKind::kProbabilities
                        : LceTargetKind::kClassIndices;
}

absl::StatusOr<LceReduction> ParseScalarReduction(
    const std::string_view reduction) {
  if (reduction == "mean") {
    return LceReduction::kMean;
  }
  if (reduction == "sum") {
    return LceReduction::kSum;
  }
  return TT_ERROR(error::kInvalidArgument)
         << "expected reduction to be 'mean' or 'sum', got '" << reduction
         << "'";
}

absl::StatusOr<LceAccPolicy> ParseAccPolicy(const std::string_view acc_policy) {
  if (acc_policy == "compact") {
    return LceAccPolicy::kCompact;
  }
  if (acc_policy == "accurate") {
    return LceAccPolicy::kAccurate;
  }
  return TT_ERROR(error::kInvalidArgument)
         << "expected acc_policy to be 'compact' or 'accurate', got '"
         << acc_policy << "'";
}

absl::Status ValidateLceTargetShape(const ConstTensor& target,
                                    const LceTargetKind target_kind,
                                    const int64_t num_batches,
                                    const int64_t num_classes) {
  TT_ASSIGN_OR_RETURN(const c10::SymIntArrayRef target_sym_sizes,
                      target.sym_sizes());
  TT_ASSIGN_OR_RETURN(const Dimensions target_dims,
                      ConcreteSizeToDimensions(target_sym_sizes));
  switch (target_kind) {
    case LceTargetKind::kProbabilities: {
      const Dimensions expected_dims = {num_batches, num_classes};
      TT_RET_CHECK(target_dims == expected_dims, error::kInvalidArgument)
          << "expected probability target shape " << ToString(expected_dims)
          << ", got " << ToString(target_dims);
      return absl::OkStatus();
    }
    case LceTargetKind::kClassIndices: {
      TT_RET_CHECK(target_dims.size() == 1, error::kInvalidArgument)
          << "expected target to be 1D for class indices, got "
          << target_dims.size() << "D";
      const Dimensions expected_dims = {num_batches};
      TT_RET_CHECK(target_dims == expected_dims, error::kInvalidArgument)
          << "expected target shape " << ToString(expected_dims) << ", got "
          << ToString(target_dims);
      return absl::OkStatus();
    }
  }
}

absl::Status ValidateLceOptionalShapes(
    const std::optional<ConstTensor>& linear_bias,
    const std::optional<ConstTensor>& weight,
    const std::optional<ConstTensor>& grad_output, const int64_t num_batches,
    const int64_t num_classes) {
  if (linear_bias.has_value()) {
    TT_ASSIGN_OR_RETURN(const c10::SymIntArrayRef sym_sizes,
                        linear_bias->sym_sizes());
    TT_ASSIGN_OR_RETURN(const Dimensions dims,
                        ConcreteSizeToDimensions(sym_sizes));
    const Dimensions expected = {num_classes};
    TT_RET_CHECK(dims == expected, error::kInvalidArgument)
        << "expected linear_bias shape " << ToString(expected) << ", got "
        << ToString(dims);
  }
  if (weight.has_value()) {
    TT_ASSIGN_OR_RETURN(const c10::SymIntArrayRef sym_sizes,
                        weight->sym_sizes());
    TT_ASSIGN_OR_RETURN(const Dimensions dims,
                        ConcreteSizeToDimensions(sym_sizes));
    const Dimensions expected = {num_classes};
    TT_RET_CHECK(dims == expected, error::kInvalidArgument)
        << "expected weight shape " << ToString(expected) << ", got "
        << ToString(dims);
  }
  if (grad_output.has_value()) {
    TT_ASSIGN_OR_RETURN(const c10::SymIntArrayRef sym_sizes,
                        grad_output->sym_sizes());
    TT_ASSIGN_OR_RETURN(const Dimensions dims,
                        ConcreteSizeToDimensions(sym_sizes));
    TT_RET_CHECK(dims.size() == 1, error::kInvalidArgument)
        << "expected grad_output to be 1D, got " << dims.size() << "D";
    const Dimensions expected = {num_batches};
    TT_RET_CHECK(dims == expected, error::kInvalidArgument)
        << "expected grad_output shape " << ToString(expected) << ", got "
        << ToString(dims);
  }
  return absl::OkStatus();
}

absl::StatusOr<ValidatedLceParams> ValidateLinearCrossEntropyInputs(
    const LceMode mode, const ConstTensor& input,
    const ConstTensor& linear_weight, const ConstTensor& target,
    const std::optional<ConstTensor>& linear_bias,
    const std::optional<ConstTensor>& weight,
    const std::optional<ConstTensor>& grad_output,
    const std::optional<std::string_view> reduction_str,
    const c10::SymInt ignore_index, const double label_smoothing,
    const c10::SymInt batch_chunk_size, const std::string_view acc_policy_str,
    const at::ScalarType acc_dtype) {
  TT_RETURN_IF_ERROR(ValidateLceDevices(input, linear_weight, target,
                                        linear_bias, weight, grad_output));
  TT_ASSIGN_OR_RETURN(
      const LceTargetKind target_kind,
      ValidateLceDtypes(input, linear_weight, target, linear_bias, weight,
                        grad_output, acc_dtype));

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

  TT_ASSIGN_OR_RETURN(const int64_t input_dim, input.dim());
  TT_RET_CHECK(input_dim == 2, error::kInvalidArgument)
      << "expected input to be 2D, got " << input_dim << "D";
  TT_ASSIGN_OR_RETURN(const int64_t weight_dim, linear_weight.dim());
  TT_RET_CHECK(weight_dim == 2, error::kInvalidArgument)
      << "expected linear_weight to be 2D, got " << weight_dim << "D";

  TT_ASSIGN_OR_RETURN(const c10::SymIntArrayRef input_sym_sizes,
                      input.sym_sizes());
  TT_ASSIGN_OR_RETURN(const c10::SymIntArrayRef lw_sym_sizes,
                      linear_weight.sym_sizes());
  TT_ASSIGN_OR_RETURN(const Dimensions input_dims,
                      ConcreteSizeToDimensions(input_sym_sizes));
  TT_ASSIGN_OR_RETURN(const Dimensions lw_dims,
                      ConcreteSizeToDimensions(lw_sym_sizes));

  const int64_t num_batches = input_dims[0];
  const int64_t in_features = input_dims[1];
  const int64_t num_classes = lw_dims[0];
  TT_RET_CHECK(in_features == lw_dims[1], error::kInvalidArgument)
      << "expected input and linear_weight to have equal last dimension, got "
      << in_features << " and " << lw_dims[1];
  TT_RET_CHECK(num_batches == 0 || num_classes > 0, error::kPythonIndexError)
      << "expected non-zero class dimension when batch size > 0, got 0";

  TT_RETURN_IF_ERROR(
      ValidateLceTargetShape(target, target_kind, num_batches, num_classes));
  TT_RETURN_IF_ERROR(ValidateLceOptionalShapes(linear_bias, weight, grad_output,
                                               num_batches, num_classes));

  return ValidatedLceParams{
      .reduction = reduction,
      .acc_policy = acc_policy,
      .target_kind = target_kind,
      .num_batches = num_batches,
      .in_features = in_features,
      .num_classes = num_classes,
      .ignore_index = ignore_index.expect_int(),
      .batch_chunk_size = chunk_size_val,
  };
}

// -----------------------------------------------------------------------------
// Precision Layout & StableHLO Utilities
// -----------------------------------------------------------------------------

[[nodiscard]] LcePrecisionLayout ComputePrecisionLayout(
    const mlir::ElementType in_dtype, const mlir::ElementType acc_dtype,
    const LceAccPolicy policy) {
  const bool use_acc = (acc_dtype != in_dtype);
  const mlir::ElementType logits_dtype =
      (use_acc && !(in_dtype == mlir::ElementType::F16 &&
                    policy == LceAccPolicy::kCompact))
          ? acc_dtype
          : in_dtype;
  // Floor fp16 reductions and softmax normalization to f32 even when
  // acc_dtype == f16 to prevent fp16 overflow (> 65504) on large vocabularies
  // and large batches.
  const mlir::ElementType reduce_dtype =
      (in_dtype == mlir::ElementType::F16) ? mlir::ElementType::F32 : acc_dtype;
  const mlir::ElementType grad_weight_acc_dtype =
      (use_acc && policy == LceAccPolicy::kAccurate) ? acc_dtype : in_dtype;
  return LcePrecisionLayout{
      .in_dtype = in_dtype,
      .acc_dtype = acc_dtype,
      .logits_dtype = logits_dtype,
      .reduce_dtype = reduce_dtype,
      .grad_weight_acc_dtype = grad_weight_acc_dtype,
      .use_acc = use_acc,
  };
}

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
  if (!op.has_value()) {
    return std::nullopt;
  }
  return RebindOp(builder, *op);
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
  rebound.d_is_zero = RebindOptionalOp(builder, inv.d_is_zero);
  rebound.loss_scale = RebindOptionalOp(builder, inv.loss_scale);
  rebound.weight_row = RebindOptionalOp(builder, inv.weight_row);
  rebound.n_runtime_i32 = RebindOp(builder, inv.n_runtime_i32);
  rebound.c_runtime = RebindOptionalOp(builder, inv.c_runtime);
  return rebound;
}

[[nodiscard]] mlir::MlirOp PadDim0(mlir::MlirOp op, const int64_t pad_high,
                                   mlir::MlirOp pad_value) {
  if (pad_high == 0) {
    return op;
  }
  const int64_t rank = GetTensorTypeOrDie(op).getRank();
  Dimensions low(rank, 0);
  Dimensions high(rank, 0);
  Dimensions interior(rank, 0);
  high[0] = pad_high;
  return mlir::stablehlo::Pad(op, pad_value, low, high, interior);
}

[[nodiscard]] mlir::MlirOp SliceChunk1D(mlir::MlirOp op, mlir::MlirOp offset,
                                        const int64_t chunk_size,
                                        const ChunkAccessMode mode) {
  switch (mode) {
    case ChunkAccessMode::kDirect:
      return op;
    case ChunkAccessMode::kDynamicSlice:
      return mlir::stablehlo::DynamicSlice(op, {offset}, {chunk_size});
  }
}

[[nodiscard]] mlir::MlirOp SliceChunk2D(mlir::MlirOp op, mlir::MlirOp offset,
                                        mlir::MlirOp zero_i32,
                                        const int64_t chunk_size,
                                        const int64_t cols,
                                        const ChunkAccessMode mode) {
  switch (mode) {
    case ChunkAccessMode::kDirect:
      return op;
    case ChunkAccessMode::kDynamicSlice:
      return mlir::stablehlo::DynamicSlice(op, {offset, zero_i32},
                                           {chunk_size, cols});
  }
}

[[nodiscard]] std::optional<mlir::MlirOp> FirstRuntimeSize(
    std::initializer_list<std::optional<mlir::MlirOp>> candidates) {
  for (std::optional<mlir::MlirOp> candidate : candidates) {
    if (candidate.has_value()) {
      return candidate;
    }
  }
  return std::nullopt;
}

// -----------------------------------------------------------------------------
// Bounded-Dynamic Input Sanitization & Empty-Batch Fast Path
// -----------------------------------------------------------------------------

[[nodiscard]] SanitizedLceInputs SanitizeDynamicInputs(
    mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> raw_inputs,
    const LceBuildConfig& config) {
  const StaticAtBounds static_input =
      MakeStaticAtBounds(raw_inputs[config.slots.input]);
  const StaticAtBounds static_lw =
      MakeStaticAtBounds(raw_inputs[config.slots.linear_weight]);
  const StaticAtBounds static_target =
      MakeStaticAtBounds(raw_inputs[config.slots.target]);

  std::optional<StaticAtBounds> static_bias;
  if (config.slots.linear_bias.has_value()) {
    static_bias = MakeStaticAtBounds(raw_inputs[*config.slots.linear_bias]);
  }
  std::optional<StaticAtBounds> static_weight;
  if (config.slots.weight.has_value()) {
    static_weight = MakeStaticAtBounds(raw_inputs[*config.slots.weight]);
  }
  std::optional<StaticAtBounds> static_grad_out;
  if (config.slots.grad_output.has_value()) {
    static_grad_out = MakeStaticAtBounds(raw_inputs[*config.slots.grad_output]);
  }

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

  mlir::MlirOp zero_in = MakeScalarConstant(builder, 0.0, config.in_dtype);
  mlir::MlirOp clean_input =
      FillPastRuntimeSizes(static_input.op, zero_in, {n_runtime, d_runtime});
  mlir::MlirOp clean_lw =
      FillPastRuntimeSizes(static_lw.op, zero_in, {c_runtime, d_runtime});
  mlir::MlirOp clean_target = static_target.op;
  if (config.target_kind == LceTargetKind::kProbabilities) {
    clean_target =
        FillPastRuntimeSizes(clean_target, zero_in, {n_runtime, c_runtime});
  } else {
    mlir::MlirOp ignore_i64 = MakeScalarConstant(builder, config.ignore_index,
                                                 mlir::ElementType::I64);
    clean_target = FillPastRuntimeSizes(clean_target, ignore_i64, {n_runtime});
  }

  std::optional<mlir::MlirOp> clean_bias;
  if (static_bias.has_value()) {
    clean_bias = FillPastRuntimeSizes(static_bias->op, zero_in, {c_runtime});
  }
  std::optional<mlir::MlirOp> clean_weight;
  if (static_weight.has_value()) {
    clean_weight =
        FillPastRuntimeSizes(static_weight->op, zero_in, {c_runtime});
  }
  std::optional<mlir::MlirOp> clean_grad_out;
  if (static_grad_out.has_value()) {
    clean_grad_out =
        FillPastRuntimeSizes(static_grad_out->op, zero_in, {n_runtime});
  }

  const Dimensions input_shape = GetStaticShape(clean_input);
  const Dimensions lw_shape = GetStaticShape(clean_lw);
  return SanitizedLceInputs{
      .input = clean_input,
      .linear_weight = clean_lw,
      .target = clean_target,
      .linear_bias = clean_bias,
      .weight = clean_weight,
      .grad_output = clean_grad_out,
      .n_runtime = n_runtime,
      .d_runtime = d_runtime,
      .c_runtime = c_runtime,
      .n_bound = input_shape[0],
      .d_bound = input_shape[1],
      .c_bound = lw_shape[0],
  };
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildEmptyBatchOutputs(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const SanitizedLceInputs& in) {
  if (config.mode == LceMode::kNoReductionFwd) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp empty_loss,
                        MakeZeroTensor(builder, config.in_dtype, {0}));
    return mlir::SmallVector<mlir::MlirOp>{empty_loss};
  }

  const Dimensions gi_shape =
      config.grad_mask.input ? Dimensions{0, in.d_bound} : Dimensions{0, 0};
  const Dimensions gw_shape = config.grad_mask.linear_weight
                                  ? Dimensions{in.c_bound, in.d_bound}
                                  : Dimensions{0, 0};
  const Dimensions gb_shape =
      config.grad_mask.linear_bias ? Dimensions{in.c_bound} : Dimensions{0};

  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_input,
                      MakeZeroTensor(builder, config.in_dtype, gi_shape));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_weight,
                      MakeZeroTensor(builder, config.in_dtype, gw_shape));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_bias,
                      MakeZeroTensor(builder, config.in_dtype, gb_shape));

  if (config.grad_mask.input) {
    grad_input =
        RestoreDynamicDimSizes(grad_input, {std::nullopt, in.d_runtime});
  }
  if (config.grad_mask.linear_weight) {
    grad_weight =
        RestoreDynamicDimSizes(grad_weight, {in.c_runtime, in.d_runtime});
  }
  if (config.grad_mask.linear_bias) {
    grad_bias = RestoreDynamicDimSizes(grad_bias, {in.c_runtime});
  }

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
                                       const LcePrecisionLayout& layout,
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

  mlir::MlirOp zero_i64_pad =
      MakeConstant(builder, int64_t{0}, target_i64_type);
  mlir::MlirOp safe_target_i64 =
      mlir::stablehlo::Select(active, target_i64, zero_i64_pad);
  inv.use_i32_target = (inv.c_bound <= std::numeric_limits<int32_t>::max());
  inv.target_pad = inv.use_i32_target
                       ? mlir::stablehlo::ConvertElementType(
                             safe_target_i64, mlir::ElementType::I32)
                       : safe_target_i64;
  inv.active = active;

  const mlir::RankedTensorType w_pad_type =
      mlir::makeTensorType(ctx, {inv.n_pad}, layout.reduce_dtype);
  mlir::MlirOp zero_w_pad = MakeConstant(builder, 0.0, w_pad_type);
  mlir::MlirOp raw_w;
  if (in.weight.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp w_cast,
                        CastIfNeeded(*in.weight, layout.reduce_dtype));
    mlir::MlirOp gathered_w = BuildIndexSelectShlo(w_cast, 0, inv.target_pad);
    raw_w = mlir::stablehlo::Select(active, gathered_w, zero_w_pad);
  } else {
    mlir::MlirOp one_w_pad = MakeConstant(builder, 1.0, w_pad_type);
    raw_w = mlir::stablehlo::Select(active, one_w_pad, zero_w_pad);
  }

  if (config.mode == LceMode::kScalarFwdGrad &&
      config.reduction == LceReduction::kMean) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp d,
                        BuildSumShlo(raw_w, {0}, ReductionMode::kDropDims,
                                     layout.reduce_dtype));
    mlir::MlirOp zero_w_scalar =
        MakeScalarConstant(builder, 0.0, layout.reduce_dtype);
    mlir::MlirOp d_is_zero = mlir::stablehlo::Compare(
        d, zero_w_scalar, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp nan_w_scalar = MakeScalarConstant(
        builder, std::numeric_limits<double>::quiet_NaN(), layout.reduce_dtype);
    mlir::MlirOp denom = mlir::stablehlo::Select(d_is_zero, nan_w_scalar, d);
    mlir::MlirOp denom_bcast =
        mlir::stablehlo::BroadcastInDim(w_pad_type, denom, {});
    mlir::MlirOp row_w = mlir::stablehlo::Div(raw_w, denom_bcast);
    if (global_row_valid.has_value()) {
      row_w = mlir::stablehlo::Select(*global_row_valid, row_w, zero_w_pad);
    }
    inv.row_w = row_w;
    inv.d_is_zero = d_is_zero;
  } else if (config.mode == LceMode::kNoReductionBwd) {
    ABSL_CHECK(inv.grad_output_pad.has_value())  // CRASH_OK=internal invariant
        << "Expected grad_output_pad in backward mode. This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp go_cast,
        CastIfNeeded(*inv.grad_output_pad, layout.reduce_dtype));
    mlir::MlirOp scaled_w = mlir::stablehlo::Mul(raw_w, go_cast);
    // Select avoids 0.0 * Inf -> NaN when grad_output is Inf on ignored rows.
    inv.row_w = mlir::stablehlo::Select(active, scaled_w, zero_w_pad);
  } else {
    inv.row_w = raw_w;
  }
  return absl::OkStatus();
}

absl::Status PrepareProbTargetPreLoop(mlir::MlirBuilder& builder,
                                      const LceBuildConfig& config,
                                      const LcePrecisionLayout& layout,
                                      const SanitizedLceInputs& in,
                                      LceLoopInvariants& inv) {
  const int64_t pad_n = inv.n_pad - inv.n_bound;
  mlir::MlirOp zero_in = MakeScalarConstant(builder, 0.0, config.in_dtype);
  inv.target_pad = PadDim0(in.target, pad_n, zero_in);

  if (in.weight.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp w_cast,
                        CastIfNeeded(*in.weight, layout.reduce_dtype));
    inv.weight_row = mlir::stablehlo::Reshape(w_cast, {1, inv.c_bound});
  }
  if (config.mode == LceMode::kScalarFwdGrad &&
      config.reduction == LceReduction::kMean) {
    mlir::MlirOp n_rt_f = mlir::stablehlo::ConvertElementType(
        inv.n_runtime_i32, layout.reduce_dtype);
    mlir::MlirOp zero_i32 =
        MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
    mlir::MlirOp n_is_zero = mlir::stablehlo::Compare(
        inv.n_runtime_i32, zero_i32, mlir::stablehlo::ComparisonDirection::EQ);
    mlir::MlirOp one_w = MakeScalarConstant(builder, 1.0, layout.reduce_dtype);
    mlir::MlirOp nan_w = MakeScalarConstant(
        builder, std::numeric_limits<double>::quiet_NaN(), layout.reduce_dtype);
    mlir::MlirOp inv_n = mlir::stablehlo::Div(one_w, n_rt_f);
    inv.loss_scale = mlir::stablehlo::Select(n_is_zero, nan_w, inv_n);
  }
  return absl::OkStatus();
}

absl::StatusOr<LceLoopInvariants> PrepareLoopInvariants(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LcePrecisionLayout& layout, const SanitizedLceInputs& in) {
  const int64_t chunk_size = std::min(config.batch_chunk_size, in.n_bound);
  const int64_t num_chunks = (in.n_bound + chunk_size - 1) / chunk_size;
  const int64_t n_pad = num_chunks * chunk_size;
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
                        CastIfNeeded(*in.linear_bias, layout.logits_dtype));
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

  switch (config.target_kind) {
    case LceTargetKind::kClassIndices:
      TT_RETURN_IF_ERROR(
          PrepareIndexTargetPreLoop(builder, config, layout, in, inv));
      break;
    case LceTargetKind::kProbabilities:
      TT_RETURN_IF_ERROR(
          PrepareProbTargetPreLoop(builder, config, layout, in, inv));
      break;
  }
  return inv;
}

// -----------------------------------------------------------------------------
// Chunk Body Builders
// -----------------------------------------------------------------------------

[[nodiscard]] std::optional<mlir::MlirOp> BuildChunkRowValid(
    mlir::MlirBuilder& builder, mlir::MlirOp offset,
    const LceLoopInvariants& inv) {
  if (!inv.need_row_valid) {
    return std::nullopt;
  }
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
    const LcePrecisionLayout& layout, const LceLoopInvariants& inv,
    std::optional<mlir::MlirOp> x_chunk) {
  mlir::MLIRContext& ctx = builder.getContext();
  const mlir::RankedTensorType logits_type = mlir::makeTensorType(
      ctx, {inv.chunk_size, inv.c_bound}, layout.logits_dtype);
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
                            layout.logits_dtype, config.precision);
    if (inv.linear_bias_logits.has_value()) {
      mlir::MlirOp bias = *inv.linear_bias_logits;
      mlir::MlirOp bias_bcast =
          mlir::stablehlo::BroadcastInDim(logits_type, bias, {1});
      logits = mlir::stablehlo::Add(logits, bias_bcast);
    }
  }

  if (inv.c_runtime.has_value()) {
    mlir::MlirOp neg_inf = MakeScalarConstant(
        builder, -std::numeric_limits<double>::infinity(), layout.logits_dtype);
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
                      CastIfNeeded(exp_shifted, layout.reduce_dtype));
  if (inv.c_runtime.has_value()) {
    mlir::MlirOp zero_sum =
        MakeScalarConstant(builder, 0.0, layout.reduce_dtype);
    exp_shifted_sum = FillPastRuntimeSizes(exp_shifted_sum, zero_sum,
                                           {std::nullopt, inv.c_runtime});
  }
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp sumexp,
      BuildSumShlo(exp_shifted_sum, {1}, ReductionMode::kDropDims,
                   layout.reduce_dtype));

  std::optional<mlir::MlirOp> log_denom;
  if (config.mode != LceMode::kNoReductionBwd) {
    log_denom = mlir::stablehlo::Log(sumexp);
  }
  return ChunkStats{
      .shifted = shifted,
      .exp_shifted_sum = exp_shifted_sum,
      .sumexp = sumexp,
      .log_denom = log_denom,
  };
}

[[nodiscard]] mlir::MlirOp BuildEffectiveIndexMask(
    const LceLoopInvariants& inv, mlir::MlirOp active_chunk,
    std::optional<mlir::MlirOp> row_valid) {
  mlir::MlirOp mask = active_chunk;
  if (inv.d_is_zero.has_value()) {
    mlir::MlirOp d_is_zero = *inv.d_is_zero;
    mlir::MlirOp d_zero_bcast = mlir::stablehlo::BroadcastInDim(
        GetTensorTypeOrDie(active_chunk), d_is_zero, {});
    mask = mlir::stablehlo::Or(mask, d_zero_bcast);
  }
  if (row_valid.has_value()) {
    mask = mlir::stablehlo::And(*row_valid, mask);
  }
  return mask;
}

absl::StatusOr<ChunkLossAndGrad> BuildChunkIndexLossAndGrad(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LcePrecisionLayout& layout, const LceLoopInvariants& inv,
    ChunkStats stats, mlir::MlirOp offset,
    std::optional<mlir::MlirOp> row_valid, const ChunkAccessMode mode) {
  mlir::MLIRContext& ctx = builder.getContext();
  mlir::MlirOp t_chunk =
      SliceChunk1D(inv.target_pad, offset, inv.chunk_size, mode);
  mlir::MlirOp w_chunk = SliceChunk1D(*inv.row_w, offset, inv.chunk_size, mode);
  mlir::MlirOp active_chunk =
      SliceChunk1D(*inv.active, offset, inv.chunk_size, mode);
  mlir::MlirOp effective_mask =
      BuildEffectiveIndexMask(inv, active_chunk, row_valid);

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
                        CastIfNeeded(stats.shifted, layout.reduce_dtype));
    mlir::MlirOp zero_2d =
        MakeConstant(builder, 0.0,
                     mlir::makeTensorType(ctx, {inv.chunk_size, inv.c_bound},
                                          layout.reduce_dtype));
    mlir::MlirOp target_masked =
        mlir::stablehlo::Select(is_target_col, shifted_loss, zero_2d);
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp target_logit,
        BuildSumShlo(target_masked, {1}, ReductionMode::kDropDims,
                     layout.reduce_dtype));
    mlir::MlirOp nll =
        mlir::stablehlo::Subtract(*stats.log_denom, target_logit);
    mlir::MlirOp per_row = mlir::stablehlo::Mul(nll, w_chunk);
    mlir::MlirOp zero_1d = MakeConstant(
        builder, 0.0,
        mlir::makeTensorType(ctx, {inv.chunk_size}, layout.reduce_dtype));
    out.per_row_loss =
        mlir::stablehlo::Select(effective_mask, per_row, zero_1d);
  }

  if (config.grad_mask.Any()) {
    const mlir::RankedTensorType gl_type = mlir::makeTensorType(
        ctx, {inv.chunk_size, inv.c_bound}, layout.reduce_dtype);
    mlir::MlirOp sumexp_bcast =
        mlir::stablehlo::BroadcastInDim(gl_type, stats.sumexp, {0});
    mlir::MlirOp probs =
        mlir::stablehlo::Div(stats.exp_shifted_sum, sumexp_bcast);
    mlir::MlirOp one_2d = MakeConstant(builder, 1.0, gl_type);
    mlir::MlirOp probs_minus_one = mlir::stablehlo::Subtract(probs, one_2d);
    mlir::MlirOp raw_gl =
        mlir::stablehlo::Select(is_target_col, probs_minus_one, probs);
    mlir::MlirOp w_bcast =
        mlir::stablehlo::BroadcastInDim(gl_type, w_chunk, {0});
    mlir::MlirOp grad_logits = mlir::stablehlo::Mul(raw_gl, w_bcast);
    const mlir::RankedTensorType mask_2d_type = mlir::makeTensorType(
        ctx, {inv.chunk_size, inv.c_bound}, mlir::ElementType::PRED);
    mlir::MlirOp mask_2d =
        mlir::stablehlo::BroadcastInDim(mask_2d_type, effective_mask, {0});
    mlir::MlirOp zero_gl = MakeConstant(builder, 0.0, gl_type);
    grad_logits = mlir::stablehlo::Select(mask_2d, grad_logits, zero_gl);
    if (inv.c_runtime.has_value()) {
      mlir::MlirOp zero_scalar =
          MakeScalarConstant(builder, 0.0, layout.reduce_dtype);
      grad_logits = FillPastRuntimeSizes(grad_logits, zero_scalar,
                                         {std::nullopt, inv.c_runtime});
    }
    out.grad_logits = grad_logits;
  }
  return out;
}

absl::StatusOr<mlir::MlirOp> BuildChunkProbWeights(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LcePrecisionLayout& layout, const LceLoopInvariants& inv,
    mlir::MlirOp offset, mlir::MlirOp zero_i32,
    std::optional<mlir::MlirOp> row_valid, const ChunkAccessMode mode) {
  mlir::MLIRContext& ctx = builder.getContext();
  mlir::MlirOp pt_chunk = SliceChunk2D(inv.target_pad, offset, zero_i32,
                                       inv.chunk_size, inv.c_bound, mode);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp wt_chunk,
                      CastIfNeeded(pt_chunk, layout.reduce_dtype));
  const mlir::RankedTensorType wt_type = mlir::makeTensorType(
      ctx, {inv.chunk_size, inv.c_bound}, layout.reduce_dtype);
  if (inv.weight_row.has_value()) {
    mlir::MlirOp weight_row = *inv.weight_row;
    mlir::MlirOp w_bcast =
        mlir::stablehlo::BroadcastInDim(wt_type, weight_row, {0, 1});
    wt_chunk = mlir::stablehlo::Mul(wt_chunk, w_bcast);
  }
  if (config.mode == LceMode::kNoReductionBwd) {
    mlir::MlirOp go_chunk =
        SliceChunk1D(*inv.grad_output_pad, offset, inv.chunk_size, mode);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp go_cast,
                        CastIfNeeded(go_chunk, layout.reduce_dtype));
    mlir::MlirOp go_bcast =
        mlir::stablehlo::BroadcastInDim(wt_type, go_cast, {0});
    wt_chunk = mlir::stablehlo::Mul(wt_chunk, go_bcast);
  }
  if (inv.c_runtime.has_value()) {
    mlir::MlirOp zero_s = MakeScalarConstant(builder, 0.0, layout.reduce_dtype);
    wt_chunk =
        FillPastRuntimeSizes(wt_chunk, zero_s, {std::nullopt, inv.c_runtime});
  }
  if (row_valid.has_value()) {
    const mlir::RankedTensorType mask_2d_type = mlir::makeTensorType(
        ctx, {inv.chunk_size, inv.c_bound}, mlir::ElementType::PRED);
    mlir::MlirOp rv_2d =
        mlir::stablehlo::BroadcastInDim(mask_2d_type, *row_valid, {0});
    mlir::MlirOp zero_wt = MakeConstant(builder, 0.0, wt_type);
    wt_chunk = mlir::stablehlo::Select(rv_2d, wt_chunk, zero_wt);
  }
  return wt_chunk;
}

absl::StatusOr<ChunkLossAndGrad> BuildChunkProbLossAndGrad(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LcePrecisionLayout& layout, const LceLoopInvariants& inv,
    ChunkStats stats, mlir::MlirOp offset, mlir::MlirOp zero_i32,
    std::optional<mlir::MlirOp> row_valid, const ChunkAccessMode mode) {
  mlir::MLIRContext& ctx = builder.getContext();
  TT_ASSIGN_OR_RETURN(mlir::MlirOp wt_chunk,
                      BuildChunkProbWeights(builder, config, layout, inv,
                                            offset, zero_i32, row_valid, mode));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp s,
                      BuildSumShlo(wt_chunk, {1}, ReductionMode::kDropDims,
                                   layout.reduce_dtype));

  const mlir::RankedTensorType vec_type =
      mlir::makeTensorType(ctx, {inv.chunk_size}, layout.reduce_dtype);
  const mlir::RankedTensorType mat_type = mlir::makeTensorType(
      ctx, {inv.chunk_size, inv.c_bound}, layout.reduce_dtype);

  ChunkLossAndGrad out;
  if (stats.log_denom.has_value()) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp shifted_sum,
                        CastIfNeeded(stats.shifted, layout.reduce_dtype));
    if (inv.c_runtime.has_value()) {
      // Mask -inf padded columns to 0.0 before multiplying by wt_chunk == 0.0
      // so 0.0 * (-inf) cannot produce NaN.
      mlir::MlirOp zero_s =
          MakeScalarConstant(builder, 0.0, layout.reduce_dtype);
      shifted_sum = FillPastRuntimeSizes(shifted_sum, zero_s,
                                         {std::nullopt, inv.c_runtime});
    }
    mlir::MlirOp wt_shifted = mlir::stablehlo::Mul(wt_chunk, shifted_sum);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp target_term,
                        BuildSumShlo(wt_shifted, {1}, ReductionMode::kDropDims,
                                     layout.reduce_dtype));
    mlir::MlirOp s_log_denom = mlir::stablehlo::Mul(s, *stats.log_denom);
    mlir::MlirOp per_row = mlir::stablehlo::Subtract(s_log_denom, target_term);
    if (inv.loss_scale.has_value()) {
      mlir::MlirOp loss_scale = *inv.loss_scale;
      mlir::MlirOp scale_bcast =
          mlir::stablehlo::BroadcastInDim(vec_type, loss_scale, {});
      per_row = mlir::stablehlo::Mul(per_row, scale_bcast);
    }
    if (row_valid.has_value()) {
      mlir::MlirOp zero_vec = MakeConstant(builder, 0.0, vec_type);
      per_row = mlir::stablehlo::Select(*row_valid, per_row, zero_vec);
    }
    out.per_row_loss = per_row;
  }

  if (config.grad_mask.Any()) {
    mlir::MlirOp sumexp_bcast =
        mlir::stablehlo::BroadcastInDim(mat_type, stats.sumexp, {0});
    mlir::MlirOp probs =
        mlir::stablehlo::Div(stats.exp_shifted_sum, sumexp_bcast);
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
    mlir::MlirOp probs_s = mlir::stablehlo::Mul(probs, s_bcast);
    mlir::MlirOp grad_logits = mlir::stablehlo::Subtract(probs_s, wt_eff);
    if (row_valid.has_value()) {
      const mlir::RankedTensorType mask_2d_type = mlir::makeTensorType(
          ctx, {inv.chunk_size, inv.c_bound}, mlir::ElementType::PRED);
      mlir::MlirOp rv_2d =
          mlir::stablehlo::BroadcastInDim(mask_2d_type, *row_valid, {0});
      mlir::MlirOp zero_mat = MakeConstant(builder, 0.0, mat_type);
      grad_logits = mlir::stablehlo::Select(rv_2d, grad_logits, zero_mat);
    }
    if (inv.c_runtime.has_value()) {
      mlir::MlirOp zero_s =
          MakeScalarConstant(builder, 0.0, layout.reduce_dtype);
      grad_logits = FillPastRuntimeSizes(grad_logits, zero_s,
                                         {std::nullopt, inv.c_runtime});
    }
    out.grad_logits = grad_logits;
  }
  return out;
}

absl::Status BuildChunkBackwardMatmuls(
    const LceBuildConfig& config, const LcePrecisionLayout& layout,
    const LceLoopInvariants& inv, mlir::MlirOp grad_logits,
    std::optional<mlir::MlirOp> x_chunk, mlir::MlirOp offset,
    mlir::MlirOp zero_i32, const ChunkAccessMode mode, LceLoopState& state) {
  if (config.grad_mask.linear_bias) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp db_chunk,
                        BuildSumShlo(grad_logits, {0}, ReductionMode::kDropDims,
                                     layout.reduce_dtype));
    state.grad_bias = (mode == ChunkAccessMode::kDirect)
                          ? db_chunk
                          : mlir::stablehlo::Add(*state.grad_bias, db_chunk);
  }
  if (inv.d_bound == 0 ||
      (!config.grad_mask.input && !config.grad_mask.linear_weight)) {
    return absl::OkStatus();
  }

  const mlir::ElementType bwd_mm_dtype =
      (config.acc_policy == LceAccPolicy::kAccurate && layout.use_acc)
          ? layout.acc_dtype
          : layout.in_dtype;
  TT_ASSIGN_OR_RETURN(mlir::MlirOp gl_mm,
                      CastIfNeeded(grad_logits, bwd_mm_dtype));

  if (config.grad_mask.input) {
    mlir::MlirOp dx_acc = BuildLinearDot(gl_mm, inv.linear_weight, {1}, {0},
                                         layout.reduce_dtype, config.precision);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp dx_chunk,
                        CastIfNeeded(dx_acc, layout.in_dtype));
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
                                         layout.reduce_dtype, config.precision);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp dw_chunk,
                        CastIfNeeded(dw_acc, layout.grad_weight_acc_dtype));
    state.grad_weight =
        (mode == ChunkAccessMode::kDirect)
            ? dw_chunk
            : mlir::stablehlo::Add(*state.grad_weight, dw_chunk);
  }
  return absl::OkStatus();
}

absl::StatusOr<LceLoopState> ExecuteChunkStep(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LcePrecisionLayout& layout, const LceLoopInvariants& inv,
    LceLoopState state, mlir::MlirOp offset, const ChunkAccessMode mode) {
  mlir::MlirOp zero_i32 =
      MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
  std::optional<mlir::MlirOp> row_valid =
      BuildChunkRowValid(builder, offset, inv);

  std::optional<mlir::MlirOp> x_chunk;
  if (inv.d_bound > 0) {
    x_chunk = SliceChunk2D(inv.x_pad, offset, zero_i32, inv.chunk_size,
                           inv.d_bound, mode);
  }

  TT_ASSIGN_OR_RETURN(
      const ChunkStats stats,
      BuildChunkLogitsAndStats(builder, config, layout, inv, x_chunk));

  ChunkLossAndGrad lg;
  switch (config.target_kind) {
    case LceTargetKind::kClassIndices: {
      TT_ASSIGN_OR_RETURN(
          lg, BuildChunkIndexLossAndGrad(builder, config, layout, inv, stats,
                                         offset, row_valid, mode));
      break;
    }
    case LceTargetKind::kProbabilities: {
      TT_ASSIGN_OR_RETURN(
          lg, BuildChunkProbLossAndGrad(builder, config, layout, inv, stats,
                                        offset, zero_i32, row_valid, mode));
      break;
    }
  }

  switch (config.mode) {
    case LceMode::kScalarFwdGrad: {
      TT_ASSIGN_OR_RETURN(
          mlir::MlirOp chunk_loss,
          BuildSumShlo(*lg.per_row_loss, {0}, ReductionMode::kDropDims,
                       layout.reduce_dtype));
      state.total_loss =
          (mode == ChunkAccessMode::kDirect)
              ? chunk_loss
              : mlir::stablehlo::Add(*state.total_loss, chunk_loss);
      break;
    }
    case LceMode::kNoReductionFwd: {
      TT_ASSIGN_OR_RETURN(mlir::MlirOp row_loss_out,
                          CastIfNeeded(*lg.per_row_loss, layout.in_dtype));
      state.per_sample_loss =
          (mode == ChunkAccessMode::kDirect)
              ? row_loss_out
              : mlir::stablehlo::DynamicUpdateSlice(*state.per_sample_loss,
                                                    row_loss_out, {offset});
      break;
    }
    case LceMode::kNoReductionBwd:
      break;
  }

  if (lg.grad_logits.has_value()) {
    TT_RETURN_IF_ERROR(
        BuildChunkBackwardMatmuls(config, layout, inv, *lg.grad_logits, x_chunk,
                                  offset, zero_i32, mode, state));
  }
  return state;
}

// -----------------------------------------------------------------------------
// While Loop Packaging & Output Finalization
// -----------------------------------------------------------------------------

absl::StatusOr<LceLoopState> InitLoopState(mlir::MlirBuilder& builder,
                                           const LceBuildConfig& config,
                                           const LcePrecisionLayout& layout,
                                           const LceLoopInvariants& inv) {
  LceLoopState state;
  if (config.mode == LceMode::kScalarFwdGrad) {
    state.total_loss = MakeScalarConstant(builder, 0.0, layout.reduce_dtype);
  } else if (config.mode == LceMode::kNoReductionFwd) {
    TT_ASSIGN_OR_RETURN(state.per_sample_loss,
                        MakeZeroTensor(builder, layout.in_dtype, {inv.n_pad}));
  }
  if (config.grad_mask.input && inv.d_bound > 0) {
    TT_ASSIGN_OR_RETURN(
        state.grad_input,
        MakeZeroTensor(builder, layout.in_dtype, {inv.n_pad, inv.d_bound}));
  }
  if (config.grad_mask.linear_weight && inv.d_bound > 0) {
    TT_ASSIGN_OR_RETURN(state.grad_weight,
                        MakeZeroTensor(builder, layout.grad_weight_acc_dtype,
                                       {inv.c_bound, inv.d_bound}));
  }
  if (config.grad_mask.linear_bias) {
    TT_ASSIGN_OR_RETURN(
        state.grad_bias,
        MakeZeroTensor(builder, layout.reduce_dtype, {inv.c_bound}));
  }
  return state;
}

[[nodiscard]] mlir::SmallVector<mlir::MlirOp> PackLoopArgs(
    mlir::MlirOp iter, const LceLoopState& state) {
  mlir::SmallVector<mlir::MlirOp> args;
  args.push_back(iter);
  if (state.total_loss.has_value()) args.push_back(*state.total_loss);
  if (state.per_sample_loss.has_value()) args.push_back(*state.per_sample_loss);
  if (state.grad_input.has_value()) args.push_back(*state.grad_input);
  if (state.grad_weight.has_value()) args.push_back(*state.grad_weight);
  if (state.grad_bias.has_value()) args.push_back(*state.grad_bias);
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

absl::StatusOr<LceLoopState> RunChunkedLoop(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LcePrecisionLayout& layout, const LceLoopInvariants& inv,
    const BatchSizeKind batch_size_kind) {
  if (inv.num_chunks == 1) {
    mlir::MlirOp zero_i32 =
        MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
    return ExecuteChunkStep(builder, config, layout, inv, LceLoopState{},
                            zero_i32, ChunkAccessMode::kDirect);
  }

  TT_ASSIGN_OR_RETURN(const LceLoopState init_state,
                      InitLoopState(builder, config, layout, inv));
  mlir::MlirOp init_iter =
      MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
  mlir::SmallVector<mlir::MlirOp> init_args =
      PackLoopArgs(init_iter, init_state);

  absl::Status body_status = absl::OkStatus();
  mlir::SmallVector<mlir::MlirOp> loop_results = mlir::stablehlo::While(
      builder, init_args,
      [&inv, batch_size_kind](
          mlir::RegionBuilder& cond) {  // REF_CAPTURE_OK=called synchronously
        mlir::SmallVector<mlir::MlirOp> args = mlir::stablehlo::Arguments(
            cond, cond.getOp<mlir::stablehlo::WhileOp>());
        mlir::MlirOp limit = MakeScalarConstant(
            cond, static_cast<int32_t>(inv.num_chunks), mlir::ElementType::I32);
        mlir::MlirOp cond_val = mlir::stablehlo::Compare(
            args[0], limit, mlir::stablehlo::ComparisonDirection::LT);
        if (batch_size_kind == BatchSizeKind::kDynamic) {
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
      [&config, &layout, &inv, &init_state,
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
            ExecuteChunkStep(body, config, layout, body_inv, curr_state, offset,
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

absl::StatusOr<mlir::MlirOp> FinalizeGradInput(mlir::MlirBuilder& builder,
                                               const LceBuildConfig& config,
                                               const SanitizedLceInputs& in,
                                               const LceLoopInvariants& inv,
                                               const LceLoopState& state) {
  if (!config.grad_mask.input) {
    return MakeZeroTensor(builder, config.in_dtype, {0, 0});
  }
  if (inv.d_bound == 0) {
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp empty_gi,
        MakeZeroTensor(builder, config.in_dtype, {inv.n_bound, 0}));
    return RestoreDynamicDimSizes(empty_gi, {in.n_runtime, std::nullopt});
  }
  mlir::MlirOp grad_input = *state.grad_input;
  if (inv.n_pad > inv.n_bound) {
    grad_input = mlir::stablehlo::Slice(grad_input, {0, 0},
                                        {inv.n_bound, inv.d_bound}, {1, 1});
  }
  return RestoreDynamicDimSizes(grad_input, {in.n_runtime, in.d_runtime});
}

absl::StatusOr<mlir::MlirOp> FinalizeGradWeight(mlir::MlirBuilder& builder,
                                                const LceBuildConfig& config,
                                                const SanitizedLceInputs& in,
                                                const LceLoopInvariants& inv,
                                                const LceLoopState& state) {
  if (!config.grad_mask.linear_weight) {
    return MakeZeroTensor(builder, config.in_dtype, {0, 0});
  }
  if (inv.d_bound == 0) {
    TT_ASSIGN_OR_RETURN(
        mlir::MlirOp empty_gw,
        MakeZeroTensor(builder, config.in_dtype, {inv.c_bound, 0}));
    return RestoreDynamicDimSizes(empty_gw, {in.c_runtime, std::nullopt});
  }
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_weight,
                      CastIfNeeded(*state.grad_weight, config.in_dtype));
  return RestoreDynamicDimSizes(grad_weight, {in.c_runtime, in.d_runtime});
}

absl::StatusOr<mlir::MlirOp> FinalizeGradBias(mlir::MlirBuilder& builder,
                                              const LceBuildConfig& config,
                                              const SanitizedLceInputs& in,
                                              const LceLoopState& state) {
  if (!config.grad_mask.linear_bias) {
    return MakeZeroTensor(builder, config.in_dtype, {0});
  }
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_bias,
                      CastIfNeeded(*state.grad_bias, config.in_dtype));
  return RestoreDynamicDimSizes(grad_bias, {in.c_runtime});
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> FinalizeLceOutputs(
    mlir::MlirBuilder& builder, const LceBuildConfig& config,
    const LcePrecisionLayout& layout, const SanitizedLceInputs& in,
    const LceLoopInvariants& inv, const LceLoopState& state) {
  if (config.mode == LceMode::kNoReductionFwd) {
    mlir::MlirOp loss = *state.per_sample_loss;
    if (inv.n_pad > inv.n_bound) {
      loss = mlir::stablehlo::Slice(loss, {0}, {inv.n_bound}, {1});
    }
    return mlir::SmallVector<mlir::MlirOp>{
        RestoreDynamicDimSizes(loss, {in.n_runtime})};
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_input,
                      FinalizeGradInput(builder, config, in, inv, state));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_weight,
                      FinalizeGradWeight(builder, config, in, inv, state));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_bias,
                      FinalizeGradBias(builder, config, in, state));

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
        builder, std::numeric_limits<double>::quiet_NaN(), layout.reduce_dtype);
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
  const SanitizedLceInputs in =
      SanitizeDynamicInputs(builder, raw_inputs, config);
  if (in.n_bound == 0) {
    return BuildEmptyBatchOutputs(builder, config, in);
  }
  const LcePrecisionLayout layout = ComputePrecisionLayout(
      config.in_dtype, config.acc_dtype, config.acc_policy);
  TT_ASSIGN_OR_RETURN(const LceLoopInvariants inv,
                      PrepareLoopInvariants(builder, config, layout, in));
  const BatchSizeKind batch_size_kind = in.n_runtime.has_value()
                                            ? BatchSizeKind::kDynamic
                                            : BatchSizeKind::kStatic;
  TT_ASSIGN_OR_RETURN(
      const LceLoopState final_state,
      RunChunkedLoop(builder, config, layout, inv, batch_size_kind));
  return FinalizeLceOutputs(builder, config, layout, in, inv, final_state);
}

// -----------------------------------------------------------------------------
// Dispatch Helpers & AutogradPrivateUse1
// -----------------------------------------------------------------------------

struct PackedDispatchInputs {
  std::vector<at::Tensor> tensors;
  LceInputSlots slots;
};

[[nodiscard]] PackedDispatchInputs PackDispatchInputs(
    const at::Tensor& input, const at::Tensor& linear_weight,
    const at::Tensor& target, const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight,
    const std::optional<at::Tensor>& grad_output) {
  PackedDispatchInputs packed;
  packed.tensors.reserve(6);
  packed.tensors.push_back(input);
  packed.tensors.push_back(linear_weight);
  packed.tensors.push_back(target);
  if (linear_bias.has_value()) {
    packed.slots.linear_bias = static_cast<int>(packed.tensors.size());
    packed.tensors.push_back(*linear_bias);
  }
  if (weight.has_value()) {
    packed.slots.weight = static_cast<int>(packed.tensors.size());
    packed.tensors.push_back(*weight);
  }
  if (grad_output.has_value()) {
    packed.slots.grad_output = static_cast<int>(packed.tensors.size());
    packed.tensors.push_back(*grad_output);
  }
  return packed;
}

[[nodiscard]] std::optional<ConstTensor> ToOptionalConstTensor(
    const std::optional<at::Tensor>& t) {
  if (!t.has_value()) {
    return std::nullopt;
  }
  return ConstTensor(*t);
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
      return torch::autograd::variable_list(9);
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
    const at::Tensor& input = saved[0];
    const at::Tensor& linear_weight = saved[1];
    const at::Tensor& target = saved[2];
    const std::optional<at::Tensor> linear_bias =
        has_linear_bias ? std::optional<at::Tensor>(saved[3]) : std::nullopt;
    const std::optional<at::Tensor> weight =
        has_weight ? std::optional<at::Tensor>(saved[4]) : std::nullopt;

    const c10::SymInt ignore_index = ctx->saved_data["ignore_index"].toSymInt();
    const c10::SymInt batch_chunk_size =
        ctx->saved_data["batch_chunk_size"].toSymInt();
    const std::string& acc_policy = ctx->saved_data["acc_policy"].toStringRef();
    const auto acc_dtype =
        static_cast<at::ScalarType>(ctx->saved_data["acc_dtype"].toInt());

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
      grads = bwd_op->call(grad_outputs[0], input, linear_weight, target,
                           linear_bias, weight, ignore_index, batch_chunk_size,
                           acc_policy, acc_dtype, compute_input_grad,
                           compute_weight_grad, compute_bias_grad);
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
        const std::optional<at::Tensor> sanitized_bias =
            SanitizeOptionalTensor(linear_bias);
        const std::optional<at::Tensor> sanitized_weight =
            SanitizeOptionalTensor(weight);
        TT_ASSIGN_OR_THROW(
            const ValidatedLceParams validated,
            ValidateLinearCrossEntropyInputs(
                LceMode::kScalarFwdGrad, input, linear_weight, target,
                ToOptionalConstTensor(sanitized_bias),
                ToOptionalConstTensor(sanitized_weight), std::nullopt,
                reduction, ignore_index, label_smoothing, batch_chunk_size,
                acc_policy, acc_dtype));
        TT_ASSIGN_OR_THROW(const mlir::ElementType in_dtype_mlir,
                           ConvertTo<mlir::ElementType>(input.scalar_type()));
        TT_ASSIGN_OR_THROW(const mlir::ElementType acc_dtype_mlir,
                           ConvertTo<mlir::ElementType>(acc_dtype));
        const mlir::stablehlo::Precision precision =
            GetAndAddPrecisionTo(param_keys);

        PackedDispatchInputs packed =
            PackDispatchInputs(input, linear_weight, target, sanitized_bias,
                               sanitized_weight, std::nullopt);
        const LceBuildConfig config{
            .mode = LceMode::kScalarFwdGrad,
            .reduction = validated.reduction,
            .acc_policy = validated.acc_policy,
            .target_kind = validated.target_kind,
            .in_dtype = in_dtype_mlir,
            .acc_dtype = acc_dtype_mlir,
            .precision = precision,
            .ignore_index = validated.ignore_index,
            .batch_chunk_size = validated.batch_chunk_size,
            .grad_mask =
                LceGradMask{
                    .input = compute_input_grad,
                    .linear_weight = compute_linear_weight_grad,
                    .linear_bias = compute_linear_bias_grad,
                },
            .slots = packed.slots,
        };

        const Dimensions loss_dims = {};
        const Dimensions gi_dims =
            compute_input_grad
                ? Dimensions{validated.num_batches, validated.in_features}
                : Dimensions{0, 0};
        const Dimensions gw_dims =
            compute_linear_weight_grad
                ? Dimensions{validated.num_classes, validated.in_features}
                : Dimensions{0, 0};
        const Dimensions gb_dims = compute_linear_bias_grad
                                       ? Dimensions{validated.num_classes}
                                       : Dimensions{0};

        const std::array<mlir::ElementType, 4> out_dtypes = {
            in_dtype_mlir, in_dtype_mlir, in_dtype_mlir, in_dtype_mlir};
        const std::array<absl::Span<const int64_t>, 4> out_dims_list = {
            loss_dims, gi_dims, gw_dims, gb_dims};

        auto op_builder = [config](absl::Span<mlir::MlirOp> inputs,
                                   mlir::MlirBuilder& builder)
            -> absl::StatusOr<MlirOpResults<4>> {
          TT_ASSIGN_OR_RETURN(
              mlir::SmallVector<mlir::MlirOp> res,
              BuildLinearCrossEntropyChunkedShlo(inputs, builder, config));
          return MlirOpResults<4>{res[0], res[1], res[2], res[3]};
        };

        TT_ASSIGN_OR_THROW(
            (std::array<DeviceBufferRef, 4> result_buffers),
            (DispatchOp<kDynamicSize, 4>(
                std::move(op_builder), packed.tensors,
                {.out_dtypes = out_dtypes,
                 .out_dims_list = out_dims_list,
                 .op_param_cache_keys = std::move(param_keys)})));
        return {MakeTensor(std::move(result_buffers[0])),
                MakeTensor(std::move(result_buffers[1])),
                MakeTensor(std::move(result_buffers[2])),
                MakeTensor(std::move(result_buffers[3]))};
      });
}

at::Tensor TorchNnLinearCrossEntropyBatchChunkedNoReduction(
    const at::Tensor& input, const at::Tensor& linear_weight,
    const at::Tensor& target, const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, const c10::SymInt ignore_index,
    const c10::SymInt batch_chunk_size, const std::string_view acc_policy,
    const at::ScalarType acc_dtype) {
  TT_KERNEL(
      OpName::kLinearCrossEntropyBatchChunkedNoReduction, param_keys,
      (input, linear_weight, target, linear_bias, weight, ignore_index,
       batch_chunk_size, acc_policy, acc_dtype),
      {
        const std::optional<at::Tensor> sanitized_bias =
            SanitizeOptionalTensor(linear_bias);
        const std::optional<at::Tensor> sanitized_weight =
            SanitizeOptionalTensor(weight);
        TT_ASSIGN_OR_THROW(const ValidatedLceParams validated,
                           ValidateLinearCrossEntropyInputs(
                               LceMode::kNoReductionFwd, input, linear_weight,
                               target, ToOptionalConstTensor(sanitized_bias),
                               ToOptionalConstTensor(sanitized_weight),
                               std::nullopt, std::nullopt, ignore_index, 0.0,
                               batch_chunk_size, acc_policy, acc_dtype));
        TT_ASSIGN_OR_THROW(const mlir::ElementType in_dtype_mlir,
                           ConvertTo<mlir::ElementType>(input.scalar_type()));
        TT_ASSIGN_OR_THROW(const mlir::ElementType acc_dtype_mlir,
                           ConvertTo<mlir::ElementType>(acc_dtype));
        const mlir::stablehlo::Precision precision =
            GetAndAddPrecisionTo(param_keys);

        PackedDispatchInputs packed =
            PackDispatchInputs(input, linear_weight, target, sanitized_bias,
                               sanitized_weight, std::nullopt);
        const LceBuildConfig config{
            .mode = LceMode::kNoReductionFwd,
            .reduction = LceReduction::kNone,
            .acc_policy = validated.acc_policy,
            .target_kind = validated.target_kind,
            .in_dtype = in_dtype_mlir,
            .acc_dtype = acc_dtype_mlir,
            .precision = precision,
            .ignore_index = validated.ignore_index,
            .batch_chunk_size = validated.batch_chunk_size,
            .grad_mask = LceGradMask{},
            .slots = packed.slots,
        };

        const Dimensions out_dims = {validated.num_batches};
        auto op_builder =
            [config](
                absl::Span<mlir::MlirOp> inputs,
                mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
          TT_ASSIGN_OR_RETURN(
              mlir::SmallVector<mlir::MlirOp> res,
              BuildLinearCrossEntropyChunkedShlo(inputs, builder, config));
          return res[0];
        };

        TT_ASSIGN_OR_THROW(
            DeviceBufferRef result_buffer,
            (DispatchOp<kDynamicSize, 1>(
                std::move(op_builder), packed.tensors,
                {.out_dtype = in_dtype_mlir,
                 .out_dims = out_dims,
                 .op_param_cache_keys = std::move(param_keys)})));
        return MakeTensor(std::move(result_buffer));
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
  TT_KERNEL(
      OpName::kTpuLinearCrossEntropyBatchChunkedNoReductionBackward, param_keys,
      (grad_output, input, linear_weight, target, linear_bias, weight,
       ignore_index, batch_chunk_size, acc_policy, acc_dtype,
       compute_input_grad, compute_linear_weight_grad,
       compute_linear_bias_grad),
      {
        const std::optional<at::Tensor> sanitized_bias =
            SanitizeOptionalTensor(linear_bias);
        const std::optional<at::Tensor> sanitized_weight =
            SanitizeOptionalTensor(weight);
        TT_ASSIGN_OR_THROW(
            const ValidatedLceParams validated,
            ValidateLinearCrossEntropyInputs(
                LceMode::kNoReductionBwd, input, linear_weight, target,
                ToOptionalConstTensor(sanitized_bias),
                ToOptionalConstTensor(sanitized_weight),
                ConstTensor(grad_output), std::nullopt, ignore_index, 0.0,
                batch_chunk_size, acc_policy, acc_dtype));
        TT_ASSIGN_OR_THROW(const mlir::ElementType in_dtype_mlir,
                           ConvertTo<mlir::ElementType>(input.scalar_type()));
        TT_ASSIGN_OR_THROW(const mlir::ElementType acc_dtype_mlir,
                           ConvertTo<mlir::ElementType>(acc_dtype));
        const mlir::stablehlo::Precision precision =
            GetAndAddPrecisionTo(param_keys);

        PackedDispatchInputs packed =
            PackDispatchInputs(input, linear_weight, target, sanitized_bias,
                               sanitized_weight, grad_output);
        const LceBuildConfig config{
            .mode = LceMode::kNoReductionBwd,
            .reduction = LceReduction::kNone,
            .acc_policy = validated.acc_policy,
            .target_kind = validated.target_kind,
            .in_dtype = in_dtype_mlir,
            .acc_dtype = acc_dtype_mlir,
            .precision = precision,
            .ignore_index = validated.ignore_index,
            .batch_chunk_size = validated.batch_chunk_size,
            .grad_mask =
                LceGradMask{
                    .input = compute_input_grad,
                    .linear_weight = compute_linear_weight_grad,
                    .linear_bias = compute_linear_bias_grad,
                },
            .slots = packed.slots,
        };

        const Dimensions gi_dims =
            compute_input_grad
                ? Dimensions{validated.num_batches, validated.in_features}
                : Dimensions{0, 0};
        const Dimensions gw_dims =
            compute_linear_weight_grad
                ? Dimensions{validated.num_classes, validated.in_features}
                : Dimensions{0, 0};
        const Dimensions gb_dims = compute_linear_bias_grad
                                       ? Dimensions{validated.num_classes}
                                       : Dimensions{0};

        const std::array<mlir::ElementType, 3> out_dtypes = {
            in_dtype_mlir, in_dtype_mlir, in_dtype_mlir};
        const std::array<absl::Span<const int64_t>, 3> out_dims_list = {
            gi_dims, gw_dims, gb_dims};

        auto op_builder = [config](absl::Span<mlir::MlirOp> inputs,
                                   mlir::MlirBuilder& builder)
            -> absl::StatusOr<MlirOpResults<3>> {
          TT_ASSIGN_OR_RETURN(
              mlir::SmallVector<mlir::MlirOp> res,
              BuildLinearCrossEntropyChunkedShlo(inputs, builder, config));
          return MlirOpResults<3>{res[0], res[1], res[2]};
        };

        TT_ASSIGN_OR_THROW(
            (std::array<DeviceBufferRef, 3> result_buffers),
            (DispatchOp<kDynamicSize, 3>(
                std::move(op_builder), packed.tensors,
                {.out_dtypes = out_dtypes,
                 .out_dims_list = out_dims_list,
                 .op_param_cache_keys = std::move(param_keys)})));
        return {MakeTensor(std::move(result_buffers[0])),
                MakeTensor(std::move(result_buffers[1])),
                MakeTensor(std::move(result_buffers[2]))};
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

}  // namespace torch_tpu
