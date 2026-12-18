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

// ANY_OP_IMPL_FILENAME_OK=shared chunked linear LM-head helpers used by
// F.linear_cross_entropy and torch.tpu.ops.linear_cross_entropy.

#include "csrc/ops/linear_cross_entropy/chunked_linear_utils.h"

#include <algorithm>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>

#include "ATen/core/TensorBody.h"
#include "ATen/ops/empty.h"
#include "absl/algorithm/container.h"
#include "absl/functional/function_ref.h"
#include "absl/log/absl_check.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/a_min_max/a_min_max.h"
#include "csrc/ops/op_builder_utils.h"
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
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

// -----------------------------------------------------------------------------
// Validation & Meta Helpers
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

absl::Status ValidateLinearAccDtype(const at::ScalarType in_dtype,
                                    const at::ScalarType acc_dtype) {
  const bool is_valid_acc_dtype =
      (acc_dtype == in_dtype) || ((in_dtype == at::ScalarType::Half ||
                                   in_dtype == at::ScalarType::BFloat16) &&
                                  acc_dtype == at::ScalarType::Float);
  TT_RET_CHECK(is_valid_acc_dtype, error::kInvalidArgument)
      << "expected acc_dtype to match input dtype " << ToString(in_dtype)
      << " (or float32 for float16/bfloat16 input), got "
      << ToString(acc_dtype);
  return absl::OkStatus();
}

bool HasDynamicTensor(const at::Tensor& tensor) {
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
                           const bool allow_bound_mismatch) {
  const absl::Span<const int64_t> actual = absl::MakeConstSpan(tensor.sizes());
  const bool ok = allow_bound_mismatch ? (actual.size() == expected.size())
                                       : (actual == expected);
  TT_RET_CHECK(ok, error::kInvalidArgument)
      << "expected " << name << " shape " << ToString(expected) << ", got "
      << ToString(actual);
  return absl::OkStatus();
}

absl::StatusOr<PaddedBatchDims> ComputeValidatedPaddedBatchSize(
    const int64_t num_batches, const int64_t batch_chunk_size) {
  ABSL_CHECK(num_batches >= 1)  // CRASH_OK=internal invariant
      << "Expected num_batches >= 1, got " << num_batches
      << ". This is a TorchTPU bug.";
  ABSL_CHECK(batch_chunk_size >= 1)  // CRASH_OK=internal invariant
      << "Expected batch_chunk_size >= 1, got " << batch_chunk_size
      << ". This is a TorchTPU bug.";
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

std::tuple<at::Tensor, at::Tensor, at::Tensor> MakeMetaLinearGrads(
    const at::Tensor& input, const at::Tensor& weight,
    const bool compute_input_grad, const bool compute_weight_grad,
    const bool compute_bias_grad) {
  at::Tensor grad_input =
      compute_input_grad ? at::empty_symint(input.sym_sizes(), input.options())
                         : at::empty({0, 0}, input.options());
  at::Tensor grad_weight =
      compute_weight_grad
          ? at::empty_symint(weight.sym_sizes(), input.options())
          : at::empty({0, 0}, input.options());
  at::Tensor grad_bias =
      compute_bias_grad
          ? at::empty_symint({weight.sym_size(0)}, input.options())
          : at::empty({0}, input.options());
  return {std::move(grad_input), std::move(grad_weight), std::move(grad_bias)};
}

// -----------------------------------------------------------------------------
// StableHLO Utilities
// -----------------------------------------------------------------------------

mlir::MlirOp MakeZeroTensor(mlir::MlirBuilder& builder,
                            const mlir::ElementType elem_type,
                            const absl::Span<const int64_t> shape) {
  const mlir::RankedTensorType type =
      mlir::makeTensorType(builder.getContext(), AsArrayRef(shape), elem_type);
  if (absl::c_linear_search(shape, 0)) {
    return mlir::stablehlo::Constant(
        builder, mlir::makeConstant(mlir::ArrayRef<int64_t>{}, type));
  }
  return MakeConstant(builder, 0.0, type);
}

namespace {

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

}  // namespace

mlir::MlirOp RebindOp(mlir::MlirBuilder& builder, mlir::MlirOp op) {
  return mlir::MlirOp(builder, op.getValue());
}

std::optional<mlir::MlirOp> RebindOptionalOp(mlir::MlirBuilder& builder,
                                             std::optional<mlir::MlirOp> op) {
  return op.has_value() ? std::optional<mlir::MlirOp>(RebindOp(builder, *op))
                        : std::nullopt;
}

mlir::MlirOp AlignStaticDim(mlir::MlirOp op, const int64_t dim,
                            const int64_t target_size, mlir::MlirOp pad_value) {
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

mlir::MlirOp SliceChunk(mlir::MlirOp op, mlir::MlirOp offset,
                        mlir::MlirOp zero_i32, const int64_t chunk_size,
                        const ChunkAccessMode mode) {
  if (mode == ChunkAccessMode::kDirect) return op;
  const Dimensions shape = GetStaticShape(op);
  if (shape.size() == 1) {
    return mlir::stablehlo::DynamicSlice(op, {offset}, {chunk_size});
  }
  return mlir::stablehlo::DynamicSlice(op, {offset, zero_i32},
                                       {chunk_size, shape[1]});
}

mlir::MlirOp ZeroPastColRuntime(mlir::MlirBuilder& builder, mlir::MlirOp op,
                                std::optional<mlir::MlirOp> c_runtime) {
  if (!c_runtime.has_value()) return op;
  mlir::MlirOp zero =
      MakeScalarConstant(builder, 0.0, GetTensorTypeOrDie(op).getElementType());
  return FillPastRuntimeSizes(op, zero, {std::nullopt, c_runtime});
}

mlir::MlirOp MaskRows2D(mlir::MlirBuilder& builder, mlir::MlirOp op,
                        mlir::MlirOp row_mask) {
  const Dimensions shape = GetStaticShape(op);
  const mlir::RankedTensorType mask_2d_type =
      mlir::makeTensorType(builder.getContext(), AsArrayRef<int64_t>(shape),
                           mlir::ElementType::PRED);
  mlir::MlirOp mask_2d =
      mlir::stablehlo::BroadcastInDim(mask_2d_type, row_mask, {0});
  mlir::MlirOp zero_2d = MakeConstantLike(op, 0.0);
  return mlir::stablehlo::Select(mask_2d, op, zero_2d);
}

std::optional<mlir::MlirOp> FirstRuntimeSize(
    const std::initializer_list<std::optional<mlir::MlirOp>> candidates) {
  for (std::optional<mlir::MlirOp> candidate : candidates) {
    if (candidate.has_value()) return candidate;
  }
  return std::nullopt;
}

AxisBound MakeAxisBound(const StaticAtBounds& sb, const int64_t dim) {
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

std::optional<mlir::MlirOp> SanitizeOptional1DInput(
    mlir::MlirBuilder& builder, const std::optional<StaticAtBounds>& sb,
    const int64_t target_bound, std::optional<mlir::MlirOp> rt) {
  if (!sb.has_value()) return std::nullopt;
  mlir::MlirOp zero_opt = MakeScalarConstant(
      builder, 0.0, GetTensorTypeOrDie(sb->op).getElementType());
  mlir::MlirOp aligned = AlignStaticDim(sb->op, 0, target_bound, zero_opt);
  return FillPastRuntimeSizes(aligned, zero_opt, {rt});
}

// -----------------------------------------------------------------------------
// Chunked LM-Head Builders
// -----------------------------------------------------------------------------

ChunkedTargetMaskResult PrepareChunkedTargetMaskAndSafeIndices(
    mlir::MlirBuilder& builder, mlir::MlirOp target, const int64_t n_pad,
    const int64_t c_bound, const int64_t ignore_index,
    mlir::MlirOp n_runtime_i32, const bool need_row_valid) {
  mlir::MLIRContext& ctx = builder.getContext();
  mlir::MlirOp ignore_i64 =
      MakeScalarConstant(builder, ignore_index, mlir::ElementType::I64);
  mlir::MlirOp target_i64 = AlignStaticDim(target, 0, n_pad, ignore_i64);
  const mlir::RankedTensorType target_i64_type =
      mlir::makeTensorType(ctx, {n_pad}, mlir::ElementType::I64);
  mlir::MlirOp ignore_bcast =
      mlir::stablehlo::BroadcastInDim(target_i64_type, ignore_i64, {});
  mlir::MlirOp is_ignored = mlir::stablehlo::Compare(
      target_i64, ignore_bcast, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp active = mlir::stablehlo::Not(is_ignored);

  std::optional<mlir::MlirOp> global_row_valid = BuildChunkRowValid(
      builder, std::nullopt, n_runtime_i32, n_pad, need_row_valid);
  if (global_row_valid.has_value()) {
    active = mlir::stablehlo::And(active, *global_row_valid);
  }

  mlir::MlirOp zero_i64_pad =
      MakeConstant(builder, int64_t{0}, target_i64_type);
  mlir::MlirOp safe_target_i64 =
      mlir::stablehlo::Select(active, target_i64, zero_i64_pad);
  const bool use_i32_target = (c_bound <= std::numeric_limits<int32_t>::max());
  mlir::MlirOp target_pad = use_i32_target
                                ? mlir::stablehlo::ConvertElementType(
                                      safe_target_i64, mlir::ElementType::I32)
                                : safe_target_i64;
  return ChunkedTargetMaskResult{
      .target_pad = target_pad,
      .active = active,
      .global_row_valid = global_row_valid,
  };
}

std::optional<mlir::MlirOp> BuildChunkRowValid(
    mlir::MlirBuilder& builder, std::optional<mlir::MlirOp> offset,
    mlir::MlirOp n_runtime_i32, const int64_t chunk_size,
    const bool need_row_valid) {
  if (!need_row_valid) return std::nullopt;
  const mlir::RankedTensorType i32_chunk_type = mlir::makeTensorType(
      builder.getContext(), {chunk_size}, mlir::ElementType::I32);
  mlir::MlirOp row_indices = mlir::stablehlo::Iota(builder, i32_chunk_type, 0);
  if (offset.has_value()) {
    mlir::MlirOp offset_bcast =
        mlir::stablehlo::BroadcastInDim(i32_chunk_type, *offset, {});
    row_indices = mlir::stablehlo::Add(row_indices, offset_bcast);
  }
  mlir::MlirOp n_rt_bcast =
      mlir::stablehlo::BroadcastInDim(i32_chunk_type, n_runtime_i32, {});
  return mlir::stablehlo::Compare(row_indices, n_rt_bcast,
                                  mlir::stablehlo::ComparisonDirection::LT);
}

mlir::MlirOp BuildChunkLinearLogits(
    mlir::MlirBuilder& builder, std::optional<mlir::MlirOp> x_chunk,
    mlir::MlirOp linear_weight, std::optional<mlir::MlirOp> linear_bias_logits,
    const int64_t chunk_size, const int64_t d_bound, const int64_t c_bound,
    const mlir::ElementType logits_dtype,
    const mlir::stablehlo::Precision precision) {
  const mlir::RankedTensorType logits_type = mlir::makeTensorType(
      builder.getContext(), {chunk_size, c_bound}, logits_dtype);
  if (d_bound == 0) {
    if (linear_bias_logits.has_value()) {
      mlir::MlirOp bias = *linear_bias_logits;
      return mlir::stablehlo::BroadcastInDim(logits_type, bias, {1});
    }
    return MakeConstant(builder, 0.0, logits_type);
  }
  ABSL_CHECK(x_chunk.has_value())  // CRASH_OK=internal invariant
      << "Expected x_chunk when d_bound > 0. This is a TorchTPU bug.";
  mlir::MlirOp logits = BuildLinearDot(*x_chunk, linear_weight, {1}, {1},
                                       logits_dtype, precision);
  if (linear_bias_logits.has_value()) {
    mlir::MlirOp bias = *linear_bias_logits;
    mlir::MlirOp bias_bcast =
        mlir::stablehlo::BroadcastInDim(logits_type, bias, {1});
    logits = mlir::stablehlo::Add(logits, bias_bcast);
  }
  return logits;
}

absl::StatusOr<ChunkSoftmaxStats> BuildChunkSoftmaxStats(
    mlir::MlirBuilder& builder, mlir::MlirOp logits,
    std::optional<mlir::MlirOp> c_runtime, const mlir::ElementType reduce_dtype,
    const bool compute_log_denom, const bool compute_probs) {
  const mlir::RankedTensorType logits_type = GetTensorTypeOrDie(logits);
  if (c_runtime.has_value()) {
    mlir::MlirOp neg_inf =
        MakeScalarConstant(builder, -std::numeric_limits<double>::infinity(),
                           logits_type.getElementType());
    logits = FillPastRuntimeSizes(logits, neg_inf, {std::nullopt, c_runtime});
  }
  TT_ASSIGN_OR_RETURN(mlir::MlirOp row_max,
                      BuildAMinMaxShlo(Dimensions{1}, ReductionMode::kDropDims,
                                       AMinMaxOp::kAmax, logits));
  mlir::MlirOp row_max_bcast =
      mlir::stablehlo::BroadcastInDim(logits_type, row_max, {0});
  mlir::MlirOp shifted = mlir::stablehlo::Subtract(logits, row_max_bcast);
  mlir::MlirOp exp_shifted = mlir::stablehlo::Exp(shifted);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp exp_shifted_sum,
                      CastIfNeeded(exp_shifted, reduce_dtype));
  exp_shifted_sum = ZeroPastColRuntime(builder, exp_shifted_sum, c_runtime);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp sumexp,
                      BuildSumShlo(exp_shifted_sum, {1},
                                   ReductionMode::kDropDims, reduce_dtype));

  ChunkSoftmaxStats stats{.shifted = shifted};
  if (compute_log_denom) {
    stats.log_denom = mlir::stablehlo::Log(sumexp);
  }
  if (compute_probs) {
    mlir::MlirOp sumexp_bcast = mlir::stablehlo::BroadcastInDim(
        GetTensorTypeOrDie(exp_shifted_sum), sumexp, {0});
    stats.probs = mlir::stablehlo::Div(exp_shifted_sum, sumexp_bcast);
  }
  return stats;
}

mlir::MlirOp BuildTargetColumnMask(mlir::MlirBuilder& builder,
                                   mlir::MlirOp t_chunk,
                                   const int64_t c_bound) {
  const mlir::RankedTensorType t_type = GetTensorTypeOrDie(t_chunk);
  const mlir::RankedTensorType iota_type = mlir::makeTensorType(
      builder.getContext(), {t_type.getDimSize(0), c_bound},
      t_type.getElementType());
  mlir::MlirOp col_iota = mlir::stablehlo::Iota(builder, iota_type, 1);
  mlir::MlirOp t_bcast =
      mlir::stablehlo::BroadcastInDim(iota_type, t_chunk, {0});
  return mlir::stablehlo::Compare(col_iota, t_bcast,
                                  mlir::stablehlo::ComparisonDirection::EQ);
}

absl::StatusOr<mlir::MlirOp> GatherChunkTargetColumn(
    mlir::MlirOp is_target_col, mlir::MlirOp values_2d,
    const mlir::ElementType reduce_dtype) {
  TT_ASSIGN_OR_RETURN(mlir::MlirOp values_reduce,
                      CastIfNeeded(values_2d, reduce_dtype));
  mlir::MlirOp zero_2d = MakeConstantLike(values_reduce, 0.0);
  mlir::MlirOp target_masked =
      mlir::stablehlo::Select(is_target_col, values_reduce, zero_2d);
  return BuildSumShlo(target_masked, {1}, ReductionMode::kDropDims,
                      reduce_dtype);
}

absl::Status BuildChunkBackwardMatmuls(
    const ChunkedLinearBackwardMatmulConfig& config, mlir::MlirOp linear_weight,
    mlir::MlirOp grad_logits, std::optional<mlir::MlirOp> x_chunk,
    mlir::MlirOp offset, mlir::MlirOp zero_i32, const ChunkAccessMode mode,
    ChunkedLinearGradAccumulators& accum) {
  if (config.grad_mask.bias) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp db_chunk,
                        BuildSumShlo(grad_logits, {0}, ReductionMode::kDropDims,
                                     config.reduce_dtype));
    if (mode == ChunkAccessMode::kDirect) {
      accum.grad_bias = db_chunk;
    } else {
      ABSL_CHECK(accum.grad_bias.has_value())  // CRASH_OK=internal invariant
          << "Expected grad_bias accumulator in kDynamicSlice mode. This is a "
             "TorchTPU bug.";
      accum.grad_bias = mlir::stablehlo::Add(*accum.grad_bias, db_chunk);
    }
  }
  if (config.d_bound == 0 ||
      (!config.grad_mask.input && !config.grad_mask.weight)) {
    return absl::OkStatus();
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp gl_mm,
                      CastIfNeeded(grad_logits, config.bwd_mm_dtype));

  if (config.grad_mask.input) {
    mlir::MlirOp dx_acc = BuildLinearDot(gl_mm, linear_weight, {1}, {0},
                                         config.reduce_dtype, config.precision);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp dx_chunk,
                        CastIfNeeded(dx_acc, config.in_dtype));
    if (mode == ChunkAccessMode::kDirect) {
      accum.grad_input = dx_chunk;
    } else {
      ABSL_CHECK(accum.grad_input.has_value())  // CRASH_OK=internal invariant
          << "Expected grad_input accumulator in kDynamicSlice mode. This is a "
             "TorchTPU bug.";
      accum.grad_input = mlir::stablehlo::DynamicUpdateSlice(
          *accum.grad_input, dx_chunk, {offset, zero_i32});
    }
  }
  if (config.grad_mask.weight) {
    ABSL_CHECK(x_chunk.has_value())  // CRASH_OK=internal invariant
        << "Expected x_chunk when d_bound > 0. This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(mlir::MlirOp x_mm,
                        CastIfNeeded(*x_chunk, config.bwd_mm_dtype));
    mlir::MlirOp dw_acc = BuildLinearDot(gl_mm, x_mm, {0}, {0},
                                         config.reduce_dtype, config.precision);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp dw_chunk,
                        CastIfNeeded(dw_acc, config.grad_weight_acc_dtype));
    if (mode == ChunkAccessMode::kDirect) {
      accum.grad_weight = dw_chunk;
    } else {
      ABSL_CHECK(accum.grad_weight.has_value())  // CRASH_OK=internal invariant
          << "Expected grad_weight accumulator in kDynamicSlice mode. This is "
             "a TorchTPU bug.";
      accum.grad_weight = mlir::stablehlo::Add(*accum.grad_weight, dw_chunk);
    }
  }
  return absl::OkStatus();
}

namespace {

mlir::MlirOp FinalizeGradInput(mlir::MlirBuilder& builder,
                               const ChunkedLinearGradFinalizeSpec& spec,
                               const std::optional<mlir::MlirOp>& accum) {
  if (!spec.grad_mask.input) {
    return MakeZeroTensor(builder, spec.in_dtype, {0, 0});
  }
  mlir::MlirOp grad_input;
  if (spec.n_bound == 0 || spec.d_bound == 0) {
    grad_input =
        MakeZeroTensor(builder, spec.in_dtype, {spec.n_bound, spec.d_bound});
  } else {
    ABSL_CHECK(accum.has_value())  // CRASH_OK=internal invariant
        << "Expected grad_input accumulator when grad_mask.input is true. "
           "This is a TorchTPU bug.";
    grad_input = *accum;
    if (spec.n_pad > spec.n_bound) {
      grad_input = mlir::stablehlo::Slice(grad_input, {0, 0},
                                          {spec.n_bound, spec.d_bound}, {1, 1});
    }
  }
  return RestoreDynamicDimSizes(grad_input,
                                {spec.input_n_runtime, spec.input_d_runtime});
}

absl::StatusOr<mlir::MlirOp> FinalizeGradWeight(
    mlir::MlirBuilder& builder, const ChunkedLinearGradFinalizeSpec& spec,
    const std::optional<mlir::MlirOp>& accum) {
  if (!spec.grad_mask.weight) {
    return MakeZeroTensor(builder, spec.in_dtype, {0, 0});
  }
  mlir::MlirOp grad_weight;
  if (spec.n_bound == 0 || spec.d_bound == 0) {
    grad_weight =
        MakeZeroTensor(builder, spec.in_dtype, {spec.c_bound, spec.lw_d_bound});
  } else {
    ABSL_CHECK(accum.has_value())  // CRASH_OK=internal invariant
        << "Expected grad_weight accumulator when grad_mask.weight is true. "
           "This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(grad_weight, CastIfNeeded(*accum, spec.in_dtype));
    if (spec.lw_d_bound != spec.d_bound) {
      mlir::MlirOp zero_in = MakeScalarConstant(builder, 0.0, spec.in_dtype);
      grad_weight = AlignStaticDim(grad_weight, 1, spec.lw_d_bound, zero_in);
    }
  }
  return RestoreDynamicDimSizes(grad_weight,
                                {spec.lw_c_runtime, spec.lw_d_runtime});
}

absl::StatusOr<mlir::MlirOp> FinalizeGradBias(
    mlir::MlirBuilder& builder, const ChunkedLinearGradFinalizeSpec& spec,
    const std::optional<mlir::MlirOp>& accum) {
  if (!spec.grad_mask.bias) {
    return MakeZeroTensor(builder, spec.in_dtype, {0});
  }
  mlir::MlirOp grad_bias;
  if (spec.n_bound == 0) {
    grad_bias = MakeZeroTensor(builder, spec.in_dtype, {spec.c_bound});
  } else {
    ABSL_CHECK(accum.has_value())  // CRASH_OK=internal invariant
        << "Expected grad_bias accumulator when grad_mask.bias is true. This "
           "is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(grad_bias, CastIfNeeded(*accum, spec.in_dtype));
  }
  return RestoreDynamicDimSizes(grad_bias, {spec.lw_c_runtime});
}

}  // namespace

absl::StatusOr<ChunkedLinearGradOutputs> FinalizeLinearGradOutputs(
    mlir::MlirBuilder& builder, const ChunkedLinearGradFinalizeSpec& spec,
    const ChunkedLinearGradAccumulators& accum) {
  mlir::MlirOp grad_input = FinalizeGradInput(builder, spec, accum.grad_input);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_weight,
                      FinalizeGradWeight(builder, spec, accum.grad_weight));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_bias,
                      FinalizeGradBias(builder, spec, accum.grad_bias));
  return ChunkedLinearGradOutputs{
      .grad_input = grad_input,
      .grad_weight = grad_weight,
      .grad_bias = grad_bias,
  };
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> RunChunkedWhile(
    mlir::MlirBuilder& builder, mlir::SmallVector<mlir::MlirOp> init_state_args,
    const int64_t num_chunks, const int64_t chunk_size,
    std::optional<mlir::MlirOp> n_runtime,
    const absl::FunctionRef<absl::StatusOr<mlir::SmallVector<mlir::MlirOp>>(
        mlir::RegionBuilder&, mlir::SmallVector<mlir::MlirOp>, mlir::MlirOp)>
        step_fn) {
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  ABSL_CHECK(  // CRASH_OK=internal invariant
      num_chunks >= 1 && num_chunks <= kMaxInt32)
      << "Expected num_chunks in [1, " << kMaxInt32 << "], got " << num_chunks
      << ". This is a TorchTPU bug.";
  ABSL_CHECK(  // CRASH_OK=internal invariant
      chunk_size >= 1 && chunk_size <= kMaxInt32)
      << "Expected chunk_size in [1, " << kMaxInt32 << "], got " << chunk_size
      << ". This is a TorchTPU bug.";
  mlir::MlirOp init_iter =
      MakeScalarConstant(builder, int32_t{0}, mlir::ElementType::I32);
  init_state_args.insert(init_state_args.begin(), init_iter);

  absl::Status body_status = absl::OkStatus();
  mlir::SmallVector<mlir::MlirOp> loop_results = mlir::stablehlo::While(
      builder, init_state_args,
      [num_chunks, chunk_size, n_runtime](mlir::RegionBuilder& cond) {
        mlir::SmallVector<mlir::MlirOp> args = mlir::stablehlo::Arguments(
            cond, cond.getOp<mlir::stablehlo::WhileOp>());
        mlir::MlirOp limit = MakeScalarConstant(
            cond, static_cast<int32_t>(num_chunks), mlir::ElementType::I32);
        mlir::MlirOp cond_val = mlir::stablehlo::Compare(
            args[0], limit, mlir::stablehlo::ComparisonDirection::LT);
        if (n_runtime.has_value()) {
          mlir::MlirOp chunk_i32 = MakeScalarConstant(
              cond, static_cast<int32_t>(chunk_size), mlir::ElementType::I32);
          mlir::MlirOp offset = mlir::stablehlo::Mul(args[0], chunk_i32);
          mlir::MlirOp n_rt = RebindOp(cond, *n_runtime);
          mlir::MlirOp cond_n = mlir::stablehlo::Compare(
              offset, n_rt, mlir::stablehlo::ComparisonDirection::LT);
          cond_val = mlir::stablehlo::And(cond_val, cond_n);
        }
        mlir::stablehlo::Return(cond, cond_val);
      },
      [chunk_size, step_fn,
       &body_status](  // REF_CAPTURE_OK=called synchronously
          mlir::RegionBuilder& body) {
        mlir::SmallVector<mlir::MlirOp> args = mlir::stablehlo::Arguments(
            body, body.getOp<mlir::stablehlo::WhileOp>());
        mlir::MlirOp iter = args[0];
        mlir::MlirOp chunk_i32 = MakeScalarConstant(
            body, static_cast<int32_t>(chunk_size), mlir::ElementType::I32);
        mlir::MlirOp offset = mlir::stablehlo::Mul(iter, chunk_i32);
        mlir::MlirOp one_i32 =
            MakeScalarConstant(body, int32_t{1}, mlir::ElementType::I32);
        mlir::MlirOp next_iter = mlir::stablehlo::Add(iter, one_i32);

        mlir::SmallVector<mlir::MlirOp> curr_state_args(args.begin() + 1,
                                                        args.end());
        absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> next_state_args =
            step_fn(body, std::move(curr_state_args), offset);
        if (!next_state_args.ok()) {
          body_status = next_state_args.status();
          mlir::stablehlo::Return(body, args);
          return;
        }
        next_state_args->insert(next_state_args->begin(), next_iter);
        mlir::stablehlo::Return(body, *next_state_args);
      });
  TT_RETURN_IF_ERROR(body_status);
  return mlir::SmallVector<mlir::MlirOp>(loop_results.begin() + 1,
                                         loop_results.end());
}

}  // namespace torch_tpu
