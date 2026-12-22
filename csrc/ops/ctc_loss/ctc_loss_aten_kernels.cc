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

#include "csrc/ops/ctc_loss/ctc_loss_aten_kernels.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Reduction.h"
#include "ATen/ops/empty.h"
#include "ATen/ops/tensor.h"
#include "absl/base/optimization.h"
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
#include "csrc/common/static_shape_check.h"
#include "csrc/common/to_string.h"
#include "csrc/common/warnings.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/binary.h"
#include "csrc/ops/copy_from/copy_common.h"
#include "csrc/ops/copy_from/tpu_to_cpu.h"
#include "csrc/ops/cumsum/cumsum.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/reductions/reductions.h"
#include "csrc/ops/reductions/sum.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/csrc/autograd/custom_function.h"
#include "torch/csrc/autograd/function_hook.h"
#include "torch/headeronly/core/DeviceType.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

absl::Status ValidateLogProbsDtype(const at::Tensor& log_probs) {
  const c10::ScalarType dtype = log_probs.scalar_type();
  TT_RET_CHECK(dtype == at::kFloat || dtype == at::kDouble,
               error::kPythonNotImplementedError)
      << "not implemented for " << ToString(dtype);
  return absl::OkStatus();
}

enum class CtcLogProbsRank { k2dOr3d, k3dOnly };
enum class CtcTargetsDtypePolicy { kInt32OrInt64Only, kAllowPublicCast };

// Whether to zero infinite losses and gradients. If kYes, infinite
// losses/gradients are zeroed out.
enum class ZeroInfinity { kNo, kYes };

absl::Status ValidateCtcLossLogProbsAndBlank(
    const at::Tensor& log_probs, const int64_t blank,
    const CtcLogProbsRank rank_mode = CtcLogProbsRank::k2dOr3d) {
  if (rank_mode == CtcLogProbsRank::k3dOnly) {
    TT_RET_CHECK(log_probs.dim() == 3, error::kInvalidArgument)
        << "expected log_probs to be 3D, got " << log_probs.dim() << "D";
  } else {
    TT_RET_CHECK(log_probs.dim() == 2 || log_probs.dim() == 3,
                 error::kInvalidArgument)
        << "expected log_probs to be 2D or 3D, got " << log_probs.dim() << "D";
  }
  TT_RET_CHECK(log_probs.numel() > 0, error::kInvalidArgument)
      << "expected log_probs to be non-empty, got shape "
      << ToString(log_probs.sizes());
  const int64_t num_labels = log_probs.size(log_probs.dim() - 1);
  TT_RET_CHECK(blank >= 0 && blank < num_labels, error::kInvalidArgument)
      << "expected blank to be in range [0, " << num_labels << "), got "
      << blank;
  TT_RET_CHECK(log_probs.size(0) <= std::numeric_limits<int32_t>::max(),
               error::kPythonNotImplementedError)
      << "expected input sequence length to be <= "
      << std::numeric_limits<int32_t>::max() << ", got " << log_probs.size(0);
  return absl::OkStatus();
}

absl::Status ValidateCtcLossTargetsAndLengthShapes(
    const at::Tensor& log_probs, const at::Tensor& targets,
    const int64_t input_lengths_numel, const int64_t target_lengths_numel,
    const CtcTargetsDtypePolicy targets_dtype_policy) {
  if (targets_dtype_policy == CtcTargetsDtypePolicy::kInt32OrInt64Only) {
    TT_RET_CHECK(
        targets.scalar_type() == at::kInt || targets.scalar_type() == at::kLong,
        error::kInvalidArgument)
        << "expected targets dtype to be int32 or int64, got "
        << ToString(targets.scalar_type());
  } else {
    TT_RET_CHECK(!IsShellDtype(targets.scalar_type()),
                 error::kPythonNotImplementedError)
        << "casting from " << ToString(targets.scalar_type())
        << " to int64 is not supported";
  }
  TT_RET_CHECK(targets.dim() == 1 || targets.dim() == 2,
               error::kInvalidArgument)
      << "expected targets to be 1D or 2D, got " << targets.dim() << "D";
  const int64_t batch_size = log_probs.dim() == 3 ? log_probs.size(1) : 1;
  if (targets.dim() == 2) {
    TT_RET_CHECK(targets.size(0) == batch_size, error::kInvalidArgument)
        << "expected targets dim 0 to have size batch_size (" << batch_size
        << "), got " << targets.size(0);
  }
  TT_RET_CHECK(input_lengths_numel == batch_size, error::kInvalidArgument)
      << "expected input_lengths to have batch_size (" << batch_size
      << ") elements, got " << input_lengths_numel;
  TT_RET_CHECK(target_lengths_numel == batch_size, error::kInvalidArgument)
      << "expected target_lengths to have batch_size (" << batch_size
      << ") elements, got " << target_lengths_numel;
  return absl::OkStatus();
}

absl::Status ValidateCtcLossLengthTensorDtypes(
    const at::Tensor& input_lengths, const at::Tensor& target_lengths) {
  TT_RET_CHECK(
      at::isIntegralType(input_lengths.scalar_type(), /*includeBool=*/false),
      error::kInvalidArgument)
      << "expected input_lengths to have an integer dtype, got "
      << ToString(input_lengths.scalar_type());
  TT_RET_CHECK(
      at::isIntegralType(target_lengths.scalar_type(), /*includeBool=*/false),
      error::kInvalidArgument)
      << "expected target_lengths to have an integer dtype, got "
      << ToString(target_lengths.scalar_type());
  return absl::OkStatus();
}

absl::Status ValidateCtcLossTensorInputs(
    const at::Tensor& log_probs, const at::Tensor& targets,
    const at::Tensor& input_lengths, const at::Tensor& target_lengths,
    const int64_t blank, const CtcLogProbsRank log_probs_rank,
    const CtcTargetsDtypePolicy targets_dtype_policy) {
  TT_RETURN_IF_ERROR(
      ValidateCtcLossLengthTensorDtypes(input_lengths, target_lengths));
  TT_RETURN_IF_ERROR(ValidateLogProbsDtype(log_probs));
  TT_RETURN_IF_ERROR(
      ValidateCtcLossLogProbsAndBlank(log_probs, blank, log_probs_rank));
  return ValidateCtcLossTargetsAndLengthShapes(
      log_probs, targets, input_lengths.numel(), target_lengths.numel(),
      targets_dtype_policy);
}

absl::StatusOr<at::Tensor> CopyLengthTensorToHost(const at::Tensor& lengths) {
  const at::Tensor lengths_cpu =
      at::empty(lengths.sizes(), lengths.options().device(at::kCPU));
  TT_RETURN_IF_ERROR(CopyTpuToCpu(lengths, lengths_cpu,
                                  GetTransferSyncMode(/*non_blocking=*/false)));
  return (lengths_cpu.scalar_type() == at::kLong)
             ? lengths_cpu.contiguous()
             : lengths_cpu.to(at::kLong).contiguous();
}

absl::StatusOr<int64_t> ValidateAndResolveCtcLossTargetLengths(
    const at::Tensor& targets, const at::IntArrayRef target_lengths) {
  int64_t max_target_length = 0;
  int64_t total_target_length = 0;
  bool sum_overflowed = false;
  for (int64_t b = 0; b < static_cast<int64_t>(target_lengths.size()); ++b) {
    TT_RET_CHECK(target_lengths[b] >= 0, error::kInvalidArgument)
        << "expected target_lengths >= 0, got " << target_lengths[b];
    max_target_length = std::max(max_target_length, target_lengths[b]);
    if (target_lengths[b] >
        std::numeric_limits<int64_t>::max() - total_target_length) {
      sum_overflowed = true;
    } else {
      total_target_length += target_lengths[b];
    }
  }
  if (targets.dim() == 1) {
    TT_RET_CHECK(!sum_overflowed && total_target_length == targets.size(0),
                 error::kInvalidArgument)
        << "expected 1D targets to have size "
        << (sum_overflowed ? "within int64 range (sum overflowed)"
                           : std::to_string(total_target_length))
        << ", got " << targets.size(0);
    return max_target_length;
  }
  TT_RET_CHECK(targets.size(1) >= max_target_length, error::kInvalidArgument)
      << "expected targets to have size at least " << max_target_length
      << " at dim 1, got " << targets.size(1);
  return targets.size(1);
}

absl::StatusOr<int64_t> ValidateCtcLossLengthValues(
    const at::Tensor& log_probs, const at::Tensor& targets,
    const at::IntArrayRef input_lengths, const at::IntArrayRef target_lengths) {
  const int64_t max_input_length = log_probs.size(0);
  for (int64_t b = 0; b < static_cast<int64_t>(input_lengths.size()); ++b) {
    TT_RET_CHECK(input_lengths[b] >= 0, error::kInvalidArgument)
        << "expected input_lengths >= 0, got " << input_lengths[b];
    TT_RET_CHECK(input_lengths[b] <= max_input_length, error::kInvalidArgument)
        << "expected input_lengths <= " << max_input_length << ", got "
        << input_lengths[b];
  }
  return ValidateAndResolveCtcLossTargetLengths(targets, target_lengths);
}

// Resolves `max_target_length` (`S`) and validates length values. Full D2H
// length-bounds validation runs only when `ShouldRunHostDebugChecks()` is true
// (`TORCH_TPU_ENABLE_DEBUG_CHECKS=1` and `AllowsHostSyncValidation()`). When
// skipped, 2D `targets` avoids D2H completely using `targets.size(1)`, while 1D
// `targets` still copies `target_lengths` to host to determine `S` and validate
// `targets` size.
absl::StatusOr<int64_t> ResolveAndValidateCtcLossTensorLengths(
    const at::Tensor& log_probs, const at::Tensor& targets,
    const at::Tensor& input_lengths, const at::Tensor& target_lengths) {
  if (!ShouldRunHostDebugChecks()) {
    if (!GetEnableDebugChecks()) {
      TT_WARN_ONCE(
          WarningCategory::kCorrectness,
          "Unlike PyTorch on CUDA or CPU, TorchTPU doesn't by default validate "
          "tensor length bounds in ctc_loss() to avoid blocking TPU-to-CPU "
          "transfers. Set the TORCH_TPU_ENABLE_DEBUG_CHECKS environment "
          "variable to \"1\" to enable this check, which incurs a performance "
          "penalty.");
    } else if (ABSL_PREDICT_FALSE(IsGraphCaptureActive())) {
      TT_WARN_ONCE(
          WarningCategory::kCorrectness,
          "skipping tensor length bounds validation in ctc_loss() while a "
          "graph capture is active");
    }
    if (targets.dim() == 2) {
      return targets.size(1);
    }
    TT_ASSIGN_OR_RETURN(const at::Tensor target_lengths_cpu,
                        CopyLengthTensorToHost(target_lengths));
    // Non-templated const_data_ptr() avoids linking errors against older OSS
    // PyTorch wheels where TensorBase::const_data_ptr<int64_t>() is missing.
    return ValidateAndResolveCtcLossTargetLengths(
        targets, at::IntArrayRef(static_cast<const int64_t*>(
                                     target_lengths_cpu.const_data_ptr()),
                                 target_lengths_cpu.numel()));
  }
  TT_ASSIGN_OR_RETURN(const at::Tensor input_lengths_cpu,
                      CopyLengthTensorToHost(input_lengths));
  TT_ASSIGN_OR_RETURN(const at::Tensor target_lengths_cpu,
                      CopyLengthTensorToHost(target_lengths));
  return ValidateCtcLossLengthValues(
      log_probs, targets,
      at::IntArrayRef(
          static_cast<const int64_t*>(input_lengths_cpu.const_data_ptr()),
          input_lengths_cpu.numel()),
      at::IntArrayRef(
          static_cast<const int64_t*>(target_lengths_cpu.const_data_ptr()),
          target_lengths_cpu.numel()));
}

absl::StatusOr<int64_t> ComputeCtcLossAlphaStates(const int64_t s) {
  constexpr int64_t kMaxCtcTargetLength =
      (std::numeric_limits<int64_t>::max() - 1) / 2;
  TT_RET_CHECK(s >= 0 && s <= kMaxCtcTargetLength, error::kInvalidArgument)
      << "expected max target length in [0, " << kMaxCtcTargetLength
      << "], got " << s;
  return 2 * s + 1;
}

// Computes a numerically stable log-sum-exp over a list of MLIR operations.
// The calculation uses the max value to prevent overflow:
// max_val + log(sum(exp(x_i - max_val))).
mlir::MlirOp LogSumExp(std::vector<mlir::MlirOp> inputs, mlir::MlirOp neg_inf,
                       mlir::MlirOp zero, mlir::MlirOp one) {
  mlir::MlirOp max_val = inputs[0];
  for (size_t i = 1; i < inputs.size(); ++i) {
    max_val = mlir::stablehlo::Max(max_val, inputs[i]);
  }

  auto max_is_neg_inf = mlir::stablehlo::Compare(
      max_val, neg_inf, mlir::stablehlo::ComparisonDirection::EQ);
  auto safe_max_val = mlir::stablehlo::Select(max_is_neg_inf, zero, max_val);

  auto sub_0 = mlir::stablehlo::Subtract(inputs[0], safe_max_val);
  mlir::MlirOp sum_exp = mlir::stablehlo::Exp(sub_0);
  for (size_t i = 1; i < inputs.size(); ++i) {
    auto sub_i = mlir::stablehlo::Subtract(inputs[i], safe_max_val);
    auto exp_i = mlir::stablehlo::Exp(sub_i);
    sum_exp = mlir::stablehlo::Add(sum_exp, exp_i);
  }

  auto sum_exp_is_zero = mlir::stablehlo::Compare(
      sum_exp, zero, mlir::stablehlo::ComparisonDirection::EQ);

  auto safe_sum_exp = mlir::stablehlo::Select(sum_exp_is_zero, one, sum_exp);
  auto log_sum_exp = mlir::stablehlo::Log(safe_sum_exp);
  auto result = mlir::stablehlo::Select(sum_exp_is_zero, neg_inf, log_sum_exp);
  return mlir::stablehlo::Add(result, max_val);
}

// Helper to construct GatherDimensionNumbersAttr, configuring how dimensions
// map during StableHLO gather operations.
mlir::stablehlo::GatherDimensionNumbersAttr GetGatherDimensionNumbers(
    mlir::MLIRContext* ctx, llvm::ArrayRef<int64_t> offset_dims,
    llvm::ArrayRef<int64_t> collapsed_slice_dims,
    llvm::ArrayRef<int64_t> operand_batching_dims,
    llvm::ArrayRef<int64_t> start_indices_batching_dims,
    llvm::ArrayRef<int64_t> start_index_map, int64_t index_vector_dim) {
  return mlir::stablehlo::GatherDimensionNumbersAttr::get(
      ctx, offset_dims, collapsed_slice_dims, operand_batching_dims,
      start_indices_batching_dims, start_index_map, index_vector_dim);
}

// Unpacks a 1-D unpadded targets tensor of shape [sum(target_lengths)] into a
// 2-D padded targets tensor of shape [N, S] using pure StableHLO operations.
absl::StatusOr<mlir::MlirOp> Unpack1DTargetsTo2DShlo(
    mlir::MlirBuilder& builder, mlir::MlirOp targets,
    mlir::MlirOp target_lengths, int64_t N, int64_t S,
    mlir::Type element_type) {
  const int64_t K = GetTensorTypeOrDie(targets).getDimSize(0);
  if (S == 0 || K == 0) {
    const mlir::RankedTensorType type_ns =
        mlir::RankedTensorType::get({N, S}, element_type);
    mlir::MlirOp zero_n = MakeConstantLike(target_lengths, 0, element_type);
    return mlir::stablehlo::BroadcastInDim(type_ns, zero_n, {0});
  }

  // 1. Exclusive prefix sum of target_lengths to obtain batch offsets:
  //    batch_offsets[i] = sum_{j=0}^{i-1} target_lengths[j].
  TT_ASSIGN_OR_RETURN(
      auto cumsum, BuildCumsumShlo(/*normalized_dim=*/0, mlir::ElementType::I32,
                                   target_lengths));
  auto zero_i32 = MakeScalarConstant(builder, 0, element_type);
  auto padded_cumsum =
      mlir::stablehlo::Pad(cumsum, zero_i32, /*edge_padding_low=*/{1},
                           /*edge_padding_high=*/{0}, /*interior_padding=*/{0});
  auto batch_offsets = mlir::stablehlo::Slice(padded_cumsum, {0}, {N}, {1});

  // 2. Broadcast batch offsets to shape [N, S].
  const auto type_ns = mlir::RankedTensorType::get({N, S}, element_type);
  auto batch_offsets_2d =
      mlir::stablehlo::BroadcastInDim(type_ns, batch_offsets, {0});

  // 3. Generate column indices [0, 1, ..., S-1] for each batch item.
  auto col_indices = mlir::stablehlo::Iota(builder, type_ns, 1);

  // 4. Compute 1-D target indices: gather_indices = batch_offsets +
  // col_indices.
  auto gather_indices = mlir::stablehlo::Add(batch_offsets_2d, col_indices);

  // 5. Mask out padding positions and ensure gather indices are safe.
  // For valid positions (col_indices < target_lengths[i]), gather_indices is
  // guaranteed to be within [0, K - 1]. For padding positions,
  // safe_gather_indices is set to 0.
  auto zero_const_2d = MakeConstantLike(gather_indices, 0);
  auto target_lengths_2d =
      mlir::stablehlo::BroadcastInDim(type_ns, target_lengths, {0});
  auto is_valid = mlir::stablehlo::Compare(
      col_indices, target_lengths_2d, mlir::stablehlo::ComparisonDirection::LT);
  auto safe_gather_indices =
      mlir::stablehlo::Select(is_valid, gather_indices, zero_const_2d);

  // 6. Gather target tokens from 1-D targets into [N, S].
  auto gather_dims = mlir::stablehlo::GatherDimensionNumbersAttr::get(
      &builder.getContext(),
      /*offset_dims=*/{},
      /*collapsed_slice_dims=*/{0},
      /*operand_batching_dims=*/{},
      /*start_indices_batching_dims=*/{},
      /*start_index_map=*/{0},
      /*index_vector_dim=*/2);
  auto gathered = mlir::stablehlo::Gather(targets, safe_gather_indices,
                                          gather_dims, /*slice_sizes=*/{1},
                                          /*indices_are_sorted=*/false);

  // 7. Mask out padding positions where col_indices >= target_lengths[i] with
  // zero.
  return mlir::stablehlo::Select(is_valid, gathered, zero_const_2d);
}

// Expands the targets [N, S] to include blanks for CTC alignment.
// A sequence [t_1, t_2, ...] becomes [blank, t_1, blank, t_2, ..., blank].
// The returned sequence has a shape of [N, 2 * S + 1].
absl::StatusOr<mlir::MlirOp> CreateTargetsWithBlanks(mlir::MlirBuilder& builder,
                                                     mlir::MlirOp targets,
                                                     int64_t blank, int64_t N,
                                                     int64_t S,
                                                     mlir::Type element_type) {
  auto blank_const = MakeScalarConstant(builder, blank, element_type);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp targets_unsqueezed, Unsqueeze(targets, 2));

  auto blanks_ns1 = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({N, S, 1}, element_type), blank_const, {});

  auto stacked = mlir::stablehlo::Concatenate(
      builder, {blanks_ns1, targets_unsqueezed}, 2);

  auto reshaped = mlir::stablehlo::Reshape(
      mlir::RankedTensorType::get({N, 2 * S}, element_type), stacked);

  auto blanks_n1 = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({N, 1}, element_type), blank_const, {});

  return mlir::stablehlo::Concatenate(builder, {reshaped, blanks_n1}, 1);
}

// Constructs the [N, L, 2] tensor of indices used to gather log probabilities.
// For each state index l in the extended sequence L, it pairs the batch index
// with the specific token (or blank) present at that state.
absl::StatusOr<mlir::MlirOp> CreateGatherIndices(
    mlir::MlirBuilder& builder, mlir::MlirOp targets_with_blanks,
    mlir::MlirOp batch_seq, int64_t N, int64_t L, mlir::Type element_type) {
  auto batch_indices = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({N, L}, element_type), batch_seq, {0, 1});

  TT_ASSIGN_OR_RETURN(auto batch_indices_unsqueezed,
                      Unsqueeze(batch_indices, 2));
  TT_ASSIGN_OR_RETURN(auto targets_unsqueezed_3d,
                      Unsqueeze(targets_with_blanks, 2));

  return mlir::stablehlo::Concatenate(
      builder, {batch_indices_unsqueezed, targets_unsqueezed_3d}, 2);
}

struct MaskAndAlphaResult {
  mlir::MlirOp mask_M;   // Transition mask for state u-2.
  mlir::MlirOp alpha_0;  // Initial DP state probabilities at t=0.
};

// Computes the initial forward variables (alpha_0) and the transition mask
// (mask_M).
//
// At t=0, only u=0 (blank) and u=1 (first target token) are valid starting
// states. alpha_0 starts with the initial probabilities for these states and
// -inf for others.
//
// mask_M determines if transitioning from u-2 is allowed. In CTC, skipping a
// blank (moving from u-2 to u) is only valid if u is not a blank and the target
// token at u is different from the target token at u-2.
absl::StatusOr<MaskAndAlphaResult> ComputeInitialMaskAndAlpha(
    mlir::MlirBuilder& builder, mlir::MlirOp targets,
    mlir::MlirOp targets_with_blanks, mlir::MlirOp log_probs,
    mlir::MlirOp batch_seq, int64_t blank, int64_t N, int64_t S, int64_t C,
    int64_t L, mlir::Type log_probs_element_type) {
  auto* ctx = &builder.getContext();
  auto blank_n_l = MakeConstantLike(targets_with_blanks, blank);
  auto t_not_blank = mlir::stablehlo::Compare(
      targets_with_blanks, blank_n_l, mlir::stablehlo::ComparisonDirection::NE);

  auto log_probs_slice =
      mlir::stablehlo::Slice(log_probs, {0, 0, 0}, {1, N, C}, {1, 1, 1});
  auto log_probs_0 = mlir::stablehlo::Reshape(
      mlir::RankedTensorType::get({N, C}, log_probs_element_type),
      log_probs_slice);

  auto val_0 =
      mlir::stablehlo::Slice(log_probs_0, {0, blank}, {N, blank + 1}, {1, 1});

  mlir::MlirOp mask_M;
  mlir::MlirOp alpha_0;

  if (S == 0) {
    alpha_0 = val_0;
    mask_M = MakeConstantLike(targets_with_blanks, false,
                              builder.getOpBuilder().getI1Type());
  } else {
    // To transition from u-2, the target at u must be different from u-2.
    // E.g., [blank, t1, blank, t2] allows t1 -> t2 without a blank.
    // But [blank, t1, blank, t1] requires a blank between identical tokens.
    auto t_slice_0 =
        mlir::stablehlo::Slice(targets_with_blanks, {0, 0}, {N, L - 2}, {1, 1});

    auto t_slice_2 =
        mlir::stablehlo::Slice(targets_with_blanks, {0, 2}, {N, L}, {1, 1});
    auto t_diff = mlir::stablehlo::Compare(
        t_slice_2, t_slice_0, mlir::stablehlo::ComparisonDirection::NE);
    // Pad the beginning with false because u-2 does not exist for u=0 and u=1.
    auto false_const =
        MakeScalarConstant(builder, false, builder.getOpBuilder().getI1Type());
    auto t_diff_padded =
        mlir::stablehlo::Pad(t_diff, false_const, {0, 2}, {0, 0}, {0, 0});

    // Both conditions: current is not blank, and current != current - 2
    mask_M = mlir::stablehlo::And(t_not_blank, t_diff_padded);

    // Extract the log_prob at t=0 for the first target token (u=1).
    auto target_0 = mlir::stablehlo::Slice(targets, {0, 0}, {N, 1}, {1, 1});
    auto val_1_indices =
        mlir::stablehlo::Concatenate(builder, {batch_seq, target_0}, 1);

    const auto gather_dims_attr_v1 =
        GetGatherDimensionNumbers(ctx, {}, {0, 1}, {}, {}, {0, 1}, 1);

    auto val_1_gathered =
        mlir::stablehlo::Gather(log_probs_0, val_1_indices, gather_dims_attr_v1,
                                {1, 1}, /*indices_are_sorted=*/false);
    TT_ASSIGN_OR_RETURN(auto val_1, Unsqueeze(val_1_gathered, 1));

    // Remaining states are unreachable at t=0, so set them to -infinity.
    auto blanks_remaining =
        MakeConstantLike(t_slice_0, -std::numeric_limits<double>::infinity(),
                         log_probs_element_type);

    alpha_0 = mlir::stablehlo::Concatenate(builder,
                                           {val_0, val_1, blanks_remaining}, 1);
  }

  return MaskAndAlphaResult{mask_M, alpha_0};
}

struct CtcLossInitResult {
  mlir::MlirOp alpha_0;
  mlir::MlirOp mask_M;
  mlir::MlirOp gather_indices;
  mlir::MlirOp neg_inf_const;
  mlir::MlirOp batch_seq;
  mlir::RankedTensorType type_nl_probs;
  int64_t N;
  int64_t S;
  int64_t L;
  int64_t T;
  int64_t C;
};

absl::StatusOr<CtcLossInitResult> InitializeCtcLoss(
    mlir::MlirOp log_probs, mlir::MlirOp targets, int64_t blank,
    mlir::MlirBuilder& builder) {
  const mlir::RankedTensorType targets_type = GetTensorTypeOrDie(targets);
  const mlir::RankedTensorType log_probs_type = GetTensorTypeOrDie(log_probs);
  const int64_t N = targets_type.getDimSize(0);
  const int64_t S = targets_type.getDimSize(1);
  const int64_t L = 2 * S + 1;
  const int64_t T = log_probs_type.getDimSize(0);
  const int64_t C = log_probs_type.getDimSize(2);

  TT_ASSIGN_OR_RETURN(auto targets_with_blanks,
                      CreateTargetsWithBlanks(builder, targets, blank, N, S,
                                              targets_type.getElementType()));

  const auto type_n1_iota =
      mlir::RankedTensorType::get({N, 1}, targets_type.getElementType());
  auto batch_seq = mlir::stablehlo::Iota(builder, type_n1_iota, 0);

  TT_ASSIGN_OR_RETURN(
      auto gather_indices,
      CreateGatherIndices(builder, targets_with_blanks, batch_seq, N, L,
                          targets_type.getElementType()));

  TT_ASSIGN_OR_RETURN(
      auto mask_and_alpha,
      ComputeInitialMaskAndAlpha(builder, targets, targets_with_blanks,
                                 log_probs, batch_seq, blank, N, S, C, L,
                                 log_probs_type.getElementType()));

  auto neg_inf_const =
      MakeScalarConstant(builder, -std::numeric_limits<double>::infinity(),
                         log_probs_type.getElementType());

  const auto type_nl_probs =
      mlir::RankedTensorType::get({N, L}, log_probs_type.getElementType());

  return CtcLossInitResult{mask_and_alpha.alpha_0,
                           mask_and_alpha.mask_M,
                           gather_indices,
                           neg_inf_const,
                           batch_seq,
                           type_nl_probs,
                           N,
                           S,
                           L,
                           T,
                           C};
}

// The core dynamic programming body for the CTC forward algorithm at time t.
// It computes alpha[t, u] given the state alpha[t-1, u].
//
// The new probability is the emission probability at time t added to the
// LogSumExp of:
//   1. alpha_curr: Staying at the same state (u).
//   2. alpha_shift_1: Transitioning from the previous state (u-1).
//   3. alpha_shift_2 (term2): Transitioning from u-2 (if allowed by mask_M).
std::vector<mlir::MlirOp> LoopBodyLogic(
    mlir::RegionBuilder& body, mlir::MlirBuilder& body_builder,
    mlir::MlirOp t_curr, mlir::MlirOp alpha_curr, mlir::MlirOp acc_curr,
    mlir::MlirOp log_probs, mlir::MlirOp gather_indices, mlir::MlirOp mask_M,
    mlir::MlirOp neg_inf_const, mlir::RankedTensorType type_nl_probs, int64_t N,
    int64_t C, int64_t L) {
  const auto ctx = &body_builder.getContext();
  const auto i32_type = body_builder.getOpBuilder().getI32Type();

  // alpha_shift_1 represents transitions from the previous state (s-1).
  auto alpha_padded_1 =
      mlir::MlirOp(body, mlir::stablehlo::Pad(/*operand=*/alpha_curr,
                                              /*padding_value=*/neg_inf_const,
                                              /*edge_padding_low=*/{0, 1},
                                              /*edge_padding_high=*/{0, 0},
                                              /*interior_padding=*/{0, 0})
                             .getValue());
  auto alpha_shift_1 = mlir::MlirOp(
      body, mlir::stablehlo::Slice(/*operand=*/alpha_padded_1,
                                   /*start_indices=*/{0, 0},
                                   /*limit_indices=*/{N, L}, /*strides=*/{1, 1})
                .getValue());

  // alpha_shift_2 represents transitions from the state before previous (s-2).
  auto alpha_padded_2 =
      mlir::MlirOp(body, mlir::stablehlo::Pad(/*operand=*/alpha_curr,
                                              /*padding_value=*/neg_inf_const,
                                              /*edge_padding_low=*/{0, 2},
                                              /*edge_padding_high=*/{0, 0},
                                              /*interior_padding=*/{0, 0})
                             .getValue());
  auto alpha_shift_2 = mlir::MlirOp(
      body, mlir::stablehlo::Slice(/*operand=*/alpha_padded_2,
                                   /*start_indices=*/{0, 0},
                                   /*limit_indices=*/{N, L}, /*strides=*/{1, 1})
                .getValue());

  auto zero_i32 = MakeScalarConstant(body_builder, 0, i32_type);

  auto log_probs_in_body = mlir::MlirOp(body, log_probs.getValue());
  auto log_probs_t = mlir::stablehlo::Reshape(
      mlir::stablehlo::DynamicSlice(
          /*operand=*/log_probs_in_body,
          /*start_indices=*/{t_curr, zero_i32, zero_i32},
          /*slice_sizes=*/{1, N, C}),
      {N, C});

  auto log_probs_mapped = mlir::stablehlo::Gather(
      log_probs_t, gather_indices,
      GetGatherDimensionNumbers(ctx, {}, {0, 1}, {}, {}, {0, 1}, 2), {1, 1},
      /*indices_are_sorted=*/false);

  auto neg_inf_in_body = mlir::MlirOp(body, neg_inf_const.getValue());
  auto neginf_nl =
      mlir::stablehlo::BroadcastInDim(type_nl_probs, neg_inf_in_body, {});

  // mask_M allows transitions from s-2 only when current label is not blank
  // and is different from the label at s-2.
  auto mask_M_in_body = mlir::MlirOp(body, mask_M.getValue());
  auto term2 = mlir::stablehlo::Select(
      /*pred=*/mask_M_in_body, /*on_true=*/alpha_shift_2,
      /*on_false=*/neginf_nl);

  auto zero_nl = MakeConstantLike(alpha_curr, 0.0);
  auto one_nl = MakeConstantLike(alpha_curr, 1.0);

  auto lse_result =
      LogSumExp({alpha_curr, alpha_shift_1, term2}, neginf_nl, zero_nl, one_nl);
  auto alpha_next = mlir::stablehlo::Add(lse_result, log_probs_mapped);

  auto alpha_next_reshaped = mlir::stablehlo::Reshape(alpha_next, {N, 1, L});
  auto acc_next = mlir::stablehlo::DynamicUpdateSlice(
      acc_curr, alpha_next_reshaped, {zero_i32, t_curr, zero_i32});

  auto one_const = MakeScalarConstant(body_builder, 1, i32_type);

  return {mlir::stablehlo::Add(t_curr, one_const), alpha_next, acc_next};
}

// Computes the total CTC loss after the dynamic programming loop has completed.
//
// Extracts the log probabilities at the final valid states for the specific
// length of each sequence in the batch. For a target sequence of length S,
// the valid final states are:
//   s1 = 2 * S      (ending on the trailing blank)
//   s2 = 2 * S - 1  (ending on the last target token)
// The loss is the negative LogSumExp of these final states at t = input_lengths
// - 1.
absl::StatusOr<mlir::MlirOp> ComputeFinalLoss(
    mlir::MlirBuilder& builder, mlir::MlirOp final_log_alpha_acc,
    mlir::MlirOp input_lengths, mlir::MlirOp target_lengths,
    mlir::MlirOp batch_seq, mlir::MlirOp neg_inf_const, int64_t N, int64_t L,
    mlir::Type log_probs_element_type) {
  auto* ctx = &builder.getContext();
  auto one_n_i32 = MakeConstantLike(input_lengths, 1);
  mlir::MlirOp zero_n_i32 = MakeConstantLike(input_lengths, 0);
  mlir::MlirOp last_t_raw = mlir::stablehlo::Subtract(input_lengths, one_n_i32);
  mlir::MlirOp last_t_safe = mlir::stablehlo::Max(last_t_raw, zero_n_i32);

  TT_ASSIGN_OR_RETURN(auto last_t_unsqueezed, Unsqueeze(last_t_safe, 1));

  auto gather_indices_loss =
      mlir::stablehlo::Concatenate(builder, {batch_seq, last_t_unsqueezed}, 1);
  auto final_alpha = mlir::stablehlo::Gather(
      final_log_alpha_acc, gather_indices_loss,
      GetGatherDimensionNumbers(ctx, {1}, {0, 1}, {}, {}, {0, 1}, 1), {1, 1, L},
      /*indices_are_sorted=*/false);

  auto two_n_i32 = MakeConstantLike(target_lengths, 2);
  auto s1 = mlir::stablehlo::Mul(target_lengths, two_n_i32);
  auto s2 = mlir::stablehlo::Subtract(s1, one_n_i32);

  auto zero_s2 = MakeConstantLike(s2, 0);
  auto s2_safe = mlir::stablehlo::Max(s2, zero_s2);

  TT_ASSIGN_OR_RETURN(auto s1_unsqueezed, Unsqueeze(s1, 1));
  TT_ASSIGN_OR_RETURN(auto s2_safe_unsqueezed, Unsqueeze(s2_safe, 1));

  auto gather_dims_attr_scalar =
      GetGatherDimensionNumbers(ctx, {}, {0, 1}, {}, {}, {0, 1}, 1);

  const auto type_n = mlir::RankedTensorType::get({N}, log_probs_element_type);

  auto gather_indices_s1 =
      mlir::stablehlo::Concatenate(builder, {batch_seq, s1_unsqueezed}, 1);
  auto alpha_s1 = mlir::stablehlo::Gather(final_alpha, gather_indices_s1,
                                          gather_dims_attr_scalar, {1, 1},
                                          /*indices_are_sorted=*/false);

  auto gather_indices_s2 =
      mlir::stablehlo::Concatenate(builder, {batch_seq, s2_safe_unsqueezed}, 1);
  auto alpha_s2 = mlir::stablehlo::Gather(final_alpha, gather_indices_s2,
                                          gather_dims_attr_scalar, {1, 1},
                                          /*indices_are_sorted=*/false);

  auto neginf_n = mlir::stablehlo::BroadcastInDim(type_n, neg_inf_const, {});
  auto zero_n = MakeConstantLike(alpha_s1, 0.0);
  auto one_n = MakeConstantLike(alpha_s1, 1.0);

  auto lengths_gt_zero = mlir::stablehlo::Compare(
      target_lengths, zero_n_i32, mlir::stablehlo::ComparisonDirection::GT);
  auto lse_alpha = LogSumExp({alpha_s1, alpha_s2}, neginf_n, zero_n, one_n);
  auto final_lse =
      mlir::stablehlo::Select(lengths_gt_zero, lse_alpha, alpha_s1);

  auto loss = mlir::stablehlo::Neg(final_lse);

  mlir::MlirOp input_len_is_zero = mlir::stablehlo::Compare(
      input_lengths, zero_n_i32, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp pos_inf_n =
      MakeConstantLike(alpha_s1, std::numeric_limits<double>::infinity());
  mlir::MlirOp zero_input_loss =
      mlir::stablehlo::Select(lengths_gt_zero, pos_inf_n, zero_n);
  loss = mlir::stablehlo::Select(input_len_is_zero, zero_input_loss, loss);

  return loss;
}

absl::Status ValidateCtcStaticShapes(
    const mlir::RankedTensorType log_probs_type,
    const mlir::RankedTensorType targets_type,
    const mlir::RankedTensorType input_lengths_type,
    const mlir::RankedTensorType target_lengths_type) {
  TT_RETURN_IF_ERROR(ValidateStaticShape(log_probs_type, "log_probs"));
  TT_RETURN_IF_ERROR(ValidateStaticShape(targets_type, "targets"));
  TT_RETURN_IF_ERROR(ValidateStaticShape(input_lengths_type, "input_lengths"));
  TT_RETURN_IF_ERROR(
      ValidateStaticShape(target_lengths_type, "target_lengths"));
  const int64_t t = log_probs_type.getDimSize(0);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated eagerly in
                 // ValidateCtcLossLogProbsAndBlank.
      t <= std::numeric_limits<int32_t>::max(),
      error::kPythonNotImplementedError)
      << "expected input sequence length to be <= "
      << std::numeric_limits<int32_t>::max() << ", got " << t;
  return absl::OkStatus();
}

// Top-level entry point to construct the StableHLO operations for CTC Loss.
//
// The process consists of:
// 1. Initializing constants, masks, and expanded targets with blanks.
// 2. Creating a while loop that executes the forward dynamic programming
//    algorithm along the time dimension of log_probs.
// 3. Extracting the negative log-likelihood from the accumulated alpha tensor.
absl::StatusOr<std::vector<mlir::MlirOp>> BuildCtcLossShlo(
    mlir::MlirOp log_probs, mlir::MlirOp targets, mlir::MlirOp input_lengths,
    mlir::MlirOp target_lengths, int64_t blank, mlir::MlirBuilder& builder,
    std::optional<int64_t> max_target_length = std::nullopt) {
  TT_ASSIGN_OR_RETURN(targets, CastIfNeeded(targets, mlir::ElementType::I32));
  TT_ASSIGN_OR_RETURN(input_lengths,
                      ConvertIfInteger(input_lengths, mlir::ElementType::I32));
  TT_ASSIGN_OR_RETURN(target_lengths,
                      ConvertIfInteger(target_lengths, mlir::ElementType::I32));

  const mlir::RankedTensorType log_probs_type = GetTensorTypeOrDie(log_probs);
  const mlir::RankedTensorType targets_type = GetTensorTypeOrDie(targets);
  const mlir::RankedTensorType input_lengths_type =
      GetTensorTypeOrDie(input_lengths);
  const mlir::RankedTensorType target_lengths_type =
      GetTensorTypeOrDie(target_lengths);
  TT_RETURN_IF_ERROR(ValidateCtcStaticShapes(
      log_probs_type, targets_type, input_lengths_type, target_lengths_type));

  if (input_lengths_type.getRank() != 1) {
    input_lengths = mlir::stablehlo::Reshape(
        input_lengths, {input_lengths_type.getNumElements()});
  }

  if (target_lengths_type.getRank() != 1) {
    target_lengths = mlir::stablehlo::Reshape(
        target_lengths, {target_lengths_type.getNumElements()});
  }

  if (targets_type.getRank() == 1) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Always provided by callers
        max_target_length.has_value(), error::kInvalidArgument)
        << "max_target_length must be provided when targets is 1D";
    const int64_t N = target_lengths_type.getNumElements();
    const int64_t S = *max_target_length;
    TT_ASSIGN_OR_RETURN(
        targets, Unpack1DTargetsTo2DShlo(builder, targets, target_lengths, N, S,
                                         targets_type.getElementType()));
  }

  TT_ASSIGN_OR_RETURN(auto init_result,
                      InitializeCtcLoss(log_probs, targets, blank, builder));
  auto alpha_0 = init_result.alpha_0;
  auto neg_inf_const = init_result.neg_inf_const;
  const int64_t N = init_result.N;
  const int64_t L = init_result.L;
  const int64_t T = init_result.T;

  TT_ASSIGN_OR_RETURN(auto alpha_0_unsqueezed, Unsqueeze(alpha_0, 1));

  const mlir::Type i32_type = builder.getOpBuilder().getI32Type();
  mlir::MlirOp zero_i32 = MakeScalarConstant(builder, 0, i32_type);
  const mlir::RankedTensorType log_alpha_acc_type =
      mlir::RankedTensorType::get({N, T, L}, log_probs_type.getElementType());
  mlir::MlirOp log_alpha_acc_buf =
      MakeUninitializedBuffer(builder, log_alpha_acc_type);
  mlir::MlirOp log_alpha_acc_init = mlir::stablehlo::DynamicUpdateSlice(
      log_alpha_acc_buf, alpha_0_unsqueezed, {zero_i32, zero_i32, zero_i32});

  auto whl = mlir::stablehlo::While(
      builder,
      {MakeScalarConstant(builder, 1, i32_type), alpha_0, log_alpha_acc_init},
      [&](mlir::RegionBuilder& cond) {  // REF_CAPTURE_OK=called synchronously
        mlir::MlirBuilder cond_builder(cond.getOpBuilder(),
                                       cond.getOpBuilder().getUnknownLoc());
        auto args = mlir::stablehlo::Arguments(
            cond, cond.getOp<mlir::stablehlo::WhileOp>());
        const auto i32_type = cond_builder.getOpBuilder().getI32Type();
        auto t_limit = MakeScalarConstant(cond_builder, T, i32_type);
        mlir::stablehlo::Return(
            cond,
            mlir::stablehlo::Compare(args[0], t_limit,
                                     mlir::stablehlo::ComparisonDirection::LT));
      },
      [&](mlir::RegionBuilder& body) {  // REF_CAPTURE_OK=called synchronously
        mlir::MlirBuilder body_builder(body.getOpBuilder(),
                                       body.getOpBuilder().getUnknownLoc());
        auto args = mlir::stablehlo::Arguments(
            body, body.getOp<mlir::stablehlo::WhileOp>());

        mlir::stablehlo::Return(
            body,
            LoopBodyLogic(body, body_builder, args[0], args[1], args[2],
                          log_probs, init_result.gather_indices,
                          init_result.mask_M, neg_inf_const,
                          init_result.type_nl_probs, N, init_result.C, L));
      });

  TT_ASSIGN_OR_RETURN(
      auto loss,
      ComputeFinalLoss(builder, whl[2], input_lengths, target_lengths,
                       init_result.batch_seq, neg_inf_const, N, L,
                       log_probs_type.getElementType()));

  return std::vector<mlir::MlirOp>{loss, whl[2]};
}

// The core dynamic programming body for the CTC backward algorithm at time t.
// It computes beta[t, s] given the state beta[t+1, s].
//
// The new probability is the emission probability at time t added to the
// LogSumExp of:
//   1. beta_curr: Staying at the same state (s).
//   2. beta_shift_1: Transitioning from the next state (s+1).
//   3. beta_shift_2 (term2): Transitioning from s+2 (if allowed by mask_M).
std::vector<mlir::MlirOp> BackwardLoopBodyLogic(
    mlir::RegionBuilder& body, mlir::MlirBuilder& body_builder,
    mlir::MlirOp t_curr, mlir::MlirOp beta_curr, mlir::MlirOp acc_curr,
    mlir::MlirOp log_probs, mlir::MlirOp gather_indices, mlir::MlirOp mask_m,
    mlir::MlirOp input_lengths, mlir::MlirOp target_lengths,
    mlir::MlirOp batch_seq, mlir::MlirOp neg_inf_const,
    mlir::RankedTensorType type_nl_probs, int64_t n, int64_t c, int64_t l) {
  const auto ctx = &body_builder.getContext();
  const auto i32_type = body_builder.getOpBuilder().getI32Type();
  const auto i1_type = body_builder.getOpBuilder().getI1Type();

  auto log_probs_in_body = mlir::MlirOp(body, log_probs.getValue());
  auto gather_indices_in_body = mlir::MlirOp(body, gather_indices.getValue());
  auto mask_m_in_body = mlir::MlirOp(body, mask_m.getValue());
  auto input_lengths_in_body = mlir::MlirOp(body, input_lengths.getValue());
  auto target_lengths_in_body = mlir::MlirOp(body, target_lengths.getValue());
  auto neg_inf_const_in_body = mlir::MlirOp(body, neg_inf_const.getValue());

  // beta_shift_1 represents transitions from the next state (s+1).
  auto beta_padded_1 = mlir::stablehlo::Pad(beta_curr, neg_inf_const_in_body,
                                            {0, 0}, {0, 1}, {0, 0});
  auto beta_shift_1 =
      mlir::stablehlo::Slice(beta_padded_1, {0, 1}, {n, l + 1}, {1, 1});

  // beta_shift_2 represents transitions from the state after next (s+2).
  auto beta_padded_2 = mlir::stablehlo::Pad(beta_curr, neg_inf_const_in_body,
                                            {0, 0}, {0, 2}, {0, 0});
  auto beta_shift_2 =
      mlir::stablehlo::Slice(beta_padded_2, {0, 2}, {n, l + 2}, {1, 1});

  auto false_const = MakeScalarConstant(body_builder, false, i1_type);
  auto mask_padded_2 =
      mlir::stablehlo::Pad(mask_m_in_body, false_const, {0, 0}, {0, 2}, {0, 0});
  auto mask_shift_2 =
      mlir::stablehlo::Slice(mask_padded_2, {0, 2}, {n, l + 2}, {1, 1});

  auto neginf_nl =
      mlir::stablehlo::BroadcastInDim(type_nl_probs, neg_inf_const_in_body, {});
  auto zero_nl = MakeConstantLike(beta_curr, 0.0);
  auto one_nl = MakeConstantLike(beta_curr, 1.0);

  // term2: Transitioning from s+2 (if allowed by mask_m).
  auto term2 = mlir::stablehlo::Select(mask_shift_2, beta_shift_2, neginf_nl);

  auto lse_result =
      LogSumExp({beta_curr, beta_shift_1, term2}, neginf_nl, zero_nl, one_nl);

  auto zero_i32 = MakeScalarConstant(body_builder, 0, i32_type);
  auto log_probs_t = mlir::stablehlo::Reshape(
      mlir::stablehlo::DynamicSlice(log_probs_in_body,
                                    {t_curr, zero_i32, zero_i32}, {1, n, c}),
      {n, c});

  auto log_probs_mapped = mlir::stablehlo::Gather(
      log_probs_t, gather_indices_in_body,
      GetGatherDimensionNumbers(ctx, {}, {0, 1}, {}, {}, {0, 1}, 2), {1, 1},
      false);

  auto beta_step = mlir::stablehlo::Add(lse_result, log_probs_mapped);

  auto t_curr_nl = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, l}, i32_type), t_curr, {});

  auto input_lengths_nl = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, l}, i32_type), input_lengths_in_body,
      {0});
  auto one_const_i32 = MakeScalarConstant(body_builder, 1, i32_type);
  auto one_i32_nl = MakeConstantLike(input_lengths_nl, 1);
  auto input_lengths_minus_1 =
      mlir::stablehlo::Subtract(input_lengths_nl, one_i32_nl);

  auto is_final_t =
      mlir::stablehlo::Compare(t_curr_nl, input_lengths_minus_1,
                               mlir::stablehlo::ComparisonDirection::EQ);
  auto is_past_t =
      mlir::stablehlo::Compare(t_curr_nl, input_lengths_minus_1,
                               mlir::stablehlo::ComparisonDirection::GT);

  auto two_n_i32 = MakeConstantLike(target_lengths_in_body, 2);
  auto s1 = mlir::stablehlo::Mul(target_lengths_in_body, two_n_i32);

  auto one_n_i32 = MakeConstantLike(target_lengths_in_body, 1);
  auto s2 = mlir::stablehlo::Subtract(s1, one_n_i32);

  auto s1_nl = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, l}, i32_type), s1, {0});
  auto s2_nl = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, l}, i32_type), s2, {0});

  auto state_indices = mlir::stablehlo::Iota(
      body_builder, mlir::RankedTensorType::get({n, l}, i32_type), 1);

  auto is_s1 = mlir::stablehlo::Compare(
      state_indices, s1_nl, mlir::stablehlo::ComparisonDirection::EQ);
  auto is_s2 = mlir::stablehlo::Compare(
      state_indices, s2_nl, mlir::stablehlo::ComparisonDirection::EQ);

  auto zero_n_i32 = MakeConstantLike(target_lengths_in_body, 0);
  auto target_lens_gt_0 =
      mlir::stablehlo::Compare(target_lengths_in_body, zero_n_i32,
                               mlir::stablehlo::ComparisonDirection::GT);
  auto target_lens_gt_0_nl = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, l}, i1_type), target_lens_gt_0, {0});

  auto valid_s2 = mlir::stablehlo::And(is_s2, target_lens_gt_0_nl);
  auto is_init_state = mlir::stablehlo::Or(is_s1, valid_s2);

  auto beta_init =
      mlir::stablehlo::Select(is_init_state, log_probs_mapped, neginf_nl);

  auto beta_next_inner =
      mlir::stablehlo::Select(is_final_t, beta_init, beta_step);
  auto beta_next =
      mlir::stablehlo::Select(is_past_t, neginf_nl, beta_next_inner);

  auto beta_next_reshaped = mlir::stablehlo::Reshape(beta_next, {n, 1, l});
  auto acc_next = mlir::stablehlo::DynamicUpdateSlice(
      acc_curr, beta_next_reshaped, {zero_i32, t_curr, zero_i32});

  auto t_next = mlir::stablehlo::Subtract(t_curr, one_const_i32);

  return {t_next, beta_next, acc_next};
}

mlir::MlirOp ReduceAddDim2(mlir::MlirBuilder& builder, mlir::MlirOp input,
                           mlir::Type element_type) {
  auto zero = MakeScalarConstant(builder, 0.0, element_type);
  return mlir::stablehlo::Reduce(
      builder, {input}, {zero},
      [&](mlir::RegionBuilder& region) {  // REF_CAPTURE_OK=called synchronously
        auto type = mlir::RankedTensorType::get({}, element_type);
        auto arg0 = mlir::Argument(region, type);
        auto arg1 = mlir::Argument(region, type);
        mlir::stablehlo::Return(region, mlir::stablehlo::Add(arg0, arg1));
      },
      {2})[0];
}

// Top-level entry point to construct the StableHLO operations for
// CTC Loss Backward.
//
// The process consists of:
// 1. Initializing constants, masks, and expanded targets with blanks.
// 2. Creating a while loop that executes the backward dynamic programming
//    algorithm along the time dimension of log_probs from T-1 down to 0.
// 3. Accumulating alpha and beta probabilities to calculate the gradient with
//    respect to log_probs.
absl::StatusOr<mlir::MlirOp> BuildCtcLossBackwardShlo(
    mlir::MlirOp grad_out, mlir::MlirOp log_probs, mlir::MlirOp targets,
    mlir::MlirOp input_lengths, mlir::MlirOp target_lengths,
    mlir::MlirOp neg_log_likelihood, mlir::MlirOp log_alpha, int64_t blank,
    ZeroInfinity zero_infinity, mlir::MlirBuilder& builder) {
  TT_ASSIGN_OR_RETURN(targets, CastIfNeeded(targets, mlir::ElementType::I32));
  TT_ASSIGN_OR_RETURN(input_lengths,
                      ConvertIfInteger(input_lengths, mlir::ElementType::I32));
  TT_ASSIGN_OR_RETURN(target_lengths,
                      ConvertIfInteger(target_lengths, mlir::ElementType::I32));

  const mlir::RankedTensorType log_probs_type = GetTensorTypeOrDie(log_probs);
  const mlir::RankedTensorType targets_type = GetTensorTypeOrDie(targets);
  const mlir::RankedTensorType input_lengths_type =
      GetTensorTypeOrDie(input_lengths);
  const mlir::RankedTensorType target_lengths_type =
      GetTensorTypeOrDie(target_lengths);
  TT_RETURN_IF_ERROR(ValidateCtcStaticShapes(
      log_probs_type, targets_type, input_lengths_type, target_lengths_type));
  TT_RETURN_IF_ERROR(
      ValidateStaticShape(GetTensorTypeOrDie(grad_out), "grad_out"));
  TT_RETURN_IF_ERROR(ValidateStaticShape(GetTensorTypeOrDie(neg_log_likelihood),
                                         "neg_log_likelihood"));
  TT_RETURN_IF_ERROR(
      ValidateStaticShape(GetTensorTypeOrDie(log_alpha), "log_alpha"));

  auto element_type = log_probs_type.getElementType();
  const auto i32_type = builder.getOpBuilder().getI32Type();

  if (input_lengths_type.getRank() != 1) {
    input_lengths = mlir::stablehlo::Reshape(
        input_lengths, {input_lengths_type.getNumElements()});
  }

  if (target_lengths_type.getRank() != 1) {
    target_lengths = mlir::stablehlo::Reshape(
        target_lengths, {target_lengths_type.getNumElements()});
  }

  if (targets_type.getRank() == 1) {
    const mlir::RankedTensorType log_alpha_type = GetTensorTypeOrDie(log_alpha);
    const int64_t L = log_alpha_type.getDimSize(2);
    const int64_t S = (L - 1) / 2;
    const int64_t N = target_lengths_type.getNumElements();
    TT_ASSIGN_OR_RETURN(
        targets, Unpack1DTargetsTo2DShlo(builder, targets, target_lengths, N, S,
                                         targets_type.getElementType()));
  }

  TT_ASSIGN_OR_RETURN(auto init_result,
                      InitializeCtcLoss(log_probs, targets, blank, builder));
  auto neg_inf_const = init_result.neg_inf_const;
  const int64_t n = init_result.N;
  const int64_t l = init_result.L;
  const int64_t t = init_result.T;
  const int64_t c = init_result.C;

  auto neginf_nl = mlir::stablehlo::BroadcastInDim(init_result.type_nl_probs,
                                                   neg_inf_const, {});
  auto beta_0 = neginf_nl;
  mlir::MlirOp log_beta_acc_init = MakeUninitializedBuffer(
      builder, mlir::RankedTensorType::get({n, t, l}, element_type));

  auto t_start = MakeScalarConstant(builder, t - 1, i32_type);

  auto whl = mlir::stablehlo::While(
      builder, {t_start, beta_0, log_beta_acc_init},
      [&](mlir::RegionBuilder& cond) {  // REF_CAPTURE_OK=called synchronously
        mlir::MlirBuilder cond_builder(cond.getOpBuilder(),
                                       cond.getOpBuilder().getUnknownLoc());
        auto args = mlir::stablehlo::Arguments(
            cond, cond.getOp<mlir::stablehlo::WhileOp>());
        auto zero_i32 = MakeScalarConstant(cond_builder, 0, i32_type);
        mlir::stablehlo::Return(
            cond,
            mlir::stablehlo::Compare(args[0], zero_i32,
                                     mlir::stablehlo::ComparisonDirection::GE));
      },
      [&](mlir::RegionBuilder& body) {  // REF_CAPTURE_OK=called synchronously
        mlir::MlirBuilder body_builder(body.getOpBuilder(),
                                       body.getOpBuilder().getUnknownLoc());
        auto args = mlir::stablehlo::Arguments(
            body, body.getOp<mlir::stablehlo::WhileOp>());

        mlir::stablehlo::Return(
            body, BackwardLoopBodyLogic(
                      body, body_builder, args[0], args[1], args[2], log_probs,
                      init_result.gather_indices, init_result.mask_M,
                      input_lengths, target_lengths, init_result.batch_seq,
                      neg_inf_const, init_result.type_nl_probs, n, c, l));
      });

  auto log_beta = whl[2];

  auto sum_alpha_beta = mlir::stablehlo::Add(log_alpha, log_beta);
  auto nll_ntl = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, t, l}, element_type), neg_log_likelihood,
      {0});
  auto log_prob_term = mlir::stablehlo::Add(sum_alpha_beta, nll_ntl);

  auto batch_indices = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, t, l}, i32_type), init_result.batch_seq,
      {0, 2});
  auto t_indices = mlir::stablehlo::Iota(
      builder, mlir::RankedTensorType::get({n, t, l}, i32_type), 1);

  TT_ASSIGN_OR_RETURN(auto targets_with_blanks,
                      CreateTargetsWithBlanks(builder, targets, blank, n,
                                              init_result.S, i32_type));
  auto target_indices = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, t, l}, i32_type), targets_with_blanks,
      {0, 2});

  TT_ASSIGN_OR_RETURN(auto batch_indices_u, Unsqueeze(batch_indices, 3));
  TT_ASSIGN_OR_RETURN(auto t_indices_u, Unsqueeze(t_indices, 3));
  TT_ASSIGN_OR_RETURN(auto target_indices_u, Unsqueeze(target_indices, 3));
  auto gather_indices = mlir::stablehlo::Concatenate(
      builder, {t_indices_u, batch_indices_u, target_indices_u}, 3);

  auto log_probs_ntl = mlir::stablehlo::Gather(
      log_probs, gather_indices,
      GetGatherDimensionNumbers(&builder.getContext(), {}, {0, 1, 2}, {}, {},
                                {0, 1, 2}, 3),
      {1, 1, 1}, /*indices_are_sorted=*/false);

  log_prob_term = mlir::stablehlo::Subtract(log_prob_term, log_probs_ntl);

  auto prob_term = mlir::stablehlo::Exp(log_prob_term);

  auto c_iota = mlir::stablehlo::Iota(
      builder, mlir::RankedTensorType::get({c}, i32_type), 0);
  auto c_iota_ntlc = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, t, l, c}, i32_type), c_iota, {3});
  auto target_indices_ntlc = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, t, l, c}, i32_type), target_indices,
      {0, 1, 2});

  auto mask =
      mlir::stablehlo::Compare(target_indices_ntlc, c_iota_ntlc,
                               mlir::stablehlo::ComparisonDirection::EQ);
  auto prob_ntlc = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({n, t, l, c}, element_type), prob_term,
      {0, 1, 2});

  auto zero_ntlc = MakeConstantLike(prob_ntlc, 0.0);

  auto selected_prob = mlir::stablehlo::Select(mask, prob_ntlc, zero_ntlc);

  auto prob_ntc = ReduceAddDim2(builder, selected_prob, element_type);

  auto prob_tnc = mlir::stablehlo::Transpose(prob_ntc, {1, 0, 2});

  auto log_probs_exp = mlir::stablehlo::Exp(log_probs);
  auto grad_inner = mlir::stablehlo::Subtract(log_probs_exp, prob_tnc);

  // Labels absent from targets yield zero accumulated probability in prob_tnc,
  // which would leave finite exp(log_probs) instead of NaN when nll is +inf (or
  // NaN) under zero_infinity=False; match CPU and small-input / deterministic
  // CUDA's exp(res + nll - lp) = NaN (non-deterministic large-input CUDA leaves
  // absent labels finite).
  mlir::MlirOp pos_inf_n = MakeConstantLike(
      neg_log_likelihood, std::numeric_limits<double>::infinity());
  mlir::MlirOp nll_lt_pos_inf = mlir::stablehlo::Compare(
      neg_log_likelihood, pos_inf_n, mlir::stablehlo::ComparisonDirection::LT);
  mlir::MlirOp nll_lt_pos_inf_tnc = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({t, n, c},
                                  builder.getOpBuilder().getI1Type()),
      nll_lt_pos_inf, {1});
  mlir::MlirOp nan_tnc =
      MakeConstantLike(grad_inner, std::numeric_limits<double>::quiet_NaN());
  grad_inner = mlir::stablehlo::Select(nll_lt_pos_inf_tnc, grad_inner, nan_tnc);

  const mlir::RankedTensorType grad_out_type = GetTensorTypeOrDie(grad_out);
  Dimensions grad_out_bcast_dims;
  if (grad_out_type.getRank() == 1) {
    grad_out_bcast_dims = {1};
  } else {
    grad_out_bcast_dims = {};
  }
  auto grad_out_tnc = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({t, n, c}, element_type), grad_out,
      grad_out_bcast_dims);
  auto grad_final = mlir::stablehlo::Mul(grad_inner, grad_out_tnc);

  auto zero_tnc = MakeConstantLike(grad_final, 0.0);

  if (zero_infinity == ZeroInfinity::kYes) {
    auto inf_n = MakeConstantLike(neg_log_likelihood,
                                  std::numeric_limits<double>::infinity());
    auto nll_is_inf = mlir::stablehlo::Compare(
        neg_log_likelihood, inf_n, mlir::stablehlo::ComparisonDirection::EQ);
    auto nll_is_inf_tnc = mlir::stablehlo::BroadcastInDim(
        mlir::RankedTensorType::get({t, n, c},
                                    builder.getOpBuilder().getI1Type()),
        nll_is_inf, {1});

    grad_final = mlir::stablehlo::Select(nll_is_inf_tnc, zero_tnc, grad_final);
  }

  auto t_iota = mlir::stablehlo::Iota(
      builder, mlir::RankedTensorType::get({t}, i32_type), 0);
  auto t_iota_tnc = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({t, n, c}, i32_type), t_iota, {0});
  auto input_lengths_tnc = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({t, n, c}, i32_type), input_lengths, {1});
  auto is_valid_t = mlir::stablehlo::Compare(
      t_iota_tnc, input_lengths_tnc, mlir::stablehlo::ComparisonDirection::LT);

  grad_final = mlir::stablehlo::Select(is_valid_t, grad_final, zero_tnc);

  return grad_final;
}

absl::StatusOr<std::vector<mlir::MlirOp>> BuildCtcLossPublicShlo(
    mlir::MlirOp log_probs, mlir::MlirOp targets, mlir::MlirOp input_lengths,
    mlir::MlirOp target_lengths, int64_t blank, ZeroInfinity zero_infinity,
    int64_t reduction, mlir::MlirBuilder& builder,
    std::optional<int64_t> max_target_length = std::nullopt) {
  TT_ASSIGN_OR_RETURN(
      targets, ComplexSafeConvertElementType(targets, mlir::ElementType::I32));
  TT_ASSIGN_OR_RETURN(
      auto results,
      BuildCtcLossShlo(log_probs, targets, input_lengths, target_lengths, blank,
                       builder, max_target_length));
  auto loss_unreduced = results[0];  // shape {N}
  auto log_alpha = results[1];       // shape {N, T, L}

  mlir::MlirOp loss_for_reduction = loss_unreduced;
  if (zero_infinity == ZeroInfinity::kYes) {
    mlir::MlirOp pos_inf_n = MakeConstantLike(
        loss_unreduced, std::numeric_limits<double>::infinity());
    mlir::MlirOp zero_n = MakeConstantLike(loss_unreduced, 0.0);
    mlir::MlirOp is_pos_inf = mlir::stablehlo::Compare(
        loss_unreduced, pos_inf_n, mlir::stablehlo::ComparisonDirection::EQ);
    loss_for_reduction =
        mlir::stablehlo::Select(is_pos_inf, zero_n, loss_unreduced);
  }

  mlir::MlirOp loss_reduced;
  auto float_type = GetTensorTypeOrDie(log_probs).getElementType();
  int64_t N = GetTensorTypeOrDie(log_probs).getDimSize(1);

  if (reduction == at::Reduction::Mean) {
    mlir::MlirOp target_lengths_1d =
        mlir::stablehlo::Reshape(target_lengths, {N});
    // Clamp target lengths to min 1: Max(target_lengths, 1)
    auto one_const = MakeScalarConstant(
        builder, 1, GetTensorTypeOrDie(target_lengths_1d).getElementType());
    TT_ASSIGN_OR_RETURN(auto target_lengths_clamped,
                        BuildMaximumShlo(target_lengths_1d, one_const));
    auto target_lengths_type = GetTensorTypeOrDie(target_lengths_clamped);
    auto float_tensor_type =
        mlir::RankedTensorType::get(target_lengths_type.getShape(), float_type);
    auto target_lengths_float =
        mlir::stablehlo::Convert(float_tensor_type, target_lengths_clamped);

    // loss_divided = loss_for_reduction / target_lengths_float
    TT_ASSIGN_OR_RETURN(auto loss_divided,
                        BuildDivShlo(loss_for_reduction, target_lengths_float));

    // loss_sum = Sum(loss_divided) over batch dim 0 (dropping dim)
    TT_ASSIGN_OR_RETURN(auto loss_sum, BuildSumShlo(loss_divided, {0},
                                                    ReductionMode::kDropDims));

    // loss_reduced = loss_sum / N
    auto n_const = MakeScalarConstant(builder, N, float_type);
    TT_ASSIGN_OR_RETURN(loss_reduced, BuildDivShlo(loss_sum, n_const));
  } else if (reduction == at::Reduction::Sum) {
    TT_ASSIGN_OR_RETURN(loss_reduced, BuildSumShlo(loss_for_reduction, {0},
                                                   ReductionMode::kDropDims));
  } else {
    loss_reduced = loss_for_reduction;
  }

  return std::vector<mlir::MlirOp>{loss_reduced, log_alpha, loss_unreduced};
}

absl::StatusOr<mlir::MlirOp> BuildCtcLossPublicBackwardShlo(
    mlir::MlirOp grad_output, mlir::MlirOp log_probs, mlir::MlirOp targets,
    mlir::MlirOp input_lengths, mlir::MlirOp target_lengths,
    mlir::MlirOp loss_unreduced, mlir::MlirOp log_alpha, int64_t blank,
    ZeroInfinity zero_infinity, int64_t reduction, mlir::MlirBuilder& builder) {
  TT_ASSIGN_OR_RETURN(
      targets, ComplexSafeConvertElementType(targets, mlir::ElementType::I32));
  TT_RETURN_IF_ERROR(ValidateCtcStaticShapes(
      GetTensorTypeOrDie(log_probs), GetTensorTypeOrDie(targets),
      GetTensorTypeOrDie(input_lengths), GetTensorTypeOrDie(target_lengths)));

  auto float_type = GetTensorTypeOrDie(log_probs).getElementType();
  int64_t N = GetTensorTypeOrDie(log_probs).getDimSize(1);

  mlir::MlirOp grad_unreduced;
  if (reduction == at::Reduction::Mean) {
    // Broadcast grad_output (0-D) to {N} (1-D)
    auto grad_output_broadcasted = mlir::stablehlo::BroadcastInDim(
        mlir::RankedTensorType::get({N}, float_type), grad_output, {});

    mlir::MlirOp target_lengths_1d =
        mlir::stablehlo::Reshape(target_lengths, {N});
    // Clamp target lengths: Max(target_lengths, 1)
    auto one_const = MakeScalarConstant(
        builder, 1, GetTensorTypeOrDie(target_lengths_1d).getElementType());
    TT_ASSIGN_OR_RETURN(auto target_lengths_clamped,
                        BuildMaximumShlo(target_lengths_1d, one_const));
    auto target_lengths_type = GetTensorTypeOrDie(target_lengths_clamped);
    auto float_tensor_type =
        mlir::RankedTensorType::get(target_lengths_type.getShape(), float_type);
    auto target_lengths_float =
        mlir::stablehlo::Convert(float_tensor_type, target_lengths_clamped);

    // divisor = N * target_lengths_float
    auto n_const = MakeScalarConstant(builder, N, float_type);
    TT_ASSIGN_OR_RETURN(auto divisor,
                        BuildMulShlo(n_const, target_lengths_float));

    // grad_unreduced = grad_output_broadcasted / divisor
    TT_ASSIGN_OR_RETURN(grad_unreduced,
                        BuildDivShlo(grad_output_broadcasted, divisor));
  } else if (reduction == at::Reduction::Sum) {
    grad_unreduced = mlir::stablehlo::BroadcastInDim(
        mlir::RankedTensorType::get({N}, float_type), grad_output, {});
  } else {
    grad_unreduced = grad_output;  // already {N}
  }

  return BuildCtcLossBackwardShlo(grad_unreduced, log_probs, targets,
                                  input_lengths, target_lengths, loss_unreduced,
                                  log_alpha, blank, zero_infinity, builder);
}

absl::StatusOr<MlirOpResults<1>> BuildCtcLossPublicInferenceShlo(
    mlir::MlirOp log_probs, mlir::MlirOp targets, mlir::MlirOp input_lengths,
    mlir::MlirOp target_lengths, int64_t blank, ZeroInfinity zero_infinity,
    int64_t reduction, mlir::MlirBuilder& builder,
    std::optional<int64_t> max_target_length = std::nullopt) {
  TT_ASSIGN_OR_RETURN(auto results, BuildCtcLossPublicShlo(
                                        log_probs, targets, input_lengths,
                                        target_lengths, blank, zero_infinity,
                                        reduction, builder, max_target_length));
  return MlirOpResults<1>{results[0]};
}

absl::StatusOr<std::tuple<at::Tensor, at::Tensor, at::Tensor>>
CtcLossForwardInternal(
    const at::Tensor& log_probs, const at::Tensor& targets,
    const at::Tensor& input_lengths, const at::Tensor& target_lengths,
    int64_t blank, int64_t reduction, bool zero_infinity,
    OpParamCacheKeys param_keys,
    std::optional<int64_t> max_target_length = std::nullopt) {
  bool is_batched = log_probs.dim() == 3;
  const int64_t batch_size = is_batched ? log_probs.size(1) : 1;
  const int64_t t = log_probs.size(0);

  int64_t s = 0;
  if (max_target_length.has_value()) {
    s = *max_target_length;
  } else {
    TT_ASSIGN_OR_RETURN(s,
                        ResolveAndValidateCtcLossTensorLengths(
                            log_probs, targets, input_lengths, target_lengths));
  }

  TT_ASSIGN_OR_RETURN(const int64_t l, ComputeCtcLossAlphaStates(s));

  TT_ASSIGN_OR_RETURN(mlir::ElementType output_dtype,
                      ConvertTo<mlir::ElementType>(log_probs.scalar_type()));
  const std::array<mlir::ElementType, 3> out_dtypes = {
      output_dtype, output_dtype, output_dtype};

  const Dimensions loss_reduced_dims =
      (is_batched && reduction == at::Reduction::None) ? Dimensions{batch_size}
                                                       : Dimensions{};
  const Dimensions log_alpha_dims = {batch_size, t, l};
  const Dimensions loss_unreduced_dims = {batch_size};

  const std::array<absl::Span<const int64_t>, 3> out_dims_list = {
      absl::MakeConstSpan(loss_reduced_dims),
      absl::MakeConstSpan(log_alpha_dims),
      absl::MakeConstSpan(loss_unreduced_dims)};

  DispatchOpOptions<3> options = {
      .out_dtypes = out_dtypes,
      .out_dims_list = out_dims_list,
      .op_param_cache_keys = std::move(param_keys),
  };

  auto op_builder = [blank, zero_infinity, reduction, is_batched,
                     s](FixedSizeSpan<mlir::MlirOp, 4> inputs)
      -> absl::StatusOr<MlirOpResults<3>> {
    auto& [log_probs_op, targets_op, input_lengths_op, target_lengths_op] =
        inputs;
    auto& builder = log_probs_op.getBuilder();

    mlir::MlirOp log_probs_batched_op = log_probs_op;
    if (!is_batched) {
      TT_ASSIGN_OR_RETURN(log_probs_batched_op, Unsqueeze(log_probs_op, 1));
    }

    TT_ASSIGN_OR_RETURN(
        auto results,
        BuildCtcLossPublicShlo(
            log_probs_batched_op, targets_op, input_lengths_op,
            target_lengths_op, blank,
            zero_infinity ? ZeroInfinity::kYes : ZeroInfinity::kNo, reduction,
            builder, s));

    mlir::MlirOp loss_reduced_op = results[0];
    if (!is_batched && reduction == at::Reduction::None) {
      TT_ASSIGN_OR_RETURN(loss_reduced_op, Squeeze(loss_reduced_op, {0}));
    }

    return MlirOpResults<3>{loss_reduced_op, results[1], results[2]};
  };

  TT_ASSIGN_OR_RETURN(
      auto output_bufs,
      (DispatchOp<4, 3>(std::move(op_builder),
                        {log_probs, targets, input_lengths, target_lengths},
                        std::move(options))));

  return std::make_tuple(MakeTensor(output_bufs[0]), MakeTensor(output_bufs[1]),
                         MakeTensor(output_bufs[2]));
}

absl::StatusOr<at::Tensor> CtcLossBackwardInternal(
    const at::Tensor& grad_output, const at::Tensor& log_probs_batched,
    const at::Tensor& targets, const at::Tensor& log_alpha,
    const at::Tensor& loss_unreduced, const at::Tensor& input_lengths,
    const at::Tensor& target_lengths, int64_t blank, int64_t reduction,
    bool zero_infinity, bool is_batched, OpParamCacheKeys param_keys) {
  const int64_t batch_size = is_batched ? log_probs_batched.size(1) : 1;
  const int64_t t = log_probs_batched.size(0);
  const int64_t c =
      is_batched ? log_probs_batched.size(2) : log_probs_batched.size(1);

  TT_ASSIGN_OR_RETURN(
      mlir::ElementType output_dtype,
      ConvertTo<mlir::ElementType>(log_probs_batched.scalar_type()));

  const Dimensions grad_input_dims =
      is_batched ? Dimensions{t, batch_size, c} : Dimensions{t, c};

  DispatchOpOptions<1> options = {
      .out_dtype = output_dtype,
      .out_dims = grad_input_dims,
      .op_param_cache_keys = std::move(param_keys),
  };

  auto op_builder = [blank, zero_infinity, reduction,
                     is_batched](FixedSizeSpan<mlir::MlirOp, 7> inputs)
      -> absl::StatusOr<MlirOpResults<1>> {
    auto& [grad_output_op, log_probs_op, targets_op, input_lengths_op,
           target_lengths_op, loss_unreduced_op, log_alpha_op] = inputs;
    auto& builder = log_probs_op.getBuilder();

    mlir::MlirOp grad_output_normalized_op = grad_output_op;
    if (!is_batched && reduction == at::Reduction::None) {
      TT_ASSIGN_OR_RETURN(grad_output_normalized_op,
                          Unsqueeze(grad_output_op, 0));
    }

    mlir::MlirOp log_probs_batched_op = log_probs_op;
    if (!is_batched) {
      TT_ASSIGN_OR_RETURN(log_probs_batched_op, Unsqueeze(log_probs_op, 1));
    }

    TT_ASSIGN_OR_RETURN(
        auto grad_input_op,
        BuildCtcLossPublicBackwardShlo(
            grad_output_normalized_op, log_probs_batched_op, targets_op,
            input_lengths_op, target_lengths_op, loss_unreduced_op,
            log_alpha_op, blank,
            zero_infinity ? ZeroInfinity::kYes : ZeroInfinity::kNo, reduction,
            builder));

    if (!is_batched) {
      TT_ASSIGN_OR_RETURN(grad_input_op, Squeeze(grad_input_op, {1}));
    }

    return MlirOpResults<1>{grad_input_op};
  };

  TT_ASSIGN_OR_RETURN(
      auto output_bufs,
      (DispatchOp<7, 1>(std::move(op_builder),
                        {grad_output, log_probs_batched, targets, input_lengths,
                         target_lengths, loss_unreduced, log_alpha},
                        std::move(options))));

  return MakeTensor(output_bufs);
}

absl::StatusOr<at::Tensor> CtcLossPublicInternal(
    const at::Tensor& log_probs, const at::Tensor& targets,
    const at::Tensor& input_lengths, const at::Tensor& target_lengths,
    int64_t blank, int64_t reduction, bool zero_infinity,
    OpParamCacheKeys param_keys,
    std::optional<int64_t> max_target_length = std::nullopt) {
  bool is_batched = log_probs.dim() == 3;
  const int64_t batch_size = is_batched ? log_probs.size(1) : 1;

  int64_t s = 0;
  if (max_target_length.has_value()) {
    s = *max_target_length;
  } else {
    TT_ASSIGN_OR_RETURN(s,
                        ResolveAndValidateCtcLossTensorLengths(
                            log_probs, targets, input_lengths, target_lengths));
  }
  TT_RETURN_IF_ERROR(ComputeCtcLossAlphaStates(s).status());
  if (targets.dim() == 1) {
    TT_RETURN_IF_ERROR(param_keys.SetParam("max_target_length", s));
  }

  TT_ASSIGN_OR_RETURN(mlir::ElementType output_dtype,
                      ConvertTo<mlir::ElementType>(log_probs.scalar_type()));
  const Dimensions loss_reduced_dims =
      (is_batched && reduction == at::Reduction::None) ? Dimensions{batch_size}
                                                       : Dimensions{};

  DispatchOpOptions<1> options = {
      .out_dtype = output_dtype,
      .out_dims = loss_reduced_dims,
      .op_param_cache_keys = std::move(param_keys),
  };

  auto op_builder = [blank, zero_infinity, reduction, is_batched,
                     s](FixedSizeSpan<mlir::MlirOp, 4> inputs)
      -> absl::StatusOr<MlirOpResults<1>> {
    auto& [log_probs_op, targets_op, input_lengths_op, target_lengths_op] =
        inputs;
    auto& builder = log_probs_op.getBuilder();

    mlir::MlirOp log_probs_batched_op = log_probs_op;
    if (!is_batched) {
      TT_ASSIGN_OR_RETURN(log_probs_batched_op, Unsqueeze(log_probs_op, 1));
    }

    TT_ASSIGN_OR_RETURN(
        auto results,
        BuildCtcLossPublicInferenceShlo(
            log_probs_batched_op, targets_op, input_lengths_op,
            target_lengths_op, blank,
            zero_infinity ? ZeroInfinity::kYes : ZeroInfinity::kNo, reduction,
            builder, s));

    mlir::MlirOp loss_reduced_op = results;
    if (!is_batched && reduction == at::Reduction::None) {
      TT_ASSIGN_OR_RETURN(loss_reduced_op, Squeeze(loss_reduced_op, {0}));
    }

    return MlirOpResults<1>{loss_reduced_op};
  };

  TT_ASSIGN_OR_RETURN(
      auto output_bufs,
      (DispatchOp<4, 1>(std::move(op_builder),
                        {log_probs, targets, input_lengths, target_lengths},
                        std::move(options))));

  return MakeTensor(output_bufs);
}

absl::StatusOr<std::tuple<at::Tensor, at::Tensor>> AtenCtcLossTensorInternal(
    const at::Tensor& log_probs, const at::Tensor& targets,
    const at::Tensor& input_lengths, const at::Tensor& target_lengths,
    int64_t blank, OpParamCacheKeys param_keys,
    std::optional<int64_t> max_target_length) {
  const int64_t n = log_probs.size(1);
  const int64_t t = log_probs.size(0);

  int64_t s = 0;
  if (max_target_length.has_value()) {
    s = *max_target_length;
  } else {
    TT_ASSIGN_OR_RETURN(s,
                        ResolveAndValidateCtcLossTensorLengths(
                            log_probs, targets, input_lengths, target_lengths));
  }
  TT_ASSIGN_OR_RETURN(const int64_t l, ComputeCtcLossAlphaStates(s));

  TT_ASSIGN_OR_RETURN(mlir::ElementType output_dtype,
                      ConvertTo<mlir::ElementType>(log_probs.scalar_type()));
  const std::array<mlir::ElementType, 2> out_dtypes = {output_dtype,
                                                       output_dtype};

  const Dimensions loss_dims = {n};
  const Dimensions log_alpha_dims = {n, t, l};

  const std::array<absl::Span<const int64_t>, 2> out_dims_list = {
      absl::MakeConstSpan(loss_dims), absl::MakeConstSpan(log_alpha_dims)};

  DispatchOpOptions<2> options = {
      .out_dtypes = out_dtypes,
      .out_dims_list = out_dims_list,
      .op_param_cache_keys = std::move(param_keys),
  };

  auto op_builder = [blank, s](FixedSizeSpan<mlir::MlirOp, 4> inputs)
      -> absl::StatusOr<MlirOpResults<2>> {
    auto& [log_probs_op, targets_op, input_lengths_op, target_lengths_op] =
        inputs;
    auto& builder = log_probs_op.getBuilder();
    TT_ASSIGN_OR_RETURN(
        auto results,
        BuildCtcLossShlo(log_probs_op, targets_op, input_lengths_op,
                         target_lengths_op, blank, builder, s));
    return MlirOpResults<2>{results[0], results[1]};
  };

  TT_ASSIGN_OR_RETURN(
      auto output_bufs,
      (DispatchOp<4, 2>(std::move(op_builder),
                        {log_probs, targets, input_lengths, target_lengths},
                        std::move(options))));

  return std::make_tuple(MakeTensor(output_bufs[0]),
                         MakeTensor(output_bufs[1]));
}

}  // namespace

std::tuple<at::Tensor, at::Tensor> AtenCtcLoss(const at::Tensor& log_probs,
                                               const at::Tensor& targets,
                                               at::IntArrayRef input_lengths,
                                               at::IntArrayRef target_lengths,
                                               int64_t blank,
                                               bool zero_infinity) {
  TT_KERNEL(
      OpName::kCtcLoss, param_keys,
      (log_probs, targets,
       IgnoreInCacheKey(input_lengths,
                        "converted to input_lengths_tensor for DispatchOp"),
       IgnoreInCacheKey(target_lengths,
                        "converted to target_lengths_tensor for DispatchOp"),
       blank,
       IgnoreInCacheKey(zero_infinity,
                        "unused in raw _ctc_loss forward; handled by "
                        "public ctc_loss and backward")),
      {
        TT_THROW_IF_ERROR(ValidateLogProbsDtype(log_probs));
        TT_THROW_IF_ERROR(ValidateCtcLossLogProbsAndBlank(
            log_probs, blank, CtcLogProbsRank::k3dOnly));
        TT_THROW_IF_ERROR(ValidateCtcLossTargetsAndLengthShapes(
            log_probs, targets, input_lengths.size(), target_lengths.size(),
            CtcTargetsDtypePolicy::kInt32OrInt64Only));
        TT_ASSIGN_OR_THROW(
            const int64_t max_target_len,
            ValidateCtcLossLengthValues(log_probs, targets, input_lengths,
                                        target_lengths));
        at::Tensor input_lengths_tensor =
            at::tensor(input_lengths, at::kLong).to(log_probs.device());
        at::Tensor target_lengths_tensor =
            at::tensor(target_lengths, at::kLong).to(log_probs.device());
        TT_ASSIGN_OR_THROW(
            auto result,
            AtenCtcLossTensorInternal(log_probs, targets, input_lengths_tensor,
                                      target_lengths_tensor, blank,
                                      std::move(param_keys), max_target_len));
        return result;
      });
}

std::tuple<at::Tensor, at::Tensor> AtenCtcLossTensor(
    const at::Tensor& log_probs, const at::Tensor& targets,
    const at::Tensor& input_lengths, const at::Tensor& target_lengths,
    int64_t blank, bool zero_infinity) {
  TT_KERNEL(
      OpName::kCtcLossTensor, param_keys,
      (log_probs, targets, input_lengths, target_lengths, blank,
       IgnoreInCacheKey(zero_infinity,
                        "unused in raw _ctc_loss forward; handled by public "
                        "ctc_loss and backward")),
      {
        TT_THROW_IF_ERROR(ValidateCtcLossTensorInputs(
            log_probs, targets, input_lengths, target_lengths, blank,
            CtcLogProbsRank::k3dOnly,
            CtcTargetsDtypePolicy::kInt32OrInt64Only));
        TT_ASSIGN_OR_THROW(
            auto result, AtenCtcLossTensorInternal(
                             log_probs, targets, input_lengths, target_lengths,
                             blank, std::move(param_keys), std::nullopt));
        return result;
      });
}

at::Tensor AtenCtcLossAutograd::forward(torch::autograd::AutogradContext* ctx,
                                        const at::Tensor& log_probs,
                                        const at::Tensor& targets,
                                        at::IntArrayRef input_lengths,
                                        at::IntArrayRef target_lengths,
                                        int64_t blank, int64_t reduction,
                                        bool zero_infinity) {
  at::Tensor input_lengths_tensor =
      at::tensor(input_lengths, at::kLong).to(log_probs.device());
  at::Tensor target_lengths_tensor =
      at::tensor(target_lengths, at::kLong).to(log_probs.device());

  TT_KERNEL(
      OpName::kCtcLossPublicTensor, param_keys,
      (IgnoreInCacheKey(ctx, "autograd context"), log_probs, targets,
       input_lengths_tensor, target_lengths_tensor, blank, reduction,
       zero_infinity),
      {
        TT_THROW_IF_ERROR(ValidateLogProbsDtype(log_probs));
        TT_THROW_IF_ERROR(ValidateCtcLossLogProbsAndBlank(log_probs, blank));
        TT_THROW_IF_ERROR(ValidateCtcLossTargetsAndLengthShapes(
            log_probs, targets, input_lengths.size(), target_lengths.size(),
            CtcTargetsDtypePolicy::kAllowPublicCast));
        TT_ASSIGN_OR_THROW(
            int64_t max_target_len,
            ValidateCtcLossLengthValues(log_probs, targets, input_lengths,
                                        target_lengths));
        TT_ASSIGN_OR_THROW(
            auto results,
            CtcLossForwardInternal(log_probs, targets, input_lengths_tensor,
                                   target_lengths_tensor, blank, reduction,
                                   zero_infinity, std::move(param_keys),
                                   max_target_len));
        auto loss_reduced = std::get<0>(results);
        auto log_alpha = std::get<1>(results);
        auto loss_unreduced = std::get<2>(results);

        ctx->save_for_backward({log_probs, targets, log_alpha, loss_unreduced});
        ctx->saved_data["input_lengths"] = input_lengths_tensor;
        ctx->saved_data["target_lengths"] = target_lengths_tensor;
        ctx->saved_data["blank"] = blank;
        ctx->saved_data["reduction"] = reduction;
        ctx->saved_data["zero_infinity"] = zero_infinity;
        ctx->saved_data["is_batched"] = (log_probs.dim() == 3);

        return loss_reduced;
      });
}

torch::autograd::variable_list AtenCtcLossAutograd::backward(
    torch::autograd::AutogradContext* ctx,
    torch::autograd::variable_list grad_outputs) {
  auto grad_output = grad_outputs[0];

  auto saved = ctx->get_saved_variables();
  auto log_probs_batched = saved[0];
  auto targets = saved[1];
  auto log_alpha = saved[2];
  auto loss_unreduced = saved[3];

  auto input_lengths = ctx->saved_data["input_lengths"].toTensor();
  auto target_lengths = ctx->saved_data["target_lengths"].toTensor();
  int64_t blank = ctx->saved_data["blank"].toInt();
  int64_t reduction = ctx->saved_data["reduction"].toInt();
  bool zero_infinity = ctx->saved_data["zero_infinity"].toBool();
  bool is_batched = ctx->saved_data["is_batched"].toBool();

  TT_KERNEL(OpName::kCtcLossBackwardTensor, _,
            (IgnoreInCacheKey(ctx, "autograd context"), grad_outputs), {
              TT_ASSIGN_OR_THROW(auto param_keys,
                                 *OpParamCacheKeysBuilder()
                                      .SetParam("blank", blank)
                                      .SetParam("reduction", reduction)
                                      .SetParam("zero_infinity", zero_infinity)
                                      .SetParam("is_batched", is_batched));

              TT_ASSIGN_OR_THROW(
                  at::Tensor grad_input,
                  CtcLossBackwardInternal(grad_output, log_probs_batched,
                                          targets, log_alpha, loss_unreduced,
                                          input_lengths, target_lengths, blank,
                                          reduction, zero_infinity, is_batched,
                                          std::move(param_keys)));
              return {grad_input,   at::Tensor(), at::Tensor(), at::Tensor(),
                      at::Tensor(), at::Tensor(), at::Tensor()};
            });
}

at::Tensor AtenCtcLossTensorAutograd::forward(
    torch::autograd::AutogradContext* ctx, const at::Tensor& log_probs,
    const at::Tensor& targets, const at::Tensor& input_lengths,
    const at::Tensor& target_lengths, int64_t blank, int64_t reduction,
    bool zero_infinity) {
  TT_KERNEL(
      OpName::kCtcLossPublicTensor, param_keys,
      (IgnoreInCacheKey(ctx, "autograd context"), log_probs, targets,
       input_lengths, target_lengths, blank, reduction, zero_infinity),
      {
        TT_THROW_IF_ERROR(ValidateCtcLossTensorInputs(
            log_probs, targets, input_lengths, target_lengths, blank,
            CtcLogProbsRank::k2dOr3d, CtcTargetsDtypePolicy::kAllowPublicCast));
        TT_ASSIGN_OR_THROW(
            auto results,
            CtcLossForwardInternal(log_probs, targets, input_lengths,
                                   target_lengths, blank, reduction,
                                   zero_infinity, std::move(param_keys)));
        auto loss_reduced = std::get<0>(results);
        auto log_alpha = std::get<1>(results);
        auto loss_unreduced = std::get<2>(results);

        ctx->save_for_backward({log_probs, targets, log_alpha, loss_unreduced});
        ctx->saved_data["input_lengths"] = input_lengths;
        ctx->saved_data["target_lengths"] = target_lengths;
        ctx->saved_data["blank"] = blank;
        ctx->saved_data["reduction"] = reduction;
        ctx->saved_data["zero_infinity"] = zero_infinity;
        ctx->saved_data["is_batched"] = (log_probs.dim() == 3);

        return loss_reduced;
      });
}

torch::autograd::variable_list AtenCtcLossTensorAutograd::backward(
    torch::autograd::AutogradContext* ctx,
    torch::autograd::variable_list grad_outputs) {
  auto grad_output = grad_outputs[0];

  auto saved = ctx->get_saved_variables();
  auto log_probs_batched = saved[0];
  auto targets = saved[1];
  auto log_alpha = saved[2];
  auto loss_unreduced = saved[3];

  auto input_lengths = ctx->saved_data["input_lengths"].toTensor();
  auto target_lengths = ctx->saved_data["target_lengths"].toTensor();
  int64_t blank = ctx->saved_data["blank"].toInt();
  int64_t reduction = ctx->saved_data["reduction"].toInt();
  bool zero_infinity = ctx->saved_data["zero_infinity"].toBool();
  bool is_batched = ctx->saved_data["is_batched"].toBool();

  TT_KERNEL(OpName::kCtcLossBackwardTensor, _,
            (IgnoreInCacheKey(ctx, "autograd context"), grad_outputs), {
              TT_ASSIGN_OR_THROW(auto param_keys,
                                 *OpParamCacheKeysBuilder()
                                      .SetParam("blank", blank)
                                      .SetParam("reduction", reduction)
                                      .SetParam("zero_infinity", zero_infinity)
                                      .SetParam("is_batched", is_batched));

              TT_ASSIGN_OR_THROW(
                  at::Tensor grad_input,
                  CtcLossBackwardInternal(grad_output, log_probs_batched,
                                          targets, log_alpha, loss_unreduced,
                                          input_lengths, target_lengths, blank,
                                          reduction, zero_infinity, is_batched,
                                          std::move(param_keys)));
              return {grad_input,   at::Tensor(), at::Tensor(), at::Tensor(),
                      at::Tensor(), at::Tensor(), at::Tensor()};
            });
}

at::Tensor AtenCtcLossPublicAutograd(const at::Tensor& log_probs,
                                     const at::Tensor& targets,
                                     at::IntArrayRef input_lengths,
                                     at::IntArrayRef target_lengths,
                                     int64_t blank, int64_t reduction,
                                     bool zero_infinity) {
  return AtenCtcLossAutograd::apply(
      log_probs, targets.requires_grad() ? targets.detach() : targets,
      input_lengths, target_lengths, blank, reduction, zero_infinity);
}

at::Tensor AtenCtcLossPublicTensorAutograd(const at::Tensor& log_probs,
                                           const at::Tensor& targets,
                                           const at::Tensor& input_lengths,
                                           const at::Tensor& target_lengths,
                                           int64_t blank, int64_t reduction,
                                           bool zero_infinity) {
  return AtenCtcLossTensorAutograd::apply(
      log_probs, targets.requires_grad() ? targets.detach() : targets,
      input_lengths, target_lengths, blank, reduction, zero_infinity);
}

at::Tensor AtenCtcLossPublicTensor(const at::Tensor& log_probs,
                                   const at::Tensor& targets,
                                   const at::Tensor& input_lengths,
                                   const at::Tensor& target_lengths,
                                   int64_t blank, int64_t reduction,
                                   bool zero_infinity) {
  TT_KERNEL(
      OpName::kCtcLossPublicTensor, param_keys,
      (log_probs, targets, input_lengths, target_lengths, blank, reduction,
       zero_infinity),
      {
        TT_THROW_IF_ERROR(ValidateCtcLossTensorInputs(
            log_probs, targets, input_lengths, target_lengths, blank,
            CtcLogProbsRank::k2dOr3d, CtcTargetsDtypePolicy::kAllowPublicCast));
        TT_ASSIGN_OR_THROW(
            at::Tensor loss,
            CtcLossPublicInternal(log_probs, targets, input_lengths,
                                  target_lengths, blank, reduction,
                                  zero_infinity, std::move(param_keys)));
        return loss;
      });
}

at::Tensor AtenCtcLossPublic(const at::Tensor& log_probs,
                             const at::Tensor& targets,
                             at::IntArrayRef input_lengths,
                             at::IntArrayRef target_lengths, int64_t blank,
                             int64_t reduction, bool zero_infinity) {
  TT_KERNEL(
      OpName::kCtcLossPublic, param_keys,
      (log_probs, targets, input_lengths, target_lengths, blank, reduction,
       zero_infinity),
      {
        TT_THROW_IF_ERROR(ValidateLogProbsDtype(log_probs));
        TT_THROW_IF_ERROR(ValidateCtcLossLogProbsAndBlank(log_probs, blank));
        TT_THROW_IF_ERROR(ValidateCtcLossTargetsAndLengthShapes(
            log_probs, targets, input_lengths.size(), target_lengths.size(),
            CtcTargetsDtypePolicy::kAllowPublicCast));
        TT_ASSIGN_OR_THROW(
            int64_t max_target_len,
            ValidateCtcLossLengthValues(log_probs, targets, input_lengths,
                                        target_lengths));
        at::Tensor input_lengths_tensor =
            at::tensor(input_lengths, at::kLong).to(log_probs.device());
        at::Tensor target_lengths_tensor =
            at::tensor(target_lengths, at::kLong).to(log_probs.device());
        TT_ASSIGN_OR_THROW(
            at::Tensor loss,
            CtcLossPublicInternal(log_probs, targets, input_lengths_tensor,
                                  target_lengths_tensor, blank, reduction,
                                  zero_infinity, std::move(param_keys),
                                  max_target_len));
        return loss;
      });
}

at::Tensor AtenCtcLossBackward(
    const at::Tensor& grad_out, const at::Tensor& log_probs,
    const at::Tensor& targets, at::IntArrayRef input_lengths,
    at::IntArrayRef target_lengths, const at::Tensor& neg_log_likelihood,
    const at::Tensor& log_alpha, int64_t blank, bool zero_infinity) {
  TT_KERNEL(
      OpName::kCtcLossBackward, _,
      (grad_out, log_probs, targets,
       IgnoreInCacheKey(input_lengths,
                        "delegates to AtenCtcLossBackwardTensor"),
       IgnoreInCacheKey(target_lengths,
                        "delegates to AtenCtcLossBackwardTensor"),
       neg_log_likelihood, log_alpha,
       IgnoreInCacheKey(blank, "delegates to AtenCtcLossBackwardTensor"),
       IgnoreInCacheKey(zero_infinity,
                        "delegates to AtenCtcLossBackwardTensor")),
      {
        TT_THROW_IF_ERROR(ValidateLogProbsDtype(log_probs));
        TT_THROW_IF_ERROR(ValidateCtcLossLogProbsAndBlank(
            log_probs, blank, CtcLogProbsRank::k3dOnly));
        TT_THROW_IF_ERROR(ValidateCtcLossTargetsAndLengthShapes(
            log_probs, targets, input_lengths.size(), target_lengths.size(),
            CtcTargetsDtypePolicy::kInt32OrInt64Only));
        at::Tensor input_lengths_tensor =
            at::tensor(input_lengths, at::kLong).to(log_probs.device());
        at::Tensor target_lengths_tensor =
            at::tensor(target_lengths, at::kLong).to(log_probs.device());
        return AtenCtcLossBackwardTensor(
            grad_out, log_probs, targets, input_lengths_tensor,
            target_lengths_tensor, neg_log_likelihood, log_alpha, blank,
            zero_infinity);
      });
}

at::Tensor AtenCtcLossBackwardTensor(
    const at::Tensor& grad_out, const at::Tensor& log_probs,
    const at::Tensor& targets, const at::Tensor& input_lengths,
    const at::Tensor& target_lengths, const at::Tensor& neg_log_likelihood,
    const at::Tensor& log_alpha, int64_t blank, bool zero_infinity) {
  TT_KERNEL(
      OpName::kCtcLossBackwardTensor, param_keys,
      (grad_out, log_probs, targets, input_lengths, target_lengths,
       neg_log_likelihood, log_alpha, blank, zero_infinity),
      {
        TT_THROW_IF_ERROR(ValidateCtcLossTensorInputs(
            log_probs, targets, input_lengths, target_lengths, blank,
            CtcLogProbsRank::k3dOnly,
            CtcTargetsDtypePolicy::kInt32OrInt64Only));

        TT_ASSIGN_OR_THROW(
            mlir::ElementType output_dtype,
            ConvertTo<mlir::ElementType>(log_probs.scalar_type()));

        DispatchOpOptions<1> options = {
            .out_dtype = output_dtype,
            .out_dims = log_probs.sizes(),
            .op_param_cache_keys = std::move(param_keys),
        };

        auto op_builder = [blank,
                           zero_infinity](FixedSizeSpan<mlir::MlirOp, 7> inputs)
            -> absl::StatusOr<MlirOpResults<1>> {
          auto& [grad_out_op, log_probs_op, targets_op, input_lengths_op,
                 target_lengths_op, neg_log_likelihood_op, log_alpha_op] =
              inputs;
          auto& builder = log_probs_op.getBuilder();
          TT_ASSIGN_OR_RETURN(
              auto result,
              BuildCtcLossBackwardShlo(
                  grad_out_op, log_probs_op, targets_op, input_lengths_op,
                  target_lengths_op, neg_log_likelihood_op, log_alpha_op, blank,
                  zero_infinity ? ZeroInfinity::kYes : ZeroInfinity::kNo,
                  builder));
          return MlirOpResults<1>{result};
        };

        TT_ASSIGN_OR_THROW(
            auto output_bufs,
            (DispatchOp<7, 1>(std::move(op_builder),
                              {grad_out, log_probs, targets, input_lengths,
                               target_lengths, neg_log_likelihood, log_alpha},
                              std::move(options))));

        return MakeTensor(output_bufs);
      });
}

}  // namespace torch_tpu
