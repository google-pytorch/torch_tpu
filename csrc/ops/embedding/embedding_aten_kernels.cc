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

#include "csrc/ops/embedding/embedding_aten_kernels.h"

#include <array>
#include <cstdint>
#include <optional>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/ops/empty.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "c10/core/TensorOptions.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/static_shape_check.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/copy_from/copy_common.h"
#include "csrc/ops/copy_from/tpu_to_cpu.h"
#include "csrc/ops/embedding/embedding.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/sparse_coo/sparse_coo.h"
#include "csrc/ops/sparse_coo/sparse_coo_aten_kernels.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/DeviceType.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {
absl::Status ValidateEmbeddingFloatType(const at::Tensor& tensor,
                                        const std::string_view arg_name) {
  const c10::ScalarType scalar_type = tensor.scalar_type();
  TT_RET_CHECK(scalar_type == at::kHalf || scalar_type == at::kBFloat16 ||
                   scalar_type == at::kFloat || scalar_type == at::kDouble,
               error::kInvalidArgument)
      << "expected " << arg_name
      << " dtype to be float16, bfloat16, float32, or float64, got "
      << ToString(scalar_type);
  return absl::OkStatus();
}
absl::Status ValidateStaticShape(const at::Tensor& tensor,
                                 const std::string_view arg_name) {
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buffer_ref, GetBaseBuffer(tensor));
  return ValidateStaticShape(tensor, buffer_ref, arg_name);
}

absl::Status ValidateEmbeddingArgs(const at::Tensor& weight,
                                   const at::Tensor& indices) {
  TT_RET_CHECK(weight.dim() == 2, error::kInvalidArgument)
      << "expected weight to be 2D, got tensor of shape "
      << ToString(weight.sizes());
  TT_RET_CHECK(
      indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt,
      error::kInvalidArgument)
      << "expected indices to be int64 or int32, got "
      << ToString(indices.scalar_type());
  // The dispatched output shape doesn't account for the two values that
  // float4_e2m1fn_x2 packs into each element. CUDA doesn't support it either.
  TT_RET_CHECK(weight.scalar_type() != at::ScalarType::Float4_e2m1fn_x2,
               error::kPythonNotImplementedError)
      << "not implemented for " << ToString(weight.scalar_type());
  TT_RETURN_IF_ERROR(ValidateStaticShape(weight, "weight"));
  TT_RETURN_IF_ERROR(ValidateStaticShape(indices, "indices"));
  // Matches PyTorch CPU: 2D embedding delegates to index_select (RuntimeError).
  TT_RET_CHECK(weight.size(0) > 0 || indices.numel() == 0,
               error::kInvalidArgument)
      << "index is out of bounds for dimension with size 0";
  return absl::OkStatus();
}

absl::Status ValidateEmbeddingBackwardArgs(const at::Tensor& grad_output,
                                           const at::Tensor& indices,
                                           const int64_t num_weights) {
  TT_RET_CHECK(
      indices.scalar_type() == at::kLong || indices.scalar_type() == at::kInt,
      error::kInvalidArgument)
      << "expected indices to be int64 or int32, got "
      << ToString(indices.scalar_type());
  // The device shape of float4_e2m1fn_x2 doesn't match its PyTorch shape, and
  // CUDA doesn't support low-precision floats either.
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(grad_output));
  TT_RETURN_IF_ERROR(ValidateStaticShape(grad_output, "grad_output"));
  TT_RETURN_IF_ERROR(ValidateStaticShape(indices, "indices"));
  TT_RET_CHECK(grad_output.dim() >= 1, error::kPythonIndexError)
      << "expected grad_output to have at least 1 dimension, got 0D";
  TT_RET_CHECK(num_weights >= 0, error::kInvalidArgument)
      << "expected num_weights to be >= 0, got " << num_weights;
  int64_t grad_leading_numel = 1;
  for (int64_t i = 0; i < grad_output.dim() - 1; ++i) {
    TT_ASSIGN_OR_RETURN(grad_leading_numel,
                        SafeMultiply(grad_leading_numel, grad_output.size(i)));
  }
  TT_RET_CHECK(grad_leading_numel == indices.numel(), error::kInvalidArgument)
      << "expected grad_output leading dimensions to have " << indices.numel()
      << " elements matching indices shape " << ToString(indices.sizes())
      << ", got grad_output shape " << ToString(grad_output.sizes());
  return absl::OkStatus();
}

Dimensions GetEmbeddingOutputDims(const at::Tensor& weight,
                                  const at::Tensor& indices) {
  if (indices.dim() == 0) {
    return {weight.size(1)};
  }
  Dimensions out_dims = CopyIntVector(indices.sizes());
  out_dims.push_back(weight.size(1));
  return out_dims;
}

absl::StatusOr<int64_t> ExtractValidCount(const at::Tensor& count_tensor) {
  at::Tensor count_cpu = at::empty(
      {}, at::TensorOptions().dtype(c10::ScalarType::Long).device(at::kCPU));
  TT_RETURN_IF_ERROR(CopyTpuToCpu(count_tensor, count_cpu,
                                  GetTransferSyncMode(/*non_blocking=*/false)));
  return count_cpu.item<int64_t>();
}

at::Tensor MakeEmptySparseEmbeddingGrad(const at::Tensor& grad,
                                        const int64_t num_weights,
                                        const int64_t num_features) {
  TT_ASSIGN_OR_THROW(
      at::Tensor empty_indices,
      MakeEmptyTensor({1, 0}, c10::ScalarType::Long, grad.device()));
  TT_ASSIGN_OR_THROW(
      at::Tensor empty_values,
      MakeEmptyTensor({0, num_features}, grad.scalar_type(), grad.device()));
  return MakeSparseCooTensor(/*sparse_dim=*/1, /*dense_dim=*/1,
                             {num_weights, num_features}, empty_indices,
                             empty_values, /*is_coalesced=*/true);
}

absl::Status ValidateEmbeddingIndexType(const at::Tensor& tensor,
                                        const std::string_view arg_name) {
  TT_RET_CHECK(
      tensor.scalar_type() == at::kLong || tensor.scalar_type() == at::kInt,
      error::kInvalidArgument)
      << "expected " << arg_name << " to be int64 or int32, got "
      << ToString(tensor.scalar_type());
  return absl::OkStatus();
}

absl::Status ValidatePerSampleWeightsMode(const int64_t mode) {
  TT_RET_CHECK(mode == static_cast<int64_t>(EmbeddingBagMode::kSum),
               error::kInvalidArgument)
      << "per_sample_weights only supported for mode='sum'";
  return absl::OkStatus();
}

absl::Status ValidateEmbeddingBagSparseBackwardArgs(const at::Tensor& indices,
                                                    bool scale_grad_by_freq,
                                                    int64_t mode,
                                                    bool has_psw) {
  TT_RET_CHECK(!scale_grad_by_freq, error::kInvalidArgument)
      << "scale_grad_by_freq not supported with sparse gradients";
  TT_RETURN_IF_ERROR(ValidateEmbeddingIndexType(indices, "indices"));
  TT_RET_CHECK(mode == static_cast<int64_t>(EmbeddingBagMode::kSum) ||
                   mode == static_cast<int64_t>(EmbeddingBagMode::kMean),
               error::kInvalidArgument)
      << "expected mode to be sum (0) or mean (1) for sparse "
         "embedding_bag_backward, got "
      << mode;
  if (has_psw) {
    TT_RETURN_IF_ERROR(ValidatePerSampleWeightsMode(mode));
  }
  return absl::OkStatus();
}

// Matches CUDA, whose max-mode backward kernel
// (embedding_bag_backward_cuda_max) only supports float16, float32, and
// float64.
absl::Status ValidateEmbeddingBagMaxBackwardDtype(const at::Tensor& grad,
                                                  int64_t mode) {
  if (mode != static_cast<int64_t>(EmbeddingBagMode::kMax)) {
    return absl::OkStatus();
  }
  const c10::ScalarType scalar_type = grad.scalar_type();
  TT_RET_CHECK(scalar_type == at::kHalf || scalar_type == at::kFloat ||
                   scalar_type == at::kDouble,
               error::kPythonNotImplementedError)
      << "not implemented for " << ToString(scalar_type)
      << " when mode is 'max'";
  return absl::OkStatus();
}

absl::Status ValidateEmbeddingBagDenseBackwardArgs(
    const at::Tensor& grad, const at::Tensor& indices,
    const at::Tensor& offset2bag, const int64_t num_weights, const int64_t mode,
    const std::optional<at::Tensor>& psw) {
  TT_RET_CHECK(mode == static_cast<int64_t>(EmbeddingBagMode::kSum) ||
                   mode == static_cast<int64_t>(EmbeddingBagMode::kMean) ||
                   mode == static_cast<int64_t>(EmbeddingBagMode::kMax),
               error::kInvalidArgument)
      << "expected mode to be sum (0), mean (1), or max (2), got " << mode;
  if (psw.has_value()) {
    TT_RETURN_IF_ERROR(ValidatePerSampleWeightsMode(mode));
    TT_RET_CHECK(psw->scalar_type() == grad.scalar_type(),
                 error::kInvalidArgument)
        << "expected per_sample_weights and grad to have the same dtype, got "
        << ToString(psw->scalar_type()) << " and "
        << ToString(grad.scalar_type());
  }
  TT_RETURN_IF_ERROR(ValidateEmbeddingBagMaxBackwardDtype(grad, mode));
  TT_RETURN_IF_ERROR(ValidateEmbeddingFloatType(grad, "grad"));
  TT_RETURN_IF_ERROR(ValidateEmbeddingIndexType(indices, "indices"));
  if (mode != static_cast<int64_t>(EmbeddingBagMode::kMax) &&
      offset2bag.numel() > 0) {
    TT_RETURN_IF_ERROR(ValidateEmbeddingIndexType(offset2bag, "offset2bag"));
    TT_RET_CHECK(offset2bag.dim() == 1, error::kInvalidArgument)
        << "expected offset2bag to be 1D, got " << offset2bag.dim() << "D";
  }
  TT_RET_CHECK(num_weights >= 0, error::kInvalidArgument)
      << "expected num_weights >= 0, got " << num_weights;
  TT_RET_CHECK(grad.dim() == 2, error::kInvalidArgument)
      << "expected grad to be 2D, got " << grad.dim() << "D";
  return absl::OkStatus();
}

absl::Status ValidateEmbeddingBagPerSampleWeightsBackwardArgs(
    const at::Tensor& grad, const at::Tensor& weight, const at::Tensor& indices,
    const at::Tensor& offsets, const at::Tensor& offset2bag,
    const int64_t mode) {
  TT_RETURN_IF_ERROR(ValidatePerSampleWeightsMode(mode));
  TT_RETURN_IF_ERROR(ValidateEmbeddingFloatType(grad, "grad"));
  TT_RET_CHECK(grad.scalar_type() == weight.scalar_type(),
               error::kInvalidArgument)
      << "expected weight and grad to have the same dtype, got "
      << ToString(weight.scalar_type()) << " and "
      << ToString(grad.scalar_type());
  TT_RETURN_IF_ERROR(ValidateEmbeddingIndexType(indices, "indices"));
  TT_RET_CHECK(grad.dim() == 2, error::kInvalidArgument)
      << "expected grad to be 2D, got " << grad.dim() << "D";
  TT_RET_CHECK(weight.dim() == 2, error::kInvalidArgument)
      << "expected weight to be 2D, got " << weight.dim() << "D";
  TT_RET_CHECK(indices.dim() == 1, error::kInvalidArgument)
      << "expected indices to be 1D, got " << indices.dim() << "D";
  TT_RET_CHECK(weight.size(1) == grad.size(1), error::kInvalidArgument)
      << "expected weight and grad to have the same embedding dimension, got "
      << weight.size(1) << " and " << grad.size(1);
  if (offset2bag.numel() > 0) {
    TT_RETURN_IF_ERROR(ValidateEmbeddingIndexType(offset2bag, "offset2bag"));
    TT_RET_CHECK(offset2bag.dim() == 1, error::kInvalidArgument)
        << "expected offset2bag to be 1D, got " << offset2bag.dim() << "D";
  } else if (indices.numel() > 0) {
    TT_RETURN_IF_ERROR(ValidateEmbeddingIndexType(offsets, "offsets"));
    TT_RET_CHECK(offsets.dim() == 1, error::kInvalidArgument)
        << "expected offsets to be 1D, got " << offsets.dim() << "D";
    TT_RET_CHECK(offsets.size(0) >= grad.size(0), error::kInvalidArgument)
        << "expected offsets length >= batch size (" << grad.size(0)
        << "), got " << offsets.size(0);
  }
  return absl::OkStatus();
}

at::Tensor DispatchEmbeddingBagDenseBackward(
    const at::Tensor& grad, const at::Tensor& indices,
    const at::Tensor& offset2bag, const at::Tensor& bag_size,
    const at::Tensor& max_indices, const int64_t num_weights,
    const bool scale_grad_by_freq, const int64_t mode,
    const std::optional<at::Tensor>& per_sample_weights,
    const int64_t padding_idx, OpParamCacheKeys&& pk) {
  const std::optional<at::Tensor> psw =
      SanitizeOptionalTensor(per_sample_weights);
  const bool has_psw = psw.has_value();
  TT_THROW_IF_ERROR(ValidateEmbeddingBagDenseBackwardArgs(
      grad, indices, offset2bag, num_weights, mode, psw));

  const auto builder_fn = [num_weights, scale_grad_by_freq, mode, padding_idx,
                           has_psw](absl::Span<mlir::MlirOp> inputs,
                                    mlir::MlirBuilder& builder) {
    std::optional<mlir::MlirOp> psw_op;
    if (has_psw) psw_op = inputs[5];
    return BuildEmbeddingBagDenseBackwardShlo(
        inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], num_weights,
        scale_grad_by_freq, mode, psw_op, padding_idx);
  };

  std::vector<at::Tensor> inputs = {grad, indices, offset2bag, bag_size,
                                    max_indices};
  if (has_psw) inputs.push_back(*psw);

  TT_ASSIGN_OR_THROW(const mlir::ElementType result_dtype,
                     ConvertTo<mlir::ElementType>(grad.scalar_type()));

  TT_ASSIGN_OR_THROW(auto result, (DispatchOp<kDynamicSize, 1>(
                                      builder_fn, inputs,
                                      {.out_dtype = result_dtype,
                                       .out_dims = {num_weights, grad.size(1)},
                                       .op_param_cache_keys = std::move(pk)})));

  return MakeTensor(std::move(result));
}

at::Tensor DispatchEmbeddingSparseBackward(const at::Tensor& grad,
                                           const at::Tensor& indices,
                                           const int64_t num_weights,
                                           const int64_t padding_idx,
                                           const bool scale_grad_by_freq,
                                           OpParamCacheKeys&& pk) {
  const int64_t num_features = grad.size(-1);
  const int64_t total_indices = indices.numel();
  if (total_indices == 0 || grad.numel() == 0) {
    return MakeEmptySparseEmbeddingGrad(grad, num_weights, num_features);
  }

  TT_ASSIGN_OR_THROW(const auto val_dtype,
                     ConvertTo<mlir::ElementType>(grad.scalar_type()));
  TT_ASSIGN_OR_THROW(const auto i64_dtype,
                     ConvertTo<mlir::ElementType>(at::kLong));
  const Dimensions ind_dims = {1, total_indices};
  const Dimensions val_dims = {total_indices, num_features};

  if (padding_idx < 0) {
    const std::array<mlir::ElementType, 2> out_dtypes = {i64_dtype, val_dtype};
    const std::array<absl::Span<const int64_t>, 2> out_dims_list = {ind_dims,
                                                                    val_dims};
    const auto builder_fn = [](FixedSizeSpan<mlir::MlirOp, 2> inputs) {
      return BuildEmbeddingSparseBackwardNoPadShlo(inputs[0], inputs[1]);
    };
    TT_ASSIGN_OR_THROW(
        auto results,
        (DispatchOp<2, 2>(builder_fn, {grad, indices},
                          {.out_dtypes = out_dtypes,
                           .out_dims_list = out_dims_list,
                           .op_param_cache_keys = std::move(pk)})));
    return MakeSparseCooTensor(
        /*sparse_dim=*/1, /*dense_dim=*/1, {num_weights, num_features},
        MakeTensor(std::move(results[0])), MakeTensor(std::move(results[1])),
        /*is_coalesced=*/false);
  }

  const Dimensions count_dims = {};
  const std::array<mlir::ElementType, 3> out_dtypes = {i64_dtype, val_dtype,
                                                       i64_dtype};
  const std::array<absl::Span<const int64_t>, 3> out_dims_list = {
      ind_dims, val_dims, count_dims};
  const auto pad_builder_fn =
      [padding_idx](FixedSizeSpan<mlir::MlirOp, 2> inputs) {
        return BuildEmbeddingSparseBackwardPadShlo(inputs[0], inputs[1],
                                                   padding_idx);
      };
  TT_ASSIGN_OR_THROW(
      auto pad_results,
      (DispatchOp<2, 3>(pad_builder_fn, {grad, indices},
                        {.out_dtypes = out_dtypes,
                         .out_dims_list = out_dims_list,
                         .op_param_cache_keys = std::move(pk)})));
  const at::Tensor compacted_indices = MakeTensor(std::move(pad_results[0]));
  const at::Tensor compacted_values = MakeTensor(std::move(pad_results[1]));
  const at::Tensor count_tensor = MakeTensor(std::move(pad_results[2]));
  TT_ASSIGN_OR_THROW(const int64_t valid_count,
                     ExtractValidCount(count_tensor));
  if (valid_count == 0) {
    return MakeEmptySparseEmbeddingGrad(grad, num_weights, num_features);
  }
  if (valid_count == total_indices) {
    return MakeSparseCooTensor(/*sparse_dim=*/1, /*dense_dim=*/1,
                               {num_weights, num_features}, compacted_indices,
                               compacted_values, /*is_coalesced=*/false);
  }

  const Dimensions sliced_ind_dims = {1, valid_count};
  const Dimensions sliced_val_dims = {valid_count, num_features};
  const std::array<mlir::ElementType, 2> slice_dtypes = {i64_dtype, val_dtype};
  const std::array<absl::Span<const int64_t>, 2> slice_dims_list = {
      sliced_ind_dims, sliced_val_dims};
  TT_ASSIGN_OR_THROW(auto slice_pk, TT_MAKE_OP_PARAM_CACHE_KEYS(valid_count));
  const auto slice_builder_fn =
      [valid_count](FixedSizeSpan<mlir::MlirOp, 2> inputs) {
        return BuildSliceCoalescedShlo(inputs[0], inputs[1], valid_count);
      };
  TT_ASSIGN_OR_THROW(
      auto slice_results,
      (DispatchOp<2, 2>(slice_builder_fn, {compacted_indices, compacted_values},
                        {.out_dtypes = slice_dtypes,
                         .out_dims_list = slice_dims_list,
                         .op_param_cache_keys = std::move(slice_pk)})));
  return MakeSparseCooTensor(/*sparse_dim=*/1, /*dense_dim=*/1,
                             {num_weights, num_features},
                             MakeTensor(std::move(slice_results[0])),
                             MakeTensor(std::move(slice_results[1])),
                             /*is_coalesced=*/false);
}

}  // namespace

// Note: `padding_idx`, `scale_grad_by_freq`, and `sparse` are wrapped in
// `IgnoreInCacheKey` because they are backward/autograd directives that do not
// affect forward pass execution or the generated StableHLO graph:
//   - `padding_idx`: In the forward pass, PyTorch looks up the row at
//     `padding_idx` normally. It only affects backward by zeroing out the
//     gradient for that entry in `embedding_dense_backward`.
//   - `scale_grad_by_freq`: Gradients do not exist in the forward pass; this
//     flag is only used during backward to scale gradients by inverse
//     frequency.
//   - `sparse`: Directs autograd to generate a sparse COO gradient tensor
//     during backward; the forward pass always produces a dense tensor.
// Excluding these arguments from the cache key prevents redundant graph
// recompilations when the same embedding table is queried with different
// backward settings.
at::Tensor AtenEmbedding(const at::Tensor& weight, const at::Tensor& indices,
                         at::SymInt padding_idx, bool scale_grad_by_freq,
                         bool sparse) {
  TT_KERNEL(
      OpName::kEmbedding, pk,
      (weight, indices, IgnoreInCacheKey(padding_idx, "Unused in forward"),
       IgnoreInCacheKey(scale_grad_by_freq, "Unused in forward"),
       IgnoreInCacheKey(sparse, "Unused in forward")),
      {
        TT_THROW_IF_ERROR(ValidateEmbeddingArgs(weight, indices));
        TT_ASSIGN_OR_THROW(const mlir::ElementType result_dtype,
                           ConvertTo<mlir::ElementType>(weight.scalar_type()));
        auto builder_fn = [](FixedSizeSpan<mlir::MlirOp, 2> inputs) {
          return BuildEmbeddingShlo(inputs[0], inputs[1]);
        };
        TT_ASSIGN_OR_THROW(
            auto result,
            DispatchOp<2>(std::move(builder_fn), {weight, indices},
                          {.out_dtype = result_dtype,
                           .out_dims = GetEmbeddingOutputDims(weight, indices),
                           .op_param_cache_keys = std::move(pk)}));
        return MakeTensor(std::move(result));
      });
}

at::Tensor& AtenEmbeddingOut(const at::Tensor& weight,
                             const at::Tensor& indices, at::SymInt padding_idx,
                             bool scale_grad_by_freq, bool sparse,
                             at::Tensor& out) {
  TT_KERNEL(
      OpName::kEmbeddingOut, pk,
      (weight, indices, IgnoreInCacheKey(padding_idx, "Unused in forward"),
       IgnoreInCacheKey(scale_grad_by_freq, "Unused in forward"),
       IgnoreInCacheKey(sparse, "Unused in forward"), out),
      {
        TT_THROW_IF_ERROR(ValidateEmbeddingArgs(weight, indices));
        TT_CHECK_THROW(IsPrivateUse1Device(out), error::kInvalidArgument)
            << "expected out tensor to be on "
            << GetPrivateUse1DeviceDebugName() << ", got " << out.device();
        TT_CHECK_THROW(out.scalar_type() == weight.scalar_type(),
                       error::kInvalidArgument)
            << "expected out tensor to have dtype "
            << ToString(weight.scalar_type()) << ", got "
            << ToString(out.scalar_type());
        const Dimensions out_dims = GetEmbeddingOutputDims(weight, indices);
        TT_ASSIGN_OR_THROW(const mlir::ElementType result_dtype,
                           ConvertTo<mlir::ElementType>(weight.scalar_type()));
        auto builder_fn = [](FixedSizeSpan<mlir::MlirOp, 2> inputs) {
          return BuildEmbeddingShlo(inputs[0], inputs[1]);
        };
        TT_THROW_IF_ERROR(
            DispatchOpOut<2>(std::move(builder_fn), {weight, indices}, out,
                             {.out_dtype = result_dtype,
                              .out_dims = out_dims,
                              .op_param_cache_keys = std::move(pk)}));
        return out;
      });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> AtenEmbeddingBag(
    const at::Tensor& weight, const at::Tensor& indices,
    const at::Tensor& offsets, bool scale_grad_by_freq, int64_t mode,
    bool sparse, const std::optional<at::Tensor>& per_sample_weights,
    bool include_last_offset, int64_t padding_idx) {
  TT_KERNEL(
      OpName::kEmbeddingBag, pk,
      (weight, indices, offsets, scale_grad_by_freq, mode, sparse,
       per_sample_weights, include_last_offset, padding_idx),
      {
        TT_THROW_IF_ERROR(ValidateEmbeddingFloatType(weight, "weight"));
        TT_THROW_IF_ERROR(ValidateStaticShape(weight, "weight"));
        TT_THROW_IF_ERROR(ValidateStaticShape(indices, "indices"));
        TT_THROW_IF_ERROR(ValidateStaticShape(offsets, "offsets"));

        TT_ASSIGN_OR_THROW(auto weight_dtype,
                           ConvertTo<mlir::ElementType>(weight.scalar_type()));
        // Valid index/offset dtypes are int32 and int64; promote them to match
        // PyTorch (int32 iff both are int32, otherwise int64).
        const mlir::ElementType idx_dtype =
            (indices.scalar_type() == at::kInt &&
             offsets.scalar_type() == at::kInt)
                ? mlir::ElementType::I32
                : mlir::ElementType::I64;

        int64_t batch_size = offsets.numel();
        if (include_last_offset) {
          TT_CHECK_THROW(batch_size >= 1, error::kInvalidArgument)
              << "expected offsets to have at least 1 element when "
                 "include_last_offset is true, got "
              << batch_size;
          batch_size -= 1;
        }
        // Matches PyTorch CPU TORCH_CHECK (RuntimeError).
        TT_CHECK_THROW(weight.size(0) > 0 || indices.numel() == 0,
                       error::kInvalidArgument)
            << "index is out of bounds for dimension with size 0";
        int64_t emb_dim = weight.size(1);

        const std::optional<at::Tensor> psw =
            SanitizeOptionalTensor(per_sample_weights);
        const bool has_psw = psw.has_value();

        auto builder_fn = [scale_grad_by_freq, mode, sparse,
                           include_last_offset, padding_idx,
                           has_psw](absl::Span<mlir::MlirOp> inputs,
                                    mlir::MlirBuilder& builder) {
          std::optional<mlir::MlirOp> psw_op;
          if (has_psw) psw_op = inputs[3];
          return BuildEmbeddingBagShlo(inputs[0], inputs[1], inputs[2],
                                       scale_grad_by_freq, mode, sparse, psw_op,
                                       include_last_offset, padding_idx);
        };

        std::vector<at::Tensor> inputs = {weight, indices, offsets};
        if (has_psw) inputs.push_back(*psw);

        std::array<mlir::ElementType, 4> out_dtypes = {weight_dtype, idx_dtype,
                                                       idx_dtype, idx_dtype};
        Dimensions d0 = {batch_size, emb_dim};
        Dimensions d1 = {indices.numel()};
        Dimensions d2 = {batch_size};
        Dimensions d3 = (mode == static_cast<int64_t>(EmbeddingBagMode::kMax))
                            ? Dimensions{batch_size, emb_dim}
                            : Dimensions{batch_size};
        std::array<absl::Span<const int64_t>, 4> out_dims_list = {d0, d1, d2,
                                                                  d3};

        TT_ASSIGN_OR_THROW(auto results,
                           (DispatchOp<kDynamicSize, 4>(
                               builder_fn, inputs,
                               {.out_dtypes = out_dtypes,
                                .out_dims_list = out_dims_list,
                                .op_param_cache_keys = std::move(pk)})));

        return std::make_tuple(MakeTensor(std::move(results[0])),
                               MakeTensor(std::move(results[1])),
                               MakeTensor(std::move(results[2])),
                               MakeTensor(std::move(results[3])));
      });
}

std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
AtenEmbeddingBagForwardOnly(const at::Tensor& weight, const at::Tensor& indices,
                            const at::Tensor& offsets, bool scale_grad_by_freq,
                            int64_t mode, bool sparse,
                            const std::optional<at::Tensor>& per_sample_weights,
                            bool include_last_offset, int64_t padding_idx) {
  TT_KERNEL(
      OpName::kEmbeddingBagForwardOnly, _,
      (weight, indices, offsets,
       IgnoreInCacheKey(scale_grad_by_freq, "Delegates to AtenEmbeddingBag"),
       IgnoreInCacheKey(mode, "Delegates to AtenEmbeddingBag"),
       IgnoreInCacheKey(sparse, "Delegates to AtenEmbeddingBag"),
       IgnoreInCacheKey(per_sample_weights, "Delegates to AtenEmbeddingBag"),
       IgnoreInCacheKey(include_last_offset, "Delegates to AtenEmbeddingBag"),
       IgnoreInCacheKey(padding_idx, "Delegates to AtenEmbeddingBag")),
      {
        return AtenEmbeddingBag(weight, indices, offsets, scale_grad_by_freq,
                                mode, sparse, per_sample_weights,
                                include_last_offset, padding_idx);
      });
}

at::Tensor AtenEmbeddingBagBackward(
    const at::Tensor& grad, const at::Tensor& indices,
    const at::Tensor& offsets, const at::Tensor& offset2bag,
    const at::Tensor& bag_size, const at::Tensor& max_indices,
    at::SymInt num_weights, bool scale_grad_by_freq, int64_t mode, bool sparse,
    const std::optional<at::Tensor>& per_sample_weights, int64_t padding_idx) {
  TT_KERNEL(
      OpName::kEmbeddingBagBackward, pk,
      (grad, indices, offsets, offset2bag, bag_size, max_indices, num_weights,
       scale_grad_by_freq, mode, sparse, per_sample_weights, padding_idx),
      {
        const int64_t nw_val = num_weights.expect_int();

        if (sparse) {
          const std::optional<at::Tensor> psw =
              SanitizeOptionalTensor(per_sample_weights);
          const bool has_psw = psw.has_value();
          TT_THROW_IF_ERROR(ValidateEmbeddingBagSparseBackwardArgs(
              indices, scale_grad_by_freq, mode, has_psw));
          if (indices.numel() == 0 || grad.numel() == 0) {
            return MakeEmptySparseEmbeddingGrad(grad, nw_val, grad.size(-1));
          }
          auto index_grad_builder_fn = [mode, padding_idx, has_psw](
                                           absl::Span<mlir::MlirOp> inputs,
                                           mlir::MlirBuilder& builder) {
            std::optional<mlir::MlirOp> psw_op;
            if (has_psw) psw_op = inputs[5];
            return BuildEmbeddingBagSparseBackwardIndexGradShlo(
                inputs[0], inputs[1], inputs[2], inputs[3], inputs[4], mode,
                psw_op, padding_idx);
          };
          std::vector<at::Tensor> inputs = {grad, indices, offsets, offset2bag,
                                            bag_size};
          if (has_psw) inputs.push_back(*psw);
          TT_ASSIGN_OR_THROW(auto result_dtype,
                             ConvertTo<mlir::ElementType>(grad.scalar_type()));
          TT_ASSIGN_OR_THROW(auto index_grad_buf,
                             (DispatchOp<kDynamicSize, 1>(
                                 index_grad_builder_fn, inputs,
                                 {.out_dtype = result_dtype,
                                  .out_dims = {indices.numel(), grad.size(-1)},
                                  .op_param_cache_keys = std::move(pk)})));
          at::Tensor index_grad = MakeTensor(std::move(index_grad_buf));
          TT_ASSIGN_OR_THROW(auto sparse_pk,
                             TT_MAKE_OP_PARAM_CACHE_KEYS(nw_val, padding_idx,
                                                         scale_grad_by_freq));
          return DispatchEmbeddingSparseBackward(
              index_grad, indices, nw_val, padding_idx, scale_grad_by_freq,
              std::move(sparse_pk));
        }

        return DispatchEmbeddingBagDenseBackward(
            grad, indices, offset2bag, bag_size, max_indices, nw_val,
            scale_grad_by_freq, mode, per_sample_weights, padding_idx,
            std::move(pk));
      });
}

at::Tensor AtenEmbeddingBagDenseBackward(
    const at::Tensor& grad, const at::Tensor& indices,
    const at::Tensor& offset2bag, const at::Tensor& bag_size,
    const at::Tensor& max_indices, const at::SymInt num_weights,
    const bool scale_grad_by_freq, const int64_t mode,
    const std::optional<at::Tensor>& per_sample_weights,
    const int64_t padding_idx) {
  TT_KERNEL(OpName::kEmbeddingBagDenseBackward, pk,
            (grad, indices, offset2bag, bag_size, max_indices, num_weights,
             scale_grad_by_freq, mode, per_sample_weights, padding_idx),
            {
              return DispatchEmbeddingBagDenseBackward(
                  grad, indices, offset2bag, bag_size, max_indices,
                  num_weights.expect_int(), scale_grad_by_freq, mode,
                  per_sample_weights, padding_idx, std::move(pk));
            });
}

at::Tensor AtenEmbeddingBagPerSampleWeightsBackward(
    const at::Tensor& grad, const at::Tensor& weight, const at::Tensor& indices,
    const at::Tensor& offsets, const at::Tensor& offset2bag, const int64_t mode,
    const int64_t padding_idx) {
  TT_KERNEL(
      OpName::kEmbeddingBagPerSampleWeightsBackward, pk,
      (grad, weight, indices, offsets, offset2bag, mode, padding_idx), {
        TT_THROW_IF_ERROR(ValidateEmbeddingBagPerSampleWeightsBackwardArgs(
            grad, weight, indices, offsets, offset2bag, mode));
        TT_ASSIGN_OR_THROW(const mlir::ElementType result_dtype,
                           ConvertTo<mlir::ElementType>(grad.scalar_type()));

        const auto builder_fn =
            [padding_idx](FixedSizeSpan<mlir::MlirOp, 5> inputs) {
              return BuildEmbeddingBagPerSampleWeightsBackwardShlo(
                  inputs[0], inputs[1], inputs[2], inputs[3], inputs[4],
                  padding_idx);
            };

        TT_ASSIGN_OR_THROW(
            auto result,
            (DispatchOp<5, 1>(builder_fn,
                              {grad, weight, indices, offsets, offset2bag},
                              {.out_dtype = result_dtype,
                               .out_dims = {indices.size(0)},
                               .op_param_cache_keys = std::move(pk)})));

        return MakeTensor(std::move(result));
      });
}

at::Tensor AtenEmbeddingDenseBackward(const at::Tensor& grad_output,
                                      const at::Tensor& indices,
                                      at::SymInt num_weights,
                                      at::SymInt padding_idx,
                                      bool scale_grad_by_freq) {
  TT_KERNEL(
      OpName::kEmbeddingDenseBackward, pk,
      (grad_output, indices, num_weights, padding_idx, scale_grad_by_freq), {
        int64_t nw_val = num_weights.expect_int();
        int64_t pi_val = padding_idx.expect_int();
        TT_THROW_IF_ERROR(
            ValidateEmbeddingBackwardArgs(grad_output, indices, nw_val));
        // CUDA only implements these floating-point dtypes.
        const at::ScalarType grad_dtype = grad_output.scalar_type();
        TT_CHECK_THROW(grad_dtype == at::kHalf || grad_dtype == at::kBFloat16 ||
                           grad_dtype == at::kFloat ||
                           grad_dtype == at::kDouble,
                       error::kPythonNotImplementedError)
            << "not implemented for " << ToString(grad_dtype);

        auto builder_fn = [nw_val, pi_val, scale_grad_by_freq](
                              FixedSizeSpan<mlir::MlirOp, 2> inputs) {
          return BuildEmbeddingDenseBackwardShlo(
              inputs[0], inputs[1], at::SymInt(nw_val), at::SymInt(pi_val),
              scale_grad_by_freq);
        };

        TT_ASSIGN_OR_THROW(auto result_dtype, ConvertTo<mlir::ElementType>(
                                                  grad_output.scalar_type()));

        TT_ASSIGN_OR_THROW(
            auto result,
            (DispatchOp<2, 1>(builder_fn, {grad_output, indices},
                              {.out_dtype = result_dtype,
                               .out_dims = {nw_val, grad_output.size(-1)},
                               .op_param_cache_keys = std::move(pk)})));

        return MakeTensor(std::move(result));
      });
}

at::Tensor& AtenEmbeddingRenorm_(at::Tensor& self, const at::Tensor& indices,
                                 double max_norm, double norm_type) {
  TT_KERNEL(
      OpName::kEmbeddingRenorm_, pk, (self, indices, max_norm, norm_type), {
        TT_CHECK_THROW(IsFloatingPoint(self) || IsComplex(self),
                       error::kInvalidArgument)
            << "expected floating point or complex, got "
            << ToString(self.scalar_type());
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(self));
        TT_CHECK_THROW(self.dim() == 2, error::kInvalidArgument)
            << "expected self to be 2D, got " << self.dim() << "D";
        TT_CHECK_THROW(indices.scalar_type() == at::kLong ||
                           indices.scalar_type() == at::kInt,
                       error::kInvalidArgument)
            << "expected indices to be int64 or int32, got "
            << ToString(indices.scalar_type());
        // Matches PyTorch CPU self[idx] select (IndexError).
        TT_CHECK_THROW(self.size(0) > 0 || indices.numel() == 0,
                       error::kIndexError)
            << "index is out of bounds for dimension with size 0";
        TT_THROW_IF_ERROR(ValidateStaticShape(self, "self"));
        TT_THROW_IF_ERROR(ValidateStaticShape(indices, "indices"));

        if (indices.numel() == 0 || self.size(1) == 0) {
          return self;
        }

        TT_ASSIGN_OR_THROW(const auto elem_type,
                           ConvertTo<mlir::ElementType>(self.scalar_type()));

        auto builder_fn = [max_norm,
                           norm_type](FixedSizeSpan<mlir::MlirOp, 2> inputs) {
          return BuildEmbeddingRenormShlo(inputs[0], inputs[1], max_norm,
                                          norm_type);
        };

        TT_THROW_IF_ERROR(
            DispatchOpOut<2>(builder_fn, {self, indices}, self,
                             {.out_dtype = elem_type,
                              .out_dims = self.sizes(),
                              .op_param_cache_keys = std::move(pk)}));
        return self;
      });
}

at::Tensor AtenEmbeddingSparseBackward(const at::Tensor& grad,
                                       const at::Tensor& indices,
                                       const int64_t num_weights,
                                       const int64_t padding_idx,
                                       const bool scale_grad_by_freq) {
  TT_KERNEL(OpName::kEmbeddingSparseBackward, pk,
            (grad, indices, num_weights, padding_idx, scale_grad_by_freq), {
              TT_CHECK_THROW(!scale_grad_by_freq, error::kInvalidArgument)
                  << "scale_grad_by_freq not supported with sparse gradients";
              TT_THROW_IF_ERROR(
                  ValidateEmbeddingBackwardArgs(grad, indices, num_weights));
              return DispatchEmbeddingSparseBackward(
                  grad, indices, num_weights, padding_idx, scale_grad_by_freq,
                  std::move(pk));
            });
}

at::Tensor AtenEmbeddingBackward(const at::Tensor& grad,
                                 const at::Tensor& indices,
                                 const at::SymInt num_weights,
                                 const at::SymInt padding_idx,
                                 const bool scale_grad_by_freq,
                                 const bool sparse) {
  if (sparse) {
    return AtenEmbeddingSparseBackward(grad, indices, num_weights.expect_int(),
                                       padding_idx.expect_int(),
                                       scale_grad_by_freq);
  }
  return AtenEmbeddingDenseBackward(grad, indices, num_weights, padding_idx,
                                    scale_grad_by_freq);
}

}  // namespace torch_tpu
