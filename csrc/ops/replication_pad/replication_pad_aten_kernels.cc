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

#include "csrc/ops/replication_pad/replication_pad_aten_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/algorithm/container.h"
#include "absl/functional/any_invocable.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/reductions/reductions.h"
#include "csrc/ops/reductions/sum.h"
#include "csrc/ops/resize/resize_aten_kernels.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {

namespace {

struct ReplicationPadAxisSpan {
  // Leading output elements clamped to input index 0 (u < 0).
  int64_t left_rep = 0;
  // Kept un-clamped input slice [core_start, core_end) within [0, input_size].
  int64_t core_start = 0;
  int64_t core_end = 0;
  // Trailing output elements clamped to input index input_size - 1
  // (u >= input_size).
  int64_t right_rep = 0;
};

// Partitions the unclamped coordinate window [-left_pad, input_size +
// right_pad) against [0, input_size) using 128-bit arithmetic so extreme
// opposite-sign pads (including INT64_MIN / INT64_MAX) never overflow or
// materialize cancelled padding.
[[nodiscard]] ReplicationPadAxisSpan ComputeReplicationPadAxisSpan(
    const int64_t input_size, const int64_t left_pad, const int64_t right_pad) {
  const absl::int128 size = input_size;
  const absl::int128 start = -absl::int128(left_pad);
  const absl::int128 end = size + absl::int128(right_pad);

  const absl::int128 clamped_start = std::clamp(start, absl::int128(0), size);
  const absl::int128 clamped_end = std::clamp(end, absl::int128(0), size);
  const absl::int128 left_rep =
      start < 0 ? std::min(end, absl::int128(0)) - start : absl::int128(0);
  const absl::int128 right_rep =
      end > size ? end - std::max(start, size) : absl::int128(0);

  return ReplicationPadAxisSpan{
      .left_rep = static_cast<int64_t>(left_rep),
      .core_start = static_cast<int64_t>(clamped_start),
      .core_end = static_cast<int64_t>(clamped_end),
      .right_rep = static_cast<int64_t>(right_rep),
  };
}

[[nodiscard]] mlir::MlirOp SliceAxis(mlir::MlirOp op, const int64_t dimension,
                                     const int64_t start, const int64_t end) {
  const Dimensions shape = CopyIntVector(GetTensorTypeOrDie(op).getShape());
  if (start == 0 && end == shape[dimension]) {
    return op;
  }
  Dimensions left_dim(shape.size(), 0);
  Dimensions right_dim = shape;
  const Dimensions strides(shape.size(), 1);
  left_dim[dimension] = start;
  right_dim[dimension] = end;
  return mlir::stablehlo::Slice(op, left_dim, right_dim, strides);
}

[[nodiscard]] mlir::MlirOp BroadcastEdgeElement(
    mlir::MlirOp op, const int64_t dimension, const int64_t index,
    const int64_t count, const Dimensions& broadcast_dims) {
  mlir::MlirOp edge = SliceAxis(op, dimension, index, index + 1);
  if (count == 1) {
    return edge;
  }
  const mlir::RankedTensorType tensor_type = GetTensorTypeOrDie(op);
  Dimensions broadcast_shape = CopyIntVector(tensor_type.getShape());
  broadcast_shape[dimension] = count;
  const mlir::RankedTensorType broadcast_type = mlir::RankedTensorType::get(
      broadcast_shape, tensor_type.getElementType());
  return mlir::stablehlo::BroadcastInDim(broadcast_type, edge, broadcast_dims);
}

absl::StatusOr<mlir::MlirOp> BuildZeroSpanShlo(mlir::MlirOp op,
                                               const int64_t dimension,
                                               const int64_t length) {
  const mlir::RankedTensorType tensor_type = GetTensorTypeOrDie(op);
  Dimensions zero_shape = CopyIntVector(tensor_type.getShape());
  zero_shape[dimension] = length;
  const mlir::RankedTensorType zero_type =
      mlir::RankedTensorType::get(zero_shape, tensor_type.getElementType());

  TT_ASSIGN_OR_RETURN(mlir::MlirOp zero_scalar_op,
                      ComplexSafeConvertElementType(
                          mlir::stablehlo::Constant(op.getBuilder(), 0),
                          GetElementTypeOrDie(op)));
  return mlir::stablehlo::BroadcastInDim(zero_type, zero_scalar_op, {});
}

absl::StatusOr<mlir::MlirOp> ReduceAxisSpanShlo(mlir::MlirOp op,
                                                const int64_t dimension,
                                                const int64_t start,
                                                const int64_t end) {
  mlir::MlirOp slice = SliceAxis(op, dimension, start, end);
  if (end - start == 1) {
    return slice;
  }
  return BuildSumShlo(slice, {dimension}, ReductionMode::kKeepDims);
}

absl::StatusOr<mlir::MlirOp> BuildReplicationPadShlo(
    mlir::MlirOp input, const Dimensions padding, const Dimensions output_shape,
    const int num_pad_dimensions) {
  Dimensions broadcast_dims(output_shape.size());
  absl::c_iota(broadcast_dims, 0);

  auto pad_axis = [&broadcast_dims](mlir::MlirOp op, const int64_t dimension,
                                    const int64_t out_size,
                                    const int64_t left_pad,
                                    const int64_t right_pad) -> mlir::MlirOp {
    const int64_t input_size = GetTensorTypeOrDie(op).getShape()[dimension];
    if (input_size == 1) {
      return BroadcastEdgeElement(op, dimension, /*index=*/0, out_size,
                                  broadcast_dims);
    }

    const ReplicationPadAxisSpan span =
        ComputeReplicationPadAxisSpan(input_size, left_pad, right_pad);

    std::vector<mlir::MlirOp> parts;
    if (span.left_rep > 0) {
      parts.push_back(BroadcastEdgeElement(op, dimension, /*index=*/0,
                                           span.left_rep, broadcast_dims));
    }
    if (span.core_end > span.core_start) {
      parts.push_back(SliceAxis(op, dimension, span.core_start, span.core_end));
    }
    if (span.right_rep > 0) {
      parts.push_back(BroadcastEdgeElement(op, dimension,
                                           /*index=*/input_size - 1,
                                           span.right_rep, broadcast_dims));
    }

    if (parts.size() == 1) {
      return parts.front();
    }
    return mlir::stablehlo::Concatenate(
        op.getBuilder(), mlir::ArrayRef<mlir::MlirOp>(parts), dimension);
  };

  // Iterate over number of dimensions we need to pad.
  mlir::MlirOp result = input;
  for (int i = 0; i < num_pad_dimensions; ++i) {
    const int64_t dim = output_shape.size() - i - 1;
    result = pad_axis(result, dim, output_shape[dim], padding[i * 2],
                      padding[i * 2 + 1]);
  }
  return result;
}

absl::StatusOr<mlir::MlirOp> BuildReplicationPadBackwardShlo(
    mlir::MlirOp input, const Dimensions padding, const Dimensions output_shape,
    const int num_pad_dimensions) {
  auto pad_backward_axis =
      [](mlir::MlirOp op, const int64_t dimension, const int64_t target_size,
         const int64_t left_pad,
         const int64_t right_pad) -> absl::StatusOr<mlir::MlirOp> {
    const int64_t grad_out_size = GetTensorTypeOrDie(op).getShape()[dimension];
    if (target_size == 1) {
      return ReduceAxisSpanShlo(op, dimension, /*start=*/0, grad_out_size);
    }

    const ReplicationPadAxisSpan span =
        ComputeReplicationPadAxisSpan(target_size, left_pad, right_pad);
    const int64_t core_len = span.core_end - span.core_start;

    std::vector<mlir::MlirOp> parts;
    if (core_len == 0) {
      // Every output element clamped to one edge (index 0 if left_rep > 0,
      // otherwise index target_size - 1).
      TT_ASSIGN_OR_RETURN(
          mlir::MlirOp reduced,
          ReduceAxisSpanShlo(op, dimension, /*start=*/0, grad_out_size));
      TT_ASSIGN_OR_RETURN(mlir::MlirOp zeros,
                          BuildZeroSpanShlo(op, dimension, target_size - 1));
      if (span.left_rep > 0) {
        parts.push_back(reduced);
        parts.push_back(zeros);
      } else {
        parts.push_back(zeros);
        parts.push_back(reduced);
      }
      return mlir::stablehlo::Concatenate(
          op.getBuilder(), mlir::ArrayRef<mlir::MlirOp>(parts), dimension);
    }

    if (span.core_start > 0) {
      TT_ASSIGN_OR_RETURN(mlir::MlirOp left_zeros,
                          BuildZeroSpanShlo(op, dimension, span.core_start));
      parts.push_back(left_zeros);
    }

    int64_t grad_pos = 0;
    if (span.left_rep > 0) {
      // Core starts at index 0, so index 0 accumulates the left_rep replicated
      // copies plus the core element at grad_output[left_rep].
      const int64_t left_end = span.left_rep + 1;
      TT_ASSIGN_OR_RETURN(
          mlir::MlirOp left_reduced,
          ReduceAxisSpanShlo(op, dimension, /*start=*/0, left_end));
      parts.push_back(left_reduced);
      grad_pos = left_end;
    }

    const int64_t mid_grad_end =
        span.left_rep + core_len - (span.right_rep > 0 ? 1 : 0);
    if (mid_grad_end > grad_pos) {
      parts.push_back(SliceAxis(op, dimension, grad_pos, mid_grad_end));
    }

    if (span.right_rep > 0) {
      // Core ends at target_size, so index target_size - 1 accumulates the last
      // core element at grad_output[mid_grad_end] plus the right_rep copies.
      TT_ASSIGN_OR_RETURN(
          mlir::MlirOp right_reduced,
          ReduceAxisSpanShlo(op, dimension, mid_grad_end, grad_out_size));
      parts.push_back(right_reduced);
    }

    const int64_t right_zeros_len = target_size - span.core_end;
    if (right_zeros_len > 0) {
      TT_ASSIGN_OR_RETURN(mlir::MlirOp right_zeros,
                          BuildZeroSpanShlo(op, dimension, right_zeros_len));
      parts.push_back(right_zeros);
    }

    if (parts.size() == 1) {
      return parts.front();
    }
    return mlir::stablehlo::Concatenate(
        op.getBuilder(), mlir::ArrayRef<mlir::MlirOp>(parts), dimension);
  };

  // Iterate over number of dimensions we need to pad.
  mlir::MlirOp result = input;
  for (int i = 0; i < num_pad_dimensions; ++i) {
    const int64_t dim = output_shape.size() - i - 1;
    TT_ASSIGN_OR_RETURN(result,
                        pad_backward_axis(result, dim, output_shape[dim],
                                          padding[i * 2], padding[i * 2 + 1]));
  }
  return result;
}

absl::StatusOr<Dimensions> ValidateAndComputeReplicationPadOutputShape(
    const at::Tensor& self, const at::IntArrayRef padding,
    const int num_pad_dimensions) {
  TT_RET_CHECK(padding.size() == static_cast<size_t>(num_pad_dimensions * 2),
               error::kInvalidArgument)
      << "expected padding to have " << (num_pad_dimensions * 2) << " elements"
      << ", got " << padding.size() << " elements";

  const int64_t ndim = self.dim();
  const bool is_batch_mode = ndim == num_pad_dimensions + 2;
  bool valid_input = is_batch_mode || ndim == num_pad_dimensions + 1;
  if (valid_input) {
    for (int64_t d = is_batch_mode ? 1 : 0; d < ndim; ++d) {
      if (self.size(d) == 0) {
        valid_input = false;
        break;
      }
    }
  }
  TT_RET_CHECK(valid_input, error::kInvalidArgument)
      << "expected a " << (num_pad_dimensions + 1) << "D or "
      << (num_pad_dimensions + 2)
      << "D (batch mode) tensor with possibly 0 batch size and other non-zero "
         "dimensions for input, got shape "
      << ToString(self.sizes());

  Dimensions output_shape = CopyIntVector(self.sizes());
  for (int i = 0; i < num_pad_dimensions; ++i) {
    const int64_t dim = ndim - 1 - i;
    const int64_t input_size = self.size(dim);
    TT_ASSIGN_OR_RETURN(const int64_t pad_sum,
                        SafeAdd(padding[2 * i], padding[2 * i + 1]));
    TT_ASSIGN_OR_RETURN(const int64_t out_size, SafeAdd(input_size, pad_sum));
    TT_RET_CHECK(out_size >= 1, error::kInvalidArgument)
        << "expected calculated output size at dimension " << dim
        << " to be >= 1, got " << out_size;
    output_shape[dim] = out_size;
  }
  return output_shape;
}

absl::StatusOr<at::Tensor> DispatchReplicationPad(
    absl::AnyInvocable<absl::StatusOr<mlir::MlirOp>(
        mlir::MlirOp input, Dimensions padding, Dimensions output_shape,
        int num_pad_dimensions) const>
        shlo_builder_function,
    OpParamCacheKeys param_keys, const at::Tensor& input,
    const at::IntArrayRef padding, const Dimensions& expected_out_shape,
    const int num_pad_dimensions,
    std::optional<std::reference_wrapper<at::Tensor>> out) {
  TT_RETURN_IF_ERROR(GetBaseBuffer(input).status());
  if (out.has_value()) {
    TT_RETURN_IF_ERROR(GetBaseBuffer(out->get()).status());
    TT_RETURN_IF_ERROR(ValidateOutDtype(out->get(), input.scalar_type(),
                                        /*allow_out_dtype_cast=*/false));
  }

  if (absl::c_any_of(expected_out_shape,
                     [](const int64_t d) { return d == 0; })) {
    if (out.has_value()) {
      TT_RETURN_IF_ERROR(
          ResizeTensorIfShapeDiffers(out->get(), expected_out_shape));
      return out->get();
    }
    return MakeEmptyTensor(expected_out_shape, input.scalar_type(),
                           input.device());
  }

  TT_RET_CHECK(!IsBool(input), error::kInvalidArgument)
      << "not implemented for bool";

  Dimensions padding_vec = CopyIntVector(padding);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType element_type,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  auto op_builder = [padding_vec = std::move(padding_vec),
                     out_shape = expected_out_shape, num_pad_dimensions,
                     shlo_builder_function = std::move(shlo_builder_function)](
                        mlir::MlirOp op) -> absl::StatusOr<mlir::MlirOp> {
    return shlo_builder_function(op, padding_vec, out_shape,
                                 num_pad_dimensions);
  };

  if (out.has_value()) {
    TT_RETURN_IF_ERROR(
        DispatchOpOut<1>(std::move(op_builder), input, out->get(),
                         {.out_dtype = element_type,
                          .out_dims = expected_out_shape,
                          .op_param_cache_keys = std::move(param_keys)}));
    return out->get();
  }

  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef result_buf,
      DispatchOp<1>(std::move(op_builder), input,
                    {.out_dtype = element_type,
                     .out_dims = expected_out_shape,
                     .op_param_cache_keys = std::move(param_keys)}));
  return MakeTensor(std::move(result_buf));
}

absl::StatusOr<at::Tensor> ReplicationPadForwardHelper(
    OpParamCacheKeys param_keys, const at::Tensor& self,
    const at::IntArrayRef padding, const int num_pad_dimensions,
    std::optional<std::reference_wrapper<at::Tensor>> out) {
  TT_ASSIGN_OR_RETURN(const Dimensions expected_out_shape,
                      ValidateAndComputeReplicationPadOutputShape(
                          self, padding, num_pad_dimensions));
  return DispatchReplicationPad(BuildReplicationPadShlo, std::move(param_keys),
                                self, padding, expected_out_shape,
                                num_pad_dimensions, out);
}

absl::StatusOr<at::Tensor> ReplicationPadBackwardHelper(
    OpParamCacheKeys param_keys, const at::Tensor& grad_output,
    const at::Tensor& self, const at::IntArrayRef padding,
    const int num_pad_dimensions,
    std::optional<std::reference_wrapper<at::Tensor>> grad_input) {
  TT_RETURN_IF_ERROR(GetBaseBuffer(self).status());
  TT_ASSIGN_OR_RETURN(const Dimensions expected_grad_output_shape,
                      ValidateAndComputeReplicationPadOutputShape(
                          self, padding, num_pad_dimensions));
  TT_RET_CHECK(grad_output.sizes() == expected_grad_output_shape,
               error::kInvalidArgument)
      << "expected grad_output to have shape "
      << ToString(expected_grad_output_shape) << ", got "
      << ToString(grad_output.sizes());
  TT_RET_CHECK(grad_output.scalar_type() == self.scalar_type(),
               error::kInvalidArgument)
      << "expected grad_output to have dtype " << ToString(self.scalar_type())
      << ", got " << ToString(grad_output.scalar_type());
  return DispatchReplicationPad(
      BuildReplicationPadBackwardShlo, std::move(param_keys), grad_output,
      padding, CopyIntVector(self.sizes()), num_pad_dimensions, grad_input);
}

}  // namespace

at::Tensor& AtenReplicationPad1dOut(const at::Tensor& self,
                                    at::IntArrayRef padding, at::Tensor& out) {
  TT_KERNEL(OpName::kReplicationPad1dOut, param_keys, (self, padding, out), {
    TT_THROW_IF_ERROR(
        ReplicationPadForwardHelper(std::move(param_keys), self, padding,
                                    /*num_pad_dimensions=*/1, std::ref(out))
            .status());
    return out;
  });
}

at::Tensor& AtenReplicationPad2dOut(const at::Tensor& self,
                                    at::IntArrayRef padding, at::Tensor& out) {
  TT_KERNEL(OpName::kReplicationPad2dOut, param_keys, (self, padding, out), {
    TT_THROW_IF_ERROR(
        ReplicationPadForwardHelper(std::move(param_keys), self, padding,
                                    /*num_pad_dimensions=*/2, std::ref(out))
            .status());
    return out;
  });
}

at::Tensor& AtenReplicationPad3dOut(const at::Tensor& self,
                                    at::IntArrayRef padding, at::Tensor& out) {
  TT_KERNEL(OpName::kReplicationPad3dOut, param_keys, (self, padding, out), {
    TT_THROW_IF_ERROR(
        ReplicationPadForwardHelper(std::move(param_keys), self, padding,
                                    /*num_pad_dimensions=*/3, std::ref(out))
            .status());
    return out;
  });
}

at::Tensor& AtenReplicationPad1dBackwardGradInput(const at::Tensor& grad_output,
                                                  const at::Tensor& self,
                                                  at::IntArrayRef padding,
                                                  at::Tensor& grad_input) {
  TT_KERNEL(
      OpName::kReplicationPad1dBackwardGradInput, param_keys,
      (grad_output, self, padding, grad_input), {
        TT_THROW_IF_ERROR(ReplicationPadBackwardHelper(
                              std::move(param_keys), grad_output, self, padding,
                              /*num_pad_dimensions=*/1, std::ref(grad_input))
                              .status());
        return grad_input;
      });
}

at::Tensor& AtenReplicationPad2dBackwardGradInput(const at::Tensor& grad_output,
                                                  const at::Tensor& self,
                                                  at::IntArrayRef padding,
                                                  at::Tensor& grad_input) {
  TT_KERNEL(
      OpName::kReplicationPad2dBackwardGradInput, param_keys,
      (grad_output, self, padding, grad_input), {
        TT_THROW_IF_ERROR(ReplicationPadBackwardHelper(
                              std::move(param_keys), grad_output, self, padding,
                              /*num_pad_dimensions=*/2, std::ref(grad_input))
                              .status());
        return grad_input;
      });
}

at::Tensor& AtenReplicationPad3dBackwardGradInput(const at::Tensor& grad_output,
                                                  const at::Tensor& self,
                                                  at::IntArrayRef padding,
                                                  at::Tensor& grad_input) {
  TT_KERNEL(
      OpName::kReplicationPad3dBackwardGradInput, param_keys,
      (grad_output, self, padding, grad_input), {
        TT_THROW_IF_ERROR(ReplicationPadBackwardHelper(
                              std::move(param_keys), grad_output, self, padding,
                              /*num_pad_dimensions=*/3, std::ref(grad_input))
                              .status());
        return grad_input;
      });
}

at::Tensor AtenReplicationPad2dBackward(const at::Tensor& grad_output,
                                        const at::Tensor& self,
                                        at::IntArrayRef padding) {
  TT_KERNEL(OpName::kReplicationPad2dBackward, param_keys,
            (grad_output, self, padding), {
              TT_ASSIGN_OR_THROW(
                  at::Tensor grad_input,
                  ReplicationPadBackwardHelper(
                      std::move(param_keys), grad_output, self, padding,
                      /*num_pad_dimensions=*/2, std::nullopt));
              return grad_input;
            });
}

at::Tensor AtenReplicationPad3dBackward(const at::Tensor& grad_output,
                                        const at::Tensor& self,
                                        at::IntArrayRef padding) {
  TT_KERNEL(OpName::kReplicationPad3dBackward, param_keys,
            (grad_output, self, padding), {
              TT_ASSIGN_OR_THROW(
                  at::Tensor grad_input,
                  ReplicationPadBackwardHelper(
                      std::move(param_keys), grad_output, self, padding,
                      /*num_pad_dimensions=*/3, std::nullopt));
              return grad_input;
            });
}

}  // namespace torch_tpu
