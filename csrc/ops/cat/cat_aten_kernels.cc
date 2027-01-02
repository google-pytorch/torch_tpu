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

#include "csrc/ops/cat/cat_aten_kernels.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/IListRef.h"
#include "ATen/core/TensorBody.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/static_shape_check.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/cat/cat.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/resize/resize_aten_kernels.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

struct CatShapeInfo {
  int64_t wrapped_dim;
  Dimensions output_dims;
};

absl::StatusOr<CatShapeInfo> ValidateCatTensors(
    const at::ITensorListRef& tensors, const int64_t dim) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PyTorch catches this error first.
      !tensors.empty(), error::kInvalidArgument)
      << "expect a non-empty list of Tensors.";

  // Reject scalars.
  int i = 0;
  for (const at::Tensor& tensor : tensors) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PyTorch catches this error first.
        tensor.dim() > 0, error::kInvalidArgument)
        << "zero-dimensional tensor (at position " << i
        << ") cannot be concatenated";
    ++i;
  }

  // Find the tensor with the most dimensions.
  const at::Tensor* tensor_with_most_dims = &(*tensors.begin());
  for (const at::Tensor& tensor : tensors) {
    if (tensor.dim() > tensor_with_most_dims->dim()) {
      tensor_with_most_dims = &tensor;
    }
  }
  ABSL_CHECK_NE(tensor_with_most_dims, nullptr);  // CRASH_OK
  const int64_t max_num_dims = tensor_with_most_dims->dim();
  TT_ASSIGN_OR_RETURN(const int64_t wrapped_dim,
                      SafeWrapDim(dim, max_num_dims));

  Dimensions output_dims = CopyIntVector(tensor_with_most_dims->sizes());
  output_dims[wrapped_dim] = 0;

  for (const at::Tensor& tensor : tensors) {
    if (tensor.dim() == 1 && tensor.size(0) == 0) continue;
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PyTorch catches this error first.
        tensor.dim() == max_num_dims, error::kInvalidArgument)
        << "tensors must have same number of dimensions or be 1D with "
           "size (0,), got "
        << max_num_dims << " and " << tensor.dim();
    for (int i = 0; i < max_num_dims; ++i) {
      if (i == wrapped_dim) continue;
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PyTorch catches this error first.
          tensor.size(i) == tensor_with_most_dims->size(i),
          error::kInvalidArgument)
          << "tensor sizes must match except at dimension " << wrapped_dim
          << ", got " << tensor.size(i) << " and "
          << tensor_with_most_dims->size(i) << " at dimension " << i;
    }
    TT_ASSIGN_OR_RETURN(
        output_dims[wrapped_dim],
        SafeAdd(output_dims[wrapped_dim], tensor.size(wrapped_dim)));
  }

  return CatShapeInfo{wrapped_dim, std::move(output_dims)};
}

struct StackDispatchParams {
  int64_t wrapped_dim;
  mlir::ElementType output_dtype;
  Dimensions output_dims;
};

absl::StatusOr<StackDispatchParams> PrepareStackDispatch(
    at::TensorList tensors, const int64_t dim,
    const at::Tensor* out = nullptr) {
  TT_RET_CHECK(!tensors.empty(), error::kInvalidArgument)
      << "expected a non-empty TensorList, got an empty list";

  const at::Tensor& first_tensor = tensors[0];
  const int64_t output_rank = first_tensor.dim() + 1;
  TT_ASSIGN_OR_RETURN(const int64_t wrapped_dim, SafeWrapDim(dim, output_rank));

  for (size_t i = 1; i < tensors.size(); ++i) {
    TT_RET_CHECK(tensors[i].sizes() == first_tensor.sizes(),
                 error::kInvalidArgument)
        << "expected each tensor to be equal size, got "
        << ToString(first_tensor.sizes()) << " at entry 0 and "
        << ToString(tensors[i].sizes()) << " at entry " << i;
  }

  Dimensions output_dims = CopyIntVector(first_tensor.sizes());
  output_dims.insert(output_dims.begin() + wrapped_dim,
                     static_cast<int64_t>(tensors.size()));

  at::ScalarType target_dtype = first_tensor.scalar_type();
  for (const at::Tensor& tensor : tensors) {
    target_dtype = c10::promoteTypes(target_dtype, tensor.scalar_type());
  }
  if (out != nullptr) {
    TT_RETURN_IF_ERROR(ValidateOutDtype(*out, target_dtype));
    target_dtype = out->scalar_type();
  }
  TT_ASSIGN_OR_RETURN(const auto output_dtype,
                      ConvertTo<mlir::ElementType>(target_dtype));

  return StackDispatchParams{
      .wrapped_dim = wrapped_dim,
      .output_dtype = output_dtype,
      .output_dims = std::move(output_dims),
  };
}

auto MakeStackOpBuilder(const int64_t wrapped_dim) {
  return [wrapped_dim](absl::Span<mlir::MlirOp> inputs,
                       mlir::MlirBuilder& builder) {
    return BuildStackShlo(inputs, wrapped_dim);
  };
}

absl::StatusOr<at::ScalarType> ResolveCatTargetDtype(
    const at::ITensorListRef& tensors, const at::ScalarType out_scalar_type) {
  const at::Tensor& first_tensor = *tensors.begin();
  at::ScalarType target_dtype = first_tensor.scalar_type();
  for (const at::Tensor& tensor : tensors) {
    if (tensor.scalar_type() != target_dtype &&
        (IsShellDtype(target_dtype) || IsShellDtype(tensor.scalar_type()))) {
      return TT_ERROR(error::kPythonNotImplementedError)
             << "promoting " << ToString(target_dtype) << " and "
             << ToString(tensor.scalar_type()) << " is not supported";
    }
    target_dtype = c10::promoteTypes(target_dtype, tensor.scalar_type());
  }
  TT_RET_CHECK(at::canCast(target_dtype, out_scalar_type),
               error::kInvalidArgument)
      << "expected the input to be castable to the desired dtype "
      << ToString(out_scalar_type) << ", got " << ToString(target_dtype);
  TT_RET_CHECK(
      out_scalar_type == target_dtype ||
          (!IsShellDtype(target_dtype) && !IsShellDtype(out_scalar_type)),
      error::kPythonNotImplementedError)
      << "casting from " << ToString(target_dtype) << " to "
      << ToString(out_scalar_type) << " is not supported";
  return out_scalar_type;
}

struct CatDispatchPlan {
  int64_t wrapped_dim;
  mlir::ElementType output_dtype;
  int64_t packing_factor;
  Dimensions output_dims;
  Dimensions device_output_dims;
  mlir::ElementType dispatch_out_dtype;
  Dimensions dispatch_out_dims;
  bool is_zero_sized = false;
  bool use_packed_byte_cat = false;
  bool use_packed_byte_output = false;
  bool unpack_packed_byte_result = false;
};

// Returns true if `tensor`'s resolved TPU layout unpacks its trailing
// dimension by `packing_factor` (the canonical layout for contiguous packed
// sub-byte tensors, where inputs can be concatenated directly without
// bitcasting).
bool HasTrailingPackedDim(const at::Tensor& tensor,
                          const int64_t packing_factor) {
  if (tensor.dim() <= 0) {
    return false;
  }
  const absl::StatusOr<TpuLayout> layout = ResolveTpuLayout(tensor);
  if (!layout.ok() ||
      layout->sizes.size() != static_cast<size_t>(tensor.dim())) {
    return false;
  }
  const int64_t last_dim = tensor.dim() - 1;
  for (int64_t d = 0; d < last_dim; ++d) {
    if (layout->sizes[d] != tensor.size(d)) {
      return false;
    }
  }
  const absl::StatusOr<int64_t> expected_last_dim =
      SafeMultiply(tensor.size(last_dim), packing_factor);
  return expected_last_dim.ok() &&
         layout->sizes[last_dim] == *expected_last_dim;
}

bool ShouldUsePackedByteCat(const at::ITensorListRef& tensors,
                            const int64_t packing_factor,
                            const bool use_packed_byte_output) {
  if (use_packed_byte_output) {
    return true;
  }
  if (packing_factor <= 1) {
    return false;
  }
  for (const at::Tensor& tensor : tensors) {
    if (tensor.dim() == 1 && tensor.size(0) == 0) continue;
    if (!HasTrailingPackedDim(tensor, packing_factor)) {
      return true;
    }
  }
  return false;
}

absl::StatusOr<CatDispatchPlan> PlanCatDispatch(
    const at::ITensorListRef& tensors, const int64_t dim,
    const at::Tensor& out) {
  TT_ASSIGN_OR_RETURN(CatShapeInfo shape_info,
                      ValidateCatTensors(tensors, dim));
  TT_ASSIGN_OR_RETURN(const at::ScalarType target_dtype,
                      ResolveCatTargetDtype(tensors, out.scalar_type()));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType output_dtype,
                      ConvertTo<mlir::ElementType>(target_dtype));

  Dimensions device_output_dims = shape_info.output_dims;
  const int64_t packing_factor = TorchPackingFactor(output_dtype);
  if (packing_factor > 1) {
    TT_ASSIGN_OR_RETURN(
        device_output_dims.back(),
        SafeMultiply(device_output_dims.back(), packing_factor));
  }

  // If `out` already matches `output_dims`, `ResizeTensorIfShapeDiffers` leaves
  // its strides intact. When its packed dimension is not trailing (e.g. a
  // transposed or strided view), keep the result as packed uint8 bytes and
  // assign via `out.view(at::kByte)`.
  const bool use_packed_byte_output =
      packing_factor > 1 && out.sizes() == shape_info.output_dims &&
      !HasTrailingPackedDim(out, packing_factor);
  const bool is_zero_sized =
      std::any_of(shape_info.output_dims.begin(), shape_info.output_dims.end(),
                  [](int64_t size) { return size == 0; });
  const bool use_packed_byte_cat =
      is_zero_sized ? use_packed_byte_output
                    : ShouldUsePackedByteCat(tensors, packing_factor,
                                             use_packed_byte_output);
  const mlir::ElementType dispatch_out_dtype =
      use_packed_byte_output ? mlir::ElementType::UI8 : output_dtype;
  Dimensions dispatch_out_dims =
      use_packed_byte_output ? shape_info.output_dims : device_output_dims;

  return CatDispatchPlan{
      .wrapped_dim = shape_info.wrapped_dim,
      .output_dtype = output_dtype,
      .packing_factor = packing_factor,
      .output_dims = std::move(shape_info.output_dims),
      .device_output_dims = std::move(device_output_dims),
      .dispatch_out_dtype = dispatch_out_dtype,
      .dispatch_out_dims = std::move(dispatch_out_dims),
      .is_zero_sized = is_zero_sized,
      .use_packed_byte_cat = use_packed_byte_cat,
      .use_packed_byte_output = use_packed_byte_output,
      .unpack_packed_byte_result =
          use_packed_byte_cat && !use_packed_byte_output,
  };
}

absl::StatusOr<mlir::MlirOp> BuildUnpackedCatShlo(
    absl::Span<mlir::MlirOp> inputs, const int64_t wrapped_dim,
    const mlir::ElementType output_dtype, const int64_t packing_factor,
    const Dimensions& device_output_dims) {
  TT_ASSIGN_OR_RETURN(mlir::MlirOp result, BuildCatShlo(inputs, wrapped_dim));
  const mlir::RankedTensorType result_type = GetTensorTypeOrDie(result);
  TT_RETURN_IF_ERROR(ValidateStaticShape(result_type, "cat output"));
  Dimensions unpacked_shape = CopyIntVector(result_type.getShape());
  unpacked_shape.push_back(packing_factor);
  const mlir::Type element_type =
      mlir::getElementType(result.getContext(), output_dtype);
  result = mlir::stablehlo::BitcastConvert(
      mlir::RankedTensorType::get(unpacked_shape, element_type), result);
  return mlir::stablehlo::Reshape(result, device_output_dims);
}

absl::Status AssignZeroSizeCatOutput(const CatDispatchPlan& plan,
                                     at::Tensor& out) {
  // If the concatenation is exclusively 0-element tensors, then the result is
  // also a 0-element tensor, and we can skip stablehlo::ConcatenateOp().
  TT_ASSIGN_OR_RETURN(DeviceBufferRef result_buf,
                      CreateZeroSizeDeviceBufferRef(plan.dispatch_out_dims,
                                                    plan.dispatch_out_dtype));
  TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(out, plan.output_dims));
  if (plan.use_packed_byte_output) {
    return AssignBufferToAtTensor(std::move(result_buf), out.view(at::kByte),
                                  /*enable_autodonation=*/false,
                                  /*bump_version=*/false);
  }
  return AssignBufferToAtTensor(std::move(result_buf), out);
}

std::vector<at::Tensor> BuildCatInputs(const at::ITensorListRef& tensors,
                                       const CatDispatchPlan& plan) {
  std::vector<at::Tensor> cat_inputs;
  cat_inputs.reserve(tensors.size());
  for (const at::Tensor& tensor : tensors) {
    // Skip 1D tensors with size (0,). They don't contribute to the output.
    // They will cause mlir::stablehlo::ConcatenateOp() to crash.
    if (tensor.dim() == 1 && tensor.size(0) == 0) continue;
    cat_inputs.push_back(plan.use_packed_byte_cat ? tensor.view(at::kByte)
                                                  : tensor);
  }
  return cat_inputs;
}

absl::Status CatOutImpl(const at::ITensorListRef& tensors, const int64_t dim,
                        OpParamCacheKeys param_keys, at::Tensor& out) {
  ABSL_VLOG(1) << "====== [C++ KERNEL AtenCat] ======";
  TT_ASSIGN_OR_RETURN(CatDispatchPlan plan, PlanCatDispatch(tensors, dim, out));
  if (plan.is_zero_sized) {
    return AssignZeroSizeCatOutput(plan, out);
  }

  std::vector<at::Tensor> cat_inputs = BuildCatInputs(tensors, plan);

  ABSL_VLOG(1) << "[AtenCat] Inferred output shape: ["
               << absl::StrJoin(plan.output_dims, ",") << "]";

  if (plan.unpack_packed_byte_result) {
    TT_RETURN_IF_ERROR(param_keys.SetParam("unpack_packed_byte_result", true));
  }
  if (plan.use_packed_byte_output) {
    TT_RETURN_IF_ERROR(param_keys.SetParam("use_packed_byte_output", true));
  }

  auto cat_op_builder =
      [wrapped_dim = plan.wrapped_dim,
       use_packed_byte_output = plan.use_packed_byte_output,
       unpack_packed_byte_result = plan.unpack_packed_byte_result,
       output_dtype = plan.output_dtype, packing_factor = plan.packing_factor,
       device_output_dims = plan.device_output_dims](
          absl::Span<mlir::MlirOp> inputs,
          mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
    if (unpack_packed_byte_result) {
      return BuildUnpackedCatShlo(inputs, wrapped_dim, output_dtype,
                                  packing_factor, device_output_dims);
    }
    TT_ASSIGN_OR_RETURN(mlir::MlirOp result, BuildCatShlo(inputs, wrapped_dim));
    if (use_packed_byte_output) {
      TT_RETURN_IF_ERROR(
          ValidateStaticShape(GetTensorTypeOrDie(result), "cat output"));
    }
    return result;
  };

  if (!plan.use_packed_byte_output) {
    const std::optional<mlir::ElementType> computation_dtype =
        plan.use_packed_byte_cat
            ? std::nullopt
            : std::optional<mlir::ElementType>(plan.output_dtype);
    return DispatchOpOut<kDynamicSize>(
        std::move(cat_op_builder), cat_inputs, out,
        {.out_dtype = plan.dispatch_out_dtype,
         .out_dims = plan.dispatch_out_dims,
         .computation_dtype = computation_dtype,
         .op_param_cache_keys = std::move(param_keys)});
  }

  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef result_buf,
      DispatchOp<kDynamicSize>(std::move(cat_op_builder), cat_inputs,
                               {.out_dtype = plan.dispatch_out_dtype,
                                .out_dims = plan.dispatch_out_dims,
                                .op_param_cache_keys = std::move(param_keys)}));
  TT_RETURN_IF_ERROR(AssignBufferToAtTensor(
      std::move(result_buf), out.view(at::kByte),
      /*enable_autodonation=*/false, /*bump_version=*/false));
  out.unsafeGetTensorImpl()->bump_version();
  return absl::OkStatus();
}

}  // namespace

at::Tensor& AtenCatOut(const at::ITensorListRef& tensors, int64_t dim,
                       at::Tensor& out) {
  TT_KERNEL(OpName::kCatOut, param_keys, (tensors, dim, out), {
    TT_THROW_IF_ERROR(CatOutImpl(tensors, dim, std::move(param_keys), out));
    ABSL_VLOG(1) << "[C++ KERNEL tpu_aten_cat_out] out(final): "
                 << ToString(out, "out");
    return out;
  });
}

at::Tensor AtenStack(at::TensorList tensors, int64_t dim) {
  TT_KERNEL(OpName::kStack, param_keys, (tensors, dim), {
    TT_ASSIGN_OR_THROW(StackDispatchParams params,
                       PrepareStackDispatch(tensors, dim));
    TT_ASSIGN_OR_THROW(auto result_buf,
                       DispatchOp<kDynamicSize>(
                           MakeStackOpBuilder(params.wrapped_dim),
                           tensors.vec(),  // VEC_OK
                           {.out_dtype = params.output_dtype,
                            .out_dims = params.output_dims,
                            .computation_dtype = params.output_dtype,
                            .op_param_cache_keys = std::move(param_keys)}));
    return MakeTensor(std::move(result_buf));
  });
}

at::Tensor& AtenStackOut(at::TensorList tensors, int64_t dim, at::Tensor& out) {
  TT_KERNEL(OpName::kStackOut, param_keys, (tensors, dim, out), {
    TT_ASSIGN_OR_THROW(StackDispatchParams params,
                       PrepareStackDispatch(tensors, dim, &out));
    TT_THROW_IF_ERROR(DispatchOpOut<kDynamicSize>(
        MakeStackOpBuilder(params.wrapped_dim),
        tensors.vec(),  // VEC_OK
        out,
        {.out_dtype = params.output_dtype,
         .out_dims = params.output_dims,
         .computation_dtype = params.output_dtype,
         .op_param_cache_keys = std::move(param_keys)}));
    return out;
  });
}

}  // namespace torch_tpu
