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

#include "csrc/ops/foreach_aten_kernels.h"

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/ops/result_type.h"
#include "absl/base/attributes.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/core/DefaultDtype.h"
#include "c10/core/Scalar.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/op_name_stack.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/binary.h"
#include "csrc/ops/binary_aten_kernels.h"
#include "csrc/ops/clamp/clamp_aten_kernels.h"
#include "csrc/ops/copy_from/copy_common.h"
#include "csrc/ops/copy_from/copy_from_aten_kernels.h"
#include "csrc/ops/linalg/vector_norm/pnorm.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/min_max/min_max_aten_kernels.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/reductions/reductions.h"
#include "csrc/ops/round/round.h"
#include "csrc/ops/sigmoid/sigmoid_aten_kernels.h"
#include "csrc/ops/to_copy/to_copy_aten_kernels.h"
#include "csrc/ops/unary.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"
#include "torch/headeronly/util/BFloat16.h"
#include "torch/headeronly/util/Half.h"
#include "torch/headeronly/util/complex.h"

namespace torch_tpu {

namespace {

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildForeachShlo(
    absl::Span<const mlir::MlirOp> self, absl::Span<const mlir::MlirOp> other,
    absl::Span<const mlir::ElementType> out_dtypes,
    absl::AnyInvocable<mlir::MlirOp(mlir::MlirOp&, mlir::MlirOp&)>
        tensor_transform,
    mlir::MlirBuilder& builder) {
  mlir::SmallVector<mlir::MlirOp> results;
  results.reserve(self.size());
  for (int i = 0; i < self.size(); ++i) {
    mlir::MlirOp current_self = self[i];
    mlir::MlirOp current_other = other[i];

    TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                        InferComputationDtype(out_dtypes[i]));

    TT_ASSIGN_OR_RETURN(current_self,
                        CastIfNeeded(current_self, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_other,
                        CastIfNeeded(current_other, compute_dtype));

    std::array<mlir::MlirOp, 2> broadcasted_ops;
    TT_ASSIGN_OR_RETURN(broadcasted_ops,
                        ApplyBroadcastIfNeeded(current_self, current_other));
    current_self = broadcasted_ops[0];
    current_other = broadcasted_ops[1];

    mlir::MlirOp result = tensor_transform(current_self, current_other);
    TT_ASSIGN_OR_RETURN(result, CastIfNeeded(result, out_dtypes[i]));
    results.push_back(result);
  }
  return results;
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildForeachAddShlo(
    absl::Span<const mlir::MlirOp> self, absl::Span<const mlir::MlirOp> other,
    std::optional<absl::Span<const mlir::MlirOp>> alpha, bool use_sub,
    absl::Span<const mlir::ElementType> out_dtypes,
    mlir::MlirBuilder& builder) {
  mlir::SmallVector<mlir::MlirOp> results;
  results.reserve(self.size());
  for (int i = 0; i < self.size(); ++i) {
    mlir::MlirOp current_self = self[i];
    mlir::MlirOp current_other = other[i];

    TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                        InferComputationDtype(out_dtypes[i]));

    TT_ASSIGN_OR_RETURN(current_self,
                        CastIfNeeded(current_self, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_other,
                        CastIfNeeded(current_other, compute_dtype));

    mlir::MlirOp scaled_other;
    if (alpha.has_value()) {
      mlir::MlirOp current_alpha = (*alpha)[i];
      TT_ASSIGN_OR_RETURN(current_alpha,
                          CastIfNeeded(current_alpha, compute_dtype));
      TT_ASSIGN_OR_RETURN(scaled_other,
                          BuildMulShlo(current_other, current_alpha));
    } else {
      scaled_other = current_other;
    }

    mlir::MlirOp result;
    if (use_sub) {
      TT_ASSIGN_OR_RETURN(result, BuildSubShlo(current_self, scaled_other));
    } else {
      TT_ASSIGN_OR_RETURN(result, BuildAddShlo(current_self, scaled_other));
    }
    TT_ASSIGN_OR_RETURN(result, CastIfNeeded(result, out_dtypes[i]));
    results.push_back(result);
  }
  return results;
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildForeachAddcdivShlo(
    absl::Span<const mlir::MlirOp> self, absl::Span<const mlir::MlirOp> tensor1,
    absl::Span<const mlir::MlirOp> tensor2,
    absl::Span<const mlir::MlirOp> value,
    absl::Span<const mlir::ElementType> out_dtypes,
    mlir::MlirBuilder& builder) {
  mlir::SmallVector<mlir::MlirOp> results;
  results.reserve(self.size());
  for (auto i = 0; i < self.size(); ++i) {
    mlir::MlirOp current_self = self[i];
    mlir::MlirOp current_tensor1 = tensor1[i];
    mlir::MlirOp current_tensor2 = tensor2[i];
    mlir::MlirOp current_value = value[i];

    TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                        InferComputationDtype(out_dtypes[i]));

    TT_ASSIGN_OR_RETURN(current_self,
                        CastIfNeeded(current_self, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_tensor1,
                        CastIfNeeded(current_tensor1, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_tensor2,
                        CastIfNeeded(current_tensor2, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_value,
                        CastIfNeeded(current_value, compute_dtype));

    TT_ASSIGN_OR_RETURN(mlir::MlirOp div,
                        BuildDivShlo(current_tensor1, current_tensor2));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp value_div,
                        BuildMulShlo(current_value, div));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp result,
                        BuildAddShlo(current_self, value_div));
    TT_ASSIGN_OR_RETURN(result, CastIfNeeded(result, out_dtypes[i]));
    results.push_back(result);
  }
  return results;
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildForeachAddcmulShlo(
    absl::Span<const mlir::MlirOp> self, absl::Span<const mlir::MlirOp> tensor1,
    absl::Span<const mlir::MlirOp> tensor2,
    absl::Span<const mlir::MlirOp> value,
    absl::Span<const mlir::ElementType> out_dtypes,
    mlir::MlirBuilder& builder) {
  mlir::SmallVector<mlir::MlirOp> results;
  results.reserve(self.size());
  for (auto i = 0; i < self.size(); ++i) {
    mlir::MlirOp current_self = self[i];
    mlir::MlirOp current_tensor1 = tensor1[i];
    mlir::MlirOp current_tensor2 = tensor2[i];
    mlir::MlirOp current_value = value[i];

    TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                        InferComputationDtype(out_dtypes[i]));

    TT_ASSIGN_OR_RETURN(current_self,
                        CastIfNeeded(current_self, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_tensor1,
                        CastIfNeeded(current_tensor1, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_tensor2,
                        CastIfNeeded(current_tensor2, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_value,
                        CastIfNeeded(current_value, compute_dtype));

    TT_ASSIGN_OR_RETURN(mlir::MlirOp product,
                        BuildMulShlo(current_tensor1, current_tensor2));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp value_product,
                        BuildMulShlo(current_value, product));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp result,
                        BuildAddShlo(current_self, value_product));
    TT_ASSIGN_OR_RETURN(result, CastIfNeeded(result, out_dtypes[i]));
    results.push_back(result);
  }
  return results;
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildForeachLerpShlo(
    absl::Span<const mlir::MlirOp> self, absl::Span<const mlir::MlirOp> other,
    absl::Span<const mlir::MlirOp> weight,
    absl::Span<const mlir::ElementType> out_dtypes,
    mlir::MlirBuilder& builder) {
  mlir::SmallVector<mlir::MlirOp> results;
  results.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    mlir::MlirOp current_self = self[i];
    mlir::MlirOp current_other = other[i];
    mlir::MlirOp current_weight = weight[i];

    TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                        InferComputationDtype(out_dtypes[i]));

    TT_ASSIGN_OR_RETURN(current_self,
                        CastIfNeeded(current_self, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_other,
                        CastIfNeeded(current_other, compute_dtype));
    TT_ASSIGN_OR_RETURN(current_weight,
                        CastIfNeeded(current_weight, compute_dtype));

    // Match PyTorch's two-branch lerp formula (ATen/native/Lerp.h):
    //   is_weight_small ? start + weight * (end - start)
    //                   : end - (end - start) * (1 - weight)
    // where is_weight_small is |weight| < 0.5 (real) or
    // re(weight)^2 + im(weight)^2 < 0.25 (complex).
    mlir::MlirOp is_weight_small;
    mlir::MlirOp one;
    if (IsComplex(compute_dtype)) {
      mlir::MlirOp real_weight = mlir::stablehlo::Real(current_weight);
      mlir::MlirOp imag_weight = mlir::stablehlo::Imag(current_weight);
      mlir::MlirOp real_sq = mlir::stablehlo::Mul(real_weight, real_weight);
      mlir::MlirOp imag_sq = mlir::stablehlo::Mul(imag_weight, imag_weight);
      mlir::MlirOp norm_sq = mlir::stablehlo::Add(real_sq, imag_sq);
      mlir::MlirOp quarter = MakeConstantLike(norm_sq, 0.25);
      is_weight_small = mlir::stablehlo::Compare(
          norm_sq, quarter, mlir::stablehlo::ComparisonDirection::LT);
      mlir::MlirOp real_one = MakeConstantLike(real_weight, 1.0);
      mlir::MlirOp real_zero = MakeConstantLike(real_weight, 0.0);
      one = mlir::stablehlo::Complex(real_one, real_zero);
    } else {
      mlir::MlirOp abs_weight = mlir::stablehlo::Abs(current_weight);
      mlir::MlirOp half = MakeConstantLike(abs_weight, 0.5);
      is_weight_small = mlir::stablehlo::Compare(
          abs_weight, half, mlir::stablehlo::ComparisonDirection::LT);
      one = MakeConstantLike(current_weight, 1.0);
    }

    TT_ASSIGN_OR_RETURN(mlir::MlirOp diff,
                        BuildSubShlo(current_other, current_self));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp weighted_diff,
                        BuildMulShlo(current_weight, diff));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp small_weight_result,
                        BuildAddShlo(current_self, weighted_diff));

    TT_ASSIGN_OR_RETURN(mlir::MlirOp one_minus_weight,
                        BuildSubShlo(one, current_weight));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp complement_diff,
                        BuildMulShlo(diff, one_minus_weight));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp large_weight_result,
                        BuildSubShlo(current_other, complement_diff));

    std::array<mlir::MlirOp, 3> broadcasted_ops;
    TT_ASSIGN_OR_RETURN(
        broadcasted_ops,
        ApplyBroadcastIfNeeded(is_weight_small, small_weight_result,
                               large_weight_result));
    mlir::MlirOp result = mlir::stablehlo::Select(
        broadcasted_ops[0], broadcasted_ops[1], broadcasted_ops[2]);
    TT_ASSIGN_OR_RETURN(result, CastIfNeeded(result, out_dtypes[i]));
    results.push_back(result);
  }
  return results;
}

using DtypeVec = std::vector<mlir::ElementType>;
using DtypeSpan = absl::Span<const mlir::ElementType>;

std::vector<at::Tensor> ForeachConvertToTensor(
    std::vector<DeviceBufferRef> result_buffers, DtypeSpan out_dtypes) {
  std::vector<at::Tensor> result;
  result.reserve(result_buffers.size());
  for (auto i = 0; i < result_buffers.size(); ++i) {
    at::Tensor tensor = MakeTensor(std::move(result_buffers[i]));
    at::ScalarType target_dtype = ConvertTo<at::ScalarType>(out_dtypes[i]);
    if (tensor.scalar_type() != target_dtype) {
      tensor = AtenToCopy(tensor, target_dtype, /*layout=*/std::nullopt,
                          /*device=*/std::nullopt, /*pin_memory=*/std::nullopt,
                          /*non_blocking=*/false,
                          /*memory_format=*/std::nullopt);
    }
    result.push_back(std::move(tensor));
  }
  return result;
}

absl::Status ForeachAssignToTensor(std::vector<DeviceBufferRef> result_buffers,
                                   at::TensorList self, DtypeSpan out_dtypes) {
  for (auto i = 0; i < result_buffers.size(); ++i) {
    at::Tensor tensor = MakeTensor(std::move(result_buffers[i]));
    at::ScalarType target_dtype = ConvertTo<at::ScalarType>(out_dtypes[i]);
    if (tensor.scalar_type() != target_dtype) {
      tensor = AtenToCopy(tensor, target_dtype, /*layout=*/std::nullopt,
                          /*device=*/std::nullopt, /*pin_memory=*/std::nullopt,
                          /*non_blocking=*/false,
                          /*memory_format=*/std::nullopt);
    }
    at::Tensor& self_tensor = const_cast<at::Tensor&>(self[i]);
    AtenCopy_(self_tensor, tensor, /*non_blocking=*/false);
  }
  return absl::OkStatus();
}

absl::Status ForeachAssignToTensor(std::vector<DeviceBufferRef> result_buffers,
                                   at::TensorList self) {
  for (int i = 0; i < result_buffers.size(); ++i) {
    TT_RETURN_IF_ERROR(
        AssignBufferToAtTensor(std::move(result_buffers[i]), self[i]));
  }
  return absl::OkStatus();
}

std::vector<absl::Span<const int64_t>> GetDimsList(at::TensorList tensor_list) {
  std::vector<absl::Span<const int64_t>> dims_list;
  dims_list.reserve(tensor_list.size());
  for (int i = 0; i < tensor_list.size(); ++i) {
    dims_list.push_back(tensor_list[i].sizes());
  }
  return dims_list;
}

// Returns non-owning spans pointing into each element of `dims_list`.
[[nodiscard]] std::vector<absl::Span<const int64_t>> GetDimsList(
    const std::vector<Dimensions>& dims_list ABSL_ATTRIBUTE_LIFETIME_BOUND) {
  std::vector<absl::Span<const int64_t>> spans;
  spans.reserve(dims_list.size());
  for (const Dimensions& dims : dims_list) {
    spans.push_back(dims);
  }
  return spans;
}

// Returns true if the active TT_KERNEL() op name represents an in-place op.
// In PyTorch/TorchTPU ATen op naming, in-place foreach ops end with '_' (e.g.
// "_foreach_abs_") or contain "_." before an overload (e.g.
// "_foreach_add_.List").
bool IsCurrentOpInPlace() {
  const std::optional<OpName> maybe_op = internal::OpNameStack::MaybeTop();
  if (!maybe_op.has_value()) return false;
  std::string_view name = ToBaseName(*maybe_op);
  return name.ends_with('_') || absl::StrContains(name, "_.");
}

// Infers element-wise broadcasted output dimensions across `self[i]` and each
// corresponding tensor in `others`. For in-place foreach ops, validates that
// the broadcasted shape equals `self[i].sizes()`.
absl::StatusOr<std::vector<Dimensions>> InferForeachBroadcastDims(
    at::TensorList self, absl::Span<const at::TensorList> others) {
  std::vector<Dimensions> dims_list;
  dims_list.reserve(self.size());
  const bool is_inplace = IsCurrentOpInPlace();
  for (size_t i = 0; i < self.size(); ++i) {
    Dimensions broadcast_dims = CopyIntVector(self[i].sizes());
    for (const at::TensorList other : others) {
      TT_ASSIGN_OR_RETURN(broadcast_dims,
                          InferSize(broadcast_dims, other[i].sizes()));
    }
    if (is_inplace) {
      TT_RET_CHECK(absl::MakeConstSpan(self[i].sizes()) == broadcast_dims,
                   error::kInvalidArgument)
          << "output with shape " << ToString(self[i].sizes())
          << " doesn't match the broadcast shape " << ToString(broadcast_dims);
    }
    dims_list.push_back(std::move(broadcast_dims));
  }
  return dims_list;
}

bool CanDispatchInPlace(at::TensorList self, DtypeSpan out_dtypes) {
  if (self.size() != out_dtypes.size()) {
    return false;
  }
  for (size_t i = 0; i < self.size(); ++i) {
    const auto self_dtype = ConvertTo<mlir::ElementType>(self[i].scalar_type());
    if (!self_dtype.ok() || *self_dtype != out_dtypes[i]) {
      return false;
    }
  }
  return true;
}

// Dispatches a foreach op. When executed in-place and output dtypes match the
// input tensors, delegates to DispatchOpOut which automatically manages
// in-place buffer donation and output tensor assignment. For out-of-place
// execution or when dtypes promote across operands, dispatches via DispatchOp
// and returns the resulting device buffers for subsequent copy/cast.
absl::StatusOr<std::vector<DeviceBufferRef>> DispatchForeach(
    at::TensorList self,
    NAryMlirOpBuilder<kDynamicSize, kDynamicSize> op_builder,
    std::vector<at::Tensor> inputs, DispatchOpOptions<kDynamicSize> options) {
  // PyTorch's dispatcher permits 0D CPU scalar tensors in secondary operands
  // (e.g. `lr=torch.tensor(0.001)` in Adagrad `_foreach_mul(List)` and Muon
  // `_foreach_mul_(Tensor)`). Promote them to 0D TPU tensors before dispatch,
  // matching `MoveCpuScalarsToTpu` in `binary_aten_kernels.cc`.
  for (size_t i = self.size(); i < inputs.size(); ++i) {
    if (IsCpuDevice(inputs[i]) && inputs[i].dim() == 0) {
      TT_ASSIGN_OR_RETURN(
          inputs[i],
          PromoteScalar(inputs[i].item()).GetTensor(inputs[i].scalar_type()));
    }
  }
  if (IsCurrentOpInPlace() && CanDispatchInPlace(self, options.out_dtypes)) {
    std::vector<at::Tensor> outputs(self.begin(), self.end());
    TT_RETURN_IF_ERROR((DispatchOpOut<kDynamicSize, kDynamicSize>(
        std::move(op_builder), inputs, outputs, std::move(options))));
    return std::vector<DeviceBufferRef>{};
  }

  return DispatchOp<kDynamicSize, kDynamicSize>(std::move(op_builder), inputs,
                                                std::move(options));
}

absl::StatusOr<DtypeVec> GetOutputDtypes(at::TensorList self,
                                         bool cast_integral_to_float = false,
                                         bool cast_complex_to_float = false) {
  const at::ScalarType default_dtype = c10::get_default_dtype_as_scalartype();
  DtypeVec out_dtypes_vec;
  out_dtypes_vec.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    c10::ScalarType tensor_type;
    if (cast_integral_to_float && IsIntegral(self[i])) {
      tensor_type = default_dtype;
    } else if (cast_complex_to_float && IsComplex(self[i])) {
      tensor_type = at::toRealValueType(self[i].scalar_type());
    } else {
      tensor_type = self[i].scalar_type();
    }
    TT_ASSIGN_OR_RETURN(auto output_element_type,
                        ConvertTo<mlir::ElementType>(tensor_type));
    out_dtypes_vec.push_back(output_element_type);
  }
  return out_dtypes_vec;
}

absl::StatusOr<DtypeVec> GetOutputDtypes(at::TensorList self,
                                         at::TensorList other,
                                         bool is_div = false) {
  const at::ScalarType default_aten_type =
      c10::get_default_dtype_as_scalartype();
  DtypeVec out_dtypes_vec;
  out_dtypes_vec.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    at::ScalarType output_scalar_type;
    if (is_div &&
        c10::isIntegralType(self[i].scalar_type(), /*includeBool=*/true) &&
        c10::isIntegralType(other[i].scalar_type(), /*includeBool=*/true)) {
      output_scalar_type = default_aten_type;
    } else {
      output_scalar_type = at::result_type(self[i], other[i]);
    }
    TT_ASSIGN_OR_RETURN(const auto output_element_type,
                        ConvertTo<mlir::ElementType>(output_scalar_type));
    out_dtypes_vec.push_back(output_element_type);
  }
  return out_dtypes_vec;
}

absl::StatusOr<DtypeVec> GetOutputDtypes(at::TensorList self,
                                         const at::Scalar& scalar,
                                         bool is_div = false) {
  const at::ScalarType default_aten_type =
      c10::get_default_dtype_as_scalartype();
  DtypeVec out_dtypes_vec;
  out_dtypes_vec.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    at::ScalarType output_scalar_type;
    if (is_div &&
        c10::isIntegralType(self[i].scalar_type(), /*includeBool=*/true) &&
        c10::isIntegralType(scalar.type(), /*includeBool=*/true)) {
      output_scalar_type = default_aten_type;
    } else {
      output_scalar_type = at::result_type(self[i], scalar);
    }
    TT_ASSIGN_OR_RETURN(const auto output_element_type,
                        ConvertTo<mlir::ElementType>(output_scalar_type));
    out_dtypes_vec.push_back(output_element_type);
  }
  return out_dtypes_vec;
}

absl::StatusOr<DtypeVec> GetOutputDtypes(at::TensorList self,
                                         at::ArrayRef<at::Scalar> scalars,
                                         bool is_div = false) {
  const at::ScalarType default_aten_type =
      c10::get_default_dtype_as_scalartype();
  DtypeVec out_dtypes_vec;
  out_dtypes_vec.reserve(self.size());
  for (size_t i = 0; i < self.size(); ++i) {
    at::ScalarType output_scalar_type;
    if (is_div &&
        c10::isIntegralType(self[i].scalar_type(), /*includeBool=*/true) &&
        c10::isIntegralType(scalars[i].type(), /*includeBool=*/true)) {
      output_scalar_type = default_aten_type;
    } else {
      output_scalar_type = at::result_type(self[i], scalars[i]);
    }
    TT_ASSIGN_OR_RETURN(const auto output_element_type,
                        ConvertTo<mlir::ElementType>(output_scalar_type));
    out_dtypes_vec.push_back(output_element_type);
  }
  return out_dtypes_vec;
}

// Helper functions for input validation.

absl::Status ValidateForeachNonEmpty(at::TensorList tensors) {
  TT_RET_CHECK(!tensors.empty(), error::kInvalidArgument)
      << "expected tensor list to have at least one tensor, got an empty list";
  return absl::OkStatus();
}

absl::Status ValidateForeachTensorLists(at::TensorList self,
                                        at::TensorList other) {
  TT_RETURN_IF_ERROR(ValidateForeachNonEmpty(self));
  TT_RETURN_IF_ERROR(ValidateForeachNonEmpty(other));
  TT_RET_CHECK(self.size() == other.size(), error::kInvalidArgument)
      << "expected tensor lists to have the same number of tensors, got "
      << self.size() << " and " << other.size();
  return absl::OkStatus();
}

absl::Status ValidateForeachTensorLists(at::TensorList self,
                                        at::TensorList tensor1,
                                        at::TensorList tensor2) {
  TT_RETURN_IF_ERROR(ValidateForeachTensorLists(self, tensor1));
  TT_RETURN_IF_ERROR(ValidateForeachTensorLists(self, tensor2));
  return absl::OkStatus();
}

absl::Status ValidateForeachScalarList(at::TensorList self,
                                       at::ArrayRef<at::Scalar> scalars) {
  TT_RETURN_IF_ERROR(ValidateForeachNonEmpty(self));
  TT_RET_CHECK(self.size() == scalars.size(), error::kInvalidArgument)
      << "expected tensor list to have the same number of elements as scalar "
         "list, got "
      << self.size() << " and " << scalars.size();
  return absl::OkStatus();
}

absl::Status ValidateScalarType(const at::Tensor& tensor,
                                const at::Scalar& scalar) {
  const at::ScalarType tensor_type = tensor.scalar_type();
  TT_RET_CHECK(tensor_type == at::result_type(tensor, scalar),
               error::kInvalidArgument)
      << "expected the scalar dtype to be castable to the tensor dtype "
         "(e.g. bool to int or int to float), got "
      << ToString(scalar.type()) << " and " << ToString(tensor_type);
  return absl::OkStatus();
}

absl::Status ValidateInplaceScalarType(at::TensorList self,
                                       const at::Scalar& scalar) {
  for (const at::Tensor& tensor : self) {
    TT_RETURN_IF_ERROR(ValidateScalarType(tensor, scalar));
  }
  return absl::OkStatus();
}

absl::Status ValidateInplaceScalarType(at::TensorList self,
                                       at::ArrayRef<at::Scalar> scalars) {
  for (size_t i = 0; i < self.size(); ++i) {
    TT_RETURN_IF_ERROR(ValidateScalarType(self[i], scalars[i]));
  }
  return absl::OkStatus();
}

inline absl::Status ValidateNotBool(const at::Scalar& scalar,
                                    const std::string_view arg_name) {
  TT_RET_CHECK(!IsBool(scalar), error::kInvalidArgument)
      << "expected the " << arg_name << " argument not to be bool, got "
      << ToString(scalar);
  return absl::OkStatus();
}

absl::Status ValidateNotBool(at::ArrayRef<at::Scalar> scalars,
                             const std::string_view arg_name) {
  const Indices& bool_indices =
      FilterIndices(scalars.size(),
                    [scalars](const int64_t i) { return IsBool(scalars[i]); });

  TT_RET_CHECK(bool_indices.empty(), error::kInvalidArgument)
      << "expected no scalar in the " << arg_name << " list to be bool, got "
      << FormatCount(bool_indices.size(), /* singular= */ "bool scalar",
                     /* plural= */ "bool scalars")
      << ": "
      << GetValueAtIndexErrorStr(bool_indices, [scalars](const int64_t i) {
           return ToString(scalars[i]);
         });

  return absl::OkStatus();
}

template <typename IsType>
absl::Status ValidateTensorsNotTypeImpl(at::TensorList tensors,
                                        const std::string_view arg_name,
                                        const IsType& is_type,
                                        const std::string_view type_name) {
  const Indices& bad_indices = FilterIndices(
      tensors.size(),
      [tensors, &is_type](const int64_t i) { return is_type(tensors[i]); });

  TT_RET_CHECK(bad_indices.empty(), error::kInvalidArgument)
      << "expected no tensor in the " << arg_name << " list to be " << type_name
      << ", got "
      << FormatCount(bad_indices.size(),
                     /* singular= */ absl::StrCat(type_name, " tensor"),
                     /* plural= */ absl::StrCat(type_name, " tensors"))
      << ": "
      << GetValueAtIndexErrorStr(bad_indices, [tensors](const int64_t i) {
           return ToString(tensors[i].scalar_type());
         });

  return absl::OkStatus();
}

absl::Status ValidateNotBool(at::TensorList tensors,
                             const std::string_view arg_name) {
  TT_RETURN_IF_ERROR(
      ValidateTensorsNotTypeImpl(tensors, arg_name,
                                 /* is_type= */ IsBool<at::Tensor>,
                                 /* type_name= */ "bool"));
  return absl::OkStatus();
}

absl::Status ValidateNotIntegral(at::TensorList tensors,
                                 const std::string_view arg_name) {
  TT_RETURN_IF_ERROR(
      ValidateTensorsNotTypeImpl(tensors, arg_name,
                                 /* is_type= */ IsIntegral<at::Tensor>,
                                 /* type_name= */ "integral"));
  return absl::OkStatus();
}

absl::Status ValidateNotComplex(at::TensorList tensors,
                                const std::string_view arg_name) {
  TT_RETURN_IF_ERROR(
      ValidateTensorsNotTypeImpl(tensors, arg_name,
                                 /* is_type= */ IsComplex<at::Tensor>,
                                 /* type_name= */ "complex"));
  return absl::OkStatus();
}

absl::Status ValidateForeachAddAlpha(at::TensorList self, at::TensorList other,
                                     const at::Scalar& alpha) {
  for (size_t i = 0; i < self.size(); ++i) {
    TT_RET_CHECK(
        !(IsIntegral(self[i]) && IsIntegral(other[i]) && !IsIntegral(alpha)),
        error::kInvalidArgument)
        << "expected alpha to be integral for integral input tensors, got "
        << ToString(alpha.type());
    TT_RET_CHECK(!alpha.isBoolean() || (IsBool(self[i]) && IsBool(other[i])),
                 error::kInvalidArgument)
        << "expected input tensor dtypes to be bool when alpha dtype is bool, "
           "got "
        << ToString(self[i].scalar_type()) << " and "
        << ToString(other[i].scalar_type());
  }
  return absl::OkStatus();
}

absl::Status ValidateForeachUnaryNotBool(at::TensorList self) {
  for (const auto& t : self) {
    TT_RET_CHECK(t.scalar_type() != at::kBool,
                 error::kPythonNotImplementedError)
        << "not implemented for " << ToString(t.scalar_type());
  }
  return absl::OkStatus();
}

// Returns the promoted output dtype for a foreach op applied to `self` and a
// `scalar`, following PyTorch type promotion, e.g. a bool tensor combined with
// an integer scalar yields int64.
absl::StatusOr<at::ScalarType> ForeachScalarResultType(
    const at::Tensor& self, const at::Scalar& scalar) {
  const at::ScalarType out_dtype = at::result_type(self, scalar);
  TT_RET_CHECK(out_dtype != at::kBool, error::kPythonNotImplementedError)
      << "not implemented for " << ToString(out_dtype);
  return out_dtype;
}

absl::Status ValidateForeachClampInplaceScalar(const at::Tensor& tensor,
                                               const at::Scalar& scalar) {
  TT_ASSIGN_OR_RETURN(const at::ScalarType out_dtype,
                      ForeachScalarResultType(tensor, scalar));
  return ValidateOutDtype(tensor, out_dtype);
}

absl::Status ValidateForeachClampInplaceScalar(at::TensorList self,
                                               const at::Scalar& scalar) {
  for (const at::Tensor& tensor : self) {
    TT_RETURN_IF_ERROR(ValidateForeachClampInplaceScalar(tensor, scalar));
  }
  return absl::OkStatus();
}

absl::Status ValidateForeachClampInplaceScalar(
    at::TensorList self, at::ArrayRef<at::Scalar> scalars) {
  for (size_t i = 0; i < self.size(); ++i) {
    TT_RETURN_IF_ERROR(ValidateForeachClampInplaceScalar(self[i], scalars[i]));
  }
  return absl::OkStatus();
}

absl::Status ValidatePairwiseAddcdivAtLeastOneNotIntegral(
    at::TensorList tensors1, at::TensorList tensors2) {
  const Indices& bad_indices =
      FilterIndices(tensors1.size(), [tensors1, tensors2](const int64_t i) {
        return IsIntegral(tensors1[i]) && IsIntegral(tensors2[i]);
      });

  TT_RET_CHECK(bad_indices.empty(), error::kInvalidArgument)
      << "expected at least one non-integral tensor in each of the "
      << tensors1.size()
      << " dividend (second tensor list) and divisor (third tensor list) "
         "pairs, got "
      << FormatCount(bad_indices.size(),
                     /* singular= */ "integral dividend-divisor tensor pair",
                     /* plural= */ "integral dividend-divisor tensor pairs")
      << ": "
      << GetValueAtIndexErrorStr(bad_indices, [tensors1,
                                               tensors2](const int64_t i) {
           return absl::StrCat("(", ToString(tensors1[i].scalar_type()), ", ",
                               ToString(tensors2[i].scalar_type()), ")");
         });

  return absl::OkStatus();
}

absl::StatusOr<std::vector<DeviceBufferRef>> ForeachUnaryOp(
    at::TensorList self, DtypeSpan out_dtypes,
    absl::AnyInvocable<absl::StatusOr<mlir::MlirOp>(mlir::MlirOp,
                                                    mlir::ElementType) const>
        tensor_transform,
    // OpName to use for dispatching. If omitted, use the op name from the
    // active TT_KERNEL() context.
    std::optional<OpName> op_name = std::nullopt,
    // If true, cast all inputs to the computation dtype before
    // applying the tensor_transform.
    bool cast_inputs = true) {
  auto op_builder =
      [out_dtypes = DtypeVec(out_dtypes.begin(), out_dtypes.end()), cast_inputs,
       tensor_transform = std::move(tensor_transform)](
          absl::Span<mlir::MlirOp> inputs, mlir::MlirBuilder& builder)
      -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
    mlir::SmallVector<mlir::MlirOp> results;
    results.reserve(inputs.size());
    for (int i = 0; i < inputs.size(); ++i) {
      TT_ASSIGN_OR_RETURN(const mlir::ElementType comp_dtype,
                          InferComputationDtype(out_dtypes[i]));
      mlir::MlirOp input_comp = inputs[i];
      if (cast_inputs) {
        TT_ASSIGN_OR_RETURN(input_comp, CastIfNeeded(inputs[i], comp_dtype));
      }
      TT_ASSIGN_OR_RETURN(mlir::MlirOp res_comp,
                          tensor_transform(input_comp, comp_dtype));
      TT_ASSIGN_OR_RETURN(mlir::MlirOp result,
                          CastIfNeeded(res_comp, out_dtypes[i]));
      results.push_back(result);
    }
    return results;
  };

  std::vector<at::Tensor> inputs(self.begin(), self.end());
  const auto out_dims_list = GetDimsList(self);
  DispatchOpOptions<kDynamicSize> options = {
      .op_name = op_name,
      .out_dtypes = out_dtypes,
      .out_dims_list = out_dims_list,
      .op_param_cache_keys = OpParamCacheKeys::Empty()};

  return DispatchForeach(self, std::move(op_builder), std::move(inputs),
                         std::move(options));
}

absl::StatusOr<std::vector<DeviceBufferRef>> ForeachUnaryOp(
    at::TensorList self, DtypeSpan out_dtypes,
    absl::AnyInvocable<absl::StatusOr<mlir::MlirOp>(mlir::MlirOp) const>
        tensor_transform,
    // OpName to use for dispatching. If omitted, use the op name from the
    // active TT_KERNEL() context.
    std::optional<OpName> op_name = std::nullopt,
    // If true, cast all inputs to the computation dtype before
    // applying the tensor_transform.
    bool cast_inputs = true) {
  auto tmp_tensor_transform = [tensor_transform = std::move(tensor_transform)](
                                  mlir::MlirOp mlir_op, mlir::ElementType)
      -> absl::StatusOr<mlir::MlirOp> { return tensor_transform(mlir_op); };
  return ForeachUnaryOp(self, out_dtypes, std::move(tmp_tensor_transform),
                        op_name, cast_inputs);
}

enum class ForeachAddMode {
  kAdd,
  kSub,
};

std::vector<DeviceBufferRef> ForeachAddList(
    at::TensorList self, at::TensorList other,
    MaybePromotedScalar promoted_alpha, DtypeSpan out_dtypes,
    OpParamCacheKeys param_keys = OpParamCacheKeys::Empty(),
    ForeachAddMode mode = ForeachAddMode::kAdd) {
  // Callers validate that self and other have the same size.
  TT_ASSIGN_OR_THROW(const std::vector<Dimensions> broadcast_dims,
                     InferForeachBroadcastDims(self, {other}));
  const std::vector<absl::Span<const int64_t>> out_dims_list =
      GetDimsList(broadcast_dims);
  size_t num_tensors = self.size();

  // The op builder.
  std::vector<at::Tensor> inputs(self.begin(), self.end());
  inputs.insert(inputs.end(), other.begin(), other.end());
  const bool alpha_is_one = promoted_alpha.IsOne();
  const bool alpha_is_minus_one = promoted_alpha.IsMinusOne();
  const bool skip_alpha = alpha_is_one || alpha_is_minus_one;
  const bool use_sub =
      mode == ForeachAddMode::kSub ? !alpha_is_minus_one : alpha_is_minus_one;
  // We create different Shlo based on whether alpha is skipped (1 or -1) and
  // whether the final op adds or subtracts.
  TT_THROW_IF_ERROR(param_keys.SetParam("skip_alpha", skip_alpha));
  TT_THROW_IF_ERROR(param_keys.SetParam("use_sub", use_sub));
  if (!skip_alpha) {
    for (size_t i = 0; i < num_tensors; ++i) {
      const at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor alpha_tensor,
                         promoted_alpha.GetTensor(scalar_type));
      inputs.push_back(alpha_tensor);
    }
  }

  auto op_builder =
      [skip_alpha, use_sub, num_tensors,
       out_dtypes = DtypeVec(out_dtypes.begin(), out_dtypes.end())](
          absl::Span<mlir::MlirOp> inputs, mlir::MlirBuilder& builder)
      -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
    absl::Span<mlir::MlirOp> self_ops = inputs.subspan(0, num_tensors);
    absl::Span<mlir::MlirOp> other_ops =
        inputs.subspan(num_tensors, num_tensors);

    if (skip_alpha) {
      return BuildForeachAddShlo(self_ops, other_ops, std::nullopt, use_sub,
                                 out_dtypes, builder);
    }

    absl::Span<mlir::MlirOp> alpha_ops =
        inputs.subspan(2 * num_tensors, num_tensors);
    return BuildForeachAddShlo(self_ops, other_ops, alpha_ops, use_sub,
                               out_dtypes, builder);
  };

  // Dispatch the op and prepare results.
  DispatchOpOptions<kDynamicSize> options = {
      // Share the same OpName for all ForeachAddList() calls, as the underlying
      // Shlo is the same.
      .op_name = OpName::kForeachAddCommon,
      .out_dtypes = out_dtypes,
      .out_dims_list = out_dims_list,
      .op_param_cache_keys = std::move(param_keys),
  };
  TT_ASSIGN_OR_THROW(auto result_buffers,
                     DispatchForeach(self, std::move(op_builder),
                                     std::move(inputs), std::move(options)));
  return result_buffers;
}

template <typename T>
std::vector<at::Scalar> UnpackTypedScalars(const void* const raw_data,
                                           const int64_t num_scalars) {
  const auto* const data = static_cast<const T*>(raw_data);
  std::vector<at::Scalar> values;
  values.reserve(num_scalars);
  for (int64_t i = 0; i < num_scalars; ++i) {
    if constexpr (c10::is_complex<T>::value) {
      values.emplace_back(
          c10::complex<double>(static_cast<double>(data[i].real()),
                               static_cast<double>(data[i].imag())));
    } else {
      values.emplace_back(data[i]);
    }
  }
  return values;
}

// Unpacks a validated 1D contiguous CPU tensor of scalars into `at::Scalar`
// values using non-templated `const_data_ptr()`. Avoids upstream
// `at::native::convert_tensor_to_scalar_list`, which instantiates out-of-line
// `TensorBase::const_data_ptr<T>()` and fails to link against older OSS PyTorch
// wheels. Supports the same dtypes as upstream `convert_tensor_to_scalar_list`.
absl::StatusOr<std::vector<at::Scalar>> UnpackScalarTensor(
    const at::Tensor& scalars) {
  const int64_t num_scalars = scalars.size(0);
  const void* const raw_data = scalars.const_data_ptr();
  switch (scalars.scalar_type()) {
    case at::ScalarType::Byte:
      return UnpackTypedScalars<uint8_t>(raw_data, num_scalars);
    case at::ScalarType::Char:
      return UnpackTypedScalars<int8_t>(raw_data, num_scalars);
    case at::ScalarType::Short:
      return UnpackTypedScalars<int16_t>(raw_data, num_scalars);
    case at::ScalarType::Int:
      return UnpackTypedScalars<int32_t>(raw_data, num_scalars);
    case at::ScalarType::Long:
      return UnpackTypedScalars<int64_t>(raw_data, num_scalars);
    case at::ScalarType::Half:
      return UnpackTypedScalars<c10::Half>(raw_data, num_scalars);
    case at::ScalarType::BFloat16:
      return UnpackTypedScalars<c10::BFloat16>(raw_data, num_scalars);
    case at::ScalarType::Float:
      return UnpackTypedScalars<float>(raw_data, num_scalars);
    case at::ScalarType::Double:
      return UnpackTypedScalars<double>(raw_data, num_scalars);
    case at::ScalarType::Bool:
      return UnpackTypedScalars<bool>(raw_data, num_scalars);
    case at::ScalarType::ComplexHalf:
      return UnpackTypedScalars<c10::complex<c10::Half>>(raw_data, num_scalars);
#if TT_TORCH_VERSION_GE(2, 14)
    case at::ScalarType::BComplex32:
      return UnpackTypedScalars<c10::complex<c10::BFloat16>>(raw_data,
                                                             num_scalars);
#endif
    case at::ScalarType::ComplexFloat:
      return UnpackTypedScalars<c10::complex<float>>(raw_data, num_scalars);
    case at::ScalarType::ComplexDouble:
      return UnpackTypedScalars<c10::complex<double>>(raw_data, num_scalars);
    default:
      return TT_ERROR(error::kPythonNotImplementedError)
             << "not implemented for " << ToString(scalars.scalar_type());
  }
}

// Converts `scalars`, the last argument of the Tensor overloads of
// _foreach_addcdiv and _foreach_addcmul, to one 0D tensor per tensor in `self`,
// each on TPU and of the computation dtype of that tensor. As on GPU,
// `scalars` has to be a contiguous 1D CPU tensor with one element per tensor
// in `self`. Callers validate that `self` is non-empty.
absl::StatusOr<std::vector<at::Tensor>> MakeValueTensors(
    const at::Tensor& scalars, at::TensorList self) {
  TT_RET_CHECK(IsCpuDevice(scalars), error::kInvalidArgument)
      << "expected scalars to be on CPU, got " << scalars.device();
  TT_RET_CHECK(scalars.is_contiguous(), error::kInvalidArgument)
      << "expected scalars to be contiguous, got non-contiguous tensor";
  TT_RET_CHECK(scalars.dim() == 1, error::kInvalidArgument)
      << "expected scalars to be a 1D tensor, got " << scalars.dim() << "D";
  const int64_t num_tensors = self.size();
  TT_RET_CHECK(scalars.size(0) == num_tensors, error::kInvalidArgument)
      << "expected scalars to have the same number of elements as the self "
         "list, got "
      << scalars.size(0) << " and " << num_tensors;

  TT_ASSIGN_OR_RETURN(const std::vector<at::Scalar> values,
                      UnpackScalarTensor(scalars));
  std::vector<at::Tensor> value_list;
  value_list.reserve(values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    TT_ASSIGN_OR_RETURN(at::Tensor value_tensor,
                        PromoteScalar(values[i]).GetTensor(
                            InferComputationDtype(self[i].scalar_type())));
    value_list.push_back(std::move(value_tensor));
  }
  return value_list;
}

std::vector<DeviceBufferRef> ForeachAddcdiv(at::TensorList self,
                                            at::TensorList tensor1,
                                            at::TensorList tensor2,
                                            at::TensorList value,
                                            DtypeSpan out_dtypes) {
  TT_ASSIGN_OR_THROW(
      const std::vector<Dimensions> broadcast_dims,
      InferForeachBroadcastDims(self, {tensor1, tensor2, value}));
  const std::vector<absl::Span<const int64_t>> out_dims_list =
      GetDimsList(broadcast_dims);
  size_t num_tensors = self.size();

  std::vector<at::Tensor> inputs;
  inputs.reserve(4 * num_tensors);
  inputs.insert(inputs.end(), self.begin(), self.end());
  inputs.insert(inputs.end(), tensor1.begin(), tensor1.end());
  inputs.insert(inputs.end(), tensor2.begin(), tensor2.end());
  inputs.insert(inputs.end(), value.begin(), value.end());

  auto op_builder =
      [num_tensors,
       out_dtypes = DtypeVec(out_dtypes.begin(), out_dtypes.end())](
          absl::Span<mlir::MlirOp> inputs, mlir::MlirBuilder& builder)
      -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
    absl::Span<mlir::MlirOp> self_ops = inputs.subspan(0, num_tensors);
    absl::Span<mlir::MlirOp> tensor1_ops =
        inputs.subspan(num_tensors, num_tensors);
    absl::Span<mlir::MlirOp> tensor2_ops =
        inputs.subspan(2 * num_tensors, num_tensors);
    absl::Span<mlir::MlirOp> value_ops =
        inputs.subspan(3 * num_tensors, num_tensors);

    return BuildForeachAddcdivShlo(self_ops, tensor1_ops, tensor2_ops,
                                   value_ops, out_dtypes, builder);
  };

  DispatchOpOptions<kDynamicSize> options = {
      // Share the same OpName for all ForeachAddcdiv() calls, as the underlying
      // Shlo is the same.
      .op_name = OpName::kForeachAddcdivCommon,
      .out_dtypes = out_dtypes,
      .out_dims_list = out_dims_list,
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
  };

  TT_ASSIGN_OR_THROW(auto result_buffers,
                     DispatchForeach(self, std::move(op_builder),
                                     std::move(inputs), std::move(options)));
  return result_buffers;
}

std::vector<DeviceBufferRef> ForeachAddcmul(at::TensorList self,
                                            at::TensorList tensor1,
                                            at::TensorList tensor2,
                                            at::TensorList value,
                                            DtypeSpan out_dtypes) {
  TT_ASSIGN_OR_THROW(
      const std::vector<Dimensions> broadcast_dims,
      InferForeachBroadcastDims(self, {tensor1, tensor2, value}));
  const std::vector<absl::Span<const int64_t>> out_dims_list =
      GetDimsList(broadcast_dims);
  size_t num_tensors = self.size();

  std::vector<at::Tensor> inputs;
  inputs.reserve(4 * num_tensors);
  inputs.insert(inputs.end(), self.begin(), self.end());
  inputs.insert(inputs.end(), tensor1.begin(), tensor1.end());
  inputs.insert(inputs.end(), tensor2.begin(), tensor2.end());
  inputs.insert(inputs.end(), value.begin(), value.end());

  auto op_builder =
      [num_tensors,
       out_dtypes = DtypeVec(out_dtypes.begin(), out_dtypes.end())](
          absl::Span<mlir::MlirOp> inputs, mlir::MlirBuilder& builder)
      -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
    absl::Span<mlir::MlirOp> self_ops = inputs.subspan(0, num_tensors);
    absl::Span<mlir::MlirOp> tensor1_ops =
        inputs.subspan(num_tensors, num_tensors);
    absl::Span<mlir::MlirOp> tensor2_ops =
        inputs.subspan(2 * num_tensors, num_tensors);
    absl::Span<mlir::MlirOp> value_ops =
        inputs.subspan(3 * num_tensors, num_tensors);

    return BuildForeachAddcmulShlo(self_ops, tensor1_ops, tensor2_ops,
                                   value_ops, out_dtypes, builder);
  };

  DispatchOpOptions<kDynamicSize> options = {
      // Share the same OpName for all calls ForeachAddcmul(), as the
      // underlying Shlo is the same.
      .op_name = OpName::kForeachAddcmulCommon,
      .out_dtypes = out_dtypes,
      .out_dims_list = out_dims_list,
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
  };

  TT_ASSIGN_OR_THROW(auto result_buffers,
                     DispatchForeach(self, std::move(op_builder),
                                     std::move(inputs), std::move(options)));
  return result_buffers;
}

// Builds division with IEEE 754 NaN semantics (0.0 / 0.0 -> NaN) for promoted
// integral inputs.
absl::StatusOr<mlir::MlirOp> BuildSafeIntegralDivision(
    mlir::MlirOp self_op, mlir::MlirOp other_op,
    const mlir::ElementType out_dtype) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(out_dtype));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp promoted_self_op,
                      CastIfNeeded(self_op, compute_dtype));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp promoted_other_op,
                      CastIfNeeded(other_op, compute_dtype));
  TT_ASSIGN_OR_RETURN(const mlir::MlirOp div_op,
                      BuildDivShlo(promoted_self_op, promoted_other_op));

  const mlir::MlirOp zero_const = MakeConstantLike(promoted_self_op, 0.0);
  TT_ASSIGN_OR_RETURN(const mlir::MlirOp is_self_zero,
                      BuildEqShlo(promoted_self_op, zero_const));
  TT_ASSIGN_OR_RETURN(const mlir::MlirOp is_other_zero,
                      BuildEqShlo(promoted_other_op, zero_const));
  TT_ASSIGN_OR_RETURN(const mlir::MlirOp is_zero_div_zero,
                      BuildBitwiseAndShlo(is_self_zero, is_other_zero));

  const mlir::MlirOp nan_const = MakeConstantLike(
      promoted_self_op, std::numeric_limits<double>::quiet_NaN());
  TT_ASSIGN_OR_RETURN(
      (auto [bcast_pred, bcast_nan, bcast_div]),
      ApplyBroadcastIfNeeded(is_zero_div_zero, nan_const, div_op));
  mlir::MlirOp result =
      mlir::stablehlo::Select(bcast_pred, bcast_nan, bcast_div);
  return CastIfNeeded(result, out_dtype);
}

std::vector<DeviceBufferRef> ForeachDiv(at::TensorList self,
                                        at::TensorList other,
                                        DtypeSpan out_dtypes) {
  TT_ASSIGN_OR_THROW(const std::vector<Dimensions> broadcast_dims,
                     InferForeachBroadcastDims(self, {other}));
  const std::vector<absl::Span<const int64_t>> out_dims_list =
      GetDimsList(broadcast_dims);
  const size_t num_tensors = self.size();

  std::vector<at::Tensor> inputs(self.begin(), self.end());
  inputs.insert(inputs.end(), other.begin(), other.end());

  auto op_builder =
      [num_tensors,
       out_dtypes = DtypeVec(out_dtypes.begin(), out_dtypes.end())](
          absl::Span<mlir::MlirOp> inputs, mlir::MlirBuilder& builder)
      -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
    absl::Span<mlir::MlirOp> self_ops = inputs.subspan(0, num_tensors);
    absl::Span<mlir::MlirOp> other_ops =
        inputs.subspan(num_tensors, num_tensors);

    mlir::SmallVector<mlir::MlirOp> results;
    results.reserve(num_tensors);
    for (size_t i = 0; i < num_tensors; ++i) {
      const mlir::RankedTensorType self_type = GetTensorTypeOrDie(self_ops[i]);
      const mlir::RankedTensorType other_type =
          GetTensorTypeOrDie(other_ops[i]);
      const bool is_integral = self_type.getElementType().isInteger() ||
                               other_type.getElementType().isInteger();
      if (is_integral) {
        TT_ASSIGN_OR_RETURN(mlir::MlirOp div_op,
                            BuildSafeIntegralDivision(self_ops[i], other_ops[i],
                                                      out_dtypes[i]));
        results.push_back(div_op);
      } else {
        TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                            InferComputationDtype(out_dtypes[i]));
        TT_ASSIGN_OR_RETURN(mlir::MlirOp promoted_self_op,
                            CastIfNeeded(self_ops[i], compute_dtype));
        TT_ASSIGN_OR_RETURN(mlir::MlirOp promoted_other_op,
                            CastIfNeeded(other_ops[i], compute_dtype));
        TT_ASSIGN_OR_RETURN(mlir::MlirOp div_op,
                            BuildDivShlo(promoted_self_op, promoted_other_op));
        TT_ASSIGN_OR_RETURN(div_op, CastIfNeeded(div_op, out_dtypes[i]));
        results.push_back(div_op);
      }
    }
    return results;
  };

  DispatchOpOptions<kDynamicSize> options = {
      // Share the same OpName for all ForeachDiv() calls, as the underlying
      // Shlo is the same.
      .op_name = OpName::kForeachDivCommon,
      .out_dtypes = out_dtypes,
      .out_dims_list = out_dims_list,
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
  };

  TT_ASSIGN_OR_THROW(auto result_buffers,
                     DispatchForeach(self, std::move(op_builder),
                                     std::move(inputs), std::move(options)));
  return result_buffers;
}

std::vector<DeviceBufferRef> ForeachLerp(at::TensorList self,
                                         at::TensorList other,
                                         at::TensorList weight,
                                         DtypeSpan out_dtypes) {
  TT_ASSIGN_OR_THROW(const std::vector<Dimensions> broadcast_dims,
                     InferForeachBroadcastDims(self, {other, weight}));
  const std::vector<absl::Span<const int64_t>> out_dims_list =
      GetDimsList(broadcast_dims);
  size_t num_tensors = self.size();

  std::vector<at::Tensor> inputs;
  inputs.reserve(3 * num_tensors);
  inputs.insert(inputs.end(), self.begin(), self.end());
  inputs.insert(inputs.end(), other.begin(), other.end());
  inputs.insert(inputs.end(), weight.begin(), weight.end());

  auto op_builder =
      [num_tensors,
       out_dtypes = DtypeVec(out_dtypes.begin(), out_dtypes.end())](
          absl::Span<mlir::MlirOp> inputs, mlir::MlirBuilder& builder)
      -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
    absl::Span<mlir::MlirOp> self_ops = inputs.subspan(0, num_tensors);
    absl::Span<mlir::MlirOp> other_ops =
        inputs.subspan(num_tensors, num_tensors);
    absl::Span<mlir::MlirOp> weight_ops =
        inputs.subspan(2 * num_tensors, num_tensors);

    return BuildForeachLerpShlo(self_ops, other_ops, weight_ops, out_dtypes,
                                builder);
  };

  DispatchOpOptions<kDynamicSize> options = {
      // Share the same OpName for all ForeachLerp() calls, as the underlying
      // Shlo is the same.
      .op_name = OpName::kForeachLerpCommon,
      .out_dtypes = out_dtypes,
      .out_dims_list = out_dims_list,
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
  };

  TT_ASSIGN_OR_THROW(auto result_buffers,
                     DispatchForeach(self, std::move(op_builder),
                                     std::move(inputs), std::move(options)));
  return result_buffers;
}

std::vector<DeviceBufferRef> ForeachMulList(at::TensorList self,
                                            at::TensorList other,
                                            DtypeSpan out_dtypes) {
  // Callers validate that self and other have the same size.
  TT_ASSIGN_OR_THROW(const std::vector<Dimensions> broadcast_dims,
                     InferForeachBroadcastDims(self, {other}));
  const std::vector<absl::Span<const int64_t>> out_dims_list =
      GetDimsList(broadcast_dims);
  const size_t num_tensors = self.size();
  auto op_builder =
      [num_tensors,
       out_dtypes = DtypeVec(out_dtypes.begin(), out_dtypes.end())](
          absl::Span<mlir::MlirOp> inputs, mlir::MlirBuilder& builder)
      -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
    absl::Span<mlir::MlirOp> self_ops = inputs.subspan(0, num_tensors);
    absl::Span<mlir::MlirOp> other_ops =
        inputs.subspan(num_tensors, num_tensors);
    return BuildForeachShlo(self_ops, other_ops, out_dtypes,
                            mlir::stablehlo::Mul, builder);
  };

  std::vector<at::Tensor> inputs(self.begin(), self.end());
  inputs.insert(inputs.end(), other.begin(), other.end());
  DispatchOpOptions<kDynamicSize> options = {
      // Share the same OpName for all ForeachMulList() calls, as the underlying
      // Shlo is the same.
      .op_name = OpName::kForeachMulCommon,
      .out_dtypes = out_dtypes,
      .out_dims_list = out_dims_list,
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
  };

  // Dispatch the op and prepare results.
  TT_ASSIGN_OR_THROW(auto result_buffers,
                     DispatchForeach(self, std::move(op_builder),
                                     std::move(inputs), std::move(options)));
  return result_buffers;
}

absl::Status ValidateForeachNormDtype(at::TensorList self,
                                      std::optional<c10::ScalarType> dtype) {
  if (!dtype.has_value()) {
    return absl::OkStatus();
  }
  const c10::ScalarType target_dtype = *dtype;
  TT_RET_CHECK(
      c10::isFloatingType(target_dtype) || c10::isComplexType(target_dtype),
      error::kInvalidArgument)
      << "expected dtype to be floating point or complex, got "
      << ToString(target_dtype);
  const Indices complexness_mismatch_indices =
      FilterIndices(self.size(), [self, target_dtype](const int64_t i) {
        return c10::isComplexType(self[i].scalar_type()) !=
               c10::isComplexType(target_dtype);
      });
  TT_RET_CHECK(complexness_mismatch_indices.empty(), error::kInvalidArgument)
      << "expected dtype (" << ToString(target_dtype)
      << ") to match complexness of all tensors in the self list, got "
      << FormatCount(complexness_mismatch_indices.size(),
                     /*singular=*/"mismatched tensor",
                     /*plural=*/"mismatched tensors")
      << ": "
      << GetValueAtIndexErrorStr(complexness_mismatch_indices,
                                 [self](const int64_t i) {
                                   return ToString(self[i].scalar_type());
                                 });
  const Indices narrowing_indices =
      FilterIndices(self.size(), [self, target_dtype](const int64_t i) {
        return c10::promoteTypes(self[i].scalar_type(), target_dtype) !=
               target_dtype;
      });
  TT_RET_CHECK(narrowing_indices.empty(), error::kInvalidArgument)
      << "expected dtype (" << ToString(target_dtype)
      << ") to be safely castable from all tensors in the self list without "
         "narrowing, got "
      << FormatCount(narrowing_indices.size(),
                     /*singular=*/"incompatible tensor",
                     /*plural=*/"incompatible tensors")
      << ": "
      << GetValueAtIndexErrorStr(narrowing_indices, [self](const int64_t i) {
           return ToString(self[i].scalar_type());
         });
  return absl::OkStatus();
}

absl::Status ValidateForeachNormInputs(at::TensorList self,
                                       const at::Scalar& ord,
                                       std::optional<c10::ScalarType> dtype) {
  TT_RET_CHECK(ord.isIntegral(/*includeBool=*/false) || ord.isFloatingPoint(),
               error::kInvalidArgument)
      << "expected ord to be integer or float, got " << ToString(ord.type());
  TT_RETURN_IF_ERROR(ValidateNotIntegral(self, /*arg_name=*/"self"));
  const double ord_val = ord.toDouble();
  const bool requires_non_empty =
      ord_val < 0.0 || ord_val == std::numeric_limits<double>::infinity();
  if (requires_non_empty) {
    const Indices empty_indices = FilterIndices(
        self.size(), [self](const int64_t i) { return self[i].numel() == 0; });
    TT_RET_CHECK(empty_indices.empty(), error::kInvalidArgument)
        << "expected all tensors in the self list to be non-empty for ord "
        << ord_val << ", got "
        << FormatCount(empty_indices.size(),
                       /*singular=*/"empty tensor",
                       /*plural=*/"empty tensors")
        << ": "
        << GetValueAtIndexErrorStr(empty_indices, [self](const int64_t i) {
             return ToString(self[i].sizes());
           });
  }
  return ValidateForeachNormDtype(self, dtype);
}

// Mirrors CUDA's checked weight.to<opmath_t>(); MakeBuffer's cast would
// silently drop the imaginary part or overflow to inf.
absl::StatusOr<at::Tensor> GetForeachLerpWeightTensor(
    PromotedScalar& promoted_weight, const mlir::ElementType out_dtype) {
  const at::ScalarType weight_dtype =
      InferComputationDtype(ConvertTo<at::ScalarType>(out_dtype));
  TT_RETURN_IF_ERROR(
      ValidateScalarCanCast(promoted_weight.scalar(), weight_dtype));
  return promoted_weight.GetTensor(weight_dtype);
}

}  // namespace

std::vector<at::Tensor> AtenForeachAbs(at::TensorList self) {
  TT_KERNEL(OpName::kForeachAbs, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/false,
                                       /*cast_complex_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildAbsShlo,
                                      // Share OpName with AtenForeachAbs_() as
                                      // the underlying Shlo is the same.
                                      OpName::kForeachAbsCommon,
                                      /*cast_inputs=*/false));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachAbs_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachAbs_, _, (self), {
    // _foreach_abs_ does not support complex dtype.
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, std::move(out_dtypes), BuildAbsShlo,
                                      // Share OpName with AtenForeachAbs() as
                                      // the underlying Shlo is the same.
                                      OpName::kForeachAbsCommon,
                                      /*cast_inputs=*/false));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachAcos(at::TensorList self) {
  TT_KERNEL(OpName::kForeachAcos, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildAcosShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachAcos_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachAcos_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildAcosShlo,
                       // Share OpName with AtenForeachAcos() as
                       // the underlying Shlo is the same.
                       OpName::kForeachAcos));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachAsin(at::TensorList self) {
  TT_KERNEL(OpName::kForeachAsin, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildAsinShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachAsin_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachAsin_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildAsinShlo,
                       // Share OpName with AtenForeachAsin() as
                       // the underlying Shlo is the same.
                       OpName::kForeachAsin));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachAtan(at::TensorList self) {
  TT_KERNEL(OpName::kForeachAtan, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildAtanShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachAtan_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachAtan_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildAtanShlo,
                       // Share OpName with AtenForeachAtan() as
                       // the underlying Shlo is the same.
                       OpName::kForeachAtan));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachCeil(at::TensorList self) {
  TT_KERNEL(OpName::kForeachCeil, _, (self), {
    TT_THROW_IF_ERROR(ValidateForeachUnaryNotBool(self));
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildCeilShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachCeil_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachCeil_, _, (self), {
    TT_THROW_IF_ERROR(ValidateForeachUnaryNotBool(self));
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildCeilShlo,
                       // Share OpName with AtenForeachCeil() as
                       // the underlying Shlo is the same.
                       OpName::kForeachCeil));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachCos(at::TensorList self) {
  TT_KERNEL(OpName::kForeachCos, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildCosShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachCos_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachCos_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, std::move(out_dtypes), BuildCosShlo,
                                      // Share OpName with AtenForeachCos() as
                                      // the underlying Shlo is the same.
                                      OpName::kForeachCos));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachCosh(at::TensorList self) {
  TT_KERNEL(OpName::kForeachCosh, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildCoshShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachCosh_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachCosh_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildCoshShlo,
                       // Share OpName with AtenForeachCosh() as
                       // the underlying Shlo is the same.
                       OpName::kForeachCosh));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachErf(at::TensorList self) {
  TT_KERNEL(OpName::kForeachErf, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildErfShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachErf_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachErf_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, std::move(out_dtypes), BuildErfShlo,
                                      // Share OpName with AtenForeachErf() as
                                      // the underlying Shlo is the same.
                                      OpName::kForeachErf));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachErfc(at::TensorList self) {
  TT_KERNEL(OpName::kForeachErfc, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildErfcShlo,
                                      /*op_name=*/std::nullopt,
                                      /*cast_inputs=*/false));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachErfc_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachErfc_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildErfcShlo,
                       // Share OpName with AtenForeachErfc() as
                       // the underlying Shlo is the same.
                       OpName::kForeachErfc,
                       /*cast_inputs=*/false));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachExp(at::TensorList self) {
  TT_KERNEL(OpName::kForeachExp, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildExpShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachExp_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachExp_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, std::move(out_dtypes), BuildExpShlo,
                                      // Share OpName with AtenForeachExp() as
                                      // the underlying Shlo is the same.
                                      OpName::kForeachExp));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachExpm1(at::TensorList self) {
  TT_KERNEL(OpName::kForeachExpm1, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildExpm1Shlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachExpm1_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachExpm1_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildExpm1Shlo,
                       // Share OpName with AtenForeachExpm1() as
                       // the underlying Shlo is the same.
                       OpName::kForeachExpm1));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachFloor(at::TensorList self) {
  TT_KERNEL(OpName::kForeachFloor, _, (self), {
    TT_THROW_IF_ERROR(ValidateForeachUnaryNotBool(self));
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildFloorShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachFloor_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachFloor_, _, (self), {
    TT_THROW_IF_ERROR(ValidateForeachUnaryNotBool(self));
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildFloorShlo,
                       // Share OpName with AtenForeachFloor() as
                       // the underlying Shlo is the same.
                       OpName::kForeachFloor));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachFrac(at::TensorList self) {
  TT_KERNEL(OpName::kForeachFrac, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildFracShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachFrac_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachFrac_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildFracShlo,
                       // Share OpName with AtenForeachFrac() as
                       // the underlying Shlo is the same.
                       OpName::kForeachFrac));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachLgamma(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLgamma, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildLgammaShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachLgamma_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLgamma_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildLgammaShlo,
                       // Share OpName with AtenForeachLgamma()
                       // as the underlying Shlo is the same.
                       OpName::kForeachLgamma));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachLog(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLog, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildLogShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachLog_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLog_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, std::move(out_dtypes), BuildLogShlo,
                                      // Share OpName with AtenForeachLog() as
                                      // the underlying Shlo is the same.
                                      OpName::kForeachLog));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachLog10(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLog10, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildLog10Shlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachLog10_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLog10_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildLog10Shlo,
                       // Share OpName with AtenForeachLog10() as
                       // the underlying Shlo is the same.
                       OpName::kForeachLog10));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachLog1p(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLog1p, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildLog1pShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachLog1p_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLog1p_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildLog1pShlo,
                       // Share OpName with AtenForeachLog1p() as
                       // the underlying Shlo is the same.
                       OpName::kForeachLog1p));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachLog2(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLog2, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildLog2Shlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachLog2_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachLog2_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildLog2Shlo,
                       // Share OpName with AtenForeachLog2() as
                       // the underlying Shlo is the same.
                       OpName::kForeachLog2));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachNeg(at::TensorList self) {
  TT_KERNEL(OpName::kForeachNeg, _, (self), {
    TT_THROW_IF_ERROR(ValidateForeachUnaryNotBool(self));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildNegShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachNeg_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachNeg_, _, (self), {
    TT_THROW_IF_ERROR(ValidateForeachUnaryNotBool(self));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, std::move(out_dtypes), BuildNegShlo,
                                      // Share OpName with AtenForeachNeg() as
                                      // the underlying Shlo is the same.
                                      OpName::kForeachNeg));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachReciprocal(at::TensorList self) {
  TT_KERNEL(OpName::kForeachReciprocal, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildReciprocalShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachReciprocal_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachReciprocal_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildReciprocalShlo,
                       // Share OpName with AtenForeachReciprocal() as
                       // the underlying Shlo is the same.
                       OpName::kForeachReciprocal));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

absl::StatusOr<std::vector<DeviceBufferRef>> ForeachRound(
    at::TensorList self, DtypeSpan out_dtypes) {
  TT_RETURN_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
  // BuildRoundShlo has a different signature from the other unary transforms.
  auto tensor_transform = [](mlir::MlirOp input, mlir::ElementType) {
    return BuildRoundShlo(input, 0);
  };
  return ForeachUnaryOp(self, out_dtypes, std::move(tensor_transform),
                        OpName::kForeachRoundCommon);
}

std::vector<at::Tensor> AtenForeachRound(at::TensorList self) {
  TT_KERNEL(OpName::kForeachRound, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers, ForeachRound(self, out_dtypes));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachRound_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachRound_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachRound(self, std::move(out_dtypes)));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachRsqrt(at::TensorList self) {
  TT_KERNEL(OpName::kForeachRsqrt, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildRsqrtShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachRsqrt_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachRsqrt_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildRsqrtShlo,
                       // Share OpName with AtenForeachRsqrt() as
                       // the underlying Shlo is the same.
                       OpName::kForeachRsqrt));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachSigmoid(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSigmoid, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildSigmoidShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachSigmoid_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSigmoid_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildSigmoidShlo,
                       // Share OpName with AtenForeachSigmoid()
                       // as the underlying Shlo is the same.
                       OpName::kForeachSigmoid));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachSign(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSign, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildSignShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachSign_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSign_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildSignShlo,
                       // Share OpName with AtenForeachSign() as
                       // the underlying Shlo is the same.
                       OpName::kForeachSign));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachSin(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSin, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildSinShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachSin_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSin_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, std::move(out_dtypes), BuildSinShlo,
                                      // Share OpName with AtenForeachSin() as
                                      // the underlying Shlo is the same.
                                      OpName::kForeachSin));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachSinh(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSinh, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildSinhShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachSinh_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSinh_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildSinhShlo,
                       // Share OpName with AtenForeachSinh() as
                       // the underlying Shlo is the same.
                       OpName::kForeachSinh));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachSqrt(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSqrt, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildSqrtShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachSqrt_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachSqrt_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildSqrtShlo,
                       // Share OpName with AtenForeachSqrt() as
                       // the underlying Shlo is the same.
                       OpName::kForeachSqrt));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachTan(at::TensorList self) {
  TT_KERNEL(OpName::kForeachTan, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildTanShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachTan_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachTan_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, std::move(out_dtypes), BuildTanShlo,
                                      // Share OpName with AtenForeachTan() as
                                      // the underlying Shlo is the same.
                                      OpName::kForeachTan));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachTanh(at::TensorList self) {
  TT_KERNEL(OpName::kForeachTanh, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, /*cast_integral_to_float=*/true));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildTanhShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachTanh_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachTanh_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildTanhShlo,
                       // Share OpName with AtenForeachTanh() as
                       // the underlying Shlo is the same.
                       OpName::kForeachTanh));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachTrunc(at::TensorList self) {
  TT_KERNEL(OpName::kForeachTrunc, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, out_dtypes, BuildTruncShlo));
    return ForeachConvertToTensor(result_buffers, out_dtypes);
  });
}

void AtenForeachTrunc_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachTrunc_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_ASSIGN_OR_THROW(
        auto result_buffers,
        ForeachUnaryOp(self, std::move(out_dtypes), BuildTruncShlo,
                       // Share OpName with AtenForeachTrunc() as
                       // the underlying Shlo is the same.
                       OpName::kForeachTrunc));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

void AtenForeachZero_(at::TensorList self) {
  TT_KERNEL(OpName::kForeachZero_, _, (self), {
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    // BuildZeroShlo is not implemented.
    auto tensor_transform = [](mlir::MlirOp input, mlir::ElementType) {
      return MakeConstantLike(input, 0.0);
    };
    TT_ASSIGN_OR_THROW(auto result_buffers,
                       ForeachUnaryOp(self, std::move(out_dtypes),
                                      std::move(tensor_transform)));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(result_buffers, self));
  });
}

std::vector<at::Tensor> AtenForeachAddList(at::TensorList self,
                                           at::TensorList other,
                                           const at::Scalar& alpha) {
  auto promoted_alpha = PromoteScalar(alpha).AvoidPromoting(
      ScalarValue::kOne, ScalarValue::kMinusOne);
  TT_KERNEL(OpName::kForeachAddList, param_keys, (self, other, promoted_alpha),
            {
              TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
              TT_THROW_IF_ERROR(ValidateForeachAddAlpha(self, other, alpha));
              TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, other));

              return ForeachConvertToTensor(
                  ForeachAddList(self, other, std::move(promoted_alpha),
                                 out_dtypes, std::move(param_keys)),
                  out_dtypes);
            });
}

std::vector<at::Tensor> AtenForeachAddScalar(at::TensorList self,
                                             const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachAddScalar, _, (self, promoted_scalar), {
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, scalar));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      const at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    return ForeachConvertToTensor(
        ForeachAddList(
            self, other,
            PromoteScalar(at::Scalar(1.0)).AvoidPromoting(ScalarValue::kOne),
            out_dtypes),
        out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachAddScalarList(
    at::TensorList self, at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachAddScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, scalars));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      const at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    return ForeachConvertToTensor(
        ForeachAddList(
            self, other,
            PromoteScalar(at::Scalar(1.0)).AvoidPromoting(ScalarValue::kOne),
            out_dtypes),
        out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachAddTensor(at::TensorList self,
                                             const at::Tensor& other,
                                             const at::Scalar& alpha) {
  auto promoted_alpha = PromoteScalar(alpha).AvoidPromoting(
      ScalarValue::kOne, ScalarValue::kMinusOne);
  TT_KERNEL(
      OpName::kForeachAddTensor, param_keys, (self, other, promoted_alpha), {
        std::vector<at::Tensor> other_list(self.size(), other);
        TT_THROW_IF_ERROR(ValidateForeachAddAlpha(self, other_list, alpha));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, other_list));
        return ForeachConvertToTensor(
            ForeachAddList(self, other_list, std::move(promoted_alpha),
                           out_dtypes, std::move(param_keys)),
            out_dtypes);
      });
}

void AtenForeachAdd_List(at::TensorList self, at::TensorList other,
                         const at::Scalar& alpha) {
  auto promoted_alpha = PromoteScalar(alpha).AvoidPromoting(
      ScalarValue::kOne, ScalarValue::kMinusOne);
  TT_KERNEL(OpName::kForeachAdd_List, param_keys, (self, other, promoted_alpha),
            {
              TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
              TT_THROW_IF_ERROR(ValidateForeachAddAlpha(self, other, alpha));
              TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
              TT_THROW_IF_ERROR(ForeachAssignToTensor(
                  ForeachAddList(self, other, std::move(promoted_alpha),
                                 out_dtypes, std::move(param_keys)),
                  self, out_dtypes));
            });
}

void AtenForeachAdd_Scalar(at::TensorList self, const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachAdd_Scalar, _, (self, promoted_scalar), {
    TT_THROW_IF_ERROR(ValidateInplaceScalarType(self, scalar));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(
                             InferComputationDtype(self[i].scalar_type())));
      other.push_back(scalar_tensor);
    }
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachAddList(
            self, other,
            PromoteScalar(at::Scalar(1.0)).AvoidPromoting(ScalarValue::kOne),
            out_dtypes),
        self, out_dtypes));
  });
}

void AtenForeachAdd_ScalarList(at::TensorList self,
                               at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachAdd_ScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    TT_THROW_IF_ERROR(ValidateInplaceScalarType(self, scalars));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(
                             InferComputationDtype(self[i].scalar_type())));
      other.push_back(scalar_tensor);
    }
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachAddList(
            self, other,
            PromoteScalar(at::Scalar(1.0)).AvoidPromoting(ScalarValue::kOne),
            out_dtypes),
        self, out_dtypes));
  });
}

void AtenForeachAdd_Tensor(at::TensorList self, const at::Tensor& other,
                           const at::Scalar& alpha) {
  auto promoted_alpha = PromoteScalar(alpha).AvoidPromoting(
      ScalarValue::kOne, ScalarValue::kMinusOne);
  TT_KERNEL(
      OpName::kForeachAdd_Tensor, param_keys, (self, other, promoted_alpha), {
        std::vector<at::Tensor> other_list(self.size(), other);
        TT_THROW_IF_ERROR(ValidateForeachAddAlpha(self, other_list, alpha));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        TT_THROW_IF_ERROR(ForeachAssignToTensor(
            ForeachAddList(self, other_list, std::move(promoted_alpha),
                           out_dtypes, std::move(param_keys)),
            self, out_dtypes));
      });
}

std::vector<at::Tensor> AtenForeachAddcdivScalar(at::TensorList self,
                                                 at::TensorList tensor1,
                                                 at::TensorList tensor2,
                                                 const at::Scalar& value) {
  auto promoted_value = PromoteScalar(value);
  TT_KERNEL(
      OpName::kForeachAddcdivScalar, _,
      (self, tensor1, tensor2, promoted_value), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        // _foreach_div supports two integral tensors, but _foreach_addcdiv
        // doesn't.
        TT_THROW_IF_ERROR(
            ValidatePairwiseAddcdivAtLeastOneNotIntegral(tensor1, tensor2));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> value_list;
        value_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          at::ScalarType scalar_type =
              InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
          TT_ASSIGN_OR_THROW(at::Tensor value_tensor,
                             promoted_value.GetTensor(scalar_type));
          value_list.push_back(value_tensor);
        }
        return ForeachConvertToTensor(
            ForeachAddcdiv(self, tensor1, tensor2, value_list, out_dtypes),
            out_dtypes);
      });
}

std::vector<at::Tensor> AtenForeachAddcdivScalarList(
    at::TensorList self, at::TensorList tensor1, at::TensorList tensor2,
    at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(
      OpName::kForeachAddcdivScalarList, _,
      (self, tensor1, tensor2, promoted_scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
        // _foreach_div supports two integral tensors, but
        // _foreach_addcdiv doesn't.
        TT_THROW_IF_ERROR(
            ValidatePairwiseAddcdivAtLeastOneNotIntegral(tensor1, tensor2));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> value_list;
        value_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          at::ScalarType scalar_type =
              InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
          TT_ASSIGN_OR_THROW(at::Tensor value_tensor,
                             promoted_scalars[i].GetTensor(scalar_type));
          value_list.push_back(value_tensor);
        }
        return ForeachConvertToTensor(
            ForeachAddcdiv(self, tensor1, tensor2, value_list, out_dtypes),
            out_dtypes);
      });
}

std::vector<at::Tensor> AtenForeachAddcdivTensor(at::TensorList self,
                                                 at::TensorList tensor1,
                                                 at::TensorList tensor2,
                                                 const at::Tensor& scalars) {
  TT_KERNEL(
      OpName::kForeachAddcdivTensor, _, (self, tensor1, tensor2, scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        // _foreach_div supports two integral tensors, but _foreach_addcdiv
        // doesn't.
        TT_THROW_IF_ERROR(
            ValidatePairwiseAddcdivAtLeastOneNotIntegral(tensor1, tensor2));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        TT_ASSIGN_OR_THROW(const std::vector<at::Tensor> value_list,
                           MakeValueTensors(scalars, self));
        return ForeachConvertToTensor(
            ForeachAddcdiv(self, tensor1, tensor2, value_list, out_dtypes),
            out_dtypes);
      });
}

void AtenForeachAddcdiv_Scalar(at::TensorList self, at::TensorList tensor1,
                               at::TensorList tensor2,
                               const at::Scalar& value) {
  auto promoted_value = PromoteScalar(value);
  TT_KERNEL(
      OpName::kForeachAddcdiv_Scalar, _,
      (self, tensor1, tensor2, promoted_value), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        // _foreach_div supports two integral tensors, but _foreach_addcdiv
        // doesn't.
        TT_THROW_IF_ERROR(
            ValidatePairwiseAddcdivAtLeastOneNotIntegral(tensor1, tensor2));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> value_list;
        value_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          TT_ASSIGN_OR_THROW(at::Tensor value_tensor,
                             promoted_value.GetTensor(
                                 InferComputationDtype(self[i].scalar_type())));
          value_list.push_back(value_tensor);
        }
        TT_THROW_IF_ERROR(ForeachAssignToTensor(
            ForeachAddcdiv(self, tensor1, tensor2, value_list, out_dtypes),
            self, out_dtypes));
      });
}

void AtenForeachAddcdiv_ScalarList(at::TensorList self, at::TensorList tensor1,
                                   at::TensorList tensor2,
                                   at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(
      OpName::kForeachAddcdiv_ScalarList, _,
      (self, tensor1, tensor2, promoted_scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
        // _foreach_div supports two integral tensors, but
        // _foreach_addcdiv doesn't.
        TT_THROW_IF_ERROR(
            ValidatePairwiseAddcdivAtLeastOneNotIntegral(tensor1, tensor2));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> value_list;
        value_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          TT_ASSIGN_OR_THROW(at::Tensor value_tensor,
                             promoted_scalars[i].GetTensor(
                                 InferComputationDtype(self[i].scalar_type())));
          value_list.push_back(value_tensor);
        }
        TT_THROW_IF_ERROR(ForeachAssignToTensor(
            ForeachAddcdiv(self, tensor1, tensor2, value_list, out_dtypes),
            self, out_dtypes));
      });
}

void AtenForeachAddcdiv_Tensor(at::TensorList self, at::TensorList tensor1,
                               at::TensorList tensor2,
                               const at::Tensor& scalars) {
  TT_KERNEL(
      OpName::kForeachAddcdiv_Tensor, _, (self, tensor1, tensor2, scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        // _foreach_div supports two integral tensors, but _foreach_addcdiv
        // doesn't.
        TT_THROW_IF_ERROR(
            ValidatePairwiseAddcdivAtLeastOneNotIntegral(tensor1, tensor2));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        TT_ASSIGN_OR_THROW(const std::vector<at::Tensor> value_list,
                           MakeValueTensors(scalars, self));
        TT_THROW_IF_ERROR(ForeachAssignToTensor(
            ForeachAddcdiv(self, tensor1, tensor2, value_list, out_dtypes),
            self, out_dtypes));
      });
}

std::vector<at::Tensor> AtenForeachAddcmulScalar(at::TensorList self,
                                                 at::TensorList tensor1,
                                                 at::TensorList tensor2,
                                                 const at::Scalar& value) {
  auto promoted_value = PromoteScalar(value);
  TT_KERNEL(
      OpName::kForeachAddcmulScalar, _,
      (self, tensor1, tensor2, promoted_value), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        // _foreach_mul and _foreach_add supports bool tensors, but
        // _foreach_addcmul doesn't.
        TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> value_list;
        value_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          at::ScalarType scalar_type =
              InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
          TT_ASSIGN_OR_THROW(at::Tensor value_tensor,
                             promoted_value.GetTensor(scalar_type));
          value_list.push_back(value_tensor);
        }
        return ForeachConvertToTensor(
            ForeachAddcmul(self, tensor1, tensor2, value_list, out_dtypes),
            out_dtypes);
      });
}

std::vector<at::Tensor> AtenForeachAddcmulScalarList(
    at::TensorList self, at::TensorList tensor1, at::TensorList tensor2,
    at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(
      OpName::kForeachAddcmulScalarList, _,
      (self, tensor1, tensor2, promoted_scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
        // _foreach_mul and _foreach_add supports bool tensors, but
        // _foreach_addcmul doesn't.
        TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> value_list;
        value_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          at::ScalarType scalar_type =
              InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
          TT_ASSIGN_OR_THROW(at::Tensor value_tensor,
                             promoted_scalars[i].GetTensor(scalar_type));
          value_list.push_back(value_tensor);
        }
        return ForeachConvertToTensor(
            ForeachAddcmul(self, tensor1, tensor2, value_list, out_dtypes),
            out_dtypes);
      });
}

std::vector<at::Tensor> AtenForeachAddcmulTensor(at::TensorList self,
                                                 at::TensorList tensor1,
                                                 at::TensorList tensor2,
                                                 const at::Tensor& scalars) {
  TT_KERNEL(
      OpName::kForeachAddcmulTensor, _, (self, tensor1, tensor2, scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        // _foreach_mul and _foreach_add supports bool tensors, but
        // _foreach_addcmul doesn't.
        TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        TT_ASSIGN_OR_THROW(const std::vector<at::Tensor> value_list,
                           MakeValueTensors(scalars, self));
        return ForeachConvertToTensor(
            ForeachAddcmul(self, tensor1, tensor2, value_list, out_dtypes),
            out_dtypes);
      });
}

void AtenForeachAddcmul_Scalar(at::TensorList self, at::TensorList tensor1,
                               at::TensorList tensor2,
                               const at::Scalar& value) {
  auto promoted_value = PromoteScalar(value);
  TT_KERNEL(
      OpName::kForeachAddcmul_Scalar, _,
      (self, tensor1, tensor2, promoted_value), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        // _foreach_mul and _foreach_add supports bool tensors, but
        // _foreach_addcmul doesn't.
        TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> value_list;
        value_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          TT_ASSIGN_OR_THROW(at::Tensor value_tensor,
                             promoted_value.GetTensor(
                                 InferComputationDtype(self[i].scalar_type())));
          value_list.push_back(value_tensor);
        }
        TT_THROW_IF_ERROR(ForeachAssignToTensor(
            ForeachAddcmul(self, tensor1, tensor2, value_list, out_dtypes),
            self, out_dtypes));
      });
}

void AtenForeachAddcmul_ScalarList(at::TensorList self, at::TensorList tensor1,
                                   at::TensorList tensor2,
                                   at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(
      OpName::kForeachAddcmul_ScalarList, _,
      (self, tensor1, tensor2, promoted_scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
        // _foreach_mul and _foreach_add supports bool tensors, but
        // _foreach_addcmul doesn't.
        TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> value_list;
        value_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          TT_ASSIGN_OR_THROW(at::Tensor value_tensor,
                             promoted_scalars[i].GetTensor(
                                 InferComputationDtype(self[i].scalar_type())));
          value_list.push_back(value_tensor);
        }
        TT_THROW_IF_ERROR(ForeachAssignToTensor(
            ForeachAddcmul(self, tensor1, tensor2, value_list, out_dtypes),
            self, out_dtypes));
      });
}

void AtenForeachAddcmul_Tensor(at::TensorList self, at::TensorList tensor1,
                               at::TensorList tensor2,
                               const at::Tensor& scalars) {
  TT_KERNEL(
      OpName::kForeachAddcmul_Tensor, _, (self, tensor1, tensor2, scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, tensor1, tensor2));
        // _foreach_mul and _foreach_add supports bool tensors, but
        // _foreach_addcmul doesn't.
        TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        TT_ASSIGN_OR_THROW(const std::vector<at::Tensor> value_list,
                           MakeValueTensors(scalars, self));
        TT_THROW_IF_ERROR(ForeachAssignToTensor(
            ForeachAddcmul(self, tensor1, tensor2, value_list, out_dtypes),
            self, out_dtypes));
      });
}

std::vector<at::Tensor> AtenForeachDivList(at::TensorList self,
                                           at::TensorList other) {
  TT_KERNEL(OpName::kForeachDivList, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, other, /*is_div=*/true));
    return ForeachConvertToTensor(ForeachDiv(self, other, out_dtypes),
                                  out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachDivScalar(at::TensorList self,
                                             const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachDivScalar, _, (self, promoted_scalar), {
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, scalar, /*is_div=*/true));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    return ForeachConvertToTensor(ForeachDiv(self, other, out_dtypes),
                                  out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachDivScalarList(
    at::TensorList self, at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachDivScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, scalars, /*is_div=*/true));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    return ForeachConvertToTensor(ForeachDiv(self, other, out_dtypes),
                                  out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachDivTensor(at::TensorList self,
                                             const at::Tensor& other) {
  TT_KERNEL(OpName::kForeachDivTensor, _, (self, other), {
    std::vector<at::Tensor> other_list(self.size(), other);
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, other_list, /*is_div=*/true));
    return ForeachConvertToTensor(ForeachDiv(self, other_list, out_dtypes),
                                  out_dtypes);
  });
}

void AtenForeachDiv_List(at::TensorList self, at::TensorList other) {
  TT_KERNEL(OpName::kForeachDiv_List, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    // In-place division on integral tensors must fail. The result type
    // promotes to float, which cannot be cast back to the integral inputs.
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, other, /*is_div=*/true));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(ForeachDiv(self, other, out_dtypes),
                                            self, out_dtypes));
  });
}

void AtenForeachDiv_Scalar(at::TensorList self, const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachDiv_Scalar, _, (self, promoted_scalar), {
    // In-place division on integral tensors must fail. The result type
    // promotes to float, which cannot be cast back to the integral inputs.
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, scalar, /*is_div=*/true));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    TT_THROW_IF_ERROR(ForeachAssignToTensor(ForeachDiv(self, other, out_dtypes),
                                            self, out_dtypes));
  });
}

void AtenForeachDiv_ScalarList(at::TensorList self,
                               at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachDiv_ScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    // In-place division on integral tensors must fail. The result type
    // promotes to float, which cannot be cast back to the integral inputs.
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, scalars, /*is_div=*/true));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    TT_THROW_IF_ERROR(ForeachAssignToTensor(ForeachDiv(self, other, out_dtypes),
                                            self, out_dtypes));
  });
}

void AtenForeachDiv_Tensor(at::TensorList self, const at::Tensor& other) {
  TT_KERNEL(OpName::kForeachDiv_Tensor, _, (self, other), {
    // In-place division on integral tensors must fail. The result type
    // promotes to float, which cannot be cast back to the integral inputs.
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    std::vector<at::Tensor> other_list(self.size(), other);
    TT_ASSIGN_OR_THROW(auto out_dtypes,
                       GetOutputDtypes(self, other_list, /*is_div=*/true));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachDiv(self, other_list, out_dtypes), self, out_dtypes));
  });
}

std::vector<at::Tensor> AtenForeachLerpList(at::TensorList self,
                                            at::TensorList other,
                                            at::TensorList weight) {
  TT_KERNEL(OpName::kForeachLerpList, _, (self, other, weight), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other, weight));
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    return ForeachConvertToTensor(ForeachLerp(self, other, weight, out_dtypes),
                                  out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachLerpScalar(at::TensorList self,
                                              at::TensorList other,
                                              const at::Scalar& weight) {
  auto promoted_weight = PromoteScalar(weight);
  TT_KERNEL(OpName::kForeachLerpScalar, _, (self, other, promoted_weight), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    std::vector<at::Tensor> weight_list;
    weight_list.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(
          at::Tensor weight_tensor,
          GetForeachLerpWeightTensor(promoted_weight, out_dtypes[i]));
      weight_list.push_back(weight_tensor);
    }
    return ForeachConvertToTensor(
        ForeachLerp(self, other, weight_list, out_dtypes), out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachLerpScalarList(
    at::TensorList self, at::TensorList other,
    at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(
      OpName::kForeachLerpScalarList, _, (self, other, promoted_scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
        TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
        TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> weight_list;
        weight_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          TT_ASSIGN_OR_THROW(
              at::Tensor weight_tensor,
              GetForeachLerpWeightTensor(promoted_scalars[i], out_dtypes[i]));
          weight_list.push_back(weight_tensor);
        }
        return ForeachConvertToTensor(
            ForeachLerp(self, other, weight_list, out_dtypes), out_dtypes);
      });
}

void AtenForeachLerp_List(at::TensorList self, at::TensorList other,
                          at::TensorList weight) {
  TT_KERNEL(OpName::kForeachLerp_List, _, (self, other, weight), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other, weight));
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachLerp(self, other, weight, out_dtypes), self, out_dtypes));
  });
}

void AtenForeachLerp_Scalar(at::TensorList self, at::TensorList other,
                            const at::Scalar& weight) {
  auto promoted_weight = PromoteScalar(weight);
  TT_KERNEL(OpName::kForeachLerp_Scalar, _, (self, other, promoted_weight), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    std::vector<at::Tensor> weight_list;
    weight_list.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(
          at::Tensor weight_tensor,
          GetForeachLerpWeightTensor(promoted_weight, out_dtypes[i]));
      weight_list.push_back(weight_tensor);
    }
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachLerp(self, other, weight_list, out_dtypes), self, out_dtypes));
  });
}

void AtenForeachLerp_ScalarList(at::TensorList self, at::TensorList other,
                                at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(
      OpName::kForeachLerp_ScalarList, _, (self, other, promoted_scalars), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
        TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
        TT_THROW_IF_ERROR(ValidateNotIntegral(self, /* arg_name= */ "self"));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
        std::vector<at::Tensor> weight_list;
        weight_list.reserve(self.size());
        for (size_t i = 0; i < self.size(); ++i) {
          TT_ASSIGN_OR_THROW(
              at::Tensor weight_tensor,
              GetForeachLerpWeightTensor(promoted_scalars[i], out_dtypes[i]));
          weight_list.push_back(weight_tensor);
        }
        TT_THROW_IF_ERROR(ForeachAssignToTensor(
            ForeachLerp(self, other, weight_list, out_dtypes), self,
            out_dtypes));
      });
}

std::vector<at::Tensor> AtenForeachMulList(at::TensorList self,
                                           at::TensorList other) {
  TT_KERNEL(OpName::kForeachMulList, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, other));
    return ForeachConvertToTensor(ForeachMulList(self, other, out_dtypes),
                                  out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachMulScalar(at::TensorList self,
                                             const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachMulScalar, _, (self, promoted_scalar), {
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, scalar));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    return ForeachConvertToTensor(ForeachMulList(self, other, out_dtypes),
                                  out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachMulScalarList(
    at::TensorList self, at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachMulScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, scalars));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    return ForeachConvertToTensor(ForeachMulList(self, other, out_dtypes),
                                  out_dtypes);
  });
}

std::vector<at::Tensor> AtenForeachMulTensor(at::TensorList self,
                                             const at::Tensor& other) {
  TT_KERNEL(OpName::kForeachMulTensor, _, (self, other), {
    std::vector<at::Tensor> other_list(self.size(), other);
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, other_list));
    return ForeachConvertToTensor(ForeachMulList(self, other_list, out_dtypes),
                                  out_dtypes);
  });
}

void AtenForeachMul_List(at::TensorList self, at::TensorList other) {
  TT_KERNEL(OpName::kForeachMul_List, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachMulList(self, other, out_dtypes), self, out_dtypes));
  });
}

void AtenForeachMul_Scalar(at::TensorList self, const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachMul_Scalar, _, (self, promoted_scalar), {
    TT_THROW_IF_ERROR(ValidateInplaceScalarType(self, scalar));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(
                             InferComputationDtype(self[i].scalar_type())));
      other.push_back(scalar_tensor);
    }
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachMulList(self, other, out_dtypes), self, out_dtypes));
  });
}

void AtenForeachMul_ScalarList(at::TensorList self,
                               at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachMul_ScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    TT_THROW_IF_ERROR(ValidateInplaceScalarType(self, scalars));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(
                             InferComputationDtype(self[i].scalar_type())));
      other.push_back(scalar_tensor);
    }
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachMulList(self, other, out_dtypes), self, out_dtypes));
  });
}

void AtenForeachMul_Tensor(at::TensorList self, const at::Tensor& other) {
  TT_KERNEL(OpName::kForeachMul_Tensor, _, (self, other), {
    std::vector<at::Tensor> other_list(self.size(), other);
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self));
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachMulList(self, other_list, out_dtypes), self, out_dtypes));
  });
}

std::vector<at::Tensor> AtenForeachSubList(at::TensorList self,
                                           at::TensorList other,
                                           const at::Scalar& alpha) {
  auto promoted_alpha = PromoteScalar(alpha).AvoidPromoting(
      ScalarValue::kOne, ScalarValue::kMinusOne);
  TT_KERNEL(
      OpName::kForeachSubList, param_keys, (self, other, promoted_alpha), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
        // _foreach_add supports bool, but _foreach_sub does not.
        TT_THROW_IF_ERROR(ValidateNotBool(alpha, /* arg_name= */ "alpha"));
        TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
        TT_THROW_IF_ERROR(ValidateNotBool(other, /* arg_name= */ "other"));
        TT_THROW_IF_ERROR(ValidateForeachAddAlpha(self, other, alpha));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, other));

        return ForeachConvertToTensor(
            ForeachAddList(self, other, std::move(promoted_alpha), out_dtypes,
                           std::move(param_keys), ForeachAddMode::kSub),
            out_dtypes);
      });
}

void AtenForeachSub_List(at::TensorList self, at::TensorList other,
                         const at::Scalar& alpha) {
  auto promoted_alpha = PromoteScalar(alpha).AvoidPromoting(
      ScalarValue::kOne, ScalarValue::kMinusOne);
  TT_KERNEL(
      OpName::kForeachSub_List, param_keys, (self, other, promoted_alpha), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
        // _foreach_add supports bool, but _foreach_sub does not.
        TT_THROW_IF_ERROR(ValidateNotBool(alpha, /* arg_name= */ "alpha"));
        TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
        TT_THROW_IF_ERROR(ValidateNotBool(other, /* arg_name= */ "other"));
        TT_THROW_IF_ERROR(ValidateForeachAddAlpha(self, other, alpha));
        TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, other));

        TT_THROW_IF_ERROR(ForeachAssignToTensor(
            ForeachAddList(self, other, std::move(promoted_alpha), out_dtypes,
                           std::move(param_keys), ForeachAddMode::kSub),
            self, out_dtypes));
      });
}

std::vector<at::Tensor> AtenForeachSubScalar(at::TensorList self,
                                             const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachSubScalar, _, (self, promoted_scalar), {
    TT_THROW_IF_ERROR(ValidateForeachNonEmpty(self));
    // _foreach_add supports bool, but _foreach_sub does not.
    TT_THROW_IF_ERROR(ValidateNotBool(scalar, /* arg_name= */ "scalar"));
    TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, scalar));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      const at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    return ForeachConvertToTensor(
        ForeachAddList(
            self, other,
            PromoteScalar(at::Scalar(-1.0)).AvoidPromoting(ScalarValue::kOne),
            out_dtypes),
        out_dtypes);
  });
}

void AtenForeachSub_Scalar(at::TensorList self, const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachSub_Scalar, _, (self, promoted_scalar), {
    TT_THROW_IF_ERROR(ValidateForeachNonEmpty(self));
    // _foreach_add supports bool, but _foreach_sub does not.
    TT_THROW_IF_ERROR(ValidateNotBool(scalar, /* arg_name= */ "scalar"));
    TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
    // TODO(cbasile): Add ValidateInplaceScalarType so incompatible scalar
    // dtypes (e.g. complex scalar into real tensor) are rejected to match CUDA.
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, scalar));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      const at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachAddList(
            self, other,
            PromoteScalar(at::Scalar(-1.0)).AvoidPromoting(ScalarValue::kOne),
            out_dtypes),
        self, out_dtypes));
  });
}

std::vector<at::Tensor> AtenForeachSubScalarList(
    at::TensorList self, at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachSubScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    // _foreach_add supports bool, but _foreach_sub does not.
    TT_THROW_IF_ERROR(ValidateNotBool(scalars, /* arg_name= */ "scalars"));
    TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, scalars));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      const at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    return ForeachConvertToTensor(
        ForeachAddList(
            self, other,
            PromoteScalar(at::Scalar(-1.0)).AvoidPromoting(ScalarValue::kOne),
            out_dtypes),
        out_dtypes);
  });
}

void AtenForeachSub_ScalarList(at::TensorList self,
                               at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachSub_ScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    // _foreach_add supports bool, but _foreach_sub does not.
    TT_THROW_IF_ERROR(ValidateNotBool(scalars, /* arg_name= */ "scalars"));
    TT_THROW_IF_ERROR(ValidateNotBool(self, /* arg_name= */ "self"));
    // TODO(cbasile): Add ValidateInplaceScalarType so incompatible scalar
    // dtypes (e.g. complex scalar into real tensor) are rejected to match CUDA.
    TT_ASSIGN_OR_THROW(auto out_dtypes, GetOutputDtypes(self, scalars));
    std::vector<at::Tensor> other;
    other.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      const at::ScalarType scalar_type =
          InferComputationDtype(ConvertTo<at::ScalarType>(out_dtypes[i]));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(scalar_type));
      other.push_back(scalar_tensor);
    }
    TT_THROW_IF_ERROR(ForeachAssignToTensor(
        ForeachAddList(
            self, other,
            PromoteScalar(at::Scalar(-1.0)).AvoidPromoting(ScalarValue::kOne),
            out_dtypes),
        self, out_dtypes));
  });
}

absl::StatusOr<at::Tensor> AtenClampMax(const at::Tensor& self,
                                        const at::Tensor& other) {
  TT_ASSIGN_OR_RETURN(const Dimensions out_dims,
                      InferSize(self.sizes(), other.sizes()));
  const at::ScalarType out_dtype = at::result_type(self, other);
  TT_ASSIGN_OR_RETURN(at::Tensor out,
                      MakeEmptyTensor(out_dims, out_dtype, self.device()));
  AtenClampMaxTensorOut(self, other, out);
  return out;
}

absl::StatusOr<at::Tensor> AtenClampMax(const at::Tensor& self,
                                        PromotedScalar& other) {
  TT_ASSIGN_OR_RETURN(
      at::Tensor other_tensor,
      other.GetTensor(InferComputationDtype(self.scalar_type())));
  TT_ASSIGN_OR_RETURN(
      at::Tensor out,
      MakeEmptyTensor(self.sizes(), self.scalar_type(), self.device()));
  AtenClampMaxTensorOut(self, other_tensor, out);
  return out;
}

std::vector<at::Tensor> AtenForeachClampMaxScalar(at::TensorList self,
                                                  const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachClampMaxScalar, _, (self, promoted_scalar), {
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (const auto& tensor : self) {
      TT_ASSIGN_OR_THROW(
          const at::ScalarType out_dtype,
          ForeachScalarResultType(tensor, promoted_scalar.scalar()));
      TT_ASSIGN_OR_THROW(auto out,
                         AtenClampMax(tensor.to(out_dtype), promoted_scalar));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachClampMax_Scalar(at::TensorList self, const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachClampMax_Scalar, _, (self, promoted_scalar), {
    TT_THROW_IF_ERROR(ValidateForeachNonEmpty(self));
    TT_THROW_IF_ERROR(ValidateForeachClampInplaceScalar(self, scalar));
    for (const auto& tensor : self) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(
                             InferComputationDtype(tensor.scalar_type())));
      AtenClampMaxTensorOut(tensor, scalar_tensor,
                            const_cast<at::Tensor&>(tensor));
    }
  });
}

std::vector<at::Tensor> AtenForeachClampMaxList(at::TensorList self,
                                                at::TensorList other) {
  TT_KERNEL(OpName::kForeachClampMaxList, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(auto out, AtenClampMax(self[i], other[i]));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachClampMax_List(at::TensorList self, at::TensorList other) {
  TT_KERNEL(OpName::kForeachClampMax_List, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    for (size_t i = 0; i < self.size(); ++i) {
      AtenClampMaxTensorOut(self[i], other[i],
                            const_cast<at::Tensor&>(self[i]));
    }
  });
}

std::vector<at::Tensor> AtenForeachClampMaxScalarList(
    at::TensorList self, at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachClampMaxScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(
          const at::ScalarType out_dtype,
          ForeachScalarResultType(self[i], promoted_scalars[i].scalar()));
      TT_ASSIGN_OR_THROW(
          auto out, AtenClampMax(self[i].to(out_dtype), promoted_scalars[i]));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachClampMax_ScalarList(at::TensorList self,
                                    at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachClampMax_ScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    TT_THROW_IF_ERROR(ValidateForeachClampInplaceScalar(self, scalars));
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(
                             InferComputationDtype(self[i].scalar_type())));
      AtenClampMaxTensorOut(self[i], scalar_tensor,
                            const_cast<at::Tensor&>(self[i]));
    }
  });
}

absl::StatusOr<at::Tensor> AtenClampMin(const at::Tensor& self,
                                        const at::Tensor& other) {
  TT_ASSIGN_OR_RETURN(const Dimensions out_dims,
                      InferSize(self.sizes(), other.sizes()));
  const at::ScalarType out_dtype = at::result_type(self, other);
  TT_ASSIGN_OR_RETURN(at::Tensor out,
                      MakeEmptyTensor(out_dims, out_dtype, self.device()));
  AtenClampMinTensorOut(self, other, out);
  return out;
}

absl::StatusOr<at::Tensor> AtenClampMin(const at::Tensor& self,
                                        PromotedScalar& other) {
  TT_ASSIGN_OR_RETURN(
      at::Tensor other_tensor,
      other.GetTensor(InferComputationDtype(self.scalar_type())));
  TT_ASSIGN_OR_RETURN(
      at::Tensor out,
      MakeEmptyTensor(self.sizes(), self.scalar_type(), self.device()));
  AtenClampMinTensorOut(self, other_tensor, out);
  return out;
}

std::vector<at::Tensor> AtenForeachClampMinScalar(at::TensorList self,
                                                  const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachClampMinScalar, _, (self, promoted_scalar), {
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (const auto& tensor : self) {
      TT_ASSIGN_OR_THROW(
          const at::ScalarType out_dtype,
          ForeachScalarResultType(tensor, promoted_scalar.scalar()));
      TT_ASSIGN_OR_THROW(auto out,
                         AtenClampMin(tensor.to(out_dtype), promoted_scalar));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachClampMin_Scalar(at::TensorList self, const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachClampMin_Scalar, _, (self, promoted_scalar), {
    TT_THROW_IF_ERROR(ValidateForeachNonEmpty(self));
    TT_THROW_IF_ERROR(ValidateForeachClampInplaceScalar(self, scalar));
    for (const auto& tensor : self) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(
                             InferComputationDtype(tensor.scalar_type())));
      AtenClampMinTensorOut(tensor, scalar_tensor,
                            const_cast<at::Tensor&>(tensor));
    }
  });
}

std::vector<at::Tensor> AtenForeachClampMinList(at::TensorList self,
                                                at::TensorList other) {
  TT_KERNEL(OpName::kForeachClampMinList, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(auto out, AtenClampMin(self[i], other[i]));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachClampMin_List(at::TensorList self, at::TensorList other) {
  TT_KERNEL(OpName::kForeachClampMin_List, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    for (size_t i = 0; i < self.size(); ++i) {
      AtenClampMinTensorOut(self[i], other[i],
                            const_cast<at::Tensor&>(self[i]));
    }
  });
}

std::vector<at::Tensor> AtenForeachClampMinScalarList(
    at::TensorList self, at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachClampMinScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(
          const at::ScalarType out_dtype,
          ForeachScalarResultType(self[i], promoted_scalars[i].scalar()));
      TT_ASSIGN_OR_THROW(
          auto out, AtenClampMin(self[i].to(out_dtype), promoted_scalars[i]));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachClampMin_ScalarList(at::TensorList self,
                                    at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachClampMin_ScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    TT_THROW_IF_ERROR(ValidateForeachClampInplaceScalar(self, scalars));
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(
                             InferComputationDtype(self[i].scalar_type())));
      AtenClampMinTensorOut(self[i], scalar_tensor,
                            const_cast<at::Tensor&>(self[i]));
    }
  });
}

namespace {

// Returns whether `tensor` is a TPU tensor with concrete sizes whose storage's
// buffer (or any deferred op producing it) has a static on-device shape.
bool IsStaticTpuTensor(const at::Tensor& tensor) {
  if (!IsPrivateUse1Device(tensor) || !tensor.has_storage() ||
      tensor.unsafeGetTensorImpl()->has_symbolic_sizes_strides()) {
    return false;
  }
  const absl::StatusOr<DeviceBufferRef> base = PeekBaseBuffer(tensor);
  return base.ok() && !base->may_have_dynamic_on_device_shape();
}

// If `self` are contiguous views that tile one contiguous range of a single
// TPU storage, in order, and each `src[i]` is a TPU tensor of the same shape
// that doesn't alias that storage, returns a 1-D view of the range. Otherwise
// returns std::nullopt.
//
// FSDP2 copies its sharded parameters into split views of one flat buffer this
// way (its all-gather copy-in and mixed-precision cast). Copied one at a time,
// each partial write to the flat buffer is a separate program that rebuilds
// the whole buffer.
//
// Tensors that may have bounded-dynamic shapes, and shell dtypes, take the
// per-tensor path. That path handles FP4's packing (its buffer has twice its
// PyTorch numel) and rejects casts with no defined conversion.
std::optional<at::Tensor> TiledDestinationRange(at::TensorList self,
                                                at::TensorList src) {
  if (self.size() < 2) {
    return std::nullopt;
  }
  const at::Tensor& first = self[0];
  const at::ScalarType dtype = first.scalar_type();
  if (dtype == at::ScalarType::Bool || IsShellDtype(dtype) ||
      !IsStaticTpuTensor(first)) {
    return std::nullopt;
  }
  int64_t offset = first.storage_offset();
  for (size_t i = 0; i < self.size(); ++i) {
    const at::Tensor& dst = self[i];
    const at::Tensor& s = src[i];
    if (!IsStaticTpuTensor(dst) || !IsStaticTpuTensor(s) ||
        IsShellDtype(s.scalar_type()) ||
        !ValidateShellDtypeCast(s.scalar_type(), dtype).ok() ||
        !dst.is_contiguous() || dst.is_conj() || dst.is_neg() || s.is_conj() ||
        s.is_neg() || dst.scalar_type() != dtype ||
        !dst.storage().is_alias_of(first.storage()) ||
        dst.storage_offset() != offset || dst.sizes() != s.sizes() ||
        s.is_alias_of(first)) {
      return std::nullopt;
    }
    offset += dst.numel();
  }
  const int64_t numel = offset - first.storage_offset();
  if (numel == 0) {
    return std::nullopt;
  }
  return first.as_strided({numel}, {1}, first.storage_offset());
}

// Builds the flattened, cast and concatenated sources. With `skip_first`, the
// first input is the destination range (passed only so that the write counts
// as in-place and donates the storage's buffer) and is not read.
auto MakeConcatSourcesOpBuilder(mlir::ElementType out_dtype, bool skip_first) {
  return [out_dtype, skip_first](
             absl::Span<mlir::MlirOp> inputs,
             mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
    std::vector<mlir::MlirOp> pieces;
    pieces.reserve(inputs.size());
    for (size_t i = skip_first ? 1 : 0; i < inputs.size(); ++i) {
      const mlir::RankedTensorType type = GetTensorTypeOrDie(inputs[i]);
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=dynamic inputs aren't tiled
          type.hasStaticShape(), error::kInternal)
          << "expected static input shapes, got " << ToString(mlir::Type(type));
      const int64_t numel = type.getNumElements();
      if (numel == 0) {
        continue;
      }
      // Like copy_, allow casts that type promotion wouldn't (e.g. float to
      // int, or complex to real).
      TT_ASSIGN_OR_RETURN(
          mlir::MlirOp piece,
          ComplexSafeConvertElementType(
              mlir::stablehlo::Reshape(inputs[i], {numel}), out_dtype));
      pieces.push_back(piece);
    }
    return mlir::stablehlo::Concatenate(builder, pieces, 0);
  };
}

}  // namespace

void AtenForeachCopy_(at::TensorList self, at::TensorList src,
                      bool non_blocking) {
  TT_KERNEL(
      OpName::kForeachCopy_, param_keys,
      (self, src, IgnoreInCacheKey(non_blocking, "Delegates to AtenCopy_")), {
        TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, src));
        if (std::optional<at::Tensor> range =
                TiledDestinationRange(self, src)) {
          // One program writes every source into the range.
          TT_ASSIGN_OR_THROW(
              const mlir::ElementType out_dtype,
              ConvertTo<mlir::ElementType>(range->scalar_type()));
          const int64_t out_dims[] = {range->numel()};
          const bool full_overwrite =
              range->storage_offset() == 0 &&
              range->nbytes() == range->storage().nbytes();
          TT_THROW_IF_ERROR(
              param_keys.SetParam("full_overwrite", full_overwrite));
          if (full_overwrite) {
            // The range replaces the storage's buffer entirely.
            TT_ASSIGN_OR_THROW(
                DeviceBufferRef result,
                DispatchOp<kDynamicSize>(
                    MakeConcatSourcesOpBuilder(out_dtype, /*skip_first=*/false),
                    src.vec(),  // VEC_OK
                    {.out_dtype = out_dtype,
                     .out_dims = out_dims,
                     .op_param_cache_keys = std::move(param_keys)}));
            TT_THROW_IF_ERROR(
                AssignBufferToAtTensor(std::move(result), *range));
          } else {
            // Passing the range as an input makes this an in-place write of
            // it, so DispatchOpOut can donate the storage's buffer and update
            // the range in place instead of rebuilding the whole buffer.
            std::vector<at::Tensor> inputs;
            inputs.reserve(src.size() + 1);
            inputs.push_back(*range);
            inputs.insert(inputs.end(), src.begin(), src.end());
            TT_THROW_IF_ERROR(DispatchOpOut<kDynamicSize>(
                MakeConcatSourcesOpBuilder(out_dtype, /*skip_first=*/true),
                inputs, *range,
                {.out_dtype = out_dtype,
                 .out_dims = out_dims,
                 .op_param_cache_keys = std::move(param_keys)}));
          }
          // The write bumped range's version counter, which as a view of
          // self[0] is self[0]'s. Bump the rest as per-tensor copy_ would:
          // destinations sharing the storage can still have their own
          // counters (e.g. .data views), and autograd checks them.
          for (size_t i = 1; i < self.size(); ++i) {
            self[i].unsafeGetTensorImpl()->bump_version();
          }
          return;
        }
        for (size_t i = 0; i < self.size(); ++i) {
          AtenCopy_(const_cast<at::Tensor&>(self[i]), src[i], non_blocking);
        }
      });
}

std::vector<at::Tensor> AtenForeachNormScalar(
    at::TensorList self, const at::Scalar& ord,
    const std::optional<c10::ScalarType> dtype) {
  PromotedScalar promoted_ord = PromoteScalar(ord);
  TT_KERNEL(
      OpName::kForeachNormScalar, param_keys,
      (self, promoted_ord,
       IgnoreInCacheKey(dtype, "Output dtype is in GraphSignature")),
      {
        TT_THROW_IF_ERROR(ValidateForeachNormInputs(self, ord, dtype));
        if (self.empty()) {
          return {};
        }
        TT_THROW_IF_ERROR(param_keys.SetParam("ord", ord));

        const size_t num_tensors = self.size();
        const double ord_val = ord.toDouble();

        DtypeVec out_dtypes;
        out_dtypes.reserve(num_tensors);
        std::vector<absl::Span<const int64_t>> out_dims_list(num_tensors);
        std::vector<at::Tensor> inputs;
        // Reserve one extra slot at the end for the promoted `ord` tensor.
        inputs.reserve(num_tensors + 1);
        inputs.insert(inputs.end(), self.begin(), self.end());

        for (const auto& tensor : self) {
          const at::ScalarType out_scalar_type =
              at::toRealValueType(dtype.value_or(tensor.scalar_type()));
          TT_ASSIGN_OR_THROW(const mlir::ElementType out_element_type,
                             ConvertTo<mlir::ElementType>(out_scalar_type));
          out_dtypes.push_back(out_element_type);
        }
        TT_ASSIGN_OR_THROW(const at::Tensor ord_tensor,
                           promoted_ord.GetTensor());
        inputs.push_back(ord_tensor);

        const auto op_builder = [num_tensors, ord_val, out_dtypes](
                                    absl::Span<mlir::MlirOp> inputs,
                                    mlir::MlirBuilder& builder)
            -> absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> {
          mlir::SmallVector<mlir::MlirOp> results;
          results.reserve(num_tensors);
          mlir::MlirOp ord_op = inputs[num_tensors];
          for (size_t i = 0; i < num_tensors; ++i) {
            mlir::MlirOp self_op = inputs[i];
            const mlir::RankedTensorType self_type =
                GetTensorTypeOrDie(self_op);
            if (self_type.hasStaticShape() && self_type.getNumElements() == 0) {
              results.push_back(
                  MakeScalarConstant(builder, 0.0, out_dtypes[i]));
              continue;
            }
            const Dimensions reduce_dims = GetAllDimensions(self_op);
            TT_ASSIGN_OR_RETURN(
                mlir::MlirOp res,
                BuildPNormShlo(self_op, ord_op, ord_val, reduce_dims,
                               ReductionMode::kDropDims, out_dtypes[i]));
            results.push_back(res);
          }
          return results;
        };

        DispatchOpOptions<kDynamicSize> options = {
            .out_dtypes = out_dtypes,
            .out_dims_list = out_dims_list,
            .op_param_cache_keys = std::move(param_keys),
        };
        TT_ASSIGN_OR_THROW(std::vector<DeviceBufferRef> result_buffers,
                           DispatchForeach(self, op_builder, std::move(inputs),
                                           std::move(options)));
        return ForeachConvertToTensor(std::move(result_buffers), out_dtypes);
      });
}

std::vector<at::Tensor> AtenForeachMax(at::TensorList self) {
  TT_KERNEL(OpName::kForeachMax, _, (self), {
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (const auto& tensor : self) {
      auto out = AtenMax(tensor);
      result.push_back(out);
    }
    return result;
  });
}

absl::StatusOr<at::Tensor> AtenMaximum(const at::Tensor& self,
                                       const at::Tensor& other) {
  TT_ASSIGN_OR_RETURN(const Dimensions out_dims,
                      InferSize(self.sizes(), other.sizes()));
  const at::ScalarType out_dtype = at::result_type(self, other);
  TT_ASSIGN_OR_RETURN(at::Tensor out,
                      MakeEmptyTensor(out_dims, out_dtype, self.device()));
  AtenMaximumOut(self, other, out);
  return out;
}

std::vector<at::Tensor> AtenForeachMaximumScalar(at::TensorList self,
                                                 const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachMaximumScalar, _, (self, promoted_scalar), {
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (const auto& tensor : self) {
      TT_ASSIGN_OR_THROW(
          const at::ScalarType out_dtype,
          ForeachScalarResultType(tensor, promoted_scalar.scalar()));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(out_dtype));
      TT_ASSIGN_OR_THROW(auto out,
                         AtenMaximum(tensor.to(out_dtype), scalar_tensor));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachMaximum_Scalar(at::TensorList self, const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachMaximum_Scalar, _, (self, promoted_scalar), {
    TT_THROW_IF_ERROR(ValidateForeachNonEmpty(self));
    TT_THROW_IF_ERROR(ValidateForeachClampInplaceScalar(self, scalar));
    for (const auto& tensor : self) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(
                             InferComputationDtype(tensor.scalar_type())));
      AtenMaximumOut(tensor, scalar_tensor, const_cast<at::Tensor&>(tensor));
    }
  });
}

std::vector<at::Tensor> AtenForeachMaximumList(at::TensorList self,
                                               at::TensorList other) {
  TT_KERNEL(OpName::kForeachMaximumList, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(auto out, AtenMaximum(self[i], other[i]));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachMaximum_List(at::TensorList self, at::TensorList other) {
  TT_KERNEL(OpName::kForeachMaximum_List, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    for (size_t i = 0; i < self.size(); ++i) {
      AtenMaximumOut(self[i], other[i], const_cast<at::Tensor&>(self[i]));
    }
  });
}

std::vector<at::Tensor> AtenForeachMaximumScalarList(
    at::TensorList self, at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachMaximumScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(
          const at::ScalarType out_dtype,
          ForeachScalarResultType(self[i], promoted_scalars[i].scalar()));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(out_dtype));
      TT_ASSIGN_OR_THROW(auto out,
                         AtenMaximum(self[i].to(out_dtype), scalar_tensor));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachMaximum_ScalarList(at::TensorList self,
                                   at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachMaximum_ScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    TT_THROW_IF_ERROR(ValidateForeachClampInplaceScalar(self, scalars));
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(
                             InferComputationDtype(self[i].scalar_type())));
      AtenMaximumOut(self[i], scalar_tensor, const_cast<at::Tensor&>(self[i]));
    }
  });
}

absl::StatusOr<at::Tensor> AtenMinimum(const at::Tensor& self,
                                       const at::Tensor& other) {
  TT_ASSIGN_OR_RETURN(const Dimensions out_dims,
                      InferSize(self.sizes(), other.sizes()));
  const at::ScalarType out_dtype = at::result_type(self, other);
  TT_ASSIGN_OR_RETURN(at::Tensor out,
                      MakeEmptyTensor(out_dims, out_dtype, self.device()));
  AtenMinimumOut(self, other, out);
  return out;
}

std::vector<at::Tensor> AtenForeachMinimumScalar(at::TensorList self,
                                                 const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachMinimumScalar, _, (self, promoted_scalar), {
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (const auto& tensor : self) {
      TT_ASSIGN_OR_THROW(
          const at::ScalarType out_dtype,
          ForeachScalarResultType(tensor, promoted_scalar.scalar()));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(out_dtype));
      TT_ASSIGN_OR_THROW(auto out,
                         AtenMinimum(tensor.to(out_dtype), scalar_tensor));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachMinimum_Scalar(at::TensorList self, const at::Scalar& scalar) {
  auto promoted_scalar = PromoteScalar(scalar);
  TT_KERNEL(OpName::kForeachMinimum_Scalar, _, (self, promoted_scalar), {
    TT_THROW_IF_ERROR(ValidateForeachNonEmpty(self));
    TT_THROW_IF_ERROR(ValidateForeachClampInplaceScalar(self, scalar));
    for (const auto& tensor : self) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalar.GetTensor(
                             InferComputationDtype(tensor.scalar_type())));
      AtenMinimumOut(tensor, scalar_tensor, const_cast<at::Tensor&>(tensor));
    }
  });
}

std::vector<at::Tensor> AtenForeachMinimumList(at::TensorList self,
                                               at::TensorList other) {
  TT_KERNEL(OpName::kForeachMinimumList, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(auto out, AtenMinimum(self[i], other[i]));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachMinimum_List(at::TensorList self, at::TensorList other) {
  TT_KERNEL(OpName::kForeachMinimum_List, _, (self, other), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, other));
    for (size_t i = 0; i < self.size(); ++i) {
      AtenMinimumOut(self[i], other[i], const_cast<at::Tensor&>(self[i]));
    }
  });
}

std::vector<at::Tensor> AtenForeachMinimumScalarList(
    at::TensorList self, at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachMinimumScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(
          const at::ScalarType out_dtype,
          ForeachScalarResultType(self[i], promoted_scalars[i].scalar()));
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(out_dtype));
      TT_ASSIGN_OR_THROW(auto out,
                         AtenMinimum(self[i].to(out_dtype), scalar_tensor));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachMinimum_ScalarList(at::TensorList self,
                                   at::ArrayRef<at::Scalar> scalars) {
  auto promoted_scalars = PromoteScalar(scalars);
  TT_KERNEL(OpName::kForeachMinimum_ScalarList, _, (self, promoted_scalars), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, scalars));
    TT_THROW_IF_ERROR(ValidateForeachClampInplaceScalar(self, scalars));
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_scalars[i].GetTensor(
                             InferComputationDtype(self[i].scalar_type())));
      AtenMinimumOut(self[i], scalar_tensor, const_cast<at::Tensor&>(self[i]));
    }
  });
}

absl::StatusOr<at::Tensor> AtenPow(const at::Tensor& self,
                                   const at::Tensor& exponent) {
  const at::ScalarType result_type = at::result_type(self, exponent);
  TT_ASSIGN_OR_RETURN(at::Tensor out, MakeEmptyTensor(self.sizes(), result_type,
                                                      self.device()));
  AtenPowTensorTensorOut(self, exponent, out);
  return out;
}

absl::StatusOr<at::Tensor> AtenPow(const at::Tensor& self,
                                   const at::Scalar& exponent) {
  const at::ScalarType result_type = at::result_type(self, exponent);
  TT_ASSIGN_OR_RETURN(at::Tensor out, MakeEmptyTensor(self.sizes(), result_type,
                                                      self.device()));
  AtenPowTensorScalarOut(self, exponent, out);
  return out;
}

absl::StatusOr<at::Tensor> AtenPow(const at::Scalar& self,
                                   const at::Tensor& exponent) {
  const at::ScalarType result_type = at::result_type(self, exponent);
  TT_ASSIGN_OR_RETURN(
      at::Tensor out,
      MakeEmptyTensor(exponent.sizes(), result_type, exponent.device()));
  AtenPowScalarOut(self, exponent, out);
  return out;
}

namespace {

absl::Status ValidateForeachPowScalarExponent(const at::Tensor& self,
                                              const at::Scalar& exponent) {
  TT_RET_CHECK(
      !(c10::isIntegralType(self.scalar_type(), /*includeBool=*/true) &&
        exponent.isIntegral(/*includeBool=*/true) && exponent.toLong() < 0),
      error::kInvalidArgument)
      << "integers to negative integer powers are not allowed";
  return absl::OkStatus();
}

absl::Status ValidateForeachPowScalarExponent(at::TensorList self,
                                              const at::Scalar& exponent) {
  for (const auto& tensor : self) {
    TT_RETURN_IF_ERROR(ValidateForeachPowScalarExponent(tensor, exponent));
  }
  return absl::OkStatus();
}

absl::Status ValidateForeachPowScalarExponent(
    at::TensorList self, at::ArrayRef<at::Scalar> exponent) {
  for (size_t i = 0; i < self.size(); ++i) {
    TT_RETURN_IF_ERROR(ValidateForeachPowScalarExponent(self[i], exponent[i]));
  }
  return absl::OkStatus();
}

}  // namespace

std::vector<at::Tensor> AtenForeachPowList(at::TensorList self,
                                           at::TensorList exponent) {
  TT_KERNEL(OpName::kForeachPowList, _, (self, exponent), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, exponent));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(auto out, AtenPow(self[i], exponent[i]));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachPow_List(at::TensorList self, at::TensorList exponent) {
  TT_KERNEL(OpName::kForeachPow_List, _, (self, exponent), {
    TT_THROW_IF_ERROR(ValidateForeachTensorLists(self, exponent));
    for (size_t i = 0; i < self.size(); ++i) {
      AtenPowTensorTensorOut(self[i], exponent[i],
                             const_cast<at::Tensor&>(self[i]));
    }
  });
}

std::vector<at::Tensor> AtenForeachPowScalar(at::TensorList self,
                                             const at::Scalar& exponent) {
  auto promoted_exponent = PromoteScalar(exponent);
  TT_KERNEL(OpName::kForeachPowScalar, _, (self, promoted_exponent), {
    TT_THROW_IF_ERROR(ValidateForeachNonEmpty(self));
    TT_THROW_IF_ERROR(ValidateForeachPowScalarExponent(self, exponent));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (const auto& tensor : self) {
      const at::ScalarType out_dtype =
          at::result_type(tensor, promoted_exponent.scalar());
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_exponent.GetTensor(out_dtype));
      TT_ASSIGN_OR_THROW(
          at::Tensor out,
          MakeEmptyTensor(tensor.sizes(), out_dtype, tensor.device()));
      TT_THROW_IF_ERROR(
          BinaryOpOut(tensor, scalar_tensor, out, BuildPowShlo,
                      {.op_name = OpName::kPowOut,
                       .op_param_cache_keys = OpParamCacheKeys::Empty()}));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachPow_Scalar(at::TensorList self, const at::Scalar& exponent) {
  auto promoted_exponent = PromoteScalar(exponent);
  TT_KERNEL(OpName::kForeachPow_Scalar, _, (self, promoted_exponent), {
    TT_THROW_IF_ERROR(ValidateForeachNonEmpty(self));
    TT_THROW_IF_ERROR(ValidateInplaceScalarType(self, exponent));
    TT_THROW_IF_ERROR(ValidateForeachPowScalarExponent(self, exponent));
    for (const auto& tensor : self) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_exponent.GetTensor(tensor.scalar_type()));
      TT_THROW_IF_ERROR(BinaryOpOut(
          tensor, scalar_tensor, const_cast<at::Tensor&>(tensor), BuildPowShlo,
          {.op_name = OpName::kPowOut,
           .op_param_cache_keys = OpParamCacheKeys::Empty()}));
    }
  });
}

std::vector<at::Tensor> AtenForeachPowScalarList(
    at::TensorList self, at::ArrayRef<at::Scalar> exponent) {
  auto promoted_exponent = PromoteScalar(exponent);
  TT_KERNEL(OpName::kForeachPowScalarList, _, (self, promoted_exponent), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, exponent));
    TT_THROW_IF_ERROR(ValidateForeachPowScalarExponent(self, exponent));
    std::vector<at::Tensor> result;
    result.reserve(self.size());
    for (size_t i = 0; i < self.size(); ++i) {
      const at::ScalarType out_dtype =
          at::result_type(self[i], promoted_exponent[i].scalar());
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_exponent[i].GetTensor(out_dtype));
      TT_ASSIGN_OR_THROW(
          at::Tensor out,
          MakeEmptyTensor(self[i].sizes(), out_dtype, self[i].device()));
      TT_THROW_IF_ERROR(
          BinaryOpOut(self[i], scalar_tensor, out, BuildPowShlo,
                      {.op_name = OpName::kPowOut,
                       .op_param_cache_keys = OpParamCacheKeys::Empty()}));
      result.push_back(out);
    }
    return result;
  });
}

void AtenForeachPow_ScalarList(at::TensorList self,
                               at::ArrayRef<at::Scalar> exponent) {
  auto promoted_exponent = PromoteScalar(exponent);
  TT_KERNEL(OpName::kForeachPow_ScalarList, _, (self, promoted_exponent), {
    TT_THROW_IF_ERROR(ValidateForeachScalarList(self, exponent));
    TT_THROW_IF_ERROR(ValidateInplaceScalarType(self, exponent));
    TT_THROW_IF_ERROR(ValidateForeachPowScalarExponent(self, exponent));
    for (size_t i = 0; i < self.size(); ++i) {
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_exponent[i].GetTensor(self[i].scalar_type()));
      TT_THROW_IF_ERROR(
          BinaryOpOut(self[i], scalar_tensor, const_cast<at::Tensor&>(self[i]),
                      BuildPowShlo,
                      {.op_name = OpName::kPowOut,
                       .op_param_cache_keys = OpParamCacheKeys::Empty()}));
    }
  });
}

std::vector<at::Tensor> AtenForeachPowScalarAndTensor(const at::Scalar& self,
                                                      at::TensorList exponent) {
  auto promoted_self = PromoteScalar(self);
  TT_KERNEL(OpName::kForeachPowScalarAndTensor, _, (promoted_self, exponent), {
    TT_THROW_IF_ERROR(ValidateForeachNonEmpty(exponent));
    std::vector<at::Tensor> result;
    result.reserve(exponent.size());
    for (const auto& tensor : exponent) {
      const at::ScalarType out_dtype =
          at::result_type(promoted_self.scalar(), tensor);
      TT_CHECK_THROW(out_dtype != at::ScalarType::Bool,
                     error::kPythonNotImplementedError)
          << "not implemented for " << ToString(out_dtype);
      TT_ASSIGN_OR_THROW(at::Tensor scalar_tensor,
                         promoted_self.GetTensor(out_dtype));
      TT_ASSIGN_OR_THROW(
          at::Tensor out,
          MakeEmptyTensor(tensor.sizes(), out_dtype, tensor.device()));
      TT_THROW_IF_ERROR(
          BinaryOpOut(scalar_tensor, tensor, out, BuildPowShlo,
                      {.op_name = OpName::kPowOut,
                       .op_param_cache_keys = OpParamCacheKeys::Empty()}));
      result.push_back(out);
    }
    return result;
  });
}

}  // namespace torch_tpu
