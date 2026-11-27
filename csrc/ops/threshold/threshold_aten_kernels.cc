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

#include "csrc/ops/threshold/threshold_aten_kernels.h"

#include <string_view>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Scalar.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/result_type.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/ops/binary.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/where/where.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

absl::StatusOr<mlir::MlirOp> BuildThresholdShlo(mlir::MlirOp input,
                                                mlir::MlirOp threshold,
                                                mlir::MlirOp value,
                                                mlir::ElementType out_dtype) {
  TT_ASSIGN_OR_RETURN(auto condition, BuildLeShlo(input, threshold));
  TT_ASSIGN_OR_RETURN(auto input_dtype, GetElementType(input));
  TT_ASSIGN_OR_RETURN(auto result,
                      BuildWhereShlo(condition, value, input, input_dtype));
  return CastIfNeeded(result, out_dtype);
}

absl::StatusOr<mlir::MlirOp> BuildThresholdBackwardShlo(
    mlir::MlirOp grad_output, mlir::MlirOp self, mlir::MlirOp threshold,
    mlir::ElementType compute_dtype, mlir::ElementType out_dtype) {
  TT_ASSIGN_OR_RETURN(grad_output, CastIfNeeded(grad_output, compute_dtype));
  TT_ASSIGN_OR_RETURN(self, CastIfNeeded(self, compute_dtype));
  TT_ASSIGN_OR_RETURN((auto [bcast_grad_output, bcast_self]),
                      ApplyBroadcastIfNeeded(grad_output, self));
  TT_ASSIGN_OR_RETURN(auto condition, BuildLeShlo(bcast_self, threshold));
  auto zero = MakeConstantLike(bcast_grad_output, 0.0, compute_dtype);
  TT_ASSIGN_OR_RETURN(
      auto result,
      BuildWhereShlo(condition, zero, bcast_grad_output, compute_dtype));
  return CastIfNeeded(result, out_dtype);
}

absl::Status ValidateThresholdDtype(at::ScalarType dtype) {
  TT_RET_CHECK(!IsBool(dtype) && !IsComplex(dtype),
               error::kPythonNotImplementedError)
      << "expected the input dtype to be non-bool and non-complex, got "
      << ToString(dtype);
  return absl::OkStatus();
}

absl::Status ValidateInPlaceBroadcast(const at::Tensor& out,
                                      const absl::Span<const at::Tensor> inputs,
                                      const Dimensions& output_dims) {
  for (const at::Tensor& input : inputs) {
    if (out.is_alias_of(input)) {
      TT_RET_CHECK(absl::MakeConstSpan(out.sizes()) == output_dims,
                   error::kInvalidArgument)
          << "output with shape " << ToString(out.sizes())
          << " doesn't match the broadcast shape of the tensor being operated "
             "on in-place, which has shape "
          << ToString(output_dims);
      break;
    }
  }
  return absl::OkStatus();
}

absl::Status ValidateThresholdScalar(const at::Scalar& scalar,
                                     at::ScalarType dtype,
                                     std::string_view name) {
  TT_ASSIGN_OR_RETURN(const bool can_cast,
                      CanCastScalarWithoutOverflow(scalar, dtype));
  TT_RET_CHECK(can_cast, error::kInvalidArgument)
      << "expected " << name << " to be representable as " << ToString(dtype)
      << ", got " << ToString(scalar);
  return absl::OkStatus();
}

absl::StatusOr<at::Tensor> MoveCpuScalarToTpuIfNeeded(
    const at::Tensor& tensor, const at::Tensor& other,
    at::ScalarType promoted_dtype) {
  if (IsCpuDevice(tensor) && tensor.dim() == 0 && IsPrivateUse1Device(other)) {
    const bool is_wrapped = tensor.unsafeGetTensorImpl()->is_wrapped_number();
    const at::ScalarType target_dtype =
        is_wrapped ? promoted_dtype : tensor.scalar_type();
    return PromoteScalar(tensor.item()).GetTensor(target_dtype);
  }
  return tensor;
}

}  // namespace

at::Tensor& AtenThresholdOut(const at::Tensor& self,
                             const at::Scalar& threshold,
                             const at::Scalar& value, at::Tensor& out) {
  PromotedScalar promoted_threshold = PromoteScalar(threshold);
  PromotedScalar promoted_value = PromoteScalar(value);
  TT_KERNEL(
      OpName::kThresholdOut, param_keys,
      (self, promoted_threshold, promoted_value, out), {
        TT_CHECK_THROW(IsPrivateUse1Device(out), error::kInvalidArgument)
            << "expected out tensor to be on "
            << GetPrivateUse1DeviceDebugName() << ", got " << out.device();
        TT_THROW_IF_ERROR(ValidateThresholdDtype(self.scalar_type()));
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(self));
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(out));
        TT_THROW_IF_ERROR(ValidateOutDtype(out, self.scalar_type(),
                                           /*allow_out_dtype_cast=*/true));
        TT_THROW_IF_ERROR(ValidateThresholdScalar(threshold, self.scalar_type(),
                                                  "threshold"));
        TT_THROW_IF_ERROR(
            ValidateThresholdScalar(value, self.scalar_type(), "value"));

        TT_ASSIGN_OR_THROW(auto threshold_tensor,
                           promoted_threshold.GetTensor(self.scalar_type()));
        TT_ASSIGN_OR_THROW(auto value_tensor,
                           promoted_value.GetTensor(self.scalar_type()));

        TT_ASSIGN_OR_THROW(const auto output_dtype,
                           ConvertTo<mlir::ElementType>(out.scalar_type()));

        auto op_builder =
            [output_dtype](FixedSizeSpan<mlir::MlirOp, 3> inputs) {
              auto& [input, threshold, value] = inputs;
              return BuildThresholdShlo(input, threshold, value, output_dtype);
            };

        TT_THROW_IF_ERROR(DispatchOpOut<3>(
            std::move(op_builder), {self, threshold_tensor, value_tensor}, out,
            {.out_dtype = output_dtype,
             .out_dims = self.sizes(),
             .op_param_cache_keys = std::move(param_keys)}));
        return out;
      });
}

at::Tensor& AtenThresholdBackwardGradInput(const at::Tensor& grad_output,
                                           const at::Tensor& self,
                                           const at::Scalar& threshold,
                                           at::Tensor& grad_input) {
  PromotedScalar promoted_threshold = PromoteScalar(threshold);
  TT_KERNEL(
      OpName::kThresholdBackwardGradInput, param_keys,
      (grad_output, self, promoted_threshold, grad_input), {
        TT_CHECK_THROW(IsPrivateUse1Device(grad_input), error::kInvalidArgument)
            << "expected grad_input tensor to be on "
            << GetPrivateUse1DeviceDebugName() << ", got "
            << grad_input.device();
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(grad_output));
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(self));
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(grad_input));

        const at::ScalarType promoted_dtype =
            at::result_type(grad_output, self);
        TT_THROW_IF_ERROR(ValidateThresholdDtype(promoted_dtype));
        TT_THROW_IF_ERROR(ValidateOutDtype(grad_input, promoted_dtype,
                                           /*allow_out_dtype_cast=*/true));
        TT_THROW_IF_ERROR(
            ValidateThresholdScalar(threshold, promoted_dtype, "threshold"));
        TT_ASSIGN_OR_THROW(const Dimensions out_dims,
                           InferSize(grad_output.sizes(), self.sizes()));
        TT_THROW_IF_ERROR(ValidateInPlaceBroadcast(
            grad_input, {grad_output, self}, out_dims));

        TT_ASSIGN_OR_THROW(
            at::Tensor grad_output_tpu,
            MoveCpuScalarToTpuIfNeeded(grad_output, self, promoted_dtype));
        TT_ASSIGN_OR_THROW(
            at::Tensor self_tpu,
            MoveCpuScalarToTpuIfNeeded(self, grad_output, promoted_dtype));
        TT_ASSIGN_OR_THROW(auto threshold_tensor,
                           promoted_threshold.GetTensor(promoted_dtype));

        TT_ASSIGN_OR_THROW(const auto compute_dtype,
                           ConvertTo<mlir::ElementType>(promoted_dtype));
        TT_ASSIGN_OR_THROW(
            const auto output_dtype,
            ConvertTo<mlir::ElementType>(grad_input.scalar_type()));

        auto op_builder = [compute_dtype, output_dtype](
                              FixedSizeSpan<mlir::MlirOp, 3> inputs) {
          auto& [grad_output, self, threshold] = inputs;
          return BuildThresholdBackwardShlo(grad_output, self, threshold,
                                            compute_dtype, output_dtype);
        };

        TT_THROW_IF_ERROR(DispatchOpOut<3>(
            std::move(op_builder),
            {grad_output_tpu, self_tpu, threshold_tensor}, grad_input,
            {.out_dtype = output_dtype,
             .out_dims = out_dims,
             .op_param_cache_keys = std::move(param_keys)}));
        return grad_input;
      });
}

}  // namespace torch_tpu
