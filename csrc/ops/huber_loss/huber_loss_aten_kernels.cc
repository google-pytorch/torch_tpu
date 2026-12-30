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

#include "csrc/ops/huber_loss/huber_loss_aten_kernels.h"

#include <cstdint>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Reduction.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/result_type.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/Scalar.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/reductions/sum.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

absl::StatusOr<mlir::MlirOp> BuildHuberLossShlo(
    mlir::MlirOp self_op, mlir::MlirOp target_op, mlir::MlirOp delta_op,
    const int64_t reduction, const mlir::ElementType out_dtype) {
  TT_ASSIGN_OR_RETURN((auto [self_b, target_b, delta_b]),
                      ApplyBroadcastIfNeeded(self_op, target_op, delta_op));
  const mlir::RankedTensorType tensor_type = GetTensorTypeOrDie(self_b);
  const mlir::Type elem_type = tensor_type.getElementType();

  mlir::MlirOp diff = mlir::stablehlo::Subtract(self_b, target_b);
  mlir::MlirOp abs_diff = mlir::stablehlo::Abs(diff);

  mlir::MlirOp half = MakeConstantLike(abs_diff, 0.5);
  mlir::MlirOp half_delta = mlir::stablehlo::Mul(half, delta_b);

  // l_n = 0.5 * |x_n - y_n|^2                if |x_n - y_n| < delta
  //       delta * (|x_n - y_n| - 0.5 * delta) otherwise
  mlir::MlirOp half_abs_diff = mlir::stablehlo::Mul(half, abs_diff);
  mlir::MlirOp quad_loss = mlir::stablehlo::Mul(half_abs_diff, abs_diff);
  mlir::MlirOp shifted_diff = mlir::stablehlo::Subtract(abs_diff, half_delta);
  mlir::MlirOp linear_loss = mlir::stablehlo::Mul(delta_b, shifted_diff);

  mlir::MlirOp is_small = mlir::stablehlo::Compare(
      abs_diff, delta_b, mlir::stablehlo::ComparisonDirection::LT);
  mlir::MlirOp loss = mlir::stablehlo::Select(is_small, quad_loss, linear_loss);

  mlir::MlirOp result = loss;
  if (reduction != at::Reduction::None) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp reduced_loss,
                        BuildSumShlo(loss, GetAllDimensions(loss)));
    if (reduction == at::Reduction::Sum) {
      result = reduced_loss;
    } else {
      mlir::MlirOp numel = GetNumElements(loss, elem_type);
      TT_ASSIGN_OR_RETURN((auto [reduced_b, numel_b]),
                          ApplyBroadcastIfNeeded(reduced_loss, numel));
      result = mlir::stablehlo::Div(reduced_b, numel_b);
    }
  }
  return ComplexSafeConvertElementType(result, out_dtype);
}

absl::StatusOr<at::Tensor> DispatchHuberLoss(const at::Tensor& self,
                                             const at::Tensor& target,
                                             const int64_t reduction,
                                             PromotedScalar& promoted_delta,
                                             OpParamCacheKeys param_keys,
                                             at::Tensor* const out) {
  if (out != nullptr) {
    TT_RET_CHECK(IsPrivateUse1Device(*out), error::kInvalidArgument)
        << "expected out tensor to be on " << GetPrivateUse1DeviceDebugName()
        << ", got " << out->device();
  }
  const double delta = promoted_delta.scalar().toDouble();
  TT_RET_CHECK(delta > 0.0, error::kInvalidArgument)
      << "expected delta to be positive, got " << delta;
  TT_RET_CHECK(reduction == at::Reduction::None ||
                   reduction == at::Reduction::Mean ||
                   reduction == at::Reduction::Sum,
               error::kInvalidArgument)
      << "unrecognized reduction mode " << reduction;

  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(self));
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(target));
  if (out != nullptr) {
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(*out));
  }

  // Upstream `aten::huber_loss` allocates `loss = at::empty_like(self)` before
  // running `TensorIterator::borrowing_binary_op`, so the output dtype is
  // `self.scalar_type()` rather than the promoted `result_dtype`.
  const at::Tensor& out_dtype_tensor = out != nullptr ? *out : self;
  const at::ScalarType out_scalar_type = out_dtype_tensor.scalar_type();

  // Match PyTorch's TensorIterator::borrowing_binary_op + AT_DISPATCH order:
  // output castability is checked before verifying the promoted dtype is
  // floating-point.
  const at::ScalarType result_dtype = at::result_type(self, target);
  TT_RETURN_IF_ERROR(ValidateOutDtype(out_dtype_tensor, result_dtype,
                                      /*allow_out_dtype_cast=*/true));
  TT_RET_CHECK(c10::isFloatingType(result_dtype),
               error::kPythonNotImplementedError)
      << "not implemented for " << ToString(result_dtype);

  TT_ASSIGN_OR_RETURN(Dimensions bcast_shape, InferSize(self, target));
  if (out != nullptr && (out->is_alias_of(self) || out->is_alias_of(target))) {
    TT_RET_CHECK(absl::MakeConstSpan(out->sizes()) == bcast_shape,
                 error::kInvalidArgument)
        << "output with shape " << ToString(out->sizes())
        << " doesn't match the broadcast shape of the tensor being operated on "
           "in-place, which has shape "
        << ToString(bcast_shape);
  }

  Dimensions out_dims = (reduction == at::Reduction::None)
                            ? std::move(bcast_shape)
                            : Dimensions();

  TT_ASSIGN_OR_RETURN(const mlir::ElementType out_dtype,
                      ConvertTo<mlir::ElementType>(out_scalar_type));
  const at::ScalarType comp_type = ToAccumulateType(result_dtype);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType computation_dtype,
                      ConvertTo<mlir::ElementType>(comp_type));
  TT_ASSIGN_OR_RETURN(at::Tensor delta_tensor,
                      promoted_delta.GetTensor(comp_type));

  auto op_builder = [reduction,
                     out_dtype](FixedSizeSpan<mlir::MlirOp, 3> inputs)
      -> absl::StatusOr<mlir::MlirOp> {
    auto& [self_op, target_op, delta_op] = inputs;
    return BuildHuberLossShlo(self_op, target_op, delta_op, reduction,
                              out_dtype);
  };

  DispatchOpOptions<1> options = {
      .out_dtype = out_dtype,
      .out_dims = std::move(out_dims),
      .computation_dtype = computation_dtype,
      .op_param_cache_keys = std::move(param_keys),
  };

  if (out != nullptr) {
    TT_RETURN_IF_ERROR(DispatchOpOut<3>(std::move(op_builder),
                                        {self, target, delta_tensor}, *out,
                                        std::move(options)));
    return *out;
  }

  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef result_buf,
      DispatchOp<3>(std::move(op_builder), {self, target, delta_tensor},
                    std::move(options)));
  return MakeTensor(std::move(result_buf));
}

}  // namespace

at::Tensor AtenHuberLoss(const at::Tensor& self, const at::Tensor& target,
                         const int64_t reduction, const double delta) {
  PromotedScalar promoted_delta = PromoteScalar(at::Scalar(delta));
  TT_KERNEL(OpName::kHuberLoss, param_keys,
            (self, target, reduction, promoted_delta), {
              TT_ASSIGN_OR_THROW(
                  at::Tensor result,
                  DispatchHuberLoss(self, target, reduction, promoted_delta,
                                    std::move(param_keys), /*out=*/nullptr));
              return result;
            });
}

at::Tensor& AtenHuberLossOut(const at::Tensor& self, const at::Tensor& target,
                             const int64_t reduction, const double delta,
                             at::Tensor& out) {
  PromotedScalar promoted_delta = PromoteScalar(at::Scalar(delta));
  TT_KERNEL(OpName::kHuberLossOut, param_keys,
            (self, target, reduction, promoted_delta, out), {
              TT_THROW_IF_ERROR(DispatchHuberLoss(self, target, reduction,
                                                  promoted_delta,
                                                  std::move(param_keys), &out)
                                    .status());
              return out;
            });
}

}  // namespace torch_tpu
