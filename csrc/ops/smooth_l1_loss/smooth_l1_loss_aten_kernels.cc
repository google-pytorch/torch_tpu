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

#include "csrc/ops/smooth_l1_loss/smooth_l1_loss_aten_kernels.h"

#include <cstdint>
#include <limits>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Reduction.h"
#include "ATen/core/Scalar.h"
#include "ATen/core/TensorBody.h"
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
#include "csrc/common/to_string.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/ops/binary.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/reductions/sum.h"
#include "csrc/ops/unary.h"
#include "csrc/ops/where/where.h"
#include "mlir/IR/Types.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

absl::Status ValidateSmoothL1Input(const at::ScalarType dtype) {
  TT_RET_CHECK(c10::isFloatingType(dtype), error::kInvalidArgument)
      << "expected the input dtype to be floating point, got "
      << ToString(dtype);
  return ValidateNotLowPrecisionFloat(dtype);
}

absl::Status ValidateReduction(const int64_t reduction) {
  TT_RET_CHECK(reduction == at::Reduction::None ||
                   reduction == at::Reduction::Mean ||
                   reduction == at::Reduction::Sum,
               error::kInvalidArgument)
      << "unrecognized reduction mode " << reduction;
  return absl::OkStatus();
}

// Rejects both negative and NaN beta values, matching PyTorch CUDA.
absl::Status ValidateSmoothL1Beta(const double beta) {
  TT_RET_CHECK(beta >= 0.0, error::kInvalidArgument)
      << "expected beta to be >= 0, got " << ToString(beta);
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

absl::StatusOr<mlir::MlirOp> BuildSmoothL1LossShlo(mlir::MlirOp self_op,
                                                   mlir::MlirOp target_op,
                                                   mlir::MlirOp beta_op,
                                                   const int64_t reduction) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType elem_type,
                      GetElementType(self_op));
  mlir::MlirBuilder& builder = self_op.getBuilder();

  TT_ASSIGN_OR_RETURN(mlir::MlirOp diff, BuildSubShlo(self_op, target_op));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp abs_diff, BuildAbsShlo(diff));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp is_quad, BuildLtShlo(abs_diff, beta_op));

  mlir::MlirOp half = MakeScalarConstant(builder, 0.5, elem_type);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp half_z, BuildMulShlo(half, abs_diff));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp half_z_sq, BuildMulShlo(half_z, abs_diff));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp quad, BuildDivShlo(half_z_sq, beta_op));

  TT_ASSIGN_OR_RETURN(mlir::MlirOp half_beta, BuildMulShlo(half, beta_op));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp lin, BuildSubShlo(abs_diff, half_beta));

  // When beta == 0, `abs_diff < 0` is false for all inputs (including 0, +inf,
  // and NaN), so this selects `abs_diff - 0.0 == abs_diff`.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp loss,
                      BuildWhereShlo(is_quad, quad, lin, elem_type));

  if (reduction == at::Reduction::None) {
    return loss;
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp reduced_loss,
                      BuildSumShlo(loss, GetAllDimensions(loss)));
  if (reduction == at::Reduction::Sum) {
    return reduced_loss;
  }

  mlir::MlirOp numel = GetNumElements(loss, elem_type);
  return BuildDivShlo(reduced_loss, numel);
}

absl::StatusOr<mlir::MlirOp> BuildSmoothL1LossBackwardShlo(
    mlir::MlirOp grad_output_op, mlir::MlirOp self_op, mlir::MlirOp target_op,
    mlir::MlirOp beta_op, const int64_t reduction) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType elem_type,
                      GetElementType(self_op));
  mlir::MlirBuilder& builder = self_op.getBuilder();

  TT_ASSIGN_OR_RETURN(mlir::MlirOp diff, BuildSubShlo(self_op, target_op));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp abs_diff, BuildAbsShlo(diff));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp is_quad, BuildLtShlo(abs_diff, beta_op));

  // Quadratic branch preserves -0.0 signbits and matches CUDA's inf/inf -> NaN
  // when beta == +inf and |diff| == +inf.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp quad, BuildDivShlo(diff, beta_op));

  mlir::MlirOp zero = MakeScalarConstant(builder, 0.0, elem_type);
  mlir::MlirOp one = MakeScalarConstant(builder, 1.0, elem_type);
  mlir::MlirOp neg_one = MakeScalarConstant(builder, -1.0, elem_type);
  mlir::MlirOp nan = MakeScalarConstant(
      builder, std::numeric_limits<double>::quiet_NaN(), elem_type);
  mlir::MlirOp inf = MakeScalarConstant(
      builder, std::numeric_limits<double>::infinity(), elem_type);

  // Linear branch: +1 if diff > 0, -1 if diff < 0, NaN if diff == 0 or NaN
  // (matches PyTorch CUDA when beta == 0).
  TT_ASSIGN_OR_RETURN(mlir::MlirOp is_pos, BuildGtShlo(diff, zero));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp is_neg, BuildLtShlo(diff, zero));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp neg_or_nan,
                      BuildWhereShlo(is_neg, neg_one, nan, elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp lin,
                      BuildWhereShlo(is_pos, one, neg_or_nan, elem_type));

  TT_ASSIGN_OR_RETURN(mlir::MlirOp beta_is_inf, BuildEqShlo(beta_op, inf));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp beta_is_not_nan,
                      BuildEqShlo(beta_op, beta_op));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_raw,
                      BuildWhereShlo(is_quad, quad, lin, elem_type));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp grad_with_inf,
                      BuildWhereShlo(beta_is_inf, quad, grad_raw, elem_type));
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp grad_checked,
      BuildWhereShlo(beta_is_not_nan, grad_with_inf, nan, elem_type));

  if (reduction == at::Reduction::Mean) {
    // Match PyTorch CUDA (and mse_loss_backward): divide by self.numel(), not
    // the broadcasted diff.numel().
    mlir::MlirOp numel = GetNumElements(self_op, elem_type);
    TT_ASSIGN_OR_RETURN(mlir::MlirOp norm, BuildDivShlo(one, numel));
    TT_ASSIGN_OR_RETURN(grad_checked, BuildMulShlo(grad_checked, norm));
  }

  return BuildMulShlo(grad_checked, grad_output_op);
}

}  // namespace

at::Tensor& AtenSmoothL1LossOut(const at::Tensor& self,
                                const at::Tensor& target,
                                const int64_t reduction, const double beta,
                                at::Tensor& out) {
  PromotedScalar promoted_beta = PromoteScalar(at::Scalar(beta));
  TT_KERNEL(OpName::kSmoothL1LossOut, param_keys,
            (self, target, reduction, promoted_beta, out), {
              TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(self));
              TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(target));
              const at::ScalarType promoted_type =
                  c10::promoteTypes(self.scalar_type(), target.scalar_type());
              TT_THROW_IF_ERROR(ValidateSmoothL1Input(promoted_type));
              TT_THROW_IF_ERROR(ValidateReduction(reduction));
              TT_THROW_IF_ERROR(ValidateSmoothL1Beta(beta));
              TT_THROW_IF_ERROR(
                  ValidateOutDtype(out, promoted_type,
                                   /*allow_out_dtype_cast=*/true));

              TT_ASSIGN_OR_THROW(Dimensions bcast_shape,
                                 InferSize(self, target));
              Dimensions out_dims = (reduction == at::Reduction::None)
                                        ? std::move(bcast_shape)
                                        : Dimensions();
              TT_THROW_IF_ERROR(
                  ValidateInPlaceBroadcast(out, {self, target}, out_dims));

              const at::ScalarType comp_type =
                  InferComputationDtype(promoted_type);
              TT_ASSIGN_OR_THROW(const at::Tensor beta_tensor,
                                 promoted_beta.GetTensor(comp_type));
              TT_ASSIGN_OR_THROW(const mlir::ElementType computation_dtype,
                                 ConvertTo<mlir::ElementType>(comp_type));
              TT_ASSIGN_OR_THROW(
                  const mlir::ElementType out_dtype,
                  ConvertTo<mlir::ElementType>(out.scalar_type()));

              auto op_builder =
                  [reduction](FixedSizeSpan<mlir::MlirOp, 3> inputs)
                  -> absl::StatusOr<mlir::MlirOp> {
                auto& [self_op, target_op, beta_op] = inputs;
                return BuildSmoothL1LossShlo(self_op, target_op, beta_op,
                                             reduction);
              };

              DispatchOpOptions<1> options = {
                  .out_dtype = out_dtype,
                  .out_dims = out_dims,
                  .computation_dtype = computation_dtype,
                  .op_param_cache_keys = std::move(param_keys),
              };
              TT_THROW_IF_ERROR(DispatchOpOut<3>(std::move(op_builder),
                                                 {self, target, beta_tensor},
                                                 out, std::move(options)));
              return out;
            });
}

at::Tensor& AtenSmoothL1LossBackwardGradInput(
    const at::Tensor& grad_output, const at::Tensor& self,
    const at::Tensor& target, const int64_t reduction, const double beta,
    at::Tensor& grad_input) {
  PromotedScalar promoted_beta = PromoteScalar(at::Scalar(beta));
  TT_KERNEL(
      OpName::kSmoothL1LossBackwardGradInput, param_keys,
      (grad_output, self, target, reduction, promoted_beta, grad_input), {
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(grad_output));
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(self));
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(target));
        const at::ScalarType promoted_type = c10::promoteTypes(
            c10::promoteTypes(self.scalar_type(), target.scalar_type()),
            grad_output.scalar_type());
        TT_THROW_IF_ERROR(ValidateSmoothL1Input(promoted_type));
        TT_THROW_IF_ERROR(ValidateOutDtype(grad_input, promoted_type,
                                           /*allow_out_dtype_cast=*/true));

        TT_ASSIGN_OR_THROW(Dimensions out_dims,
                           InferSize(self, target, grad_output));
        TT_THROW_IF_ERROR(ValidateInPlaceBroadcast(
            grad_input, {grad_output, self, target}, out_dims));

        const at::ScalarType comp_type = InferComputationDtype(promoted_type);
        TT_ASSIGN_OR_THROW(const at::Tensor beta_tensor,
                           promoted_beta.GetTensor(comp_type));
        TT_ASSIGN_OR_THROW(const mlir::ElementType computation_dtype,
                           ConvertTo<mlir::ElementType>(comp_type));
        TT_ASSIGN_OR_THROW(
            const mlir::ElementType out_dtype,
            ConvertTo<mlir::ElementType>(grad_input.scalar_type()));

        auto op_builder = [reduction](FixedSizeSpan<mlir::MlirOp, 4> inputs)
            -> absl::StatusOr<mlir::MlirOp> {
          auto& [grad_output_op, self_op, target_op, beta_op] = inputs;
          return BuildSmoothL1LossBackwardShlo(grad_output_op, self_op,
                                               target_op, beta_op, reduction);
        };

        DispatchOpOptions<1> options = {
            .out_dtype = out_dtype,
            .out_dims = out_dims,
            .computation_dtype = computation_dtype,
            .op_param_cache_keys = std::move(param_keys),
        };
        TT_THROW_IF_ERROR(
            DispatchOpOut<4>(std::move(op_builder),
                             {grad_output, self, target, beta_tensor},
                             grad_input, std::move(options)));
        return grad_input;
      });
}

}  // namespace torch_tpu
