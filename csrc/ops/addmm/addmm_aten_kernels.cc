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

#include "csrc/ops/addmm/addmm_aten_kernels.h"

#include <cmath>
#include <cstddef>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/log/absl_check.h"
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
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/gelu/gelu.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/precision_context.h"
#include "csrc/ops/unary.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

namespace stablehlo = mlir::stablehlo;

// Minimum `std::frexp` exponent allowed when pre-folding a power-of-two `alpha`
// into bfloat16 `mat1` under DEFAULT precision (bfloat16 min normal is 2^-126;
// stopping at 2^-63 leaves >= 63 bits of headroom against flushing normal
// inputs to zero before `dot`).
constexpr int kMinExactBfloat16AlphaFoldExp = -62;

[[nodiscard]] bool IsExactBfloat16AlphaFold(const at::Scalar& alpha) {
  if (!alpha.isFloatingPoint()) {
    return false;
  }
  const double value = alpha.toDouble();
  if (!(value > 0.0 && value < 1.0)) {
    return false;
  }
  int exponent = 0;
  const double mantissa = std::frexp(value, &exponent);
  return mantissa == 0.5 && exponent >= kMinExactBfloat16AlphaFoldExp;
}

enum class BetaMode {
  kZero,
  kOne,
  kScale,
};

enum class AlphaMode {
  kOne,
  kFoldIntoMat1,
  kScaleDot,
};

absl::StatusOr<mlir::MlirOp> BuildAddmmShlo(
    mlir::MlirOp self_op, mlir::MlirOp mat1_op, mlir::MlirOp mat2_op,
    const BetaMode beta_mode, const std::optional<mlir::MlirOp> beta_op,
    const AlphaMode alpha_mode, const std::optional<mlir::MlirOp> alpha_op,
    const mlir::ElementType out_dtype,
    const mlir::stablehlo::Precision precision) {
  const mlir::RankedTensorType mat1_type = GetTensorTypeOrDie(mat1_op);
  const mlir::RankedTensorType mat2_type = GetTensorTypeOrDie(mat2_op);

  // TODO: XLA doesn't support matmuls with i64, so we convert them to f64.
  const bool is_any_i64 = mat1_type.getElementType().isInteger(64) ||
                          mat2_type.getElementType().isInteger(64);
  if (is_any_i64) {
    mat1_op = stablehlo::ConvertElementType(mat1_op, mlir::ElementType::F64);
    mat2_op = stablehlo::ConvertElementType(mat2_op, mlir::ElementType::F64);
  }

  // Fold an exact power-of-two bfloat16 `alpha` into `mat1` before `Dot` (under
  // DEFAULT precision) so the float32 dot output has no trailing elementwise
  // multiply blocking XLA:TPU from fusing the `Add` into the producing matmul's
  // epilogue (e.g. LoRA `base + alpha * (x A) B`).
  if (alpha_mode == AlphaMode::kFoldIntoMat1) {
    ABSL_CHECK(alpha_op.has_value())  // CRASH_OK=DispatchAddmm invariant
        << "alpha_op must be present when folding alpha into mat1. "
           "This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(mlir::MlirOp alpha_tensor,
                        BroadcastIfNeeded(*alpha_op, mat1_op));
    mat1_op = stablehlo::Mul(mat1_op, alpha_tensor);
  }

  const auto precision_config = mlir::stablehlo::PrecisionConfigAttr::get(
      &self_op.getContext(), {precision, precision});

  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(out_dtype));

  mlir::MlirOp dot_result = stablehlo::Dot(
      mat1_op, mat2_op, precision_config,
      is_any_i64 ? std::nullopt
                 : std::optional<mlir::ElementType>(compute_dtype));
  if (is_any_i64) {
    dot_result = stablehlo::ConvertElementType(dot_result, compute_dtype);
  }

  mlir::MlirOp scaled_dot_result = dot_result;
  if (alpha_mode == AlphaMode::kScaleDot) {
    ABSL_CHECK(alpha_op.has_value())  // CRASH_OK=DispatchAddmm invariant
        << "alpha_op must be present when scaling dot result. "
           "This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(mlir::MlirOp alpha_converted,
                        CastIfNeeded(*alpha_op, compute_dtype));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp alpha_tensor,
                        BroadcastIfNeeded(alpha_converted, dot_result));
    scaled_dot_result = stablehlo::Mul(dot_result, alpha_tensor);
  }

  if (beta_mode == BetaMode::kZero) {
    return CastIfNeeded(scaled_dot_result, out_dtype);
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp scaled_input_result,
                      CastIfNeeded(self_op, compute_dtype));
  if (beta_mode == BetaMode::kScale) {
    ABSL_CHECK(beta_op.has_value())  // CRASH_OK=DispatchAddmm invariant
        << "beta_op must be present when scaling self. "
           "This is a TorchTPU bug.";
    TT_ASSIGN_OR_RETURN(mlir::MlirOp beta_converted,
                        CastIfNeeded(*beta_op, compute_dtype));
    TT_ASSIGN_OR_RETURN(mlir::MlirOp beta_tensor,
                        BroadcastIfNeeded(beta_converted, scaled_input_result));
    scaled_input_result = stablehlo::Mul(scaled_input_result, beta_tensor);
  }

  TT_ASSIGN_OR_RETURN(
      (auto [bcast_scaled_dot_result, bcast_scaled_input_result]),
      ApplyBroadcastIfNeeded(scaled_dot_result, scaled_input_result));

  mlir::MlirOp add_result =
      stablehlo::Add(bcast_scaled_dot_result, bcast_scaled_input_result);
  return CastIfNeeded(add_result, out_dtype);
}

absl::Status ValidateInputBroadcast(const at::Tensor& self,
                                    const Dimensions& output_dims_vec) {
  if (self.dim() == 1 && self.size(0) == 1) {
    return absl::OkStatus();
  }
  TT_RET_CHECK(self.dim() <= output_dims_vec.size(), error::kInvalidArgument)
      << "expected input tensor to have at most as many dimensions as the"
      << " product of mat1 @ mat2, got " << self.dim() << "D input and "
      << output_dims_vec.size() << "D product of mat1 @ mat2";
  absl::StatusOr<Dimensions> broadcast_shape =
      InferSize(self.sizes(), output_dims_vec);
  TT_RET_CHECK(broadcast_shape.ok() && *broadcast_shape == output_dims_vec,
               error::kInvalidArgument)
      << "input tensor shape [" << absl::StrJoin(self.sizes(), ", ")
      << "] cannot be broadcasted to matmul result shape ["
      << absl::StrJoin(output_dims_vec, ", ") << "]";
  return absl::OkStatus();
}

// Validates input dtypes, matrix dimensions, and broadcastability for addmm
// variants, returning the corresponding MLIR element type for the output.
absl::StatusOr<mlir::ElementType> ValidateAddmmInputsAndGetOutputDtype(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    const MaybePromotedScalar& beta, const MaybePromotedScalar& alpha,
    std::optional<at::ScalarType> out_dtype) {
  const at::ScalarType out_scalar_type = out_dtype.value_or(self.scalar_type());
  TT_RET_CHECK(self.scalar_type() != at::kBool &&
                   mat1.scalar_type() != at::kBool &&
                   mat2.scalar_type() != at::kBool,
               error::kInvalidArgument)
      << "boolean dtypes are not supported";
  TT_RET_CHECK(mat1.scalar_type() == mat2.scalar_type(),
               error::kInvalidArgument)
      << "expected mat1 and mat2 to have the same dtype, got "
      << ToString(mat1.scalar_type()) << " and "
      << ToString(mat2.scalar_type());
  if (!out_dtype.has_value()) {
    TT_RET_CHECK(self.scalar_type() == mat1.scalar_type(),
                 error::kInvalidArgument)
        << "expected self and mat1 to have the same dtype, got "
        << ToString(self.scalar_type()) << " and "
        << ToString(mat1.scalar_type());
  }
  TT_RET_CHECK(
      mat1.numel() == 0 || mat2.numel() == 0 ||
          !c10::isIntegralType(mat1.scalar_type(), /*includeBool=*/false),
      error::kPythonNotImplementedError)
      << "not implemented for " << ToString(mat1.scalar_type());
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(out_scalar_type));
  TT_RET_CHECK(!self.is_complex() && !mat1.is_complex() && !mat2.is_complex() &&
                   beta.scalar().type() != at::kComplexFloat &&
                   beta.scalar().type() != at::kComplexDouble &&
                   alpha.scalar().type() != at::kComplexFloat &&
                   alpha.scalar().type() != at::kComplexDouble,
               error::kPythonNotImplementedError)
      << "complex dtypes are not yet supported";
  TT_RET_CHECK(mat1.dim() == 2, error::kInvalidArgument)
      << "expected mat1 to be a matrix, got " << mat1.dim() << "D tensor";
  TT_RET_CHECK(mat2.dim() == 2, error::kInvalidArgument)
      << "expected mat2 to be a matrix, got " << mat2.dim() << "D tensor";
  TT_RET_CHECK(mat1.size(1) == mat2.size(0), error::kInvalidArgument)
      << "expected size 1 of mat1 to be same as size 0 of mat2, got "
      << mat1.size(1) << " and " << mat2.size(0) << " respectively";

  Dimensions output_dims_vec = {mat1.size(0), mat2.size(1)};
  TT_RETURN_IF_ERROR(ValidateInputBroadcast(self, output_dims_vec));
  TT_ASSIGN_OR_RETURN(mlir::ElementType output_dtype_mlir,
                      ConvertTo<mlir::ElementType>(out_scalar_type),
                      _.SetOverride()
                          << "TorchTPU does not yet support the output dtype "
                          << ToString(out_scalar_type));
  if (out_dtype.has_value()) {
    TT_RET_CHECK(out_scalar_type == mat1.scalar_type() ||
                     (out_scalar_type == at::kFloat &&
                      (mat1.scalar_type() == at::kHalf ||
                       mat1.scalar_type() == at::kBFloat16)),
                 error::kInvalidArgument)
        << "expected out_dtype to be the same as input dtype or float32 for "
           "float16/bfloat16 inputs, got "
        << ToString(out_scalar_type);
    TT_RET_CHECK(self.scalar_type() == out_scalar_type ||
                     self.scalar_type() == mat1.scalar_type(),
                 error::kInvalidArgument)
        << "expected self dtype to match either out_dtype ("
        << ToString(out_scalar_type) << ") or mat1 dtype ("
        << ToString(mat1.scalar_type()) << "), got "
        << ToString(self.scalar_type());
  }
  return output_dtype_mlir;
}

template <typename ReturnType, typename DispatchFn>
ReturnType DispatchAddmm(const at::Tensor& self, const at::Tensor& mat1,
                         const at::Tensor& mat2, MaybePromotedScalar beta,
                         MaybePromotedScalar alpha,
                         std::optional<at::ScalarType> out_dtype,
                         OpParamCacheKeys& param_keys,
                         std::optional<bool> use_gelu,
                         DispatchFn&& dispatch_fn) {
  TT_ASSIGN_OR_RETURN(mlir::ElementType output_dtype_mlir,
                      ValidateAddmmInputsAndGetOutputDtype(
                          self, mat1, mat2, beta, alpha, out_dtype));
  const at::ScalarType out_scalar_type = out_dtype.value_or(self.scalar_type());
  const at::ScalarType compute_scalar_type =
      InferComputationDtype(out_scalar_type);
  Dimensions output_dims_vec = {mat1.size(0), mat2.size(1)};
  const mlir::stablehlo::Precision current_precision =
      GetAndAddPrecisionTo(param_keys);

  const bool beta_is_zero = beta.IsZero();
  const bool has_beta_tensor = !beta.ValueMatchesExclude();
  const BetaMode beta_mode =
      beta_is_zero ? BetaMode::kZero
                   : (has_beta_tensor ? BetaMode::kScale : BetaMode::kOne);
  const bool has_alpha_tensor = !alpha.ValueMatchesExclude();
  // Restrict the bfloat16 pre-fold to DEFAULT precision so HIGH/HIGHEST
  // preserve post-dot float32 scaling for extreme-exponent inputs.
  const bool is_default_precision =
      current_precision ==
      stablehlo::Precision::DEFAULT;  // EXPLICIT_PRECISION_OK=fast-path only
  const bool fold_alpha_into_mat1 = is_default_precision && has_alpha_tensor &&
                                    out_scalar_type == at::kBFloat16 &&
                                    mat1.scalar_type() == at::kBFloat16 &&
                                    mat2.scalar_type() == at::kBFloat16 &&
                                    IsExactBfloat16AlphaFold(alpha.scalar());
  const AlphaMode alpha_mode =
      !has_alpha_tensor ? AlphaMode::kOne
                        : (fold_alpha_into_mat1 ? AlphaMode::kFoldIntoMat1
                                                : AlphaMode::kScaleDot);
  TT_RETURN_IF_ERROR(
      param_keys.SetParam("fold_alpha_into_mat1", fold_alpha_into_mat1));

  // Keep `self` in `inputs` even when `beta == 0` to preserve buffer donation
  // semantics for in-place/out variants.
  std::vector<at::Tensor> inputs;
  inputs.reserve(3 + (has_beta_tensor ? 1 : 0) + (has_alpha_tensor ? 1 : 0));
  inputs.push_back(self);
  inputs.push_back(mat1);
  inputs.push_back(mat2);
  if (has_beta_tensor) {
    TT_ASSIGN_OR_RETURN(at::Tensor beta_tensor,
                        beta.GetTensor(compute_scalar_type));
    inputs.push_back(std::move(beta_tensor));
  }
  if (has_alpha_tensor) {
    const at::ScalarType alpha_scalar_type =
        fold_alpha_into_mat1 ? at::kBFloat16 : compute_scalar_type;
    TT_ASSIGN_OR_RETURN(at::Tensor alpha_tensor,
                        alpha.GetTensor(alpha_scalar_type));
    inputs.push_back(std::move(alpha_tensor));
  }

  auto apply_activation =
      [use_gelu,
       output_dtype_mlir](mlir::MlirOp res) -> absl::StatusOr<mlir::MlirOp> {
    if (!use_gelu.has_value()) {
      return res;
    }
    if (*use_gelu) {
      return BuildGeluShlo(res, "none", output_dtype_mlir);
    }
    return BuildReluShlo(res);
  };

  auto op_builder = [beta_mode, has_beta_tensor, alpha_mode, has_alpha_tensor,
                     output_dtype_mlir, current_precision, apply_activation](
                        absl::Span<mlir::MlirOp> inputs_op,
                        mlir::MlirBuilder&) -> absl::StatusOr<mlir::MlirOp> {
    size_t idx = 0;
    mlir::MlirOp self_op = inputs_op[idx++];
    mlir::MlirOp mat1_op = inputs_op[idx++];
    mlir::MlirOp mat2_op = inputs_op[idx++];
    std::optional<mlir::MlirOp> beta_op;
    if (has_beta_tensor) {
      beta_op = inputs_op[idx++];
    }
    std::optional<mlir::MlirOp> alpha_op;
    if (has_alpha_tensor) {
      alpha_op = inputs_op[idx++];
    }
    TT_ASSIGN_OR_RETURN(mlir::MlirOp res,
                        BuildAddmmShlo(self_op, mat1_op, mat2_op, beta_mode,
                                       beta_op, alpha_mode, alpha_op,
                                       output_dtype_mlir, current_precision));
    return apply_activation(res);
  };

  return dispatch_fn(
      std::move(op_builder), std::move(inputs),
      DispatchOpOptions<1>{.out_dtype = output_dtype_mlir,
                           .out_dims = output_dims_vec,
                           .op_param_cache_keys = std::move(param_keys)});
}

absl::StatusOr<DeviceBufferRef> AddMm(
    const at::Tensor& self, const at::Tensor& mat1, const at::Tensor& mat2,
    MaybePromotedScalar beta, MaybePromotedScalar alpha,
    at::ScalarType out_scalar_type, OpParamCacheKeys& param_keys) {
  return DispatchAddmm<absl::StatusOr<DeviceBufferRef>>(
      self, mat1, mat2, std::move(beta), std::move(alpha), out_scalar_type,
      param_keys, /*use_gelu=*/std::nullopt,
      [](auto op_builder, auto inputs, auto options) {
        return DispatchOp<kDynamicSize>(std::move(op_builder), inputs,
                                        std::move(options));
      });
}

absl::Status AddMmOut(const at::Tensor& self, const at::Tensor& mat1,
                      const at::Tensor& mat2, MaybePromotedScalar beta,
                      MaybePromotedScalar alpha,
                      std::optional<at::ScalarType> out_dtype,
                      OpParamCacheKeys& param_keys, at::Tensor& out) {
  return DispatchAddmm<absl::Status>(
      self, mat1, mat2, std::move(beta), std::move(alpha), out_dtype,
      param_keys, /*use_gelu=*/std::nullopt,
      [&]  // REF_CAPTURE_OK=called synchronously
      (auto op_builder, auto inputs, auto options) {
        return DispatchOpOut<kDynamicSize>(std::move(op_builder), inputs, out,
                                           std::move(options));
      });
}

absl::Status AddMmActivationOut(const at::Tensor& self, const at::Tensor& mat1,
                                const at::Tensor& mat2,
                                MaybePromotedScalar beta,
                                MaybePromotedScalar alpha, bool use_gelu,
                                OpParamCacheKeys& param_keys, at::Tensor& out) {
  return DispatchAddmm<absl::Status>(
      self, mat1, mat2, std::move(beta), std::move(alpha),
      /*out_dtype=*/std::nullopt, param_keys, use_gelu,
      [&]  // REF_CAPTURE_OK=called synchronously
      (auto op_builder, auto inputs, auto options) {
        return DispatchOpOut<kDynamicSize>(std::move(op_builder), inputs, out,
                                           std::move(options));
      });
}

}  // namespace

at::Tensor& AtenAddmmOut(const at::Tensor& self, const at::Tensor& mat1,
                         const at::Tensor& mat2, const at::Scalar& beta,
                         const at::Scalar& alpha, at::Tensor& out) {
  MaybePromotedScalar promoted_beta =
      PromoteScalar(beta).AvoidPromoting(ScalarValue::kZero, ScalarValue::kOne);
  MaybePromotedScalar promoted_alpha =
      PromoteScalar(alpha).AvoidPromoting(ScalarValue::kOne);
  TT_KERNEL(
      OpName::kAddmmOut, param_keys,
      (self, mat1, mat2, promoted_beta, promoted_alpha, out), {
        TT_CHECK_THROW(out.scalar_type() == self.scalar_type(),
                       error::kInvalidArgument)
            << "expected input and out tensors to have the same dtype, got "
            << ToString(self.scalar_type()) << " vs "
            << ToString(out.scalar_type());
        TT_THROW_IF_ERROR(AddMmOut(self, mat1, mat2, std::move(promoted_beta),
                                   std::move(promoted_alpha),
                                   /*out_dtype=*/std::nullopt, param_keys,
                                   out));
        return out;
      });
}

at::Tensor& AtenAddmmActivationOut(const at::Tensor& self,
                                   const at::Tensor& mat1,
                                   const at::Tensor& mat2,
                                   const at::Scalar& beta,
                                   const at::Scalar& alpha, bool use_gelu,
                                   at::Tensor& out) {
  MaybePromotedScalar promoted_beta =
      PromoteScalar(beta).AvoidPromoting(ScalarValue::kZero, ScalarValue::kOne);
  MaybePromotedScalar promoted_alpha =
      PromoteScalar(alpha).AvoidPromoting(ScalarValue::kOne);
  TT_KERNEL(
      OpName::kAddmmActivationOut, param_keys,
      (self, mat1, mat2, promoted_beta, promoted_alpha, use_gelu, out), {
        TT_CHECK_THROW(out.scalar_type() == self.scalar_type(),
                       error::kInvalidArgument)
            << "expected input and out tensors to have the same dtype, got "
            << ToString(self.scalar_type()) << " vs "
            << ToString(out.scalar_type());
        TT_THROW_IF_ERROR(AddMmActivationOut(
            self, mat1, mat2, std::move(promoted_beta),
            std::move(promoted_alpha), use_gelu, param_keys, out));
        return out;
      });
}

at::Tensor AtenAddmmDtype(const at::Tensor& self, const at::Tensor& mat1,
                          const at::Tensor& mat2, at::ScalarType out_dtype,
                          const at::Scalar& beta, const at::Scalar& alpha) {
  MaybePromotedScalar promoted_beta =
      PromoteScalar(beta).AvoidPromoting(ScalarValue::kZero, ScalarValue::kOne);
  MaybePromotedScalar promoted_alpha =
      PromoteScalar(alpha).AvoidPromoting(ScalarValue::kOne);
  TT_KERNEL(OpName::kAddmmDtype, param_keys,
            (self, mat1, mat2, out_dtype, promoted_beta, promoted_alpha), {
              TT_ASSIGN_OR_THROW(
                  auto result_buffer,
                  AddMm(self, mat1, mat2, std::move(promoted_beta),
                        std::move(promoted_alpha), out_dtype, param_keys));
              return MakeTensor(std::move(result_buffer));
            });
}

at::Tensor& AtenAddmmDtypeOut(const at::Tensor& self, const at::Tensor& mat1,
                              const at::Tensor& mat2, at::ScalarType out_dtype,
                              const at::Scalar& beta, const at::Scalar& alpha,
                              at::Tensor& out) {
  MaybePromotedScalar promoted_beta =
      PromoteScalar(beta).AvoidPromoting(ScalarValue::kZero, ScalarValue::kOne);
  MaybePromotedScalar promoted_alpha =
      PromoteScalar(alpha).AvoidPromoting(ScalarValue::kOne);
  TT_KERNEL(
      OpName::kAddmmDtypeOut, param_keys,
      (self, mat1, mat2, out_dtype, promoted_beta, promoted_alpha, out), {
        TT_CHECK_THROW(out.scalar_type() == out_dtype, error::kInvalidArgument)
            << "expected out dtype to match out_dtype, got out dtype "
            << ToString(out.scalar_type()) << " and out_dtype "
            << ToString(out_dtype);
        TT_THROW_IF_ERROR(AddMmOut(self, mat1, mat2, std::move(promoted_beta),
                                   std::move(promoted_alpha), out_dtype,
                                   param_keys, out));
        return out;
      });
}

}  // namespace torch_tpu
