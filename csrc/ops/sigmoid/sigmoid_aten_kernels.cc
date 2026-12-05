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

#include "csrc/ops/sigmoid/sigmoid_aten_kernels.h"

#include <tuple>
#include <utility>

#include "ATen/core/TensorBody.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/resize/resize_aten_kernels.h"
#include "csrc/ops/unary.h"
#include "csrc/ops/unary_aten_kernels.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

// Sigmoid backward formula:
// d(sigmoid(x))/dx = sigmoid(x) * (1 - sigmoid(x))
// So, grad_input = grad_output * conj(output * (1 - output)),
// where output = sigmoid(x).
absl::StatusOr<mlir::MlirOp> BuildSigmoidBackwardShlo(mlir::MlirOp grad_output,
                                                      mlir::MlirOp output) {
  const mlir::ElementType orig_dtype = GetElementTypeOrDie(output);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(orig_dtype));
  TT_ASSIGN_OR_RETURN(grad_output, CastIfNeeded(grad_output, compute_dtype));
  TT_ASSIGN_OR_RETURN(output, CastIfNeeded(output, compute_dtype));

  auto one = MakeConstantLike(output, 1.0);
  auto sub = mlir::stablehlo::Subtract(one, output);
  auto mul = mlir::stablehlo::Mul(output, sub);

  // For complex numbers, the gradient is grad_output * conj(f'(x))
  TT_ASSIGN_OR_RETURN(auto conj_mul, BuildConjPhysicalShlo(mul));

  auto result = mlir::stablehlo::Mul(grad_output, conj_mul);
  return CastIfNeeded(result, orig_dtype);
}

absl::Status LogSigmoidForward(const at::Tensor& self, at::Tensor& out,
                               at::Tensor& buffer) {
  TT_RET_CHECK(self.is_floating_point(), error::kInvalidArgument)
      << "expected the input dtype to be floating point, got "
      << ToString(self.scalar_type());

  TT_RETURN_IF_ERROR(ValidateOutDtype(out, self.scalar_type(),
                                      /*allow_out_dtype_cast=*/false));
  TT_RETURN_IF_ERROR(ValidateOutDtype(buffer, self.scalar_type(),
                                      /*allow_out_dtype_cast=*/false));

  TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(out, self.sizes()));
  TT_RETURN_IF_ERROR(ResizeTensorIfShapeDiffers(buffer, self.sizes()));

  auto op_builder =
      [](mlir::MlirOp self_op) -> absl::StatusOr<MlirOpResults<2>> {
    const mlir::ElementType orig_dtype = GetElementTypeOrDie(self_op);
    TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                        InferComputationDtype(orig_dtype));
    TT_ASSIGN_OR_RETURN(self_op, CastIfNeeded(self_op, compute_dtype));

    // Stable formula for log_sigmoid:
    // log_sigmoid(x) = -softplus(-x) = -(max(-x, 0) + log1p(exp(-|x|)))
    auto neg_self_op = mlir::stablehlo::Neg(self_op);
    auto zero = MakeConstantLike(self_op, 0.0);
    auto max_val = mlir::stablehlo::Max(neg_self_op, zero);

    auto is_nan = mlir::stablehlo::Compare(
        neg_self_op, neg_self_op, mlir::stablehlo::ComparisonDirection::NE);

    auto abs_val = mlir::stablehlo::Abs(self_op);
    auto neg_abs = mlir::stablehlo::Neg(abs_val);
    auto exp_val = mlir::stablehlo::Exp(neg_abs);

    mlir::MlirOp log1p_val;
    if (compute_dtype == mlir::ElementType::F32) {
      // Evaluate log1p(z) = 2 * artanh(s)
      // = s * (2 + 2/3*s^2 + 2/5*s^4 + ... + 2/13*s^12)
      // via Horner's scheme, where z = exp(-|x|) in [0, 1] and
      // s = z / (2 + z) in [0, 1/3].
      auto two = MakeConstantLike(self_op, 2.0);
      auto c1 = MakeConstantLike(self_op, 2.0 / 3.0);
      auto c2 = MakeConstantLike(self_op, 2.0 / 5.0);
      auto c3 = MakeConstantLike(self_op, 2.0 / 7.0);
      auto c4 = MakeConstantLike(self_op, 2.0 / 9.0);
      auto c5 = MakeConstantLike(self_op, 2.0 / 11.0);
      auto c6 = MakeConstantLike(self_op, 2.0 / 13.0);

      auto two_plus_z = mlir::stablehlo::Add(two, exp_val);
      auto s = mlir::stablehlo::Div(exp_val, two_plus_z);
      auto s2 = mlir::stablehlo::Mul(s, s);
      auto MulAdd = [](mlir::MlirOp a, mlir::MlirOp b, mlir::MlirOp c) {
        auto mul_res = mlir::stablehlo::Mul(a, b);
        return mlir::stablehlo::Add(mul_res, c);
      };

      auto p = MulAdd(c6, s2, c5);
      p = MulAdd(p, s2, c4);
      p = MulAdd(p, s2, c3);
      p = MulAdd(p, s2, c2);
      p = MulAdd(p, s2, c1);
      p = MulAdd(p, s2, two);
      log1p_val = mlir::stablehlo::Mul(s, p);
    } else {
      log1p_val = mlir::stablehlo::Log1p(exp_val);
    }

    auto sum_val = mlir::stablehlo::Add(max_val, log1p_val);

    auto res = mlir::stablehlo::Select(is_nan, neg_self_op, sum_val);
    auto output = mlir::stablehlo::Neg(res);

    TT_ASSIGN_OR_RETURN(output, CastIfNeeded(output, orig_dtype));
    TT_ASSIGN_OR_RETURN(exp_val, CastIfNeeded(exp_val, orig_dtype));
    return MlirOpResults<2>{output, exp_val};
  };

  c10::ScalarType out_scalar_type = self.scalar_type();
  if (IsIntegral(out_scalar_type)) {
    out_scalar_type = c10::ScalarType::Float;
  }
  TT_ASSIGN_OR_RETURN(mlir::ElementType dtype,
                      ConvertTo<mlir::ElementType>(out_scalar_type));

  return DispatchOpOut<1, 2>(
      std::move(op_builder), self, {out, buffer},
      {.out_dtypes = {dtype, dtype},
       .out_dims_list = {self.sizes(), self.sizes()},
       .op_param_cache_keys = OpParamCacheKeys::Empty()});
}

absl::Status LogSigmoidBackward(const at::Tensor& grad_output,
                                const at::Tensor& self,
                                const at::Tensor& /*buffer*/,
                                at::Tensor& grad_input) {
  TT_RET_CHECK(self.is_floating_point(), error::kInvalidArgument)
      << "expected the input dtype to be floating point, got "
      << ToString(self.scalar_type());

  auto op_builder = [](FixedSizeSpan<mlir::MlirOp, 2> inputs)
      -> absl::StatusOr<mlir::MlirOp> {
    auto& [grad_output_op, self_op] = inputs;

    const mlir::ElementType orig_dtype = GetElementTypeOrDie(self_op);
    TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                        InferComputationDtype(orig_dtype));
    TT_ASSIGN_OR_RETURN(grad_output_op,
                        CastIfNeeded(grad_output_op, compute_dtype));
    TT_ASSIGN_OR_RETURN(self_op, CastIfNeeded(self_op, compute_dtype));

    mlir::MlirOp zero = MakeConstantLike(self_op, 0.0);
    mlir::MlirOp one = MakeConstantLike(self_op, 1.0);
    mlir::MlirOp neg_one = MakeConstantLike(self_op, -1.0);

    mlir::MlirOp self_lt_zero = mlir::stablehlo::Compare(
        self_op, zero, mlir::stablehlo::ComparisonDirection::LT);

    mlir::MlirOp max_deriv = mlir::stablehlo::Select(self_lt_zero, one, zero);
    mlir::MlirOp sign = mlir::stablehlo::Select(self_lt_zero, one, neg_one);

    // Recompute z = exp(-|self|) in compute_dtype (matching CUDA) rather than
    // reading `buffer`, which is quantized to low precision in forward.
    mlir::MlirOp abs_self = mlir::stablehlo::Abs(self_op);
    mlir::MlirOp neg_abs_self = mlir::stablehlo::Neg(abs_self);
    mlir::MlirOp z = mlir::stablehlo::Exp(neg_abs_self);

    mlir::MlirOp one_plus_z = mlir::stablehlo::Add(one, z);
    mlir::MlirOp z_div = mlir::stablehlo::Div(z, one_plus_z);
    mlir::MlirOp sign_mul = mlir::stablehlo::Mul(sign, z_div);
    mlir::MlirOp deriv = mlir::stablehlo::Subtract(max_deriv, sign_mul);
    mlir::MlirOp result = mlir::stablehlo::Mul(grad_output_op, deriv);

    return CastIfNeeded(result, orig_dtype);
  };

  c10::ScalarType out_scalar_type = grad_output.scalar_type();
  TT_ASSIGN_OR_RETURN(mlir::ElementType dtype,
                      ConvertTo<mlir::ElementType>(out_scalar_type));

  DispatchOpOptions<1> options = {
      .out_dtype = dtype,
      .out_dims = grad_output.sizes(),
      .op_param_cache_keys = OpParamCacheKeys::Empty(),
  };
  return DispatchOpOut<2>(std::move(op_builder), {grad_output, self},
                          grad_input, std::move(options));
}

}  // namespace

absl::StatusOr<mlir::MlirOp> BuildSigmoidShlo(
    mlir::MlirOp input_op, const mlir::ElementType out_dtype) {
  // Convert integral and boolean dtypes to `out_dtype` before evaluating
  // sigmoid since StableHLO doesn't support floating-point ops for integer
  // dtypes.
  TT_ASSIGN_OR_RETURN(input_op, ConvertIfInteger(input_op, out_dtype));
  const mlir::ElementType orig_dtype = GetElementTypeOrDie(input_op);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(orig_dtype));
  TT_ASSIGN_OR_RETURN(input_op, CastIfNeeded(input_op, compute_dtype));

  mlir::MlirOp one = MakeConstantLike(input_op, 1.0);
  mlir::MlirOp neg_x = mlir::stablehlo::Neg(input_op);
  mlir::MlirOp exp_neg_x = mlir::stablehlo::Exp(neg_x);
  mlir::MlirOp denom = mlir::stablehlo::Add(one, exp_neg_x);
  mlir::MlirOp result = mlir::stablehlo::Div(one, denom);
  return CastIfNeeded(result, orig_dtype);
}

at::Tensor& AtenSigmoidOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kSigmoidOut, param_keys, (self, out), {
    const c10::ScalarType out_scalar_type = InferOutputDtype(self);
    if (!IsFloatingPoint(self) && !IsComplex(self)) {
      TT_THROW_IF_ERROR(param_keys.SetParam("default_dtype", out_scalar_type));
    }
    TT_ASSIGN_OR_THROW(const mlir::ElementType out_dtype,
                       ConvertTo<mlir::ElementType>(out_scalar_type));
    MlirUnaryOpBuilder op_builder =
        [out_dtype](mlir::MlirOp input_op) -> absl::StatusOr<mlir::MlirOp> {
      return BuildSigmoidShlo(input_op, out_dtype);
    };
    TT_THROW_IF_ERROR(UnaryOpOut(self, out, std::move(op_builder),
                                 {.op_param_cache_keys = std::move(param_keys),
                                  .out_dtype = out_dtype}));
    return out;
  });
}

at::Tensor& AtenSigmoidBackwardGradInput(const at::Tensor& grad_output,
                                         const at::Tensor& output,
                                         at::Tensor& grad_input) {
  TT_KERNEL(
      OpName::kSigmoidBackwardGradInput, _, (grad_output, output, grad_input), {
        TT_CHECK_THROW(output.is_floating_point() || output.is_complex(),
                       error::kPythonNotImplementedError)
            << "not implemented for input type "
            << ToString(output.scalar_type());
        TT_ASSIGN_OR_THROW(  // ERROR_COV_INFEASIBLE=all dtypes are supported.
            const auto output_mlir_type,
            ConvertTo<mlir::ElementType>(output.scalar_type()));
        const auto comp_type = ToAccumulateType(output.scalar_type());
        TT_ASSIGN_OR_THROW(const auto computation_dtype,
                           ConvertTo<mlir::ElementType>(comp_type));

        DispatchOpOptions<1> options = {
            .out_dtype = output_mlir_type,
            .out_dims = grad_input.sizes(),
            .computation_dtype = computation_dtype,
            .op_param_cache_keys = OpParamCacheKeys::Empty(),
        };
        TT_THROW_IF_ERROR(DispatchOpOut<2>(
            [](FixedSizeSpan<mlir::MlirOp, 2> inputs)
                -> absl::StatusOr<mlir::MlirOp> {
              auto& [grad_output_op, output_op] = inputs;
              return BuildSigmoidBackwardShlo(grad_output_op, output_op);
            },
            {grad_output, output}, grad_input, std::move(options)));
        return grad_input;
      });
}

std::tuple<at::Tensor&, at::Tensor&> AtenLogSigmoidForwardOut(
    const at::Tensor& self, at::Tensor& out, at::Tensor& buffer) {
  TT_KERNEL(OpName::kLogSigmoidForwardOut, _, (self, out, buffer), {
    TT_THROW_IF_ERROR(LogSigmoidForward(self, out, buffer));
    return {out, buffer};
  });
}

std::tuple<at::Tensor, at::Tensor> AtenLogSigmoidForward(
    const at::Tensor& self) {
  TT_KERNEL(OpName::kLogSigmoidForward, _, (self), {
    TT_ASSIGN_OR_THROW(
        at::Tensor output,
        MakeEmptyTensor(self.sizes(), self.scalar_type(), self.device()));
    TT_ASSIGN_OR_THROW(
        at::Tensor buffer,
        MakeEmptyTensor(self.sizes(), self.scalar_type(), self.device()));
    TT_THROW_IF_ERROR(LogSigmoidForward(self, output, buffer));
    return {output, buffer};
  });
}

at::Tensor& AtenLogSigmoidBackwardGradInput(const at::Tensor& grad_output,
                                            const at::Tensor& self,
                                            const at::Tensor& buffer,
                                            at::Tensor& grad_input) {
  TT_KERNEL(OpName::kLogSigmoidBackwardGradInput, _,
            (grad_output, self, buffer, grad_input), {
              TT_THROW_IF_ERROR(
                  LogSigmoidBackward(grad_output, self, buffer, grad_input));
              return grad_input;
            });
}

at::Tensor AtenLogSigmoidBackward(const at::Tensor& grad_output,
                                  const at::Tensor& self,
                                  const at::Tensor& buffer) {
  TT_KERNEL(OpName::kLogSigmoidBackward, _, (grad_output, self, buffer), {
    TT_ASSIGN_OR_THROW(
        at::Tensor grad_input,
        MakeEmptyTensor(grad_output.sizes(), grad_output.scalar_type(),
                        grad_output.device()));
    TT_THROW_IF_ERROR(
        LogSigmoidBackward(grad_output, self, buffer, grad_input));
    return grad_input;
  });
}

}  // namespace torch_tpu
