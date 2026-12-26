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

#include "csrc/ops/unary_aten_kernels.h"

#include <optional>
#include <string_view>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "absl/log/absl_check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"  // IWYU pragma: keep
#include "csrc/common/to_string.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/unary.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"  // IWYU pragma: keep
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

// A "Simple Unary" op is an Aten op that:
// - takes 1 input and produces 1 output
// - the dtype and shape of the output is the same as the input
// - doesn't have any parameters
// TODO(b/442660800): minimize the number of kernels implemented by macros
#define TT_DEFINE_ATEN_UNARY_OUT(op_name, func_name, op_builder)        \
  at::Tensor& func_name##Out(const at::Tensor& self, at::Tensor& out) { \
    TT_KERNEL(op_name, _, (self, out), {                                \
      TT_THROW_IF_ERROR(::torch_tpu::UnaryOpOut(                        \
          self, out, op_builder,                                        \
          {.op_param_cache_keys = OpParamCacheKeys::Empty(),            \
           .allow_out_dtype_cast = false}));                            \
      return out;                                                       \
    });                                                                 \
  }                                                                     \
  TT_REQUIRE_SEMICOLON_

// A floating-point (FP) only op is a simple Aten op (see above), with the
// additional restriction that it will cast its integer arguments to the default
// PyTorch data type. This captures the default dtype at **dispatch** time, not
// **compile** time, to mirror eager CUDA behavior.
// This means the default dtype also needs to be included as a parameter key.
// TODO(b/440585584): parameterize by explicit output dtype, not by default
// dtype, and remove the cache to avoid unnecessary cache misses when unused.
// TODO(b/442660800): minimize the number of kernels implemented by macros
#define TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(op_name, func_name, op_builder)     \
  at::Tensor& func_name##Out(const at::Tensor& self, at::Tensor& out) {      \
    TT_KERNEL(op_name, param_keys, (self, out), {                            \
      /* Find the desired output dtype. */                                   \
      const c10::ScalarType out_dtype = ::torch_tpu::InferOutputDtype(self); \
      if (!::torch_tpu::IsFloatingPoint(self) &&                             \
          !::torch_tpu::IsComplex(self)) {                                   \
        TT_THROW_IF_ERROR(param_keys.SetParam("default_dtype", out_dtype));  \
      }                                                                      \
      TT_ASSIGN_OR_THROW(                                                    \
          const auto out_mlir_type,                                          \
          ::torch_tpu::ConvertTo<mlir::ElementType>(out_dtype));             \
      ::torch_tpu::MlirUnaryOpBuilder op_builder_with_out_dtype =            \
          [out_mlir_type](                                                   \
              mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {          \
        return op_builder(input, out_mlir_type);                             \
      };                                                                     \
      TT_THROW_IF_ERROR(::torch_tpu::UnaryOpOut(                             \
          self, out, std::move(op_builder_with_out_dtype),                   \
          {.op_param_cache_keys = std::move(param_keys),                     \
           .out_dtype = out_mlir_type}));                                    \
      return out;                                                            \
    });                                                                      \
  }                                                                          \
  TT_REQUIRE_SEMICOLON_

namespace torch_tpu {

absl::Status ValidateNotComplex(const at::Tensor& tensor,
                                const std::string_view arg_name) {
  TT_RET_CHECK(!IsComplex(tensor), error::kInvalidArgument)
      << "expected " << arg_name << " not to be complex, got "
      << ToString(tensor.scalar_type());
  return absl::OkStatus();
}

absl::StatusOr<at::Tensor> UnaryOp(const at::Tensor& self,
                                   MlirUnaryOpBuilder op_builder,
                                   UnaryOpOptions options) {
  mlir::ElementType output_dtype;
  if (options.out_dtype.has_value()) {
    output_dtype = *options.out_dtype;
  } else {
    TT_ASSIGN_OR_RETURN(output_dtype,
                        ConvertTo<mlir::ElementType>(self.scalar_type()));
  }
  if (!options.allow_low_precision_float) {
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(self));
    TT_RETURN_IF_ERROR(
        ValidateNotLowPrecisionFloat(ConvertTo<at::ScalarType>(output_dtype)));
  }
  const at::IntArrayRef output_dims = options.out_dims.has_value()
                                          ? options.out_dims.value()
                                          : at::IntArrayRef(self.sizes());
  TT_ASSIGN_OR_RETURN(
      auto result_buf,
      DispatchOp<1>(
          std::move(op_builder), self,
          {.op_name = options.op_name,
           .out_dtype = output_dtype,
           .out_dims = output_dims,
           .computation_dtype = options.computation_dtype,
           .op_param_cache_keys = std::move(options.op_param_cache_keys)}));
  return MakeTensor(std::move(result_buf));
}
absl::StatusOr<at::Tensor> UnaryOp(const at::Tensor& self, OpName op_name,
                                   MlirUnaryOpBuilder op_builder,
                                   UnaryOpOptions options) {
  ABSL_CHECK(!options.op_name.has_value())  // CRASH_OK
      << "Cannot set the op name in options when calling UnaryOp with an "
         "explicit OpName parameter.";
  options.op_name = op_name;
  return UnaryOp(self, std::move(op_builder), std::move(options));
}

absl::Status UnaryOpInPlace(at::Tensor& self, MlirUnaryOpBuilder op_builder,
                            UnaryOpOptions options) {
  if (!options.allow_low_precision_float) {
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(self));
  }
  TT_ASSIGN_OR_RETURN(const auto output_dtype,
                      ConvertTo<mlir::ElementType>(self.scalar_type()));
  return DispatchOpOut<1>(
      std::move(op_builder), self, self,
      {.op_name = options.op_name,
       .out_dtype = output_dtype,
       .out_dims = self.sizes(),
       .computation_dtype = options.computation_dtype,
       .op_param_cache_keys = std::move(options.op_param_cache_keys)});
}

absl::Status UnaryOpInPlace(at::Tensor& self, OpName op_name,
                            MlirUnaryOpBuilder op_builder,
                            UnaryOpOptions options) {
  ABSL_CHECK(!options.op_name.has_value())  // CRASH_OK
      << "Cannot set the op name in options when calling UnaryOpInPlace with "
         "an explicit OpName parameter.";
  options.op_name = op_name;
  return UnaryOpInPlace(self, std::move(op_builder), std::move(options));
}

absl::Status UnaryOpOut(const at::Tensor& self, at::Tensor& out,
                        MlirUnaryOpBuilder op_builder, UnaryOpOptions options) {
  TT_RET_CHECK(IsPrivateUse1Device(out), error::kInvalidArgument)
      << "expected the output tensor to be on "
      << GetPrivateUse1DeviceDebugName() << ", got " << out.device();

  const at::IntArrayRef shape =
      options.out_dims.has_value() ? *options.out_dims : self.sizes();

  const at::ScalarType expected_result_type =
      options.out_dtype.has_value()
          ? ConvertTo<at::ScalarType>(*options.out_dtype)
          : self.scalar_type();

  TT_RETURN_IF_ERROR(ValidateOutDtype(out, expected_result_type,
                                      options.allow_out_dtype_cast));
  if (!options.allow_low_precision_float) {
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(self));
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(expected_result_type));
    TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(out));
  }

  TT_ASSIGN_OR_RETURN(const auto output_dtype,
                      ConvertTo<mlir::ElementType>(out.scalar_type()));

  return DispatchOpOut<1>(
      std::move(op_builder), self, out,
      {.op_name = options.op_name,
       .out_dtype = output_dtype,
       .out_dims = shape,
       .computation_dtype = options.computation_dtype,
       .op_param_cache_keys = std::move(options.op_param_cache_keys)});
}

absl::Status UnaryOpOut(const at::Tensor& self, at::Tensor& out, OpName op_name,
                        MlirUnaryOpBuilder op_builder, UnaryOpOptions options) {
  ABSL_CHECK(!options.op_name.has_value())  // CRASH_OK
      << "Cannot set the op name in options when calling UnaryOpOut with an "
         "explicit OpName parameter.";
  options.op_name = op_name;
  return UnaryOpOut(self, out, std::move(op_builder), std::move(options));
}

// go/keep-sorted start
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kAcosOut, AtenAcos, BuildAcosShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kAcoshOut, AtenAcosh, BuildAcoshShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kAsinOut, AtenAsin, BuildAsinShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kAsinhOut, AtenAsinh, BuildAsinhShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kAtanOut, AtenAtan, BuildAtanShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kAtanhOut, AtenAtanh, BuildAtanhShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kCosOut, AtenCos, BuildCosShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kCoshOut, AtenCosh, BuildCoshShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kExp2Out, AtenExp2, BuildExp2Shlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kExpM1Out, AtenExpm1, BuildExpm1Shlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kExpOut, AtenExp, BuildExpShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kLog10Out, AtenLog10, BuildLog10Shlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kLog1pOut, AtenLog1p, BuildLog1pShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kLog2Out, AtenLog2, BuildLog2Shlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kLogOut, AtenLog, BuildLogShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kReciprocalOut, AtenReciprocal,
                                 BuildReciprocalShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kRsqrtOut, AtenRsqrt, BuildRsqrtShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kSinOut, AtenSin, BuildSinShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kSinhOut, AtenSinh, BuildSinhShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kSqrtOut, AtenSqrt, BuildSqrtShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kTanOut, AtenTan, BuildTanShlo);
TT_DEFINE_FP_ONLY_ATEN_UNARY_OUT(OpName::kTanhOut, AtenTanh, BuildTanhShlo);
// go/keep-sorted end

at::Tensor& AtenAbsOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kAbsOut, _, (self, out), {
    TT_ASSIGN_OR_THROW(
        const auto out_dtype,
        ConvertTo<mlir::ElementType>(c10::toRealValueType(self.scalar_type())));
    // PyTorch ATen's abs enforces check_all_same_dtype(true) for real inputs,
    // but allows promotional safe-casting for complex-to-real outputs (matching
    // unary_op_impl_with_complex_to_float_out in PyTorch's UnaryOps.cpp).
    // float8_e5m2 supports abs (as used by torchao amax calculation).
    TT_THROW_IF_ERROR(UnaryOpOut(
        self, out, BuildAbsShlo,
        {.op_param_cache_keys = OpParamCacheKeys::Empty(),
         .out_dtype = out_dtype,
         .allow_out_dtype_cast = self.is_complex() && !out.is_complex(),
         .allow_low_precision_float =
             self.scalar_type() == at::ScalarType::Float8_e5m2 &&
             out.scalar_type() == at::ScalarType::Float8_e5m2}));
    return out;
  });
}

at::Tensor& AtenErfOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kErfOut, param_keys, (self, out), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    const c10::ScalarType out_scalar_type = InferOutputDtype(self);
    if (!IsFloatingPoint(self)) {
      TT_THROW_IF_ERROR(param_keys.SetParam("default_dtype", out_scalar_type));
    }
    TT_ASSIGN_OR_THROW(const mlir::ElementType out_dtype,
                       ConvertTo<mlir::ElementType>(out_scalar_type));
    MlirUnaryOpBuilder op_builder =
        [out_dtype](mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
      return BuildErfShlo(input, out_dtype);
    };
    TT_THROW_IF_ERROR(UnaryOpOut(self, out, std::move(op_builder),
                                 {.op_param_cache_keys = std::move(param_keys),
                                  .out_dtype = out_dtype}));
    return out;
  });
}

at::Tensor& AtenErfInvOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kErfInvOut, param_keys, (self, out), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    const c10::ScalarType out_scalar_type = InferOutputDtype(self);
    if (!IsFloatingPoint(self)) {
      TT_THROW_IF_ERROR(param_keys.SetParam("default_dtype", out_scalar_type));
    }
    TT_ASSIGN_OR_THROW(const mlir::ElementType out_dtype,
                       ConvertTo<mlir::ElementType>(out_scalar_type));
    MlirUnaryOpBuilder op_builder =
        [out_dtype](mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
      return BuildErfInvShlo(input, out_dtype);
    };
    TT_THROW_IF_ERROR(UnaryOpOut(self, out, std::move(op_builder),
                                 {.op_param_cache_keys = std::move(param_keys),
                                  .out_dtype = out_dtype}));
    return out;
  });
}

at::Tensor& AtenErfcOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kErfcOut, param_keys, (self, out), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    const c10::ScalarType out_scalar_type = InferOutputDtype(self);
    if (!IsFloatingPoint(self)) {
      TT_THROW_IF_ERROR(param_keys.SetParam("default_dtype", out_scalar_type));
    }
    TT_ASSIGN_OR_THROW(const mlir::ElementType out_dtype,
                       ConvertTo<mlir::ElementType>(out_scalar_type));
    MlirUnaryOpBuilder op_builder =
        [out_dtype](mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
      return BuildErfcShlo(input, out_dtype);
    };
    TT_THROW_IF_ERROR(UnaryOpOut(self, out, std::move(op_builder),
                                 {.op_param_cache_keys = std::move(param_keys),
                                  .out_dtype = out_dtype}));
    return out;
  });
}

at::Tensor& AtenLgammaOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kLgammaOut, param_keys, (self, out), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    const c10::ScalarType out_scalar_type = InferOutputDtype(self);
    if (!IsFloatingPoint(self)) {
      TT_THROW_IF_ERROR(param_keys.SetParam("default_dtype", out_scalar_type));
    }
    TT_ASSIGN_OR_THROW(const mlir::ElementType out_dtype,
                       ConvertTo<mlir::ElementType>(out_scalar_type));
    MlirUnaryOpBuilder op_builder =
        [out_dtype](mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
      return BuildLgammaShlo(input, out_dtype);
    };
    TT_THROW_IF_ERROR(UnaryOpOut(self, out, std::move(op_builder),
                                 {.op_param_cache_keys = std::move(param_keys),
                                  .out_dtype = out_dtype}));
    return out;
  });
}

at::Tensor& AtenNegOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kNegOut, _, (self, out), {
    TT_CHECK_THROW(self.scalar_type() != at::kBool,
                   error::kPythonNotImplementedError)
        << "not implemented for " << ToString(self.scalar_type());
    TT_THROW_IF_ERROR(
        UnaryOpOut(self, out, BuildNegShlo,
                   {.op_param_cache_keys = OpParamCacheKeys::Empty(),
                    .allow_out_dtype_cast = false}));
    return out;
  });
}

at::Tensor AtenRelu(const at::Tensor& self) {
  TT_KERNEL(OpName::kRelu, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_CHECK_THROW(self.scalar_type() != at::kBool,
                   error::kPythonNotImplementedError)
        << "not implemented for " << ToString(self.scalar_type());
    TT_ASSIGN_OR_THROW(
        at::Tensor result,
        UnaryOp(self, BuildReluShlo,
                {.op_param_cache_keys = OpParamCacheKeys::Empty()}));
    return result;
  });
}

at::Tensor& AtenRelu_(at::Tensor& self) {
  TT_KERNEL(OpName::kRelu_, _, (self), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_CHECK_THROW(self.scalar_type() != at::kBool,
                   error::kPythonNotImplementedError)
        << "not implemented for " << ToString(self.scalar_type());
    TT_THROW_IF_ERROR(
        UnaryOpInPlace(self, BuildReluShlo,
                       {.op_param_cache_keys = OpParamCacheKeys::Empty()}));
    return self;
  });
}

at::Tensor& AtenSignOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kSignOut, _, (self, out), {
    TT_CHECK_THROW(!IsComplex(self), error::kInvalidArgument)
        << "expected the input dtype not to be complex, got "
        << ToString(self.scalar_type())
        << "; use torch.sgn() instead if you intend to normalize a complex "
           "tensor to each complex element having magnitude 1";
    TT_THROW_IF_ERROR(
        UnaryOpOut(self, out, BuildSignShlo,
                   {.op_param_cache_keys = OpParamCacheKeys::Empty(),
                    .allow_out_dtype_cast = false}));
    return out;
  });
}

at::Tensor& AtenSignbitOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kSignbitOut, _, (self, out), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    const auto output_dtype = mlir::ElementType::PRED;
    auto op_builder =
        [output_dtype](mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
      const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);

      if (IsBooleanType(input_type) || IsUnsignedType(input_type)) {
        return MakeConstantLike(input, false, output_dtype);
      } else if (IsFloatType(input_type)) {
        auto zero_float = MakeConstantLike(input, +0.0f);
        return mlir::stablehlo::Compare(
            input, zero_float, mlir::stablehlo::ComparisonDirection::LT,
            mlir::stablehlo::ComparisonTypeAttr::get(
                &input.getContext(),
                mlir::stablehlo::ComparisonType::TOTALORDER));
      } else {
        auto zero = MakeConstantLike(input, 0);
        return mlir::stablehlo::Compare(
            input, zero, mlir::stablehlo::ComparisonDirection::LT);
      }
    };

    TT_THROW_IF_ERROR(
        UnaryOpOut(self, out, std::move(op_builder),
                   {.op_param_cache_keys = OpParamCacheKeys::Empty(),
                    .out_dtype = output_dtype,
                    .allow_out_dtype_cast = false}));
    return out;
  });
}

at::Tensor& AtenTruncOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kTruncOut, _, (self, out), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_CHECK_THROW(self.scalar_type() != at::kBool, error::kInvalidArgument)
        << "does not support boolean types";
    TT_THROW_IF_ERROR(
        UnaryOpOut(self, out, BuildTruncShlo,
                   {.op_param_cache_keys = OpParamCacheKeys::Empty(),
                    .allow_out_dtype_cast = false}));
    return out;
  });
}

// go/keep-sorted start
TT_DEFINE_ATEN_UNARY_OUT(OpName::kConjPhysicalOut, AtenConjPhysical,
                         BuildConjPhysicalShlo);
TT_DEFINE_ATEN_UNARY_OUT(OpName::kLiftFreshOut, AtenLiftFresh,
                         BuildLiftFreshShlo);
TT_DEFINE_ATEN_UNARY_OUT(OpName::kSgnOut, AtenSgn, BuildSgnShlo);
// go/keep-sorted end

at::Tensor& AtenBitwiseNotOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kBitwiseNotOut, _, (self, out), {
    TT_CHECK_THROW(!IsFloatingPoint(self) && !IsComplex(self),
                   error::kInvalidArgument)
        << "expected the dtype of the argument to be neither "
           "floating-point nor complex, got "
        << ToString(self.scalar_type());
    TT_THROW_IF_ERROR(
        UnaryOpOut(self, out, BuildNotShlo,
                   {.op_param_cache_keys = OpParamCacheKeys::Empty(),
                    .allow_out_dtype_cast = false}));
    return out;
  });
}

at::Tensor& AtenCeilOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kCeilOut, _, (self, out), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_CHECK_THROW(self.scalar_type() != at::kBool,
                   error::kPythonNotImplementedError)
        << "not implemented for " << ToString(self.scalar_type());
    TT_THROW_IF_ERROR(
        UnaryOpOut(self, out, BuildCeilShlo,
                   {.op_param_cache_keys = OpParamCacheKeys::Empty(),
                    .allow_out_dtype_cast = false}));
    return out;
  });
}

at::Tensor& AtenFloorOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kFloorOut, _, (self, out), {
    TT_THROW_IF_ERROR(ValidateNotComplex(self, /*arg_name=*/"self"));
    TT_CHECK_THROW(self.scalar_type() != at::kBool,
                   error::kPythonNotImplementedError)
        << "not implemented for " << ToString(self.scalar_type());
    TT_THROW_IF_ERROR(
        UnaryOpOut(self, out, BuildFloorShlo,
                   {.op_param_cache_keys = OpParamCacheKeys::Empty(),
                    .allow_out_dtype_cast = false}));
    return out;
  });
}

at::Tensor& AtenFracOut(const at::Tensor& self, at::Tensor& out) {
  TT_KERNEL(OpName::kFracOut, _, (self, out), {
    TT_CHECK_THROW(c10::isFloatingType(self.scalar_type()),
                   error::kInvalidArgument)
        << "expected the input dtype to be floating point, got "
        << ToString(self.scalar_type());
    TT_THROW_IF_ERROR(
        UnaryOpOut(self, out, BuildFracShlo,
                   {.op_param_cache_keys = OpParamCacheKeys::Empty(),
                    .allow_out_dtype_cast = false}));
    return out;
  });
}

}  // namespace torch_tpu
