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

#include "csrc/ops/normal/normal_aten_kernels.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Generator.h"
#include "ATen/core/TensorBody.h"
#include "absl/base/optimization.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/const_tensor.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/common/warnings.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/copy_from/copy_common.h"
#include "csrc/ops/copy_from/tpu_to_cpu.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/min_max/min_max.h"
#include "csrc/ops/min_max/min_max_aten_kernels.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/rng_utils.h"
#include "csrc/ops/uniform/uniform.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/ChloBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

// Generates a standard normal distribution N(0, 1) using the Inverse Transform
// Sampling method (via the inverse error function).
//
// We generate a uniform random variable in [from, 1.0) and apply chlo::ErfInv
// to map it to a normal distribution.
absl::StatusOr<MlirOpResults<1>> BuildStandardNormalShlo(
    mlir::MlirOp rng_state, llvm::ArrayRef<int64_t> shape,
    mlir::ElementType type) {
  // Use chlo::erfcinv to generate a standard normal distribution from a uniform
  // distribution.
  // Compute nextafter(-1, 0) in the target type to prevent erfinv(-1) = -inf.
  const mlir::Type mlir_type =
      mlir::getElementType(rng_state.getContext(), type);
  auto float_type = mlir::cast<mlir::FloatType>(mlir_type);
  llvm::APFloat from_ap(float_type.getFloatSemantics(), "-1.0");
  from_ap.next(/*nextDown=*/false);
  double from = from_ap.convertToDouble();
  TT_ASSIGN_OR_RETURN(auto uniform_results,
                      BuildUniformShlo(rng_state, from, 1.0, shape, type));
  auto uniform_op = uniform_results;
  auto erf_inv_op = mlir::chlo::ErfInv(uniform_op);
  auto two = MakeConstantLike(erf_inv_op, 2.0, type);
  auto sqrt_two = mlir::stablehlo::Sqrt(two);
  auto gaussian_op = mlir::stablehlo::Mul(erf_inv_op, sqrt_two);
  return gaussian_op;
}

// Scales and shifts the standard normal distribution to match the requested
// mean and standard deviation for real-valued outputs:
// Y = std * X_std + mean.
//
// Computations run in `InferComputationDtype(out_dtype)` (`F32` for
// `BF16`/`F16`/`F32`, `F64` for `F64`) before casting to `out_dtype`, matching
// PyTorch's `normal_kernel` so reduced-precision outputs retain full mantissa
// resolution and Gaussian tail reach.
absl::StatusOr<MlirOpResults<1>> BuildNormalRealShlo(
    mlir::MlirOp rng_state, mlir::MlirOp mean_op, mlir::MlirOp std_op,
    const llvm::ArrayRef<int64_t> out_dims, const mlir::ElementType out_dtype) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(out_dtype));
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp std_normal,
      BuildStandardNormalShlo(rng_state, out_dims, compute_dtype));

  TT_ASSIGN_OR_RETURN(mlir::MlirOp mean, CastIfNeeded(mean_op, compute_dtype));
  TT_ASSIGN_OR_RETURN(mean, BroadcastIfNeeded(mean, out_dims));

  TT_ASSIGN_OR_RETURN(mlir::MlirOp std, CastIfNeeded(std_op, compute_dtype));
  TT_ASSIGN_OR_RETURN(std, BroadcastIfNeeded(std, out_dims));

  mlir::MlirOp normal_with_variance = mlir::stablehlo::Mul(std_normal, std);
  mlir::MlirOp normal = mlir::stablehlo::Add(normal_with_variance, mean);
  return CastIfNeeded(normal, out_dtype);
}

enum class ComplexScalarMeanMode {
  // Real mean shifts only the real component (E[Z] = mean + 0j), matching
  // `at::full({}, mean, output.options())` in `normal.float_Tensor_out`.
  kRealOnly,
  // Real mean shifts both real and imaginary components
  // (E[Z] = mean + i * mean), matching
  // `view_as_real(self).normal_(mean, std / sqrt(2))` in `normal_`.
  kBothComponents,
};

// Generates a complex-valued normal distribution.
//
// In PyTorch, a complex normal variable Z = X + iY has independent real (X) and
// imaginary (Y) parts, each with half the variance of the target distribution
// (variance = std^2 / 2). This means the standard deviation of each component
// is std / sqrt(2).
//
// We generate a standard normal of shape [S, 2] (where S is the output shape)
// to get independent random numbers for both components, slice them, apply the
// scaling and shifting, and combine them using stablehlo::Complex.
absl::StatusOr<MlirOpResults<1>> BuildNormalComplexShlo(
    mlir::MlirOp rng_state, mlir::MlirOp mean_op, mlir::MlirOp std_op,
    const llvm::ArrayRef<int64_t> out_dims, const mlir::ElementType out_dtype,
    const ComplexScalarMeanMode scalar_mean_mode) {
  const mlir::ElementType real_dtype = RealComponentOf(out_dtype);

  // 1. Generate standard normal [S, 2]
  llvm::SmallVector<int64_t> rng_shape(out_dims.begin(), out_dims.end());
  rng_shape.push_back(2);

  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp std_normal_raw,
      BuildStandardNormalShlo(rng_state, rng_shape, real_dtype));

  // 2. Slice and Squeeze to get real and imag components [S]
  const int64_t rank = out_dims.size();

  llvm::SmallVector<int64_t> start_indices_real(rank + 1, 0);
  llvm::SmallVector<int64_t> limit_indices_real(rng_shape.begin(),
                                                rng_shape.end());
  limit_indices_real[rank] = 1;
  const llvm::SmallVector<int64_t> strides(rank + 1, 1);

  mlir::MlirOp slice_real = mlir::stablehlo::Slice(
      std_normal_raw, start_indices_real, limit_indices_real, strides);

  llvm::SmallVector<int64_t> start_indices_imag(rank + 1, 0);
  start_indices_imag[rank] = 1;
  llvm::SmallVector<int64_t> limit_indices_imag(rng_shape.begin(),
                                                rng_shape.end());
  limit_indices_imag[rank] = 2;

  mlir::MlirOp slice_imag = mlir::stablehlo::Slice(
      std_normal_raw, start_indices_imag, limit_indices_imag, strides);

  mlir::MlirOp std_normal_real = mlir::stablehlo::Reshape(slice_real, out_dims);
  mlir::MlirOp std_normal_imag = mlir::stablehlo::Reshape(slice_imag, out_dims);

  // 3. Prepare mean components [S]
  mlir::MlirOp mean_real, mean_imag;
  const mlir::RankedTensorType mean_type = GetTensorTypeOrDie(mean_op);
  if (mlir::isa<mlir::ComplexType>(mean_type.getElementType())) {
    mean_real = mlir::stablehlo::Real(mean_op);
    mean_imag = mlir::stablehlo::Imag(mean_op);
    TT_ASSIGN_OR_RETURN(mean_real, CastIfNeeded(mean_real, real_dtype));
    TT_ASSIGN_OR_RETURN(mean_imag, CastIfNeeded(mean_imag, real_dtype));
    TT_ASSIGN_OR_RETURN(mean_real, BroadcastIfNeeded(mean_real, out_dims));
    TT_ASSIGN_OR_RETURN(mean_imag, BroadcastIfNeeded(mean_imag, out_dims));
  } else {
    TT_ASSIGN_OR_RETURN(mean_real, CastIfNeeded(mean_op, real_dtype));
    TT_ASSIGN_OR_RETURN(mean_real, BroadcastIfNeeded(mean_real, out_dims));
    mean_imag = scalar_mean_mode == ComplexScalarMeanMode::kBothComponents
                    ? mean_real
                    : MakeConstantLike(std_normal_real, 0.0, real_dtype);
  }

  // 4. Prepare std [S]
  TT_ASSIGN_OR_RETURN(mlir::MlirOp std_real, CastIfNeeded(std_op, real_dtype));
  TT_ASSIGN_OR_RETURN(std_real, BroadcastIfNeeded(std_real, out_dims));

  // 5. Scale std by 1/sqrt(2)
  mlir::MlirOp std_scale =
      MakeConstantLike(std_normal_real, 1.0 / std::sqrt(2.0), real_dtype);
  mlir::MlirOp scaled_std = mlir::stablehlo::Mul(std_real, std_scale);

  // 6. Compute real and imag parts
  mlir::MlirOp mul_real = mlir::stablehlo::Mul(std_normal_real, scaled_std);
  mlir::MlirOp real_part = mlir::stablehlo::Add(mul_real, mean_real);
  mlir::MlirOp mul_imag = mlir::stablehlo::Mul(std_normal_imag, scaled_std);
  mlir::MlirOp imag_part = mlir::stablehlo::Add(mul_imag, mean_imag);

  // 7. Combine
  return mlir::stablehlo::Complex(real_part, imag_part);
}

// Unified entry point for building normal distribution graphs. Dispatches to
// the real or complex implementation based on the output data type.
absl::StatusOr<MlirOpResults<1>> BuildNormalShlo(
    mlir::MlirOp rng_state, mlir::MlirOp mean_op, mlir::MlirOp std_op,
    const llvm::ArrayRef<int64_t> out_dims, const mlir::ElementType out_dtype,
    const ComplexScalarMeanMode scalar_mean_mode =
        ComplexScalarMeanMode::kRealOnly) {
  if (mlir::IsComplex(out_dtype)) {
    return BuildNormalComplexShlo(rng_state, mean_op, std_op, out_dims,
                                  out_dtype, scalar_mean_mode);
  }
  return BuildNormalRealShlo(rng_state, mean_op, std_op, out_dims, out_dtype);
}

absl::Status ValidateNormalPreconditions(const ConstTensor& tensor,
                                         const std::string_view arg_name) {
  TT_RET_CHECK(tensor.is_floating_point() || tensor.is_complex(),
               error::kInvalidArgument)
      << "expected the " << arg_name
      << " tensor to be floating point or complex type, got "
      << ToString(tensor.scalar_type());
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(tensor.scalar_type()));
  return absl::OkStatus();
}

absl::Status ValidateNormalStdPreconditions(const double std) {
  TT_RET_CHECK(std >= 0.0, error::kInvalidArgument)
      << "expected std >= 0.0, got " << std;
  return absl::OkStatus();
}

enum class StdDtypeMode {
  // Allows floating-point and integer `std` tensors (`normal.Tensor_Tensor*`).
  kAllowInteger,
  // Restricts `std` tensors to floating-point types (`normal.float_Tensor*`).
  kFloatOnly,
};

absl::Status ValidateNormalStdPreconditions(
    const at::Tensor& std,
    const StdDtypeMode dtype_mode = StdDtypeMode::kAllowInteger) {
  const bool allow_integer = dtype_mode == StdDtypeMode::kAllowInteger;
  TT_RET_CHECK(IsFloatingPoint(std) || (allow_integer && IsInteger(std)),
               error::kInvalidArgument)
      << "expected the std tensor to be "
      << (allow_integer ? "non-complex" : "floating point") << ", got "
      << ToString(std.scalar_type());
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(std));
  if (std.numel() == 0) {
    return absl::OkStatus();
  }

  // Skip synchronous device-to-host transfer during compilation/tracing or
  // manual-sync deferral on the calling thread, or while a graph capture is
  // active in the process.
  if (!AllowsHostSyncValidation()) {
    if (ABSL_PREDICT_FALSE(IsGraphCaptureActive())) {
      TT_WARN_ONCE(
          WarningCategory::kCorrectness,
          "skipping std >= 0 validation in torch.normal() while a graph "
          "capture is active");
    }
    return absl::OkStatus();
  }

  // Run min natively on TPU.
  TT_ASSIGN_OR_RETURN(DeviceBufferRef min_buf,
                      DispatchUnaryMinMax(std, MinMaxOp::kMin, OpName::kMin));
  // Blocking copy so that we can immediately call .item() and check the value.
  TT_ASSIGN_OR_RETURN(
      at::Tensor cpu_min,
      CopyDeviceBufferRefToCpuTensor(
          min_buf, GetTransferSyncMode(/*non_blocking=*/false)));
  TT_RET_CHECK(cpu_min.item<double>() >= 0.0, error::kInvalidArgument)
      << "expected all elements of std >= 0.0, got min element: "
      << cpu_min.item();

  return absl::OkStatus();
}

NAryMlirOpBuilder<3, 1> GetNormalBuilder(
    const absl::Span<const int64_t> out_dims, const mlir::ElementType mlir_type,
    const ComplexScalarMeanMode scalar_mean_mode =
        ComplexScalarMeanMode::kRealOnly) {
  return [out_dims = CopyIntVector(out_dims), mlir_type,
          scalar_mean_mode](FixedSizeSpan<mlir::MlirOp, 3> inputs)
             -> absl::StatusOr<MlirOpResults<1>> {
    auto [mean_op, std_op, rng_state] = inputs;
    return BuildNormalShlo(rng_state, mean_op, std_op, out_dims, mlir_type,
                           scalar_mean_mode);
  };
}

absl::StatusOr<RngUsage> GetNormalRngUsage(
    const absl::Span<const int64_t> out_dims,
    const mlir::ElementType out_dtype) {
  TT_ASSIGN_OR_RETURN(const int64_t num_elements, NumElements(out_dims));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(out_dtype));
  return RngUsage{.num_elements = num_elements,
                  .bit_width = TorchEquivalentBitwidth(compute_dtype)};
}

at::ScalarType GetNormalScalarComputeType(const mlir::ElementType out_dtype) {
  return InferComputationDtype(
      ConvertTo<at::ScalarType>(RealComponentOf(out_dtype)));
}

absl::StatusOr<at::Tensor> DispatchNormal(
    std::optional<at::Generator> generator, const at::Tensor& mean,
    const at::Tensor& std, const mlir::ElementType mlir_type,
    const absl::Span<const int64_t> out_dims) {
  TT_ASSIGN_OR_RETURN(const RngUsage usage,
                      GetNormalRngUsage(out_dims, mlir_type));
  NAryMlirOpBuilder<3, 1> builder = GetNormalBuilder(out_dims, mlir_type);
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef output_buf,
      DispatchRngOpAndReturnBuffer(
          std::move(generator),
          [&]  // REF_CAPTURE_OK=called synchronously
          (at::Tensor rng_input_state)
              -> absl::StatusOr<std::vector<DeviceBufferRef>> {
            TT_ASSIGN_OR_RETURN(
                DeviceBufferRef buf,
                (DispatchOp<3, 1>(
                    std::move(builder), {mean, std, rng_input_state},
                    {.out_dtype = mlir_type,
                     .out_dims = out_dims,
                     .op_param_cache_keys = OpParamCacheKeys::Empty()})));
            return std::vector<DeviceBufferRef>{std::move(buf)};
          },
          usage));
  return MakeTensor(std::move(output_buf));
}

absl::Status DispatchNormalOut(std::optional<at::Generator> generator,
                               const at::Tensor& mean, const at::Tensor& std,
                               at::Tensor& out,
                               const mlir::ElementType mlir_type,
                               const absl::Span<const int64_t> out_dims,
                               const ComplexScalarMeanMode scalar_mean_mode =
                                   ComplexScalarMeanMode::kRealOnly) {
  TT_ASSIGN_OR_RETURN(const RngUsage usage,
                      GetNormalRngUsage(out_dims, mlir_type));
  NAryMlirOpBuilder<3, 1> builder =
      GetNormalBuilder(out_dims, mlir_type, scalar_mean_mode);
  return DispatchRngOpOut(
      out, std::move(generator), mlir_type,
      [&]  // REF_CAPTURE_OK=called synchronously
      (at::Tensor rng_input_state) -> absl::Status {
        return DispatchOpOut<3, 1>(
            std::move(builder), {mean, std, rng_input_state}, out,
            {.out_dtype = mlir_type,
             .out_dims = out_dims,
             .op_param_cache_keys = OpParamCacheKeys::Empty()});
      },
      usage);
}

}  // namespace

at::Tensor& AtenNormal_(at::Tensor& self, const double mean, const double std,
                        std::optional<at::Generator> generator) {
  PromotedScalar promoted_mean = PromoteScalar(at::Scalar(mean));
  PromotedScalar promoted_std = PromoteScalar(at::Scalar(std));
  TT_KERNEL(
      OpName::kNormal_, _,
      (self, promoted_mean, promoted_std,
       IgnoreInCacheKey(generator, "Doesn't affect SHLO")),
      {
        TT_THROW_IF_ERROR(
            ValidateNormalPreconditions(self, /*arg_name=*/"self"));
        TT_THROW_IF_ERROR(ValidateNormalStdPreconditions(std));

        TT_ASSIGN_OR_THROW(const mlir::ElementType mlir_type,
                           ConvertTo<mlir::ElementType>(self.scalar_type()));
        const at::ScalarType compute_scalar_type =
            GetNormalScalarComputeType(mlir_type);
        TT_ASSIGN_OR_THROW(const at::Tensor mean_tensor,
                           promoted_mean.GetTensor(compute_scalar_type));
        TT_ASSIGN_OR_THROW(const at::Tensor std_tensor,
                           promoted_std.GetTensor(compute_scalar_type));

        TT_THROW_IF_ERROR(DispatchNormalOut(
            std::move(generator), mean_tensor, std_tensor, self, mlir_type,
            self.sizes(), ComplexScalarMeanMode::kBothComponents));
        return self;
      });
}

at::Tensor AtenNormalFloatTensor(const double mean, const at::Tensor& std,
                                 std::optional<at::Generator> generator) {
  PromotedScalar promoted_mean = PromoteScalar(at::Scalar(mean));
  TT_KERNEL(
      OpName::kNormalFloatTensor, _,
      (promoted_mean, std, IgnoreInCacheKey(generator, "Doesn't affect SHLO")),
      {
        TT_THROW_IF_ERROR(
            // This variant (scalar mean, tensor std) does not allow
            // integer std.
            ValidateNormalStdPreconditions(std, StdDtypeMode::kFloatOnly));

        const at::ScalarType out_dtype = std.scalar_type();
        TT_ASSIGN_OR_THROW(const mlir::ElementType mlir_type,
                           ConvertTo<mlir::ElementType>(out_dtype));
        const at::ScalarType compute_scalar_type =
            GetNormalScalarComputeType(mlir_type);
        TT_ASSIGN_OR_THROW(const at::Tensor mean_tensor,
                           promoted_mean.GetTensor(compute_scalar_type));

        TT_ASSIGN_OR_THROW(at::Tensor result,
                           DispatchNormal(std::move(generator), mean_tensor,
                                          std, mlir_type, std.sizes()));
        return result;
      });
}

at::Tensor& AtenNormalFloatTensorOut(const double mean, const at::Tensor& std,
                                     std::optional<at::Generator> generator,
                                     at::Tensor& out) {
  PromotedScalar promoted_mean = PromoteScalar(at::Scalar(mean));
  TT_KERNEL(
      OpName::kNormalFloatTensorOut, _,
      (promoted_mean, std, IgnoreInCacheKey(generator, "Doesn't affect SHLO"),
       out),
      {
        TT_THROW_IF_ERROR(
            // This variant (scalar mean, tensor std) does not allow
            // integer std.
            ValidateNormalStdPreconditions(std, StdDtypeMode::kFloatOnly));
        TT_THROW_IF_ERROR(ValidateNormalPreconditions(out, /*arg_name=*/"out"));

        TT_ASSIGN_OR_THROW(const mlir::ElementType mlir_type,
                           ConvertTo<mlir::ElementType>(out.scalar_type()));
        const at::ScalarType compute_scalar_type =
            GetNormalScalarComputeType(mlir_type);
        TT_ASSIGN_OR_THROW(const at::Tensor mean_tensor,
                           promoted_mean.GetTensor(compute_scalar_type));

        TT_THROW_IF_ERROR(DispatchNormalOut(std::move(generator), mean_tensor,
                                            std, out, mlir_type, std.sizes()));
        return out;
      });
}

at::Tensor AtenNormalTensorFloat(const at::Tensor& mean, const double std,
                                 std::optional<at::Generator> generator) {
  PromotedScalar promoted_std = PromoteScalar(at::Scalar(std));
  TT_KERNEL(
      OpName::kNormalTensorFloat, _,
      (mean, promoted_std, IgnoreInCacheKey(generator, "Doesn't affect SHLO")),
      {
        TT_THROW_IF_ERROR(
            ValidateNormalPreconditions(mean, /*arg_name=*/"mean"));
        TT_THROW_IF_ERROR(ValidateNormalStdPreconditions(std));

        TT_ASSIGN_OR_THROW(const mlir::ElementType mlir_type,
                           ConvertTo<mlir::ElementType>(mean.scalar_type()));
        const at::ScalarType compute_scalar_type =
            GetNormalScalarComputeType(mlir_type);
        TT_ASSIGN_OR_THROW(const at::Tensor std_tensor,
                           promoted_std.GetTensor(compute_scalar_type));

        TT_ASSIGN_OR_THROW(at::Tensor result,
                           DispatchNormal(std::move(generator), mean,
                                          std_tensor, mlir_type, mean.sizes()));
        return result;
      });
}

at::Tensor& AtenNormalTensorFloatOut(const at::Tensor& mean, const double std,
                                     std::optional<at::Generator> generator,
                                     at::Tensor& out) {
  PromotedScalar promoted_std = PromoteScalar(at::Scalar(std));
  TT_KERNEL(
      OpName::kNormalTensorFloatOut, _,
      (mean, promoted_std, IgnoreInCacheKey(generator, "Doesn't affect SHLO"),
       out),
      {
        TT_THROW_IF_ERROR(
            ValidateNormalPreconditions(mean, /*arg_name=*/"mean"));
        TT_THROW_IF_ERROR(ValidateNormalStdPreconditions(std));
        TT_THROW_IF_ERROR(ValidateNormalPreconditions(out, /*arg_name=*/"out"));
        TT_THROW_IF_ERROR(ValidateOutDtype(out, mean.scalar_type()));

        TT_ASSIGN_OR_THROW(const mlir::ElementType mlir_type,
                           ConvertTo<mlir::ElementType>(out.scalar_type()));
        const at::ScalarType compute_scalar_type =
            GetNormalScalarComputeType(mlir_type);
        TT_ASSIGN_OR_THROW(const at::Tensor std_tensor,
                           promoted_std.GetTensor(compute_scalar_type));

        TT_THROW_IF_ERROR(DispatchNormalOut(std::move(generator), mean,
                                            std_tensor, out, mlir_type,
                                            mean.sizes()));
        return out;
      });
}

at::Tensor AtenNormalTensorTensor(const at::Tensor& mean, const at::Tensor& std,
                                  std::optional<at::Generator> generator) {
  TT_KERNEL(
      OpName::kNormalTensorTensor, _,
      (mean, std, IgnoreInCacheKey(generator, "Doesn't affect SHLO")), {
        TT_THROW_IF_ERROR(
            ValidateNormalPreconditions(mean, /*arg_name=*/"mean"));
        TT_THROW_IF_ERROR(ValidateNormalStdPreconditions(std));

        TT_ASSIGN_OR_THROW(const Dimensions out_dims, InferSize(mean, std));
        TT_ASSIGN_OR_THROW(const mlir::ElementType mlir_type,
                           ConvertTo<mlir::ElementType>(mean.scalar_type()));

        TT_ASSIGN_OR_THROW(at::Tensor result,
                           DispatchNormal(std::move(generator), mean, std,
                                          mlir_type, out_dims));
        return result;
      });
}

at::Tensor& AtenNormalTensorTensorOut(const at::Tensor& mean,
                                      const at::Tensor& std,
                                      std::optional<at::Generator> generator,
                                      at::Tensor& out) {
  TT_KERNEL(
      OpName::kNormalTensorTensorOut, _,
      (mean, std, IgnoreInCacheKey(generator, "Doesn't affect SHLO"), out), {
        TT_THROW_IF_ERROR(
            ValidateNormalPreconditions(mean, /*arg_name=*/"mean"));
        TT_THROW_IF_ERROR(ValidateNormalStdPreconditions(std));
        TT_ASSIGN_OR_THROW(const Dimensions out_dims, InferSize(mean, std));
        TT_THROW_IF_ERROR(ValidateNormalPreconditions(out, /*arg_name=*/"out"));
        TT_THROW_IF_ERROR(ValidateOutDtype(out, mean.scalar_type()));

        TT_ASSIGN_OR_THROW(const mlir::ElementType mlir_type,
                           ConvertTo<mlir::ElementType>(out.scalar_type()));

        TT_THROW_IF_ERROR(DispatchNormalOut(std::move(generator), mean, std,
                                            out, mlir_type, out_dims));
        return out;
      });
}

}  // namespace torch_tpu
