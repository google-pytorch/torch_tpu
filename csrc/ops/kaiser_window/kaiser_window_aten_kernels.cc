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

#include "csrc/ops/kaiser_window/kaiser_window_aten_kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/DefaultDtype.h"
#include "c10/core/Device.h"
#include "c10/core/DeviceGuard.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/nullary_aten_kernels.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/Layout.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

// Cephes Chebyshev coefficients matching PyTorch's ATen/native/cuda/Math.cuh.
constexpr std::array<double, 30> kChebyshevI0eA = {
    -4.41534164647933937950E-18, 3.33079451882223809783E-17,
    -2.43127984654795469359E-16, 1.71539128555513303061E-15,
    -1.16853328779934516808E-14, 7.67618549860493561688E-14,
    -4.85644678311192946090E-13, 2.95505266312963983461E-12,
    -1.72682629144155570723E-11, 9.67580903537323691224E-11,
    -5.18979560163526290666E-10, 2.65982372468238665035E-9,
    -1.30002500998624804212E-8,  6.04699502254191894932E-8,
    -2.67079385394061173391E-7,  1.11738753912010371815E-6,
    -4.41673835845875056359E-6,  1.64484480707288970893E-5,
    -5.75419501008210370398E-5,  1.88502885095841655729E-4,
    -5.76375574538582365885E-4,  1.63947561694133579842E-3,
    -4.32430999505057594430E-3,  1.05464603945949983183E-2,
    -2.37374148058994688156E-2,  4.93052842396707084878E-2,
    -9.49010970480476444210E-2,  1.71620901522208775349E-1,
    -3.04682672343198398683E-1,  6.76795274409476084995E-1,
};

constexpr std::array<double, 25> kChebyshevI0eB = {
    -7.23318048787475395456E-18, -4.83050448594418207126E-18,
    4.46562142029675999901E-17,  3.46122286769746109310E-17,
    -2.82762398051658348494E-16, -3.42548561967721913462E-16,
    1.77256013305652638360E-15,  3.81168066935262242075E-15,
    -9.55484669882830764870E-15, -4.15056934728722208663E-14,
    1.54008621752140982691E-14,  3.85277838274214270114E-13,
    7.18012445138366623367E-13,  -1.79417853150680611778E-12,
    -1.32158118404477131188E-11, -3.14991652796324136454E-11,
    1.18891471078464383424E-11,  4.94060238822496958910E-10,
    3.39623202570838634515E-9,   2.26666899049817806459E-8,
    2.04891858946906374183E-7,   2.89137052083475648297E-6,
    6.88975834691682398426E-5,   3.36911647825569408990E-3,
    8.04490411014108831608E-1,
};

// Evaluates a Chebyshev polynomial using Clenshaw's recurrence. `coeffs`
// holds the coefficients in descending degree order (highest degree first,
// constant term last), matching Cephes' `chbevl`.
mlir::MlirOp EvalChebyshev(mlir::MlirOp x,
                           const absl::Span<const double> coeffs) {
  mlir::MlirOp b0 = MakeConstantLike(x, coeffs[0]);
  mlir::MlirOp b1 = MakeConstantLike(x, 0.0);
  mlir::MlirOp b2 = b1;
  for (size_t i = 1; i < coeffs.size(); ++i) {
    b2 = b1;
    b1 = b0;
    b0 = mlir::stablehlo::Add(
        mlir::stablehlo::Subtract(mlir::stablehlo::Mul(x, b1), b2),
        MakeConstantLike(x, coeffs[i]));
  }
  return mlir::stablehlo::Mul(MakeConstantLike(x, 0.5),
                              mlir::stablehlo::Subtract(b0, b2));
}

// Computes exp(-x) * I0(x) for x >= 0 (or NaN).
mlir::MlirOp BuildBesselI0eShlo(mlir::MlirOp x) {
  mlir::MlirOp two = MakeConstantLike(x, 2.0);
  mlir::MlirOp eight = MakeConstantLike(x, 8.0);
  mlir::MlirOp small_arg =
      mlir::stablehlo::Subtract(mlir::stablehlo::Div(x, two), two);
  mlir::MlirOp small_val = EvalChebyshev(small_arg, kChebyshevI0eA);

  // Clamp the unused branch's input away from 0 to avoid Inf/0.
  mlir::MlirOp safe_x = mlir::stablehlo::Max(x, eight);
  mlir::MlirOp large_arg = mlir::stablehlo::Subtract(
      mlir::stablehlo::Div(MakeConstantLike(x, 32.0), safe_x), two);
  mlir::MlirOp large_val = mlir::stablehlo::Div(
      EvalChebyshev(large_arg, kChebyshevI0eB), mlir::stablehlo::Sqrt(safe_x));

  mlir::MlirOp is_small = mlir::stablehlo::Compare(
      x, eight, mlir::stablehlo::ComparisonDirection::LE);
  return mlir::stablehlo::Select(is_small, small_val, large_val);
}

absl::StatusOr<mlir::MlirOp> BuildKaiserWindowShlo(
    const int64_t window_length, const mlir::ElementType compute_mlir_type,
    const mlir::ElementType out_mlir_type, mlir::MlirOp inv_alpha_op,
    mlir::MlirOp beta_op) {
  mlir::MlirBuilder& builder = inv_alpha_op.getBuilder();
  TT_ASSIGN_OR_RETURN(const mlir::Type compute_elem_type,
                      GetMlirType(builder.getContext(), compute_mlir_type));
  const mlir::RankedTensorType vec_type =
      mlir::RankedTensorType::get({window_length}, compute_elem_type);

  mlir::MlirOp abs_beta = mlir::stablehlo::Abs(beta_op);
  // Evaluate i0e(|beta|) on the scalar before broadcasting.
  mlir::MlirOp i0e_beta = BuildBesselI0eShlo(abs_beta);

  mlir::MlirOp abs_beta_vec =
      mlir::stablehlo::BroadcastInDim(vec_type, abs_beta, {});
  mlir::MlirOp i0e_beta_vec =
      mlir::stablehlo::BroadcastInDim(vec_type, i0e_beta, {});
  mlir::MlirOp inv_alpha_vec =
      mlir::stablehlo::BroadcastInDim(vec_type, inv_alpha_op, {});

  mlir::MlirOp zero = MakeConstant(builder, 0.0, vec_type);
  mlir::MlirOp one = MakeConstant(builder, 1.0, vec_type);
  mlir::MlirOp iota = mlir::stablehlo::Iota(builder, vec_type, 0);
  mlir::MlirOp x =
      mlir::stablehlo::Subtract(mlir::stablehlo::Mul(iota, inv_alpha_vec), one);
  mlir::MlirOp y = mlir::stablehlo::Max(
      zero, mlir::stablehlo::Subtract(one, mlir::stablehlo::Mul(x, x)));
  mlir::MlirOp sqrt_y = mlir::stablehlo::Sqrt(y);

  // Use I0(z) / I0(b) = exp(b * (sqrt(y) - 1)) * i0e(z) / i0e(b) to avoid
  // exp(b) overflow for large beta (e.g. beta > 88 in float32).
  mlir::MlirOp z = mlir::stablehlo::Mul(abs_beta_vec, sqrt_y);
  mlir::MlirOp scale = mlir::stablehlo::Exp(mlir::stablehlo::Mul(
      abs_beta_vec, mlir::stablehlo::Subtract(sqrt_y, one)));
  mlir::MlirOp result = mlir::stablehlo::Mul(
      scale, mlir::stablehlo::Div(BuildBesselI0eShlo(z), i0e_beta_vec));
  return CastIfNeeded(result, out_mlir_type);
}

at::Tensor DispatchKaiserWindow(const int64_t window_length,
                                const bool periodic, const double beta,
                                const at::ScalarType out_dtype) {
  // Since window_length >= 2 here, periodic (window_length + 1) - 1 simplifies
  // directly to window_length and avoids signed int64_t overflow at INT64_MAX.
  const double inv_alpha =
      2.0 / static_cast<double>(periodic ? window_length : window_length - 1);
  auto promoted_inv_alpha = PromoteScalar(at::Scalar(inv_alpha));
  auto promoted_beta = PromoteScalar(at::Scalar(beta));

  // Validate out_dtype via ConvertTo before InferComputationDtype, which
  // asserts on unrecognized dtypes such as float6_e2m3fn_x4.
  TT_ASSIGN_OR_THROW(const mlir::ElementType out_mlir_type,
                     ConvertTo<mlir::ElementType>(out_dtype));
  const at::ScalarType compute_dtype = InferComputationDtype(out_dtype);
  TT_ASSIGN_OR_THROW(const mlir::ElementType compute_mlir_type,
                     ConvertTo<mlir::ElementType>(compute_dtype));
  TT_ASSIGN_OR_THROW(at::Tensor inv_alpha_tensor,
                     promoted_inv_alpha.GetTensor(compute_dtype));
  TT_ASSIGN_OR_THROW(at::Tensor beta_tensor,
                     promoted_beta.GetTensor(compute_dtype));

  auto op_builder = [window_length, compute_mlir_type,
                     out_mlir_type](FixedSizeSpan<mlir::MlirOp, 2> inputs)
      -> absl::StatusOr<mlir::MlirOp> {
    auto [inv_alpha_op, beta_op] = inputs;
    return BuildKaiserWindowShlo(window_length, compute_mlir_type,
                                 out_mlir_type, inv_alpha_op, beta_op);
  };
  TT_ASSIGN_OR_THROW(
      DeviceBufferRef result,
      DispatchOp<2>(std::move(op_builder), {inv_alpha_tensor, beta_tensor},
                    {.out_dtype = out_mlir_type,
                     .out_dims = {window_length},
                     .op_param_cache_keys = OpParamCacheKeys::Empty()}));
  return MakeTensor(std::move(result));
}

at::Tensor KaiserWindowImpl(const int64_t window_length, const bool periodic,
                            const double beta,
                            const std::optional<at::ScalarType> dtype_opt,
                            const std::optional<at::Layout> layout_opt,
                            const std::optional<at::Device> device_opt,
                            const std::optional<bool> pin_memory_opt) {
  CheckDeviceIsTpu(device_opt, "kaiser_window");
  const c10::OptionalDeviceGuard device_guard(device_opt);
  const at::ScalarType out_dtype =
      dtype_opt.value_or(c10::get_default_dtype_as_scalartype());
  const at::Layout layout = layout_opt.value_or(at::Layout::Strided);
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=PyTorch catches other layouts first.
      layout == at::Layout::Strided, error::kPythonNotImplementedError)
      << "expected layout to be torch.strided (other layouts are not yet "
         "supported), got "
      << layout;
  TT_CHECK_THROW(
      c10::isFloatingType(out_dtype) || c10::isComplexType(out_dtype),
      error::kInvalidArgument)
      << "expected floating point or complex dtype, got "
      << ToString(out_dtype);
  TT_CHECK_THROW(window_length >= 0, error::kInvalidArgument)
      << "expected window_length to be >= 0, got " << window_length;
  TT_CHECK_THROW(!pin_memory_opt.value_or(false), error::kInvalidArgument)
      << "only dense CPU tensors can be pinned";
  TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(out_dtype));

  if (window_length == 0 || window_length == 1) {
    TT_CHECK_THROW(out_dtype != at::ScalarType::ComplexHalf,
                   error::kPythonNotImplementedError)
        << "TorchTPU does not yet support dtype complex32";
    auto op_builder =
        [window_length, out_dtype](
            mlir::MlirBuilder& builder) -> absl::StatusOr<mlir::MlirOp> {
      TT_ASSIGN_OR_RETURN(const mlir::ElementType mlir_dtype,
                          ConvertTo<mlir::ElementType>(out_dtype));
      auto type = mlir::makeTensorType(builder.getContext(), {window_length},
                                       mlir_dtype);
      return MakeConstant(builder, window_length == 0 ? 0.0 : 1.0, type);
    };
    return ApplyNullaryOp(std::move(op_builder), out_dtype, {window_length},
                          OpParamCacheKeys::Empty());
  }

  TT_CHECK_THROW(c10::isFloatingType(out_dtype),
                 error::kPythonNotImplementedError)
      << "not implemented for " << ToString(out_dtype);
  return DispatchKaiserWindow(window_length, periodic, beta, out_dtype);
}

}  // namespace

at::Tensor AtenKaiserWindow(const int64_t window_length,
                            const std::optional<at::ScalarType> dtype_opt,
                            const std::optional<at::Layout> layout_opt,
                            const std::optional<at::Device> device_opt,
                            const std::optional<bool> pin_memory_opt) {
  TT_KERNEL(
      OpName::kKaiserWindow, _,
      (IgnoreInCacheKey(window_length, "Output shape is in GraphSignature"),
       IgnoreInCacheKey(dtype_opt, "Output dtype is in GraphSignature"),
       IgnoreInCacheKey(layout_opt, "Doesn't affect SHLO"),
       IgnoreInCacheKey(device_opt, "Doesn't affect SHLO"),
       IgnoreInCacheKey(pin_memory_opt, "Doesn't affect SHLO")),
      {
        return KaiserWindowImpl(window_length, /*periodic=*/true, /*beta=*/12.0,
                                dtype_opt, layout_opt, device_opt,
                                pin_memory_opt);
      });
}

at::Tensor AtenKaiserWindowPeriodic(
    const int64_t window_length, const bool periodic,
    const std::optional<at::ScalarType> dtype_opt,
    const std::optional<at::Layout> layout_opt,
    const std::optional<at::Device> device_opt,
    const std::optional<bool> pin_memory_opt) {
  TT_KERNEL(
      OpName::kKaiserWindowPeriodic, _,
      (IgnoreInCacheKey(window_length, "Output shape is in GraphSignature"),
       IgnoreInCacheKey(periodic, "Encoded in promoted inv_alpha"),
       IgnoreInCacheKey(dtype_opt, "Output dtype is in GraphSignature"),
       IgnoreInCacheKey(layout_opt, "Doesn't affect SHLO"),
       IgnoreInCacheKey(device_opt, "Doesn't affect SHLO"),
       IgnoreInCacheKey(pin_memory_opt, "Doesn't affect SHLO")),
      {
        return KaiserWindowImpl(window_length, periodic, /*beta=*/12.0,
                                dtype_opt, layout_opt, device_opt,
                                pin_memory_opt);
      });
}

at::Tensor AtenKaiserWindowBeta(const int64_t window_length,
                                const bool periodic, const double beta,
                                const std::optional<at::ScalarType> dtype_opt,
                                const std::optional<at::Layout> layout_opt,
                                const std::optional<at::Device> device_opt,
                                const std::optional<bool> pin_memory_opt) {
  TT_KERNEL(
      OpName::kKaiserWindowBeta, _,
      (IgnoreInCacheKey(window_length, "Output shape is in GraphSignature"),
       IgnoreInCacheKey(periodic, "Encoded in promoted inv_alpha"),
       IgnoreInCacheKey(beta, "Promoted to scalar tensor"),
       IgnoreInCacheKey(dtype_opt, "Output dtype is in GraphSignature"),
       IgnoreInCacheKey(layout_opt, "Doesn't affect SHLO"),
       IgnoreInCacheKey(device_opt, "Doesn't affect SHLO"),
       IgnoreInCacheKey(pin_memory_opt, "Doesn't affect SHLO")),
      {
        return KaiserWindowImpl(window_length, periodic, beta, dtype_opt,
                                layout_opt, device_opt, pin_memory_opt);
      });
}

}  // namespace torch_tpu
