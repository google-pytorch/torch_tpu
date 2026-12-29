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

#include "csrc/ops/exponential/exponential_aten_kernels.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Generator.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/rng_utils.h"
#include "csrc/ops/uniform/uniform.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"
#include "torch/headeronly/util/BFloat16.h"
#include "torch/headeronly/util/Half.h"

namespace torch_tpu {
namespace {

absl::StatusOr<MlirOpResults<1>> BuildExponentialShlo(
    mlir::MlirOp rng_input_state, mlir::MlirOp lambd_op,
    const llvm::ArrayRef<int64_t> sizes, const mlir::ElementType output_dtype) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(output_dtype));
  TT_ASSIGN_OR_RETURN(lambd_op, CastIfNeeded(lambd_op, compute_dtype));

  mlir::MlirOp neg_log;
  if (compute_dtype == mlir::ElementType::F32) {
    // Match PyTorch CUDA's `standard_exponential(uint32_t x)` so both tails
    // use all 32 bits of entropy (samples down to 2^-33 and upper tail up to
    // -ln(2^-33) ~= 22.9) instead of saturating on fp32's 2^-23 uniform grid.
    mlir::MlirBuilder& builder = rng_input_state.getBuilder();
    const mlir::stablehlo::RngAlgorithmAttr rng_alg =
        mlir::stablehlo::RngAlgorithmAttr::get(
            &builder.getContext(), mlir::stablehlo::RngAlgorithm::DEFAULT);
    const mlir::RankedTensorType rng_bits_type =
        makeTensorType(builder.getContext(), sizes, mlir::ElementType::UI32);
    mlir::MlirOp x =
        RngBitGeneratorLike(rng_input_state, rng_bits_type, rng_alg).output;

    mlir::MlirOp small_thresh = MakeConstantLike(x, uint32_t{0x00FFFFFFu});
    mlir::MlirOp is_small = mlir::stablehlo::Compare(
        x, small_thresh, mlir::stablehlo::ComparisonDirection::LT);
    mlir::MlirOp raw =
        mlir::stablehlo::Select(is_small, x, mlir::stablehlo::Not(x));

    const mlir::RankedTensorType f32_type =
        makeTensorType(builder.getContext(), sizes, mlir::ElementType::F32);
    mlir::MlirOp raw_f32 = mlir::stablehlo::Convert(f32_type, raw);
    mlir::MlirOp scale = MakeConstantLike(raw_f32, 0x1p-32f);
    mlir::MlirOp half_step = MakeConstantLike(raw_f32, 0x1p-33f);
    mlir::MlirOp v =
        mlir::stablehlo::Add(mlir::stablehlo::Mul(raw_f32, scale), half_step);

    // For small v < 2^-8, -ln(1 - v) = v * (1 + v * (1/2 + v/3)) to fp32
    // precision; for v >= 2^-8, -ln(v) covers the upper tail.
    mlir::MlirOp one = MakeConstantLike(v, 1.0f);
    mlir::MlirOp half = MakeConstantLike(v, 0.5f);
    mlir::MlirOp third = MakeConstantLike(v, 1.0f / 3.0f);
    mlir::MlirOp poly = mlir::stablehlo::Add(
        one,
        mlir::stablehlo::Mul(
            v, mlir::stablehlo::Add(half, mlir::stablehlo::Mul(v, third))));
    mlir::MlirOp small_q = mlir::stablehlo::Mul(v, poly);
    mlir::MlirOp large_q = mlir::stablehlo::Neg(mlir::stablehlo::Log(v));
    neg_log = mlir::stablehlo::Select(is_small, small_q, large_q);
  } else {
    // Generate uniform distribution in [0, 1) using F64 (52-bit mantissa).
    TT_ASSIGN_OR_RETURN(
        auto uniform_results,
        BuildUniformShlo(rng_input_state, 0.0, 1.0, sizes, compute_dtype));
    mlir::MlirOp u = uniform_results;

    // exponential = -ln(1 - U) / lambda
    // U is in [0, 1), so 1 - U is in (0, 1].
    // When U == 0, 1 - U == 1 and ln(1 - U) == 0, which would yield -0.0 and
    // violate exponential_'s strictly positive (0, inf) support.
    // Cap ln(1 - U) at -epsilon / 2 before negation and division by lambda.
    const double eps = std::numeric_limits<double>::epsilon();
    mlir::MlirOp one_op = MakeConstantLike(u, 1.0);
    mlir::MlirOp max_log_op = MakeConstantLike(u, -eps / 2.0);
    auto one_minus_u = mlir::stablehlo::Subtract(one_op, u);
    auto log_one_minus_u = mlir::stablehlo::Log(one_minus_u);
    log_one_minus_u = mlir::stablehlo::Min(log_one_minus_u, max_log_op);
    neg_log = mlir::stablehlo::Neg(log_one_minus_u);
  }

  TT_ASSIGN_OR_RETURN((auto [neg_log_bcast, lambd_bcast]),
                      ApplyBroadcastIfNeeded(neg_log, lambd_op));
  auto result = mlir::stablehlo::Div(neg_log_bcast, lambd_bcast);

  // For F16/BF16/F32 outputs, prevent strictly positive samples from rounding
  // or flushing to 0.0 on TPU (e.g. small neg_log / large finite lambd falling
  // below F32 normal min 2^-126, or F16/BF16 conversion underflow), while
  // preserving 0.0 when lambd == +inf. Half uses denorm_min (2^-24, which is
  // normal in f32), whereas BFloat16 and Float32 use min (2^-126, since TPU
  // flushes f32/bf16 subnormals).
  if (output_dtype == mlir::ElementType::F16 ||
      output_dtype == mlir::ElementType::BF16 ||
      output_dtype == mlir::ElementType::F32) {
    double min_pos = 0.0;
    if (output_dtype == mlir::ElementType::F16) {
      min_pos =
          static_cast<double>(std::numeric_limits<c10::Half>::denorm_min());
    } else if (output_dtype == mlir::ElementType::BF16) {
      min_pos = static_cast<double>(std::numeric_limits<c10::BFloat16>::min());
    } else {
      min_pos = static_cast<double>(std::numeric_limits<float>::min());
    }
    mlir::MlirOp pos_inf_op =
        MakeConstantLike(lambd_bcast, std::numeric_limits<double>::infinity());
    mlir::MlirOp min_pos_op = MakeConstantLike(result, min_pos);
    mlir::MlirOp is_finite_lambd = mlir::stablehlo::Compare(
        lambd_bcast, pos_inf_op, mlir::stablehlo::ComparisonDirection::LT);
    mlir::MlirOp clamped = mlir::stablehlo::Max(result, min_pos_op);
    result = mlir::stablehlo::Select(is_finite_lambd, clamped, result);
  }

  return CastIfNeeded(result, output_dtype);
}

NAryMlirOpBuilder<2, 1> GetExponentialFunctional(
    Dimensions dims, mlir::ElementType output_dtype) {
  return [dims, output_dtype](FixedSizeSpan<mlir::MlirOp, 2> inputs) {
    auto [rng_input_state_op, lambd_op] = inputs;
    return BuildExponentialShlo(rng_input_state_op, lambd_op, dims,
                                output_dtype);
  };
}

absl::Status ValidateExponentialLambda(const double lambd) {
  TT_RET_CHECK(lambd > 0.0, error::kInvalidArgument)
      << "expected lambd > 0, got " << ToString(lambd);
  return absl::OkStatus();
}

at::Tensor& AtenExponentialEmpty_(at::Tensor& self, const double lambd,
                                  std::optional<at::Generator> generator) {
  TT_KERNEL(OpName::kExponential_, _,
            (self, IgnoreInCacheKey(lambd, "Empty tensor early return"),
             IgnoreInCacheKey(generator, "Empty tensor early return")),
            {
              TT_THROW_IF_ERROR(ValidateExponentialLambda(lambd));
              return self;
            });
}

}  // namespace

at::Tensor& AtenExponential_(at::Tensor& self, double lambd,
                             std::optional<at::Generator> generator) {
  if (self.numel() == 0) {
    return AtenExponentialEmpty_(self, lambd, std::move(generator));
  }
  PromotedScalar promoted_lambd = PromoteScalar(at::Scalar(lambd));
  TT_KERNEL(
      OpName::kExponential_, param_keys, (self, promoted_lambd, generator), {
        TT_THROW_IF_ERROR(ValidateExponentialLambda(lambd));
        TT_CHECK_THROW(self.is_floating_point(), error::kInvalidArgument)
            << "expected input tensor dtype to be a floating-point real type, "
               "got "
            << ToString(self.scalar_type());
        TT_THROW_IF_ERROR(ValidateNotLowPrecisionFloat(self));

        TT_ASSIGN_OR_THROW(mlir::ElementType output_dtype,
                           ConvertTo<mlir::ElementType>(self.scalar_type()));
        TT_ASSIGN_OR_THROW(const mlir::ElementType compute_dtype,
                           InferComputationDtype(output_dtype));
        const at::ScalarType compute_scalar_type =
            ConvertTo<at::ScalarType>(compute_dtype);
        auto dims = CopyIntVector(self.sizes());

        TT_ASSIGN_OR_THROW(at::Tensor lambd_tensor,
                           promoted_lambd.GetTensor(compute_scalar_type));

        TT_THROW_IF_ERROR(DispatchRngOpOut(
            self, generator, output_dtype,
            [&]  // REF_CAPTURE_OK=called synchronously
            (at::Tensor rng_input_state) -> absl::Status {
              return DispatchOpOut<2, 1>(
                  GetExponentialFunctional(dims, output_dtype),
                  {rng_input_state, lambd_tensor}, self,
                  {.out_dtype = output_dtype,
                   .out_dims = self.sizes(),
                   .op_param_cache_keys = std::move(param_keys)});
            },
            RngUsage{.num_elements = self.numel(),
                     .bit_width = TorchEquivalentBitwidth(compute_dtype)}));
        return self;
      });
}

}  // namespace torch_tpu
