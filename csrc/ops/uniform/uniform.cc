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

#include "csrc/ops/uniform/uniform.h"

#include <cstdint>
#include <optional>

#include "absl/status/statusor.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/ops/op_builder_utils.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {
namespace {

namespace stablehlo = mlir::stablehlo;

// Converts random unsigned integer bits (`ui32` for f16/bf16/f32, `ui64` for
// f64) to a uniform distribution in `[from, to)` of `output_dtype`.
//
// Uniform sampling and affine scaling run in `compute_dtype` (`f32` for
// `f16`/`bf16`/`f32`, `f64` for `f64`) before casting to `output_dtype` and
// clamping any value that rounded up to `to` back to `from`, matching
// PyTorch's `uniform_kernel`.
absl::StatusOr<mlir::MlirOp> BitsToUniform(
    mlir::MlirOp random_bits, const double from, const double to,
    const mlir::ElementType compute_dtype,
    const mlir::ElementType output_dtype) {
  auto& op_builder = random_bits.getBuilder().getOpBuilder();
  mlir::RankedTensorType random_bits_type = GetTensorTypeOrDie(random_bits);

  // Float is 1 sign bit, k exponent bits, and n mantissa bits. Exponent is
  // an unsigned integer minus a bias; setting it to bias gives 1.0:
  //   f64: k=11, n=52, bias=1023 -> mask=0x000F'FFFF'FFFF'FFFF,
  //                                 1.0=0x3FF0'0000'0000'0000
  //   f32: k=8,  n=23, bias=127  -> mask=0x007F'FFFF,
  //                                 1.0=0x3F80'0000
  mlir::MlirOp clear_exponent_mask;
  mlir::MlirOp set_exp_to_bias_mask;
  mlir::RankedTensorType random_bits_as_float_type;
  if (compute_dtype == mlir::ElementType::F64) {
    clear_exponent_mask =
        MakeConstantLike(random_bits, 0x000F'FFFF'FFFF'FFFFUL);
    set_exp_to_bias_mask =
        MakeConstantLike(random_bits, 0x3FF0'0000'0000'0000UL);
    random_bits_as_float_type = random_bits_type.clone(op_builder.getF64Type());
  } else {
    clear_exponent_mask = MakeConstantLike(random_bits, 0x007F'FFFFUL);
    set_exp_to_bias_mask = MakeConstantLike(random_bits, 0x3F80'0000UL);
    random_bits_as_float_type = random_bits_type.clone(op_builder.getF32Type());
  }

  mlir::MlirOp random_mantissa =
      stablehlo::And(random_bits, clear_exponent_mask);
  mlir::MlirOp random_between_one_and_two =
      stablehlo::Or(random_mantissa, set_exp_to_bias_mask);
  random_between_one_and_two = stablehlo::BitcastConvert(
      random_bits_as_float_type, random_between_one_and_two);
  mlir::MlirOp one_const = MakeConstantLike(random_between_one_and_two, 1.0);
  mlir::MlirOp random_between_zero_and_one =
      stablehlo::Subtract(random_between_one_and_two, one_const);

  // Narrow bounds to `output_dtype` first and widen to `compute_dtype` so
  // scaling matches the exact representable `[from_out, to_out)` interval.
  mlir::MlirOp from_out = MakeConstantLike(random_bits, from, output_dtype);
  mlir::MlirOp to_out = MakeConstantLike(random_bits, to, output_dtype);
  TT_ASSIGN_OR_RETURN(mlir::MlirOp from_compute,
                      CastIfNeeded(from_out, compute_dtype));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp to_compute,
                      CastIfNeeded(to_out, compute_dtype));

  mlir::MlirOp diff_op = stablehlo::Subtract(to_compute, from_compute);
  mlir::MlirOp scaled_op = stablehlo::Mul(diff_op, random_between_zero_and_one);
  mlir::MlirOp result = stablehlo::Add(from_compute, scaled_op);
  TT_ASSIGN_OR_RETURN(result, CastIfNeeded(result, output_dtype));

  // Clamp values that rounded up to `to` back to `from` to preserve the
  // half-open `[from, to)` contract (and return `from` when `from == to`).
  mlir::MlirOp at_or_above_to =
      stablehlo::Compare(result, to_out, stablehlo::ComparisonDirection::GE);
  return stablehlo::Select(at_or_above_to, from_out, result);
}

}  // namespace

absl::StatusOr<int64_t> UniformRngBitWidth(
    const mlir::ElementType output_dtype) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(output_dtype));
  return TorchEquivalentBitwidth(compute_dtype);
}

absl::StatusOr<MlirOpResults<1>> BuildUniformShlo(
    mlir::MlirOp rng_input_state, const double from, const double to,
    mlir::RankedTensorType output_tensor_type,
    std::optional<mlir::MlirOp> shape_reference) {
  auto& builder = rng_input_state.getBuilder();
  auto& op_builder = builder.getOpBuilder();

  const mlir::Type out_elem_type = output_tensor_type.getElementType();
  if (!out_elem_type.isF64() && !out_elem_type.isF32() &&
      !out_elem_type.isBF16() && !out_elem_type.isF16()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Callers validate standard
                      // floating-point dtypes before lowering.
               error::kInvalidArgument)
           << "expected the float type to be one of float64, float32, "
              "bfloat16, or float16, got "
           << ToString(out_elem_type);
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType output_dtype,
                      ConvertTo<mlir::ElementType>(out_elem_type));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType compute_dtype,
                      InferComputationDtype(output_dtype));
  const int64_t bit_width = TorchEquivalentBitwidth(compute_dtype);
  const mlir::stablehlo::RngAlgorithmAttr rng_alg =
      stablehlo::RngAlgorithmAttr::get(op_builder.getContext(),
                                       stablehlo::RngAlgorithm::DEFAULT);

  const mlir::RankedTensorType rng_bits_type =
      output_tensor_type.clone(op_builder.getIntegerType(bit_width,
                                                         /*isSigned=*/false));
  auto [rng_output_state, rng_bits] = RngBitGeneratorLike(
      rng_input_state, rng_bits_type, rng_alg, shape_reference);

  return BitsToUniform(rng_bits, from, to, compute_dtype, output_dtype);
}

absl::StatusOr<MlirOpResults<1>> BuildUniformShlo(
    mlir::MlirOp rng_input_state, const double from, const double to,
    const llvm::ArrayRef<int64_t> sizes, const mlir::ElementType mlir_type) {
  auto& builder = rng_input_state.getBuilder();
  mlir::RankedTensorType output_tensor_type =
      makeTensorType(builder.getContext(), sizes, mlir_type);
  return BuildUniformShlo(rng_input_state, from, to, output_tensor_type);
}

}  // namespace torch_tpu
