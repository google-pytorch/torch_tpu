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

#include "csrc/ops/mm/mm_aten_kernels.h"

#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>

#include "ATen/core/TensorBody.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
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
#include "csrc/ops/precision_context.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/DebugStringHelper.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

namespace stablehlo = mlir::stablehlo;

absl::StatusOr<mlir::MlirOp> BuildMmShlo(
    mlir::MlirOp lhs, mlir::MlirOp rhs, const mlir::ElementType out_dtype,
    const mlir::stablehlo::Precision precision) {
  mlir::MlirBuilder& builder = lhs.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const mlir::RankedTensorType lhs_tensor_type = GetTensorTypeOrDie(lhs);
  auto lhs_shape = lhs_tensor_type.getShape();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Rank constraint is checked before Mlir
                 // lowering.
      lhs_shape.size() == 2, error::kInvalidArgument)
      << "BuildMmShlo: lhs must be a 2D tensor, got rank "
      << lhs_tensor_type.getRank();

  const mlir::RankedTensorType rhs_tensor_type = GetTensorTypeOrDie(rhs);
  auto rhs_shape = rhs_tensor_type.getShape();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Rank constraint is checked before Mlir
                 // lowering.
      rhs_shape.size() == 2, error::kInvalidArgument)
      << "BuildMmShlo: rhs must be a 2D tensor, got rank "
      << rhs_tensor_type.getRank();

  auto dot_general_element_type = lhs_tensor_type.getElementType();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Type constraint is checked before Mlir
                 // lowering.
      rhs_tensor_type.getElementType() == dot_general_element_type,
      error::kInvalidArgument)
      << "BuildMmShlo: lhs and rhs must have the same element type, got "
      << mlir::debugString(lhs_tensor_type.getElementType()) << " and "
      << mlir::debugString(rhs_tensor_type.getElementType());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Dimension constraint is checked before
                 // Mlir lowering.
      lhs_shape[1] == rhs_shape[0], error::kInvalidArgument)
      << "BuildMmShlo: lhs and rhs must have the same contracting dimension, "
         "got "
      << lhs_shape[1] << " and " << rhs_shape[0];

  // XLA doesn't support matmul with i64, so we convert them to f64.
  const bool is_any_i64 = lhs_tensor_type.getElementType().isInteger(64) ||
                          rhs_tensor_type.getElementType().isInteger(64);
  if (is_any_i64) {
    lhs = stablehlo::ConvertElementType(lhs, mlir::ElementType::F64);
    rhs = stablehlo::ConvertElementType(rhs, mlir::ElementType::F64);
  }

  // Explanation: (m , n) @ (n, p) -> (m, p)
  // n is a contracting dimension, m and p are result dimensions.
  // There are no batch dimensions (like (b, m, n) @ (b, n, p) -> (b, m, p))).
  int64_t lhs_contracting_dimensions[1] = {1};
  int64_t rhs_contracting_dimensions[1] = {0};
  stablehlo::DotDimensionNumbersAttr dot_dimension_numbers =
      stablehlo::DotDimensionNumbersAttr::get(
          &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
          lhs_contracting_dimensions, rhs_contracting_dimensions);

  // TODO(bawilson): Enable precision config once StableHLO lowering is fixed.
  // Update: Enabling precision config via context manager.
  stablehlo::Precision precisions[2] = {precision, precision};
  auto precision_config_attr =
      stablehlo::PrecisionConfigAttr::get(&ctx, precisions);

  // NB: deliberately using DotGeneral instead of Dot because Dot is scheduled
  // for removal from StableHLO.
  mlir::MlirOp dot_result = stablehlo::DotGeneral(
      lhs, rhs, dot_dimension_numbers,
      /*precision_config=*/precision_config_attr,
      is_any_i64 ? std::nullopt : std::optional<mlir::ElementType>(out_dtype));
  return is_any_i64 ? stablehlo::ConvertElementType(dot_result, out_dtype)
                    : dot_result;
}

absl::Status ValidateMmOutInputs(const at::Tensor& lhs, const at::Tensor& rhs,
                                 at::Tensor& out,
                                 std::optional<at::ScalarType> out_dtype) {
  // DType checks.
  TT_RET_CHECK(lhs.scalar_type() == rhs.scalar_type(), error::kInvalidArgument)
      << "expected the two arguments to have the same dtype, got "
      << ToString(lhs.scalar_type()) << " vs " << ToString(rhs.scalar_type());

  if (out_dtype.has_value()) {
    auto out_scalar_type = out_dtype.value();
    TT_RET_CHECK(out_scalar_type == out.scalar_type(), error::kInvalidArgument)
        << "expected out_dtype to be the same as the dtype of the out tensor, "
           "got out_dtype "
        << ToString(out_scalar_type) << " vs out tensor dtype "
        << ToString(out.scalar_type());
    TT_RET_CHECK(out_scalar_type == lhs.scalar_type() ||
                     (out_scalar_type == at::kFloat &&
                      (lhs.scalar_type() == at::kHalf ||
                       lhs.scalar_type() == at::kBFloat16)) ||
                     (c10::isFloat8Type(lhs.scalar_type()) &&
                      (out_scalar_type == at::kBFloat16 ||
                       out_scalar_type == at::kFloat)),
                 error::kInvalidArgument)
        << "expected out_dtype to be the same as input dtype, float32 for "
           "float16/bfloat16 inputs, or bfloat16/float32 for float8 inputs, "
           "got "
        << ToString(out_scalar_type);
  } else {
    // For mm, the inputs and output should have the same dtype
    TT_RET_CHECK(out.scalar_type() == lhs.scalar_type(),
                 error::kInvalidArgument)
        << "expected the output to have the same dtype as inputs,"
        << " got out dtype " << ToString(out.scalar_type())
        << " vs inputs dtype " << ToString(lhs.scalar_type());
  }

  // Dimension checks.
  TT_RETURN_IF_ERROR(ValidateIsMatrix(lhs, /* arg_name= */ "first"));
  TT_RETURN_IF_ERROR(ValidateIsMatrix(rhs, /* arg_name= */ "second"));
  TT_RET_CHECK(lhs.size(1) == rhs.size(0), error::kInvalidArgument)
      << "expected the column size of the first matrix to match the row size "
         "of the second matrix, got shape "
      << ToString(lhs.sizes()) << " vs " << ToString(rhs.sizes()) << " where "
      << lhs.size(1) << " != " << rhs.size(0);

  // Must come after the dtype and shape checks. CUDA validates those criteria
  // before reaching the dispatch that reports the dtype as unimplemented.
  TT_RET_CHECK(lhs.numel() == 0 || rhs.numel() == 0 ||
                   c10::isFloatingType(lhs.scalar_type()) ||
                   c10::isComplexType(lhs.scalar_type()),
               error::kPythonNotImplementedError)
      << "not implemented for " << ToString(lhs.scalar_type());
  TT_RETURN_IF_ERROR(ValidateNotLowPrecisionFloat(out));

  return absl::OkStatus();
}

absl::Status Mm(const at::Tensor& lhs, const at::Tensor& rhs, at::Tensor& out,
                OpParamCacheKeys param_keys,
                std::optional<at::ScalarType> out_dtype = std::nullopt) {
  TT_RETURN_IF_ERROR(ValidateMmOutInputs(lhs, rhs, out, out_dtype));
  int64_t output_dims[2] = {lhs.size(0), rhs.size(1)};

  // if out_dtype is not specified, use the scalar type of the inputs
  at::ScalarType target_scalar_type =
      out_dtype.has_value() ? out_dtype.value() : lhs.scalar_type();
  TT_ASSIGN_OR_RETURN(mlir::ElementType target_elem_dtype,
                      ConvertTo<mlir::ElementType>(target_scalar_type));

  const auto current_precision = GetAndAddPrecisionTo(param_keys);
  // Keep pre-dot conversion for FP8 inputs (including fnuz variants);
  // bf16/fp16 -> f32 widening lowers natively via DotGeneral's preferred
  // element type to avoid multi-pass f32 MXU emulation.
  const bool needs_conversion = c10::isFloat8Type(lhs.scalar_type());

  auto op_builder = [current_precision, target_elem_dtype,
                     needs_conversion](FixedSizeSpan<mlir::MlirOp, 2> inputs)
      -> absl::StatusOr<mlir::MlirOp> {
    mlir::MlirOp lhs_op = inputs[0];
    mlir::MlirOp rhs_op = inputs[1];

    if (needs_conversion) {
      lhs_op = mlir::stablehlo::ConvertElementType(lhs_op, target_elem_dtype);
      rhs_op = mlir::stablehlo::ConvertElementType(rhs_op, target_elem_dtype);
    }

    return BuildMmShlo(lhs_op, rhs_op, target_elem_dtype, current_precision);
  };

  return DispatchOpOut<2>(std::move(op_builder), {lhs, rhs}, out,
                          {.out_dtype = target_elem_dtype,
                           .out_dims = output_dims,
                           .op_param_cache_keys = std::move(param_keys)});
}

}  // namespace

at::Tensor AtenMmDtype(const at::Tensor& lhs, const at::Tensor& rhs,
                       at::ScalarType out_dtype) {
  TT_KERNEL(OpName::kMmDtype, param_keys, (lhs, rhs, out_dtype), {
    TT_THROW_IF_ERROR(ValidateIsMatrix(lhs, /* arg_name= */ "first"));
    TT_THROW_IF_ERROR(ValidateIsMatrix(rhs, /* arg_name= */ "second"));
    int64_t output_dims[2] = {lhs.size(0), rhs.size(1)};
    TT_ASSIGN_OR_THROW(at::Tensor out,
                       MakeEmptyTensor(output_dims, out_dtype, lhs.device()));
    TT_THROW_IF_ERROR(Mm(lhs, rhs, out, std::move(param_keys), out_dtype));
    return out;
  });
}

at::Tensor& AtenMmDtypeOut(const at::Tensor& lhs, const at::Tensor& rhs,
                           at::ScalarType out_dtype, at::Tensor& out) {
  TT_KERNEL(OpName::kMmDtypeOut, param_keys, (lhs, rhs, out_dtype, out), {
    TT_THROW_IF_ERROR(Mm(lhs, rhs, out, std::move(param_keys), out_dtype));
    return out;
  });
}

at::Tensor& AtenMmOut(const at::Tensor& lhs, const at::Tensor& rhs,
                      at::Tensor& out) {
  TT_KERNEL(OpName::kMmOut, param_keys, (lhs, rhs, out), {
    TT_THROW_IF_ERROR(Mm(lhs, rhs, out, std::move(param_keys)));
    return out;
  });
}

}  // namespace torch_tpu
