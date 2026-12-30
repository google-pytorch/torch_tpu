// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "csrc/ops/dot/dot.h"

#include "absl/status/statusor.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/error_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "mlir/IR/BuiltinTypes.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {

absl::StatusOr<mlir::MlirOp> BuildDotShlo(
    mlir::MlirOp lhs, mlir::MlirOp rhs, mlir::stablehlo::Precision precision) {
  TT_ASSIGN_OR_RETURN(const mlir::ElementType lhs_dtype, GetElementType(lhs));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType rhs_dtype, GetElementType(rhs));
  const auto is_int64 = [](mlir::ElementType dtype) {
    return dtype == mlir::ElementType::I64 || dtype == mlir::ElementType::UI64;
  };
  const bool is_any_i64 = is_int64(lhs_dtype) || is_int64(rhs_dtype);
  mlir::ElementType acc_dtype = lhs_dtype;
  if (is_any_i64) {
    lhs = mlir::stablehlo::ConvertElementType(lhs, mlir::ElementType::F64);
    rhs = mlir::stablehlo::ConvertElementType(rhs, mlir::ElementType::F64);
    acc_dtype = mlir::ElementType::F64;
  } else {
    TT_ASSIGN_OR_RETURN(acc_dtype, InferComputationDtype(lhs_dtype));
  }
  auto precision_config = mlir::stablehlo::PrecisionConfigAttr::get(
      &lhs.getContext(), {precision, precision});
  auto dot_dimension_numbers =
      mlir::stablehlo::getDefaultDotDimensionNumbers(lhs.getValue());
  // Use an explicit 0D result type both to avoid inferDotGeneralOp propagating
  // operand #stablehlo.bounds onto a 0D scalar (which fails the bounds-length
  // assertion) and to accumulate 16-bit floats in `acc_dtype` (F32) so XLA's
  // 1D dot strength-reduction multiplies and reduces in F32 (matching CPU/CUDA
  // and avoiding F16/BF16 overflow and premature rounding).
  // TODO(b/594457045): Switch to `preferred_element_type` once StableHLO's
  // inferDotGeneralOp drops #stablehlo.bounds on 0D scalar results.
  const mlir::RankedTensorType result_type =
      mlir::makeTensorType(lhs.getContext(), {}, acc_dtype);
  mlir::MlirOp dot_result = mlir::stablehlo::DotGeneral(
      result_type, lhs, rhs, dot_dimension_numbers, precision_config);
  return CastIfNeeded(dot_result, lhs_dtype);
}

}  // namespace torch_tpu
