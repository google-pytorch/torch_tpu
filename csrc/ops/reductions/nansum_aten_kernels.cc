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

#include "csrc/ops/reductions/nansum_aten_kernels.h"

#include <cstdint>
#include <optional>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "c10/core/ScalarType.h"
#include "c10/util/OptionalArrayRef.h"
#include "csrc/common/aten_utils.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/reductions/reduction_utils.h"
#include "csrc/ops/reductions/reductions.h"
#include "csrc/ops/reductions/sum.h"
#include "csrc/ops/unary_aten_kernels.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

// ATen sends integral inputs to sum, since they have no NaN. Its nansum
// kernels dispatch on the result dtype and cover only floating types, so a
// complex input or an integral dtype for a floating input is unsupported.
absl::Status ValidateNansumDtypes(const c10::ScalarType self_dtype,
                                  const c10::ScalarType result_dtype) {
  TT_RET_CHECK(c10::isIntegralType(self_dtype, /*includeBool=*/true) ||
                   c10::isFloatingType(result_dtype),
               error::kPythonNotImplementedError)
      << "not implemented for " << ToString(result_dtype);
  return absl::OkStatus();
}

// sum(where(isnan(x), 0, x)) over `dims`.
MlirUnaryOpBuilder GetNansumBuilder(Dimensions dims,
                                    const ReductionMode reduction_mode,
                                    const mlir::ElementType result_dtype) {
  return [dims = std::move(dims), reduction_mode,
          result_dtype](mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
    if (IsFloatType(GetTensorTypeOrDie(input))) {
      // The stablehlo builders take MlirOp& and reject temporaries.
      mlir::MlirOp is_nan = mlir::stablehlo::Compare(
          input, input, mlir::stablehlo::ComparisonDirection::NE);
      mlir::MlirOp zero = MakeConstantLike(input, 0.0);
      input = mlir::stablehlo::Select(is_nan, zero, input);
    }
    return BuildSumShlo(input, dims, reduction_mode, result_dtype);
  };
}

}  // namespace

at::Tensor AtenNansum(const at::Tensor& self,
                      c10::OptionalArrayRef<int64_t> dim, bool keep_dim,
                      std::optional<c10::ScalarType> dtype) {
  TT_KERNEL(OpName::kNansum, param_keys, (self, dim, keep_dim, dtype), {
    // Like sum, integral inputs accumulate in int64 by default.
    const c10::ScalarType result_dtype = dtype.value_or(
        c10::isIntegralType(self.scalar_type(), /*includeBool=*/true)
            ? c10::ScalarType::Long
            : self.scalar_type());
    TT_THROW_IF_ERROR(ValidateNansumDtypes(self.scalar_type(), result_dtype));
    const ReductionMode reduction_mode =
        keep_dim ? ReductionMode::kKeepDims : ReductionMode::kDropDims;
    TT_ASSIGN_OR_THROW(Dimensions canonical_dims, CanonicalizeDims(self, dim));
    const Dimensions output_dims =
        GetSizesAfterReduction(self.sizes(), reduction_mode, canonical_dims);
    TT_ASSIGN_OR_THROW(const mlir::ElementType result_mlir_dtype,
                       ConvertTo<mlir::ElementType>(result_dtype));
    TT_ASSIGN_OR_THROW(
        at::Tensor result,
        UnaryOp(self,
                GetNansumBuilder(std::move(canonical_dims), reduction_mode,
                                 result_mlir_dtype),
                {.op_param_cache_keys = std::move(param_keys),
                 .out_dtype = result_mlir_dtype,
                 .out_dims = output_dims,
                 .allow_low_precision_float =
                     !IsLowPrecisionFloat(result_dtype)}));
    return result;
  });
}

at::Tensor& AtenNansumOut(const at::Tensor& self,
                          c10::OptionalArrayRef<int64_t> dim, bool keep_dim,
                          std::optional<c10::ScalarType> dtype,
                          at::Tensor& out) {
  TT_KERNEL(
      OpName::kNansumOut, param_keys, (self, dim, keep_dim, dtype, out), {
        const c10::ScalarType result_dtype =
            dtype.value_or(out.scalar_type());
        TT_THROW_IF_ERROR(
            ValidateNansumDtypes(self.scalar_type(), result_dtype));
        const ReductionMode reduction_mode =
            keep_dim ? ReductionMode::kKeepDims : ReductionMode::kDropDims;
        TT_ASSIGN_OR_THROW(Dimensions canonical_dims,
                           CanonicalizeDims(self, dim));
        const Dimensions output_dims = GetSizesAfterReduction(
            self.sizes(), reduction_mode, canonical_dims);
        TT_ASSIGN_OR_THROW(const mlir::ElementType result_mlir_dtype,
                           ConvertTo<mlir::ElementType>(result_dtype));
        TT_THROW_IF_ERROR(UnaryOpOut(
            self, out,
            GetNansumBuilder(std::move(canonical_dims), reduction_mode,
                             result_mlir_dtype),
            {.op_param_cache_keys = std::move(param_keys),
             .out_dtype = result_mlir_dtype,
             .out_dims = output_dims,
             .allow_low_precision_float = !IsLowPrecisionFloat(result_dtype) &&
                                          !IsLowPrecisionFloat(out)}));
        return out;
      });
}

}  // namespace torch_tpu
