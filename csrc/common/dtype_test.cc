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

#include "csrc/common/dtype.h"

#include "c10/core/ScalarType.h"      // IWYU pragma: keep
#include "csrc/common/error_utils.h"  // IWYU pragma: keep
#include "csrc/common/macro_utils.h"
#include "gtest/gtest.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"

namespace torch_tpu {
namespace {

TEST(DtypeTest, FormatElementTypeForErrorEnum) {
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::PRED), "bool");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::I8), "int8");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::I32), "int32");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::UI8), "uint8");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::UI32), "uint32");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::BF16), "bfloat16");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::F16), "float16");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::F32), "float32");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::F64), "float64");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::COMPLEXF32),
            "complex64");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::COMPLEXF64),
            "complex128");

  // Element types without an at::ScalarType mapping fall back to short names.
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::F6E2M3FN), "f6E2M3FN");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::F6E3M2FN), "f6E3M2FN");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::F8E3M4), "f8E3M4");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::F8E4M3B11FNUZ),
            "f8E4M3B11FNUZ");
  EXPECT_EQ(FormatElementTypeForError(mlir::ElementType::F8E5M3FNU),
            "f8E5M3FNU");
}

TEST(DtypeTest, FormatElementTypeForErrorMlirType) {
  mlir::MLIRContext ctx;

  // Canonical MLIR element types.
  EXPECT_EQ(FormatElementTypeForError(
                mlir::getElementType(ctx, mlir::ElementType::PRED)),
            "bool");
  EXPECT_EQ(FormatElementTypeForError(
                mlir::getElementType(ctx, mlir::ElementType::F32)),
            "float32");
  EXPECT_EQ(FormatElementTypeForError(
                mlir::getElementType(ctx, mlir::ElementType::I32)),
            "int32");
  EXPECT_EQ(FormatElementTypeForError(
                mlir::getElementType(ctx, mlir::ElementType::UI32)),
            "uint32");
  EXPECT_EQ(FormatElementTypeForError(
                mlir::getElementType(ctx, mlir::ElementType::COMPLEXF32)),
            "complex64");
  EXPECT_EQ(FormatElementTypeForError(mlir::Float6E2M3FNType::get(&ctx)),
            "f6E2M3FN");
  EXPECT_EQ(FormatElementTypeForError(mlir::Float6E3M2FNType::get(&ctx)),
            "f6E3M2FN");

  // Non-canonical MLIR integer types (signed `si32`/`si1` and unsigned `ui1`).
  EXPECT_EQ(FormatElementTypeForError(
                mlir::IntegerType::get(&ctx, 32, mlir::IntegerType::Signed)),
            "non-canonical int32");
  EXPECT_EQ(FormatElementTypeForError(
                mlir::IntegerType::get(&ctx, 1, mlir::IntegerType::Signed)),
            "non-canonical bool");
  EXPECT_EQ(FormatElementTypeForError(
                mlir::IntegerType::get(&ctx, 1, mlir::IntegerType::Unsigned)),
            "non-canonical bool");

  // Unsupported MLIR element types do not leak raw StableHLO type names.
  EXPECT_EQ(FormatElementTypeForError(mlir::Type()), "unsupported dtype");
  EXPECT_EQ(FormatElementTypeForError(
                mlir::IntegerType::get(&ctx, 7, mlir::IntegerType::Signed)),
            "unsupported dtype");
  EXPECT_EQ(FormatElementTypeForError(mlir::IndexType::get(&ctx)),
            "unsupported dtype");
  EXPECT_EQ(FormatElementTypeForError(
                mlir::ComplexType::get(mlir::Float16Type::get(&ctx))),
            "unsupported dtype");
  EXPECT_EQ(FormatElementTypeForError(mlir::NoneType::get(&ctx)),
            "unsupported dtype");
}

#if TT_TORCH_VERSION_GE(2, 17)
TEST(DtypeTest, Float6E2m3fnX4) {
  auto elem_type =
      ConvertTo<mlir::ElementType>(at::ScalarType::Float6_e2m3fn_x4);
  EXPECT_EQ(elem_type.status().code(), error::kPythonNotImplementedError);
  EXPECT_EQ(ToAccumulateType(at::ScalarType::Float6_e2m3fn_x4),
            at::ScalarType::Float);
}
#endif

}  // namespace
}  // namespace torch_tpu
