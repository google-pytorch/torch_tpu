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

// ANY_OP_IMPL_FILENAME_OK=Unit test for shared dot_precision helper library.

#include "csrc/ops/matmul/dot_precision.h"

#include "gtest/gtest.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace torch_tpu {
namespace {

constexpr mlir::stablehlo::Precision kDefaultPrecision =
    mlir::stablehlo::Precision::DEFAULT;  // EXPLICIT_PRECISION_OK=unit test
constexpr mlir::stablehlo::Precision kHighPrecision =
    mlir::stablehlo::Precision::HIGH;  // EXPLICIT_PRECISION_OK=unit test
constexpr mlir::stablehlo::Precision kHighestPrecision =
    mlir::stablehlo::Precision::HIGHEST;  // EXPLICIT_PRECISION_OK=unit test

class DotPrecisionTest : public testing::Test {
 protected:
  DotPrecisionTest() {
    mlir::DialectRegistry registry;
    mlir::stablehlo::registerAllDialects(registry);
    context_.appendDialectRegistry(registry);
    context_.getOrLoadDialect<mlir::stablehlo::StablehloDialect>();
  }

  mlir::MLIRContext context_;
};

TEST_F(DotPrecisionTest, DefaultAndSymmetricConstructors) {
  constexpr MatmulPrecisionPair kDefaultPair;
  EXPECT_EQ(kDefaultPair.lhs, kDefaultPrecision);
  EXPECT_EQ(kDefaultPair.rhs, kDefaultPrecision);

  constexpr MatmulPrecisionPair kHigh = kHighPrecision;
  EXPECT_EQ(kHigh.lhs, kHighPrecision);
  EXPECT_EQ(kHigh.rhs, kHighPrecision);

  EXPECT_EQ(kDefaultPair,
            (MatmulPrecisionPair{kDefaultPrecision, kDefaultPrecision}));
  EXPECT_NE(kDefaultPair, kHigh);
}

TEST_F(DotPrecisionTest, MakeDotPrecisionConfigEmitsTwoElementArrayAttr) {
  const mlir::ArrayAttr symmetric =
      MakeDotPrecisionConfig(context_, kHighestPrecision);
  ASSERT_EQ(symmetric.size(), 2u);
  EXPECT_EQ(mlir::cast<mlir::stablehlo::PrecisionAttr>(symmetric[0]).getValue(),
            kHighestPrecision);
  EXPECT_EQ(mlir::cast<mlir::stablehlo::PrecisionAttr>(symmetric[1]).getValue(),
            kHighestPrecision);

  const MatmulPrecisionPair asymmetric{kHighestPrecision, kDefaultPrecision};
  const mlir::ArrayAttr asym_attr =
      MakeDotPrecisionConfig(context_, asymmetric);
  ASSERT_EQ(asym_attr.size(), 2u);
  EXPECT_EQ(mlir::cast<mlir::stablehlo::PrecisionAttr>(asym_attr[0]).getValue(),
            kHighestPrecision);
  EXPECT_EQ(mlir::cast<mlir::stablehlo::PrecisionAttr>(asym_attr[1]).getValue(),
            kDefaultPrecision);
}

}  // namespace
}  // namespace torch_tpu
