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

// ANY_OP_IMPL_FILENAME_OK=unit test file

#include "csrc/ops/scatter/scatter.h"

#include <cstdint>
#include <string>

#include "csrc/common/status_test_utils.h"
#include "gtest/gtest.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {
namespace {

struct RowBroadcastCase {
  std::string name;
  llvm::SmallVector<int64_t> target_shape;
  llvm::SmallVector<int64_t> target_bounds;
  llvm::SmallVector<int64_t> operand_shape;
  llvm::SmallVector<int64_t> operand_bounds;
  int64_t dim;
  bool expect_row_scatter;
};

class ScatterRowBroadcastTest
    : public testing::TestWithParam<RowBroadcastCase> {
 protected:
  ScatterRowBroadcastTest()
      : context_(), module_builder_(context_, mlir::unknownLoc(context_)) {
    mlir::DialectRegistry registry;
    mlir::stablehlo::registerAllDialects(registry);
    context_.appendDialectRegistry(registry);
    context_.loadAllAvailableDialects();
  }

  mlir::RankedTensorType MakeTensorType(const llvm::ArrayRef<int64_t> shape,
                                        const llvm::ArrayRef<int64_t> bounds,
                                        const mlir::Type element_type) {
    mlir::stablehlo::TypeExtensionsAttr encoding = nullptr;
    if (!bounds.empty()) {
      encoding = mlir::stablehlo::TypeExtensionsAttr::get(
          &context_, mlir::DenseI64ArrayAttr::get(&context_, bounds));
    }
    return mlir::RankedTensorType::get(shape, element_type, encoding);
  }

  mlir::MLIRContext context_;
  mlir::ModuleBuilder module_builder_;
};

TEST_P(ScatterRowBroadcastTest, RowBroadcastFastPathEligibility) {
  const RowBroadcastCase& tc = GetParam();
  mlir::func::FunctionBuilder fb(module_builder_, "main");
  const mlir::Type f32 = mlir::Float32Type::get(&context_);
  const mlir::Type i64 = mlir::IntegerType::get(&context_, 64);

  mlir::MlirOp self = mlir::func::Argument(
      fb, MakeTensorType(tc.target_shape, tc.target_bounds, f32));
  mlir::MlirOp src = mlir::func::Argument(
      fb, MakeTensorType(tc.target_shape, tc.target_bounds, f32));
  mlir::MlirOp index_1d = mlir::func::Argument(
      fb, MakeTensorType(tc.operand_shape, tc.operand_bounds, i64));
  const mlir::RankedTensorType index_type =
      MakeTensorType(tc.target_shape, tc.target_bounds, i64);
  mlir::MlirOp index =
      mlir::stablehlo::BroadcastInDim(index_type, index_1d, {tc.dim});

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp result,
      BuildScatterShlo(self, tc.dim, index, src, ScatterOp::kAdd,
                       mlir::ElementType::F32, ScatterIncludeSelf::kYes));
  mlir::func::Return(fb, result);
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder_.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

  bool saw_scatter = false;
  bool saw_row_scatter = false;
  module->walk([&](mlir::stablehlo::ScatterOp op) {
    saw_scatter = true;
    if (!op.getScatterDimensionNumbers().getUpdateWindowDims().empty()) {
      saw_row_scatter = true;
    }
  });
  EXPECT_TRUE(saw_scatter);
  EXPECT_EQ(saw_row_scatter, tc.expect_row_scatter);
}

INSTANTIATE_TEST_SUITE_P(
    RowBroadcastCases, ScatterRowBroadcastTest,
    testing::Values(
        RowBroadcastCase{
            .name = "ValidRowBroadcast",
            .target_shape = {4, 6},
            .target_bounds = {},
            .operand_shape = {4},
            .operand_bounds = {},
            .dim = 0,
            .expect_row_scatter = true,
        },
        RowBroadcastCase{
            .name = "SizeOneIdentityBroadcast",
            .target_shape = {1, 6},
            .target_bounds = {},
            .operand_shape = {1},
            .operand_bounds = {},
            .dim = 0,
            .expect_row_scatter = true,
        },
        RowBroadcastCase{
            .name = "SizeOneExpandingDim0",
            .target_shape = {4, 6},
            .target_bounds = {},
            .operand_shape = {1},
            .operand_bounds = {},
            .dim = 0,
            .expect_row_scatter = false,
        },
        RowBroadcastCase{
            .name = "SizeOneExpandingDim1",
            .target_shape = {4, 6},
            .target_bounds = {},
            .operand_shape = {1},
            .operand_bounds = {},
            .dim = 1,
            .expect_row_scatter = false,
        },
        RowBroadcastCase{
            .name = "DynamicOperandBroadcast",
            .target_shape = {4, 6},
            .target_bounds = {},
            .operand_shape = {mlir::ShapedType::kDynamic},
            .operand_bounds = {4},
            .dim = 0,
            .expect_row_scatter = false,
        },
        RowBroadcastCase{
            .name = "DynamicTargetBroadcast",
            .target_shape = {4, mlir::ShapedType::kDynamic},
            .target_bounds = {mlir::ShapedType::kDynamic, 6},
            .operand_shape = {4},
            .operand_bounds = {},
            .dim = 0,
            .expect_row_scatter = false,
        }),
    [](const testing::TestParamInfo<RowBroadcastCase>& info) {
      return info.param.name;
    });

}  // namespace
}  // namespace torch_tpu
