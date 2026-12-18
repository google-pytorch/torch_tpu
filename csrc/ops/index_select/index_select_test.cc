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

#include "csrc/ops/index_select/index_select.h"

#include "csrc/ops/op_builder_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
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
#include "mlir/Support/LogicalResult.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {
namespace {

using ::testing::ElementsAre;

class IndexSelectTest : public testing::Test {
 protected:
  IndexSelectTest()
      : context_(), module_builder_(context_, mlir::unknownLoc(context_)) {
    mlir::DialectRegistry registry;
    mlir::stablehlo::registerAllDialects(registry);
    context_.appendDialectRegistry(registry);
    context_.loadAllAvailableDialects();
  }

  mlir::MLIRContext context_;
  mlir::ModuleBuilder module_builder_;
};

TEST_F(IndexSelectTest, PreservesBoundedIndexAndSupportsScalarIndex) {
  mlir::func::FunctionBuilder fb(module_builder_, "main");
  const mlir::Type f32 = mlir::Float32Type::get(&context_);
  const mlir::Type i32 = mlir::IntegerType::get(&context_, 32);

  mlir::MlirOp self =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({5, 4}, f32));
  const auto bounded_encoding = mlir::stablehlo::TypeExtensionsAttr::get(
      &context_, mlir::DenseI64ArrayAttr::get(&context_, {8}));
  mlir::MlirOp bounded_index = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({mlir::ShapedType::kDynamic}, i32,
                                      bounded_encoding));
  const auto get_gather_op = [](mlir::MlirOp out) -> mlir::stablehlo::GatherOp {
    mlir::Operation* op = out.getValue().getDefiningOp();
    if (auto convert = mlir::dyn_cast_or_null<mlir::stablehlo::ConvertOp>(op)) {
      op = convert.getOperand().getDefiningOp();
    }
    return mlir::dyn_cast_or_null<mlir::stablehlo::GatherOp>(op);
  };

  mlir::MlirOp bounded_out =
      BuildIndexSelectShlo(self, /*dim=*/0, bounded_index);
  const mlir::RankedTensorType bounded_out_type =
      GetTensorTypeOrDie(bounded_out);
  EXPECT_THAT(GetStaticShape(bounded_out), ElementsAre(8, 4));
  EXPECT_TRUE(bounded_out_type.isDynamicDim(0));
  EXPECT_FALSE(bounded_out_type.isDynamicDim(1));
  mlir::stablehlo::GatherOp bounded_gather = get_gather_op(bounded_out);
  ASSERT_TRUE(bounded_gather);
  const auto bounded_start_type = mlir::cast<mlir::RankedTensorType>(
      bounded_gather.getStartIndices().getType());
  EXPECT_THAT(bounded_start_type.getShape(),
              ElementsAre(mlir::ShapedType::kDynamic, 1));

  mlir::MlirOp scalar_index =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({}, i32));
  mlir::MlirOp scalar_out = BuildIndexSelectShlo(self, /*dim=*/0, scalar_index);
  EXPECT_THAT(GetStaticShape(scalar_out), ElementsAre(1, 4));
  EXPECT_TRUE(GetTensorTypeOrDie(scalar_out).hasStaticShape());
  mlir::stablehlo::GatherOp scalar_gather = get_gather_op(scalar_out);
  ASSERT_TRUE(scalar_gather);
  const auto scalar_start_type = mlir::cast<mlir::RankedTensorType>(
      scalar_gather.getStartIndices().getType());
  EXPECT_THAT(scalar_start_type.getShape(), ElementsAre(1, 1));

  mlir::func::Return(fb, {bounded_out, scalar_out});
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder_.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*module)));
}

}  // namespace
}  // namespace torch_tpu
