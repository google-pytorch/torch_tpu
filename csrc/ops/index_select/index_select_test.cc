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

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string_view>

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
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"

namespace torch_tpu {
namespace {

using ::testing::ElementsAre;
using ::testing::ElementsAreArray;

TEST(IndexSelectTest, PreservesBoundedIndexAndSupportsScalarIndex) {
  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
  mlir::ModuleBuilder module_builder(context);

  mlir::func::FunctionBuilder fb(module_builder, "main");
  const mlir::Type f32 = mlir::Float32Type::get(&context);
  const mlir::Type i32 = mlir::IntegerType::get(&context, 32);

  mlir::MlirOp self =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({5, 4}, f32));
  const auto bounded_encoding = mlir::stablehlo::TypeExtensionsAttr::get(
      &context, mlir::DenseI64ArrayAttr::get(&context, {8}));
  mlir::MlirOp bounded_index = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({mlir::ShapedType::kDynamic}, i32,
                                      bounded_encoding));
  mlir::MlirOp scalar_index =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({}, i32));

  const auto check_output = [](std::string_view label, mlir::MlirOp out,
                               std::initializer_list<int64_t> expected_bounds,
                               std::optional<int64_t> expected_dynamic_dim)
      -> mlir::stablehlo::GatherOp {
    SCOPED_TRACE(label);
    const mlir::RankedTensorType out_type = GetTensorTypeOrDie(out);
    EXPECT_THAT(GetStaticShape(out), ElementsAreArray(expected_bounds));
    for (int64_t i = 0; i < out_type.getRank(); ++i) {
      EXPECT_EQ(out_type.isDynamicDim(i), expected_dynamic_dim == i)
          << "dim=" << i;
    }
    return out.getValue().getDefiningOp<mlir::stablehlo::GatherOp>();
  };

  mlir::MlirOp bounded_dim0 =
      BuildIndexSelectShlo(self, /*dim=*/0, bounded_index);
  mlir::stablehlo::GatherOp gather_dim0 =
      check_output("bounded_dim0", bounded_dim0, {8, 4}, 0);
  ASSERT_TRUE(gather_dim0);
  EXPECT_EQ(gather_dim0.getStartIndices(), bounded_index.getValue());

  mlir::MlirOp bounded_dim1 =
      BuildIndexSelectShlo(self, /*dim=*/1, bounded_index);
  mlir::stablehlo::GatherOp gather_dim1 =
      check_output("bounded_dim1", bounded_dim1, {5, 8}, 1);
  ASSERT_TRUE(gather_dim1);
  EXPECT_EQ(gather_dim1.getStartIndices(), bounded_index.getValue());

  mlir::MlirOp scalar_out = BuildIndexSelectShlo(self, /*dim=*/0, scalar_index);
  mlir::stablehlo::GatherOp scalar_gather =
      check_output("scalar_out", scalar_out, {1, 4}, std::nullopt);
  ASSERT_TRUE(scalar_gather);
  const auto scalar_start_type = mlir::cast<mlir::RankedTensorType>(
      scalar_gather.getStartIndices().getType());
  EXPECT_THAT(scalar_start_type.getShape(), ElementsAre(1));

  mlir::func::Return(fb, {bounded_dim0, bounded_dim1, scalar_out});
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*module)));
}

}  // namespace
}  // namespace torch_tpu
