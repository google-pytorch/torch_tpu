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
#include "mlir/IR/Value.h"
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

TEST(ScatterBroadcastDotTest, BroadcastDotGuardsInt64IndicesBeforeNarrowing) {
  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();

  mlir::ModuleBuilder module_builder(context, mlir::unknownLoc(context));
  mlir::func::FunctionBuilder fb(module_builder, "main");
  const mlir::Type f32 = mlir::Float32Type::get(&context);
  const mlir::Type i64 = mlir::IntegerType::get(&context, 64);

  mlir::MlirOp self =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 6, 4}, f32));
  mlir::MlirOp src =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 5, 4}, f32));
  mlir::MlirOp index_base =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 5}, i64));
  mlir::MlirOp index = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get({2, 5, 4}, i64), index_base, {0, 1});

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp result,
      BuildScatterShlo(self, /*dim=*/1, index, src, ScatterOp::kAdd,
                       mlir::ElementType::F32, ScatterIncludeSelf::kYes));
  mlir::func::Return(fb, result);
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

  bool saw_dot_general = false;
  bool saw_scatter = false;
  bool saw_guarded_i32_narrow = false;
  module->walk([&](mlir::stablehlo::DotGeneralOp) { saw_dot_general = true; });
  module->walk([&](mlir::stablehlo::ScatterOp) { saw_scatter = true; });
  module->walk([&](mlir::stablehlo::ConvertOp convert_op) {
    const auto src_type = mlir::dyn_cast<mlir::RankedTensorType>(
        convert_op.getOperand().getType());
    const auto dst_type = mlir::dyn_cast<mlir::RankedTensorType>(
        convert_op.getResult().getType());
    if (!src_type || !dst_type ||
        !src_type.getElementType().isSignlessInteger(64) ||
        !dst_type.getElementType().isSignlessInteger(32)) {
      return;
    }
    auto select_op = mlir::dyn_cast_or_null<mlir::stablehlo::SelectOp>(
        convert_op.getOperand().getDefiningOp());
    ASSERT_TRUE(select_op) << "expected SelectOp guarding i64 -> i32 convert";
    EXPECT_EQ(select_op.getOnTrue(), index_base.getValue());

    auto neg_one = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
        select_op.getOnFalse().getDefiningOp());
    ASSERT_TRUE(neg_one);
    EXPECT_EQ(mlir::cast<mlir::DenseElementsAttr>(neg_one.getValue())
                  .getSplatValue<int64_t>(),
              -1);

    auto and_op = mlir::dyn_cast_or_null<mlir::stablehlo::AndOp>(
        select_op.getPred().getDefiningOp());
    ASSERT_TRUE(and_op);
    bool has_ge_zero = false;
    bool has_lt_upper = false;
    auto check_splat_i64 = [](const mlir::Value v, const int64_t expected) {
      if (auto bcast =
              mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
                  v.getDefiningOp())) {
        if (auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
                bcast.getOperand().getDefiningOp())) {
          const auto dense =
              mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
          return dense && dense.isSplat() &&
                 dense.getSplatValue<int64_t>() == expected;
        }
      }
      if (auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
              v.getDefiningOp())) {
        const auto dense =
            mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
        return dense && dense.isSplat() &&
               dense.getSplatValue<int64_t>() == expected;
      }
      return false;
    };
    for (const mlir::Value side : {and_op.getLhs(), and_op.getRhs()}) {
      auto cmp = mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(
          side.getDefiningOp());
      ASSERT_TRUE(cmp);
      EXPECT_EQ(cmp.getLhs(), index_base.getValue());
      if (cmp.getComparisonDirection() ==
              mlir::stablehlo::ComparisonDirection::GE &&
          check_splat_i64(cmp.getRhs(), 0)) {
        has_ge_zero = true;
      } else if (cmp.getComparisonDirection() ==
                     mlir::stablehlo::ComparisonDirection::LT &&
                 check_splat_i64(cmp.getRhs(), 6)) {
        has_lt_upper = true;
      }
    }
    EXPECT_TRUE(has_ge_zero);
    EXPECT_TRUE(has_lt_upper);
    saw_guarded_i32_narrow = true;
  });

  EXPECT_TRUE(saw_dot_general);
  EXPECT_FALSE(saw_scatter);
  EXPECT_TRUE(saw_guarded_i32_narrow);
}

TEST(ScatterBroadcastDotTest, BroadcastDotSkipsGuardForI32AndNonWideningCasts) {
  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();

  // i32 base indices take dot_general directly without an i64 range guard.
  {
    mlir::ModuleBuilder module_builder(context, mlir::unknownLoc(context));
    mlir::func::FunctionBuilder fb(module_builder, "main");
    const mlir::Type f32 = mlir::Float32Type::get(&context);
    const mlir::Type i32 = mlir::IntegerType::get(&context, 32);
    mlir::MlirOp self =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 6, 4}, f32));
    mlir::MlirOp src =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 5, 4}, f32));
    mlir::MlirOp index_base =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 5}, i32));
    mlir::MlirOp index = mlir::stablehlo::BroadcastInDim(
        mlir::RankedTensorType::get({2, 5, 4}, i32), index_base, {0, 1});
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp result,
        BuildScatterShlo(self, /*dim=*/1, index, src, ScatterOp::kAdd,
                         mlir::ElementType::F32, ScatterIncludeSelf::kYes));
    mlir::func::Return(fb, result);
    mlir::OwningOpRef<mlir::ModuleOp> module = module_builder.build();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

    bool saw_dot_general = false;
    bool saw_select = false;
    module->walk(
        [&](mlir::stablehlo::DotGeneralOp) { saw_dot_general = true; });
    module->walk([&](mlir::stablehlo::SelectOp) { saw_select = true; });
    EXPECT_TRUE(saw_dot_general);
    EXPECT_FALSE(saw_select);
  }

  // Narrowing (i64 -> i32) and unsigned-to-signless (ui64 -> i64) casts after
  // BroadcastInDim must not be stripped into the i64 broadcast-dot path.
  for (const mlir::Type src_int_type :
       {mlir::Type(mlir::IntegerType::get(&context, 64)),
        mlir::Type(mlir::IntegerType::get(&context, 64,
                                          mlir::IntegerType::Unsigned))}) {
    mlir::ModuleBuilder module_builder(context, mlir::unknownLoc(context));
    mlir::func::FunctionBuilder fb(module_builder, "main");
    const mlir::Type f32 = mlir::Float32Type::get(&context);
    const mlir::Type dst_int_type = src_int_type.isUnsignedInteger()
                                        ? mlir::IntegerType::get(&context, 64)
                                        : mlir::IntegerType::get(&context, 32);
    mlir::MlirOp self =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 6, 4}, f32));
    mlir::MlirOp src =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 5, 4}, f32));
    mlir::MlirOp index_base = mlir::func::Argument(
        fb, mlir::RankedTensorType::get({2, 5}, src_int_type));
    mlir::MlirOp bcast = mlir::stablehlo::BroadcastInDim(
        mlir::RankedTensorType::get({2, 5, 4}, src_int_type), index_base,
        {0, 1});
    mlir::MlirOp index =
        mlir::stablehlo::ConvertElementType(bcast, dst_int_type);
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp result,
        BuildScatterShlo(self, /*dim=*/1, index, src, ScatterOp::kAdd,
                         mlir::ElementType::F32, ScatterIncludeSelf::kYes));
    mlir::func::Return(fb, result);
    mlir::OwningOpRef<mlir::ModuleOp> module = module_builder.build();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

    bool saw_dot_general = false;
    bool saw_scatter = false;
    module->walk(
        [&](mlir::stablehlo::DotGeneralOp) { saw_dot_general = true; });
    module->walk([&](mlir::stablehlo::ScatterOp) { saw_scatter = true; });
    EXPECT_FALSE(saw_dot_general);
    EXPECT_TRUE(saw_scatter);
  }

  // Widening signless casts (i32 -> i64) after BroadcastInDim ARE stripped into
  // the i32 broadcast-dot path without emitting an i64 range guard.
  {
    mlir::ModuleBuilder module_builder(context, mlir::unknownLoc(context));
    mlir::func::FunctionBuilder fb(module_builder, "main");
    const mlir::Type f32 = mlir::Float32Type::get(&context);
    const mlir::Type i32 = mlir::IntegerType::get(&context, 32);
    const mlir::Type i64 = mlir::IntegerType::get(&context, 64);
    mlir::MlirOp self =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 6, 4}, f32));
    mlir::MlirOp src =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 5, 4}, f32));
    mlir::MlirOp index_base =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 5}, i32));
    mlir::MlirOp bcast = mlir::stablehlo::BroadcastInDim(
        mlir::RankedTensorType::get({2, 5, 4}, i32), index_base, {0, 1});
    mlir::MlirOp index = mlir::stablehlo::ConvertElementType(bcast, i64);
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp result,
        BuildScatterShlo(self, /*dim=*/1, index, src, ScatterOp::kAdd,
                         mlir::ElementType::F32, ScatterIncludeSelf::kYes));
    mlir::func::Return(fb, result);
    mlir::OwningOpRef<mlir::ModuleOp> module = module_builder.build();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

    bool saw_dot_general = false;
    bool saw_select = false;
    module->walk(
        [&](mlir::stablehlo::DotGeneralOp) { saw_dot_general = true; });
    module->walk([&](mlir::stablehlo::SelectOp) { saw_select = true; });
    EXPECT_TRUE(saw_dot_general);
    EXPECT_FALSE(saw_select);
  }

  // Direct unsigned index types (ui64 without any ConvertOp) must not enter
  // the signless broadcast-dot path.
  {
    mlir::ModuleBuilder module_builder(context, mlir::unknownLoc(context));
    mlir::func::FunctionBuilder fb(module_builder, "main");
    const mlir::Type f32 = mlir::Float32Type::get(&context);
    const mlir::Type ui64 =
        mlir::IntegerType::get(&context, 64, mlir::IntegerType::Unsigned);
    mlir::MlirOp self =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 6, 4}, f32));
    mlir::MlirOp src =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 5, 4}, f32));
    mlir::MlirOp index_base =
        mlir::func::Argument(fb, mlir::RankedTensorType::get({2, 5}, ui64));
    mlir::MlirOp index = mlir::stablehlo::BroadcastInDim(
        mlir::RankedTensorType::get({2, 5, 4}, ui64), index_base, {0, 1});
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp result,
        BuildScatterShlo(self, /*dim=*/1, index, src, ScatterOp::kAdd,
                         mlir::ElementType::F32, ScatterIncludeSelf::kYes));
    mlir::func::Return(fb, result);
    mlir::OwningOpRef<mlir::ModuleOp> module = module_builder.build();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

    bool saw_dot_general = false;
    bool saw_scatter = false;
    module->walk(
        [&](mlir::stablehlo::DotGeneralOp) { saw_dot_general = true; });
    module->walk([&](mlir::stablehlo::ScatterOp) { saw_scatter = true; });
    EXPECT_FALSE(saw_dot_general);
    EXPECT_TRUE(saw_scatter);
  }
}

}  // namespace
}  // namespace torch_tpu
