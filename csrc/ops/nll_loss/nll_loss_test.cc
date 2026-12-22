// Copyright 2026 Google LLC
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

// ANY_OP_IMPL_FILENAME_OK=unit test file

#include "csrc/ops/nll_loss/nll_loss.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "ATen/core/Reduction.h"
#include "csrc/common/dimension_types.h"
#include "csrc/ops/op_builder_utils.h"
#include "gtest/gtest.h"
#include "llvm/ADT/APInt.h"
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

bool IsI64SplatValue(const mlir::Value value, const int64_t expected) {
  if (auto bcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
          value.getDefiningOp())) {
    return IsI64SplatValue(bcast.getOperand(), expected);
  }
  auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
      value.getDefiningOp());
  if (!cst) {
    return false;
  }
  const auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
  if (!dense || !dense.isSplat() || !dense.getElementType().isInteger(64)) {
    return false;
  }
  return dense.getSplatValue<llvm::APInt>().getSExtValue() == expected;
}

bool TracesToDynamicClassDimSize(const mlir::Value value,
                                 const mlir::Value self_val) {
  if (auto get_dim =
          mlir::dyn_cast_or_null<mlir::stablehlo::GetDimensionSizeOp>(
              value.getDefiningOp())) {
    return get_dim.getOperand() == self_val && get_dim.getDimension() == 1;
  }
  if (auto bcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
          value.getDefiningOp())) {
    return TracesToDynamicClassDimSize(bcast.getOperand(), self_val);
  }
  if (auto widen = mlir::dyn_cast_or_null<mlir::stablehlo::ConvertOp>(
          value.getDefiningOp())) {
    return TracesToDynamicClassDimSize(widen.getOperand(), self_val);
  }
  if (auto mul = mlir::dyn_cast_or_null<mlir::stablehlo::MulOp>(
          value.getDefiningOp())) {
    return TracesToDynamicClassDimSize(mul.getLhs(), self_val) ||
           TracesToDynamicClassDimSize(mul.getRhs(), self_val);
  }
  return false;
}

bool MatchesTargetI64RangePredicate(const mlir::Value pred,
                                    const mlir::Value target_i64,
                                    const int64_t num_classes) {
  llvm::SmallVector<mlir::Value> worklist = {pred};
  bool has_ge_zero = false;
  bool has_lt_c = false;
  while (!worklist.empty()) {
    const mlir::Value cur = worklist.pop_back_val();
    if (auto and_op = mlir::dyn_cast_or_null<mlir::stablehlo::AndOp>(
            cur.getDefiningOp())) {
      worklist.push_back(and_op.getLhs());
      worklist.push_back(and_op.getRhs());
      continue;
    }
    auto cmp =
        mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(cur.getDefiningOp());
    if (!cmp || cmp.getLhs() != target_i64) {
      continue;
    }
    if (cmp.getComparisonDirection() ==
            mlir::stablehlo::ComparisonDirection::GE &&
        IsI64SplatValue(cmp.getRhs(), 0)) {
      has_ge_zero = true;
    }
    if (cmp.getComparisonDirection() ==
            mlir::stablehlo::ComparisonDirection::LT &&
        IsI64SplatValue(cmp.getRhs(), num_classes)) {
      has_lt_c = true;
    }
  }
  return has_ge_zero && has_lt_c;
}

class NllLossTest : public testing::Test {
 protected:
  NllLossTest() {
    mlir::DialectRegistry registry;
    mlir::stablehlo::registerAllDialects(registry);
    context_.appendDialectRegistry(registry);
    context_.loadAllAvailableDialects();
  }

  mlir::OwningOpRef<mlir::ModuleOp> BuildMaskedSumForwardModule(
      const llvm::ArrayRef<int64_t> self_shape,
      const llvm::ArrayRef<int64_t> target_shape) {
    mlir::ModuleBuilder module_builder(context_, mlir::unknownLoc(context_));
    mlir::func::FunctionBuilder fb(module_builder, "main");
    const mlir::Type f32 = mlir::Float32Type::get(&context_);
    const mlir::Type i64 = mlir::IntegerType::get(&context_, 64);

    mlir::MlirOp self =
        mlir::func::Argument(fb, mlir::RankedTensorType::get(self_shape, f32));
    mlir::MlirOp target = mlir::func::Argument(
        fb, mlir::RankedTensorType::get(target_shape, i64));

    auto outputs = BuildNllLossForwardOutShlo(
        self, target, /*weight=*/std::nullopt, at::Reduction::None,
        /*ignore_index=*/-100, fb, NllTargetSelection::kMaskedSum);
    EXPECT_TRUE(outputs.ok()) << outputs.status();
    if (!outputs.ok()) {
      return nullptr;
    }
    mlir::func::Return(fb, {(*outputs)[0], (*outputs)[1]});

    mlir::OwningOpRef<mlir::ModuleOp> module = module_builder.build();
    EXPECT_TRUE(mlir::succeeded(mlir::verify(*module)));
    return module;
  }

  mlir::MLIRContext context_;
};

TEST_F(NllLossTest, MaskedSumRangeChecksInt64TargetsBeforeNarrowing2DAnd3D) {
  struct Case {
    Dimensions self_shape;
    Dimensions target_shape;
    int64_t num_classes;
  };
  const std::vector<Case> cases = {
      {{4, 6}, {4}, 6},
      {{2, 6, 3}, {2, 3}, 6},
  };

  for (const Case& tc : cases) {
    mlir::OwningOpRef<mlir::ModuleOp> module =
        BuildMaskedSumForwardModule(AsArrayRef<int64_t>(tc.self_shape),
                                    AsArrayRef<int64_t>(tc.target_shape));
    ASSERT_TRUE(module);

    int gather_count = 0;
    bool found_range_guarded_i32_narrow = false;
    bool found_i32_class_compare = false;
    module->walk([&](mlir::stablehlo::GatherOp) { ++gather_count; });
    module->walk([&](mlir::stablehlo::ConvertOp convert_op) {
      const auto src_type = mlir::dyn_cast<mlir::RankedTensorType>(
          convert_op.getOperand().getType());
      const auto dst_type = mlir::dyn_cast<mlir::RankedTensorType>(
          convert_op.getResult().getType());
      if (!src_type || !dst_type || !src_type.getElementType().isInteger(64) ||
          !dst_type.getElementType().isInteger(32)) {
        return;
      }
      auto select_op = mlir::dyn_cast_or_null<mlir::stablehlo::SelectOp>(
          convert_op.getOperand().getDefiningOp());
      if (!select_op) {
        ADD_FAILURE() << "expected SelectOp guarding i64 -> i32 convert";
        return;
      }
      if (MatchesTargetI64RangePredicate(
              select_op.getPred(), select_op.getOnTrue(), tc.num_classes) &&
          IsI64SplatValue(select_op.getOnFalse(), -1)) {
        found_range_guarded_i32_narrow = true;
      }
    });
    module->walk([&](mlir::stablehlo::CompareOp cmp) {
      const auto lhs_type =
          mlir::dyn_cast<mlir::RankedTensorType>(cmp.getLhs().getType());
      if (cmp.getComparisonDirection() ==
              mlir::stablehlo::ComparisonDirection::EQ &&
          lhs_type &&
          lhs_type.getShape() == AsArrayRef<int64_t>(tc.self_shape) &&
          lhs_type.getElementType().isInteger(32)) {
        found_i32_class_compare = true;
      }
    });

    EXPECT_EQ(gather_count, 0);
    EXPECT_TRUE(found_range_guarded_i32_narrow);
    EXPECT_TRUE(found_i32_class_compare);
  }
}

TEST_F(NllLossTest, MaskedSumUsesInt64CompareWhenClassesExceedInt32Max) {
  const int64_t huge_classes =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 2;
  mlir::OwningOpRef<mlir::ModuleOp> module =
      BuildMaskedSumForwardModule({1, huge_classes}, {1});
  ASSERT_TRUE(module);

  bool found_i64_to_i32_convert = false;
  bool found_i64_class_compare = false;
  module->walk([&](mlir::stablehlo::ConvertOp convert_op) {
    const auto src_type = mlir::dyn_cast<mlir::RankedTensorType>(
        convert_op.getOperand().getType());
    const auto dst_type = mlir::dyn_cast<mlir::RankedTensorType>(
        convert_op.getResult().getType());
    if (src_type && dst_type && src_type.getElementType().isInteger(64) &&
        dst_type.getElementType().isInteger(32)) {
      found_i64_to_i32_convert = true;
    }
  });
  module->walk([&](mlir::stablehlo::CompareOp cmp) {
    const auto lhs_type =
        mlir::dyn_cast<mlir::RankedTensorType>(cmp.getLhs().getType());
    if (cmp.getComparisonDirection() ==
            mlir::stablehlo::ComparisonDirection::EQ &&
        lhs_type && lhs_type.getRank() == 2 &&
        lhs_type.getDimSize(1) == huge_classes &&
        lhs_type.getElementType().isInteger(64)) {
      found_i64_class_compare = true;
    }
  });

  EXPECT_FALSE(found_i64_to_i32_convert);
  EXPECT_TRUE(found_i64_class_compare);
}

TEST_F(NllLossTest, MaskedSumHandlesDynamicClassDim) {
  mlir::ModuleBuilder module_builder(context_, mlir::unknownLoc(context_));
  mlir::func::FunctionBuilder fb(module_builder, "main");
  const mlir::Type f32 = mlir::Float32Type::get(&context_);
  const mlir::Type i32 = mlir::IntegerType::get(&context_, 32);
  const mlir::Type i64 = mlir::IntegerType::get(&context_, 64);

  mlir::MlirOp self_arg =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({4, 6}, f32));
  mlir::MlirOp dyn_c =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({}, i32));
  mlir::MlirOp self =
      mlir::stablehlo::SetDimensionSize(self_arg, dyn_c, /*dim=*/1);
  mlir::MlirOp target =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({4}, i64));

  auto outputs = BuildNllLossForwardOutShlo(
      self, target, /*weight=*/std::nullopt, at::Reduction::None,
      /*ignore_index=*/-100, fb, NllTargetSelection::kMaskedSum);
  ASSERT_TRUE(outputs.ok()) << outputs.status();
  mlir::func::Return(fb, {(*outputs)[0], (*outputs)[1]});

  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

  bool found_dyn_get_dim_size = false;
  bool found_dyn_guarded_i32_narrow = false;
  bool found_i32_class_compare = false;
  module->walk([&](mlir::stablehlo::GetDimensionSizeOp op) {
    if (op.getOperand() == self.getValue() && op.getDimension() == 1) {
      found_dyn_get_dim_size = true;
    }
  });
  module->walk([&](mlir::stablehlo::ConvertOp convert_op) {
    const auto src_type = mlir::dyn_cast<mlir::RankedTensorType>(
        convert_op.getOperand().getType());
    const auto dst_type = mlir::dyn_cast<mlir::RankedTensorType>(
        convert_op.getResult().getType());
    if (!src_type || !dst_type || !src_type.getElementType().isInteger(64) ||
        !dst_type.getElementType().isInteger(32)) {
      return;
    }
    auto select_op = mlir::dyn_cast_or_null<mlir::stablehlo::SelectOp>(
        convert_op.getOperand().getDefiningOp());
    if (!select_op || !IsI64SplatValue(select_op.getOnFalse(), -1)) {
      return;
    }
    llvm::SmallVector<mlir::Value> worklist = {select_op.getPred()};
    while (!worklist.empty()) {
      const mlir::Value cur = worklist.pop_back_val();
      if (auto and_op = mlir::dyn_cast_or_null<mlir::stablehlo::AndOp>(
              cur.getDefiningOp())) {
        worklist.push_back(and_op.getLhs());
        worklist.push_back(and_op.getRhs());
        continue;
      }
      auto cmp = mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(
          cur.getDefiningOp());
      if (!cmp || cmp.getComparisonDirection() !=
                      mlir::stablehlo::ComparisonDirection::LT) {
        continue;
      }
      // Verify LT compares against the runtime upper bound rather than
      // INT64_MIN (kDynamic).
      EXPECT_FALSE(
          IsI64SplatValue(cmp.getRhs(), std::numeric_limits<int64_t>::min()));
      if (TracesToDynamicClassDimSize(cmp.getRhs(), self.getValue())) {
        found_dyn_guarded_i32_narrow = true;
      }
    }
  });
  module->walk([&](mlir::stablehlo::CompareOp cmp) {
    const auto lhs_type =
        mlir::dyn_cast<mlir::RankedTensorType>(cmp.getLhs().getType());
    if (cmp.getComparisonDirection() ==
            mlir::stablehlo::ComparisonDirection::EQ &&
        lhs_type && lhs_type.getRank() == 2 &&
        lhs_type.getElementType().isInteger(32)) {
      found_i32_class_compare = true;
    }
  });

  EXPECT_TRUE(found_dyn_get_dim_size);
  EXPECT_TRUE(found_dyn_guarded_i32_narrow);
  EXPECT_TRUE(found_i32_class_compare);
}

}  // namespace
}  // namespace torch_tpu
