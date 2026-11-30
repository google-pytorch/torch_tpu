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

// ANY_OP_IMPL_FILENAME_OK=Unit test for shared dot_bounds helper library.

#include "csrc/ops/matmul/dot_bounds.h"

#include <cstdint>
#include <memory>

#include "absl/status/status_matchers.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/ArrayRef.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;

constexpr int64_t kDyn = mlir::ShapedType::kDynamic;

mlir::RankedTensorType MakeBoundedTensorType(mlir::MLIRContext& ctx,
                                             llvm::ArrayRef<int64_t> shape,
                                             llvm::ArrayRef<int64_t> bounds,
                                             mlir::Type elem_type) {
  auto encoding = mlir::stablehlo::TypeExtensionsAttr::get(&ctx, bounds);
  return mlir::RankedTensorType::get(shape, elem_type, encoding);
}

class DotBoundsTest : public testing::Test {
 protected:
  DotBoundsTest() {
    mlir::DialectRegistry registry;
    mlir::stablehlo::registerAllDialects(registry);
    context_.appendDialectRegistry(registry);
    context_.loadAllAvailableDialects();
    module_builder_ = std::make_unique<mlir::ModuleBuilder>(
        context_, mlir::UnknownLoc::get(&context_));
  }

  mlir::MLIRContext context_;
  std::unique_ptr<mlir::ModuleBuilder> module_builder_;
};

TEST_F(DotBoundsTest, RejectsInvalidAndMismatchedDimensionLists) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp lhs =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 3, 4}, f32));
  mlir::MlirOp rhs =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 4, 5}, f32));

  EXPECT_THAT(ValidateAndReconcileDotDimensions(lhs, rhs, /*lhs_batching=*/{0},
                                                /*rhs_batching=*/{},
                                                /*lhs_contracting=*/{2},
                                                /*rhs_contracting=*/{1}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("batching dimension counts must match")));
  EXPECT_THAT(ValidateAndReconcileDotDimensions(lhs, rhs, /*lhs_batching=*/{0},
                                                /*rhs_batching=*/{0},
                                                /*lhs_contracting=*/{2},
                                                /*rhs_contracting=*/{1, 2}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("contracting dimension counts must match")));
  EXPECT_THAT(ValidateAndReconcileDotDimensions(lhs, rhs, /*lhs_batching=*/{-1},
                                                /*rhs_batching=*/{0},
                                                /*lhs_contracting=*/{2},
                                                /*rhs_contracting=*/{1}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("lhs batch dimension -1 out of bounds")));
  EXPECT_THAT(ValidateAndReconcileDotDimensions(lhs, rhs, /*lhs_batching=*/{0},
                                                /*rhs_batching=*/{0},
                                                /*lhs_contracting=*/{3},
                                                /*rhs_contracting=*/{1}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("lhs contracting dimension 3 out of bounds")));
  EXPECT_THAT(
      ValidateAndReconcileDotDimensions(lhs, rhs, /*lhs_batching=*/{0, 0},
                                        /*rhs_batching=*/{0, 1},
                                        /*lhs_contracting=*/{2},
                                        /*rhs_contracting=*/{2}),
      StatusIs(error::kInvalidArgument,
               HasSubstr("duplicate lhs batch dimension 0")));
  EXPECT_THAT(
      ValidateAndReconcileDotDimensions(lhs, rhs, /*lhs_batching=*/{0},
                                        /*rhs_batching=*/{0},
                                        /*lhs_contracting=*/{0},
                                        /*rhs_contracting=*/{1}),
      StatusIs(error::kInvalidArgument,
               HasSubstr("cannot be both batch/contracting or duplicated")));

  mlir::MlirOp rhs_bad_k =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 7, 5}, f32));
  EXPECT_THAT(
      ValidateAndReconcileDotDimensions(lhs, rhs_bad_k, /*lhs_batching=*/{0},
                                        /*rhs_batching=*/{0},
                                        /*lhs_contracting=*/{2},
                                        /*rhs_contracting=*/{1}),
      StatusIs(error::kInvalidArgument,
               HasSubstr("contracting dimension sizes do not match")));
}

TEST_F(DotBoundsTest, RejectsAliasedLhsAndRhs) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  const mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp operand = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, kDyn}, {4, 6}, f32));

  EXPECT_THAT(
      ValidateAndReconcileDotDimensions(operand, operand, /*lhs_batching=*/{},
                                        /*rhs_batching=*/{},
                                        /*lhs_contracting=*/{1},
                                        /*rhs_contracting=*/{0}),
      StatusIs(error::kInvalidArgument, HasSubstr("distinct")));
}

TEST_F(DotBoundsTest, EqualStaticAndEqualBoundedDimsEmitNoOps) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();

  mlir::MlirOp lhs_static =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 3, 4}, f32));
  mlir::MlirOp rhs_static =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 4, 5}, f32));
  mlir::MlirOp orig_lhs_static = lhs_static;
  mlir::MlirOp orig_rhs_static = rhs_static;
  EXPECT_THAT(ValidateAndReconcileDotDimensions(lhs_static, rhs_static, {0},
                                                {0}, {2}, {1}),
              IsOk());
  EXPECT_EQ(lhs_static.getValue(), orig_lhs_static.getValue());
  EXPECT_EQ(rhs_static.getValue(), orig_rhs_static.getValue());

  mlir::MlirOp lhs_dyn = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3, kDyn}, {8, kDyn, 4}, f32));
  mlir::MlirOp rhs_dyn = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, kDyn, 5}, {8, 4, kDyn}, f32));
  mlir::MlirOp orig_lhs_dyn = lhs_dyn;
  mlir::MlirOp orig_rhs_dyn = rhs_dyn;
  EXPECT_THAT(
      ValidateAndReconcileDotDimensions(lhs_dyn, rhs_dyn, {0}, {0}, {2}, {1}),
      IsOk());
  EXPECT_EQ(lhs_dyn.getValue(), orig_lhs_dyn.getValue());
  EXPECT_EQ(rhs_dyn.getValue(), orig_rhs_dyn.getValue());
}

TEST_F(DotBoundsTest, ReconcilesBothBatchAndContractingBoundedDims) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();
  // Both batch (?<=8 vs ?<=4) AND contracting (?<=6 vs ?<=3) need slicing.
  mlir::MlirOp lhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, kDyn, kDyn}, {8, 5, 6}, f32));
  mlir::MlirOp rhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, kDyn, 7}, {4, 3, kDyn}, f32));

  ASSERT_THAT(ValidateAndReconcileDotDimensions(lhs, rhs, {0}, {0}, {2}, {1}),
              IsOk());
  mlir::func::Return(fn, {lhs, rhs});
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  EXPECT_THAT(GetStaticShape(lhs), ElementsAre(4, 5, 3));
  EXPECT_THAT(GetStaticShape(rhs), ElementsAre(4, 3, 7));
  auto lhs_type = mlir::cast<mlir::RankedTensorType>(lhs.getType());
  auto rhs_type = mlir::cast<mlir::RankedTensorType>(rhs.getType());
  EXPECT_THAT(lhs_type.getShape(), ElementsAre(kDyn, kDyn, kDyn));
  EXPECT_THAT(rhs_type.getShape(), ElementsAre(kDyn, kDyn, 7));
}

TEST_F(DotBoundsTest, ReconcilesMixedStaticAndBoundedDynamicDims) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();

  // Static 3 vs bounded ?<=5 -> both reconciled to ?<=3.
  mlir::MlirOp lhs_s3 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 3}, f32));
  mlir::MlirOp rhs_d5 = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 4}, {5, kDyn}, f32));
  ASSERT_THAT(
      ValidateAndReconcileDotDimensions(lhs_s3, rhs_d5, {}, {}, {1}, {0}),
      IsOk());
  EXPECT_THAT(GetStaticShape(lhs_s3), ElementsAre(2, 3));
  EXPECT_THAT(GetStaticShape(rhs_d5), ElementsAre(3, 4));

  // Bounded ?<=5 vs static 3 -> both reconciled to ?<=3.
  mlir::MlirOp lhs_d5 = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {2, kDyn}, {kDyn, 5}, f32));
  mlir::MlirOp rhs_s3 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({3, 4}, f32));
  ASSERT_THAT(
      ValidateAndReconcileDotDimensions(lhs_d5, rhs_s3, {}, {}, {1}, {0}),
      IsOk());
  EXPECT_THAT(GetStaticShape(lhs_d5), ElementsAre(2, 3));
  EXPECT_THAT(GetStaticShape(rhs_s3), ElementsAre(3, 4));

  // Multi-axis batching {0, 1} with equal bound static 3 vs ?<=3.
  mlir::MlirOp lhs_b = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3, 2, 4},
                                {6, kDyn, kDyn, kDyn}, f32));
  mlir::MlirOp rhs_b = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, kDyn, 4, 5},
                                {4, 3, kDyn, kDyn}, f32));
  ASSERT_THAT(
      ValidateAndReconcileDotDimensions(lhs_b, rhs_b, {0, 1}, {0, 1}, {3}, {2}),
      IsOk());
  EXPECT_THAT(GetStaticShape(lhs_b), ElementsAre(4, 3, 2, 4));
  EXPECT_THAT(GetStaticShape(rhs_b), ElementsAre(4, 3, 4, 5));

  mlir::func::Return(fn, {lhs_s3, rhs_d5, lhs_d5, rhs_s3, lhs_b, rhs_b});
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));
}

TEST_F(DotBoundsTest, ReconcilesStaticZeroWithBoundedDynamicWithoutCrash) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();

  // Static K == 0 paired with bounded dynamic K (?<=4) slices dynamic to 0.
  mlir::MlirOp lhs_zero = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 0}, {6, kDyn}, f32));
  mlir::MlirOp rhs_dyn = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 5}, {4, kDyn}, f32));
  ASSERT_THAT(
      ValidateAndReconcileDotDimensions(lhs_zero, rhs_dyn, {}, {}, {1}, {0}),
      IsOk());

  // Symmetric: bounded dynamic lhs (?<=4) paired with static zero rhs.
  mlir::MlirOp lhs_dyn = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {2, kDyn}, {kDyn, 4}, f32));
  mlir::MlirOp rhs_zero =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({0, 5}, f32));
  ASSERT_THAT(
      ValidateAndReconcileDotDimensions(lhs_dyn, rhs_zero, {}, {}, {1}, {0}),
      IsOk());

  mlir::func::Return(fn, {lhs_zero, rhs_dyn, lhs_dyn, rhs_zero});
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  EXPECT_THAT(GetStaticShape(rhs_dyn), ElementsAre(0, 5));
  EXPECT_FALSE(
      mlir::cast<mlir::RankedTensorType>(rhs_dyn.getType()).isDynamicDim(0));
  EXPECT_THAT(GetStaticShape(lhs_dyn), ElementsAre(2, 0));
  EXPECT_FALSE(
      mlir::cast<mlir::RankedTensorType>(lhs_dyn.getType()).isDynamicDim(1));
}

TEST_F(DotBoundsTest, RejectsStaticExceedingDynamicUpperBoundOnBothSides) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp lhs_static =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 6}, f32));
  mlir::MlirOp rhs_dyn = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3}, {4, kDyn}, f32));
  EXPECT_THAT(
      ValidateAndReconcileDotDimensions(lhs_static, rhs_dyn, {}, {}, {1}, {0}),
      StatusIs(error::kInvalidArgument,
               HasSubstr("exceeds bounded dynamic upper bound")));

  mlir::MlirOp lhs_dyn = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {2, kDyn}, {kDyn, 4}, f32));
  mlir::MlirOp rhs_static =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({6, 3}, f32));
  EXPECT_THAT(
      ValidateAndReconcileDotDimensions(lhs_dyn, rhs_static, {}, {}, {1}, {0}),
      StatusIs(error::kInvalidArgument,
               HasSubstr("exceeds bounded dynamic upper bound")));

  // Bounded-dynamic axis with upper bound 0 cannot be reconciled with ?<=4.
  mlir::MlirOp lhs_d0 = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {2, kDyn}, {kDyn, 0}, f32));
  EXPECT_THAT(
      ValidateAndReconcileDotDimensions(lhs_d0, rhs_dyn, {}, {}, {1}, {0}),
      StatusIs(error::kInvalidArgument, HasSubstr("zero bound")));
}

TEST_F(DotBoundsTest, ComputeBroadcastBatchDimsEdgeCasesAndValidation) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp lhs =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({0, 2, 3}, f32));
  mlir::MlirOp rhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3, 4}, {5, kDyn, kDyn}, f32));

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::stablehlo::Dimensions batch_dims,
      ComputeBroadcastBatchDims(GetDimensions(lhs), GetDimensions(rhs)));
  ASSERT_EQ(batch_dims.size(), 1u);
  EXPECT_EQ(batch_dims[0].size, 0);
  EXPECT_FALSE(batch_dims[0].boundOp.has_value());

  // Static 0 vs static 5 must still fail.
  mlir::MlirOp rhs_static5 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({5, 3, 4}, f32));
  EXPECT_THAT(
      ComputeBroadcastBatchDims(GetDimensions(lhs), GetDimensions(rhs_static5)),
      StatusIs(error::kInvalidArgument, HasSubstr("not broadcastable")));

  // Static 1 vs bounded ?<=1 preserves the dynamic bound so runtime 0 is kept.
  mlir::MlirOp lhs_s1 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({1, 2, 3}, f32));
  mlir::MlirOp rhs_b1 = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3, 4}, {1, kDyn, kDyn}, f32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::stablehlo::Dimensions one_dims,
      ComputeBroadcastBatchDims(GetDimensions(lhs_s1), GetDimensions(rhs_b1)));
  ASSERT_EQ(one_dims.size(), 1u);
  EXPECT_EQ(one_dims[0].size, 1);
  EXPECT_TRUE(one_dims[0].boundOp.has_value());
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp bcast_s1,
                          BroadcastMatrixBatchDims(lhs_s1, one_dims));
  EXPECT_TRUE(
      mlir::cast<mlir::RankedTensorType>(bcast_s1.getType()).isDynamicDim(0));

  // Right-aligned rank mismatch: [2, 1, 2, 3] vs [4, 3, 4] -> [2, 4].
  mlir::MlirOp lhs_4d =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 1, 2, 3}, f32));
  mlir::MlirOp rhs_3d =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({4, 3, 4}, f32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::stablehlo::Dimensions aligned_dims,
      ComputeBroadcastBatchDims(GetDimensions(lhs_4d), GetDimensions(rhs_3d)));
  ASSERT_EQ(aligned_dims.size(), 2u);
  EXPECT_EQ(aligned_dims[0].size, 2);
  EXPECT_EQ(aligned_dims[1].size, 4);

  // Bounded ?<=1 broadcasting against static 0 stays static 0.
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::stablehlo::Dimensions b1_zero_dims,
      ComputeBroadcastBatchDims(GetDimensions(rhs_b1), GetDimensions(lhs)));
  ASSERT_EQ(b1_zero_dims.size(), 1u);
  EXPECT_EQ(b1_zero_dims[0].size, 0);
  EXPECT_FALSE(b1_zero_dims[0].boundOp.has_value());

  // Bounded ?<=1 broadcasting against bounded ?<=4 succeeds.
  mlir::MlirOp lhs_b1 = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 2, 3}, {1, kDyn, kDyn}, f32));
  mlir::MlirOp rhs_b4 = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3, 4}, {4, kDyn, kDyn}, f32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::stablehlo::Dimensions b1_dims,
      ComputeBroadcastBatchDims(GetDimensions(lhs_b1), GetDimensions(rhs_b4)));
  ASSERT_EQ(b1_dims.size(), 1u);
  EXPECT_EQ(b1_dims[0].size, 4);
  EXPECT_TRUE(b1_dims[0].boundOp.has_value());

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp bcast_lhs,
                          BroadcastMatrixBatchDims(lhs_b1, b1_dims));
  EXPECT_THAT(GetStaticShape(bcast_lhs), ElementsAreArray({4, 2, 3}));

  // Rejects rank < 2 and target batch rank < matrix batch rank.
  mlir::MlirOp vec =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({3}, f32));
  EXPECT_THAT(BroadcastMatrixBatchDims(vec, b1_dims),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected matrix rank >= 2")));
  EXPECT_THAT(BroadcastMatrixBatchDims(lhs_4d, b1_dims),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("smaller than matrix batch rank")));

  mlir::func::Return(fn, {bcast_s1, bcast_lhs});
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));
}

TEST_F(DotBoundsTest,
       ComputeBroadcastBatchDimsReconcilesNonUnitBoundedAndStatic) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  const mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp b5 = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 2, 3}, {5, kDyn, kDyn}, f32));
  mlir::MlirOp b3 = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3, 4}, {3, kDyn, kDyn}, f32));
  mlir::MlirOp s2 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 2, 3}, f32));

  // Mismatched non-unit bounded dims (?<=5 vs ?<=3) pick the tighter boundOp.
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::stablehlo::Dimensions b5_vs_b3,
      ComputeBroadcastBatchDims(GetDimensions(b5), GetDimensions(b3)));
  ASSERT_EQ(b5_vs_b3.size(), 1u);
  EXPECT_EQ(b5_vs_b3[0].size, 3);
  ASSERT_TRUE(b5_vs_b3[0].boundOp.has_value());
  EXPECT_EQ(*b5_vs_b3[0].boundOp, b3.getValue());
  EXPECT_EQ(b5_vs_b3[0].boundOpDim, 0);

  // Symmetric (?<=3 vs ?<=5) still picks the tighter boundOp.
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::stablehlo::Dimensions b3_vs_b5,
      ComputeBroadcastBatchDims(GetDimensions(b3), GetDimensions(b5)));
  ASSERT_EQ(b3_vs_b5.size(), 1u);
  EXPECT_EQ(b3_vs_b5[0].size, 3);
  ASSERT_TRUE(b3_vs_b5[0].boundOp.has_value());
  EXPECT_EQ(*b3_vs_b5[0].boundOp, b3.getValue());
  EXPECT_EQ(b3_vs_b5[0].boundOpDim, 0);

  // Non-unit static vs bounded (2 vs ?<=5) clamps to 2 and keeps dynamic op.
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::stablehlo::Dimensions s2_vs_b5,
      ComputeBroadcastBatchDims(GetDimensions(s2), GetDimensions(b5)));
  ASSERT_EQ(s2_vs_b5.size(), 1u);
  EXPECT_EQ(s2_vs_b5[0].size, 2);
  ASSERT_TRUE(s2_vs_b5[0].boundOp.has_value());
  EXPECT_EQ(*s2_vs_b5[0].boundOp, b5.getValue());
  EXPECT_EQ(s2_vs_b5[0].boundOpDim, 0);

  // Symmetric (?<=5 vs 2) clamps to 2 and keeps dynamic op.
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::stablehlo::Dimensions b5_vs_s2,
      ComputeBroadcastBatchDims(GetDimensions(b5), GetDimensions(s2)));
  ASSERT_EQ(b5_vs_s2.size(), 1u);
  EXPECT_EQ(b5_vs_s2[0].size, 2);
  ASSERT_TRUE(b5_vs_s2[0].boundOp.has_value());
  EXPECT_EQ(*b5_vs_s2[0].boundOp, b5.getValue());
  EXPECT_EQ(b5_vs_s2[0].boundOpDim, 0);
}

TEST_F(DotBoundsTest, BroadcastMatrixBatchDimsAnchorsBoundedOneToStaticOne) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  const mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp matrix = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 2, 3}, {1, kDyn, kDyn}, f32));
  const mlir::stablehlo::Dimensions static_one_batch = {{1}};

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp bcast,
                          BroadcastMatrixBatchDims(matrix, static_one_batch));
  mlir::func::Return(fn, {bcast});
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  const auto out_type = mlir::cast<mlir::RankedTensorType>(bcast.getType());
  EXPECT_THAT(out_type.getShape(), ElementsAre(1, 2, 3));
  EXPECT_FALSE(out_type.isDynamicDim(0));
}

TEST_F(DotBoundsTest, ApplyDimensionBoundsSkipsZeroAndClampsLargerBoundOp) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp bound_src = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 2}, {5, kDyn}, f32));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp zero_tensor,
                          MakeZeroSizedTensor(fn, f32, {0, 3}));
  // Source `bound_src` dim 0 has upper bound 5 > target dim 1 upper bound 3,
  // so `ApplyDimensionBounds` must clamp with `stablehlo.minimum(size, 3)`.
  mlir::stablehlo::Dimensions dims = {
      {0, bound_src.getValue(), 0},
      {3, bound_src.getValue(), 0},
  };
  mlir::MlirOp bounded = ApplyDimensionBounds(zero_tensor, dims);
  mlir::func::Return(fn, {bounded});
  mlir::OwningOpRef<mlir::ModuleOp> module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));
  auto out_type = mlir::cast<mlir::RankedTensorType>(bounded.getType());
  EXPECT_THAT(out_type.getShape(), ElementsAre(0, kDyn));

  int min_count = 0;
  module->walk([&min_count](mlir::stablehlo::MinOp) { ++min_count; });
  EXPECT_EQ(min_count, 1);
}

using DotBoundsDeathTest = DotBoundsTest;

TEST_F(DotBoundsDeathTest, ApplyDimensionBoundsCrashesOnRankMismatch) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  const mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp input =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 3}, f32));

  const mlir::stablehlo::Dimensions too_few = {{2}};
  EXPECT_DEATH(
      static_cast<void>(ApplyDimensionBounds(input, too_few)),
      "Expected dims to match input rank\\. This is a TorchTPU bug\\.");

  const mlir::stablehlo::Dimensions too_many = {{2}, {3}, {4}};
  EXPECT_DEATH(
      static_cast<void>(ApplyDimensionBounds(input, too_many)),
      "Expected dims to match input rank\\. This is a TorchTPU bug\\.");
}

}  // namespace
}  // namespace torch_tpu
