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
#include "csrc/ops/linalg/lu/linalg_lu_kernels.h"

#include <cstdint>
#include <string>

#include "absl/status/status_matchers.h"
#include "absl/types/span.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"

namespace torch_tpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;

class TestModuleBuilder {
 public:
  TestModuleBuilder()
      : context_(), module_builder_(context_, mlir::unknownLoc(context_)) {
    mlir::DialectRegistry registry;
    mlir::stablehlo::registerAllDialects(registry);
    context_.appendDialectRegistry(registry);
    context_.loadAllAvailableDialects();
  }

  mlir::ModuleBuilder& get() { return module_builder_; }

 private:
  mlir::MLIRContext context_;
  mlir::ModuleBuilder module_builder_;
};

// Returns an f32 function argument of `shape` with `bound_dims` made bounded
// dynamic by `set_dimension_size` with runtime size arguments.
mlir::MlirOp MakeBoundedArg(mlir::func::FunctionBuilder& fb,
                            const Dimensions& shape,
                            absl::Span<const int64_t> bound_dims) {
  mlir::OpBuilder& op_builder = fb.getOpBuilder();
  mlir::MlirOp op = mlir::func::Argument(
      fb, mlir::RankedTensorType::get(shape, op_builder.getF32Type()));
  for (const int64_t dim : bound_dims) {
    mlir::MlirOp size = mlir::func::Argument(
        fb, mlir::RankedTensorType::get({}, op_builder.getI32Type()));
    op = mlir::stablehlo::SetDimensionSize(op, size, dim);
  }
  return op;
}

struct TargetDirectionCase {
  std::string name;
  LuPivotTarget target;
  LuPivotDirection direction;
  int64_t bounded_matrix_dim;
  int64_t static_matrix_dim;
  int64_t expected_offset_dim;
  int64_t expected_collapsed_dim;
  Dimensions expected_slice_sizes;
};

class ApplyLuPivotsTargetDirectionTest
    : public testing::TestWithParam<TargetDirectionCase> {};

TEST_P(ApplyLuPivotsTargetDirectionTest, PreservesBoundsAndLowersMode) {
  const TargetDirectionCase& test_case = GetParam();
  TestModuleBuilder test_builder;
  mlir::ModuleBuilder& mb = test_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const Dimensions input_shape = test_case.target == LuPivotTarget::kRows
                                     ? Dimensions{6, 8, 5}
                                     : Dimensions{6, 5, 8};
  mlir::MlirOp input =
      MakeBoundedArg(fb, input_shape, {0, test_case.bounded_matrix_dim});
  mlir::MlirOp pivots_f32 = MakeBoundedArg(fb, {6, 8}, {0, 1});
  mlir::MlirOp pivots =
      mlir::stablehlo::ConvertElementType(pivots_f32, mlir::ElementType::I32);

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp result,
      ApplyLuPivots(input, pivots,
                    LuPivotOptions{.target = test_case.target,
                                   .direction = test_case.direction}));
  mlir::func::Return(fb, result);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::stablehlo::Dimensions dims = GetDimensions(result);
  ASSERT_EQ(dims.size(), 3);
  EXPECT_EQ(dims[0].size, 6);
  EXPECT_TRUE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[test_case.bounded_matrix_dim].size, 8);
  EXPECT_TRUE(dims[test_case.bounded_matrix_dim].boundOp.has_value());
  EXPECT_EQ(dims[test_case.static_matrix_dim].size, 5);
  EXPECT_FALSE(dims[test_case.static_matrix_dim].boundOp.has_value());

  int num_gathers = 0;
  module->walk([&](mlir::stablehlo::GatherOp gather) {
    ++num_gathers;
    const mlir::stablehlo::GatherDimensionNumbersAttr dnums =
        gather.getDimensionNumbers();
    EXPECT_THAT(dnums.getOffsetDims(),
                ElementsAre(test_case.expected_offset_dim));
    EXPECT_THAT(dnums.getCollapsedSliceDims(),
                ElementsAre(test_case.expected_collapsed_dim));
    EXPECT_THAT(dnums.getStartIndexMap(),
                ElementsAre(test_case.expected_collapsed_dim));
    EXPECT_EQ(gather.getSliceSizes(),
              llvm::ArrayRef<int64_t>(test_case.expected_slice_sizes));
  });
  EXPECT_EQ(num_gathers, 1);

  int num_while_subtracts = 0;
  module->walk([&](mlir::stablehlo::WhileOp while_op) {
    while_op.getBody().walk(
        [&](mlir::stablehlo::SubtractOp) { ++num_while_subtracts; });
  });
  EXPECT_EQ(num_while_subtracts,
            test_case.direction == LuPivotDirection::kForward ? 1 : 0);
}

INSTANTIATE_TEST_SUITE_P(
    AllModes, ApplyLuPivotsTargetDirectionTest,
    testing::Values(
        TargetDirectionCase{
            .name = "RowsInverse",
            .target = LuPivotTarget::kRows,
            .direction = LuPivotDirection::kInverse,
            .bounded_matrix_dim = 1,
            .static_matrix_dim = 2,
            .expected_offset_dim = 2,
            .expected_collapsed_dim = 1,
            .expected_slice_sizes = {1, 1, 5},
        },
        TargetDirectionCase{
            .name = "RowsForward",
            .target = LuPivotTarget::kRows,
            .direction = LuPivotDirection::kForward,
            .bounded_matrix_dim = 1,
            .static_matrix_dim = 2,
            .expected_offset_dim = 2,
            .expected_collapsed_dim = 1,
            .expected_slice_sizes = {1, 1, 5},
        },
        TargetDirectionCase{
            .name = "ColumnsInverse",
            .target = LuPivotTarget::kColumns,
            .direction = LuPivotDirection::kInverse,
            .bounded_matrix_dim = 2,
            .static_matrix_dim = 1,
            .expected_offset_dim = 1,
            .expected_collapsed_dim = 2,
            .expected_slice_sizes = {1, 5, 1},
        },
        TargetDirectionCase{
            .name = "ColumnsForward",
            .target = LuPivotTarget::kColumns,
            .direction = LuPivotDirection::kForward,
            .bounded_matrix_dim = 2,
            .static_matrix_dim = 1,
            .expected_offset_dim = 1,
            .expected_collapsed_dim = 2,
            .expected_slice_sizes = {1, 5, 1},
        }),
    [](const testing::TestParamInfo<TargetDirectionCase>& info) {
      return info.param.name;
    });

TEST(ApplyLuPivotsTest, SupportsUnbatched2DInput) {
  TestModuleBuilder test_builder;
  mlir::ModuleBuilder& mb = test_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {8, 5}, {0});
  mlir::MlirOp pivots_f32 = MakeBoundedArg(fb, {8}, {0});
  mlir::MlirOp pivots =
      mlir::stablehlo::ConvertElementType(pivots_f32, mlir::ElementType::I32);

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp result,
      ApplyLuPivots(input, pivots,
                    LuPivotOptions{.target = LuPivotTarget::kRows,
                                   .direction = LuPivotDirection::kInverse}));
  mlir::func::Return(fb, result);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::stablehlo::Dimensions dims = GetDimensions(result);
  ASSERT_EQ(dims.size(), 2);
  EXPECT_EQ(dims[0].size, 8);
  EXPECT_TRUE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[1].size, 5);
  EXPECT_FALSE(dims[1].boundOp.has_value());
}

TEST(ApplyLuPivotsTest, SupportsMultiBatch4DInput) {
  TestModuleBuilder test_builder;
  mlir::ModuleBuilder& mb = test_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {2, 3, 8, 5}, {0, 1, 2});
  mlir::MlirOp pivots_f32 = MakeBoundedArg(fb, {2, 3, 8}, {0, 1, 2});
  mlir::MlirOp pivots =
      mlir::stablehlo::ConvertElementType(pivots_f32, mlir::ElementType::I32);

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp result,
      ApplyLuPivots(input, pivots,
                    LuPivotOptions{.target = LuPivotTarget::kRows,
                                   .direction = LuPivotDirection::kForward}));
  mlir::func::Return(fb, result);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::stablehlo::Dimensions dims = GetDimensions(result);
  ASSERT_EQ(dims.size(), 4);
  EXPECT_EQ(dims[0].size, 2);
  EXPECT_TRUE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[1].size, 3);
  EXPECT_TRUE(dims[1].boundOp.has_value());
  EXPECT_EQ(dims[2].size, 8);
  EXPECT_TRUE(dims[2].boundOp.has_value());
  EXPECT_EQ(dims[3].size, 5);
  EXPECT_FALSE(dims[3].boundOp.has_value());
}

TEST(ApplyLuPivotsTest, SupportsPivotsUpperBoundExceedingStaticPivotedDim) {
  TestModuleBuilder test_builder;
  mlir::ModuleBuilder& mb = test_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {4, 5}, {});
  mlir::MlirOp pivots_f32 = MakeBoundedArg(fb, {8}, {0});
  mlir::MlirOp pivots =
      mlir::stablehlo::ConvertElementType(pivots_f32, mlir::ElementType::I32);

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp result,
      ApplyLuPivots(input, pivots,
                    LuPivotOptions{.target = LuPivotTarget::kRows,
                                   .direction = LuPivotDirection::kForward}));
  mlir::func::Return(fb, result);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::stablehlo::Dimensions dims = GetDimensions(result);
  ASSERT_EQ(dims.size(), 2);
  EXPECT_EQ(dims[0].size, 4);
  EXPECT_FALSE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[1].size, 5);
  EXPECT_FALSE(dims[1].boundOp.has_value());

  // Three Selects in the swap body (`masked_at_pk`, `after_pk`, `next_perm`),
  // plus one bounds-check Select when `num_pivots > size`.
  int num_while_selects = 0;
  module->walk([&](mlir::stablehlo::WhileOp while_op) {
    while_op.getBody().walk(
        [&](mlir::stablehlo::SelectOp) { ++num_while_selects; });
  });
  EXPECT_EQ(num_while_selects, 4);
}

struct ZeroSizeCase {
  std::string name;
  Dimensions input_shape;
  Dimensions input_bound_dims;
  Dimensions pivots_shape;
  Dimensions pivots_bound_dims;
};

class ApplyLuPivotsZeroSizeTest : public testing::TestWithParam<ZeroSizeCase> {
};

TEST_P(ApplyLuPivotsZeroSizeTest, ReturnsInputWithoutWhileLoop) {
  const ZeroSizeCase& test_case = GetParam();
  TestModuleBuilder test_builder;
  mlir::ModuleBuilder& mb = test_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input =
      MakeBoundedArg(fb, test_case.input_shape, test_case.input_bound_dims);
  mlir::MlirOp pivots_f32 =
      MakeBoundedArg(fb, test_case.pivots_shape, test_case.pivots_bound_dims);
  mlir::MlirOp pivots =
      mlir::stablehlo::ConvertElementType(pivots_f32, mlir::ElementType::I32);

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp result,
                          ApplyLuPivots(input, pivots, LuPivotOptions{}));
  mlir::func::Return(fb, result);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_TRUE(result.getValue() == input.getValue());
  int num_whiles = 0;
  module->walk([&](mlir::stablehlo::WhileOp) { ++num_whiles; });
  EXPECT_EQ(num_whiles, 0);
}

INSTANTIATE_TEST_SUITE_P(ZeroDimPaths, ApplyLuPivotsZeroSizeTest,
                         testing::Values(
                             ZeroSizeCase{
                                 .name = "RowsZero",
                                 .input_shape = {6, 0, 5},
                                 .input_bound_dims = {0},
                                 .pivots_shape = {6, 2},
                                 .pivots_bound_dims = {0},
                             },
                             ZeroSizeCase{
                                 .name = "ColsZero",
                                 .input_shape = {6, 4, 0},
                                 .input_bound_dims = {0, 1},
                                 .pivots_shape = {6, 4},
                                 .pivots_bound_dims = {0, 1},
                             },
                             ZeroSizeCase{
                                 .name = "BatchZero",
                                 .input_shape = {0, 4, 5},
                                 .input_bound_dims = {},
                                 .pivots_shape = {0, 4},
                                 .pivots_bound_dims = {},
                             },
                             ZeroSizeCase{
                                 .name = "PivotsZero",
                                 .input_shape = {6, 4, 5},
                                 .input_bound_dims = {0, 1},
                                 .pivots_shape = {6, 0},
                                 .pivots_bound_dims = {0},
                             }),
                         [](const testing::TestParamInfo<ZeroSizeCase>& info) {
                           return info.param.name;
                         });

TEST(ApplyLuPivotsTest, RejectsMismatchedBatchUpperBounds) {
  TestModuleBuilder test_builder;
  mlir::ModuleBuilder& mb = test_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {8, 4, 4}, {0});
  mlir::MlirOp pivots_f32 = MakeBoundedArg(fb, {6, 4}, {0});
  mlir::MlirOp pivots =
      mlir::stablehlo::ConvertElementType(pivots_f32, mlir::ElementType::I32);

  EXPECT_THAT(
      ApplyLuPivots(input, pivots, LuPivotOptions{}),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected input and pivots to have matching batch "
                         "upper bounds at dimension 0, got 8 and 6")));
}

}  // namespace
}  // namespace torch_tpu
