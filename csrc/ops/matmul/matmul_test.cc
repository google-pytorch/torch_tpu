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

// ANY_OP_IMPL_FILENAME_OK=Unit test for shared matmul helper library.

#include "csrc/ops/matmul/matmul.h"

#include <complex>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

// Force the StableHLO Reference headers to be included before the builder
// headers to prevent a namespace collision on `Tuple`.
// clang-format off
#include "mlir/IR/Value.h"
#include "stablehlo/reference/Api.h"
#include "stablehlo/reference/Configuration.h"
// clang-format on

#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/ops/matmul/dot_precision.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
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
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::Eq;
using ::testing::ExplainMatchResult;
using ::testing::HasSubstr;
using ::testing::Optional;

constexpr int64_t kDyn = mlir::ShapedType::kDynamic;
constexpr mlir::stablehlo::Precision kDefaultPrecision =
    mlir::stablehlo::Precision::DEFAULT;  // EXPLICIT_PRECISION_OK=unit test
constexpr mlir::stablehlo::Precision kHighestPrecision =
    mlir::stablehlo::Precision::HIGHEST;  // EXPLICIT_PRECISION_OK=unit test

template <typename T>
struct EvaluatedTensor {
  llvm::SmallVector<int64_t> shape;
  llvm::SmallVector<T> values;
};

template <typename T>
absl::StatusOr<EvaluatedTensor<T>> EvaluateModule(mlir::ModuleOp module) {
  if (mlir::failed(module.verify())) {
    return TT_ERROR(error::kInternal) << "mlir module verification failed";
  }
  const mlir::stablehlo::InterpreterConfiguration config;
  const llvm::SmallVector<mlir::DenseElementsAttr> empty_inputs;
  const mlir::FailureOr<llvm::SmallVector<mlir::DenseElementsAttr>>
      eval_result = mlir::stablehlo::evalModule(module, empty_inputs, config);
  if (mlir::failed(eval_result) || eval_result->size() != 1) {
    return TT_ERROR(error::kInternal) << "stablehlo interpreter failed";
  }
  const mlir::DenseElementsAttr res_attr = (*eval_result)[0];
  const llvm::ArrayRef<int64_t> shape_ref = res_attr.getType().getShape();
  EvaluatedTensor<T> out;
  out.shape.assign(shape_ref.begin(), shape_ref.end());
  const auto vals = res_attr.getValues<T>();
  out.values.assign(vals.begin(), vals.end());
  return out;
}

MATCHER_P2(MatchesTensor, expected_shape, expected_values, "") {
  return ExplainMatchResult(ElementsAreArray(expected_shape), arg.shape,
                            result_listener) &&
         ExplainMatchResult(ElementsAreArray(expected_values), arg.values,
                            result_listener);
}

template <typename T>
auto EvaluatesTo(llvm::ArrayRef<int64_t> expected_shape,
                 llvm::ArrayRef<T> expected_values) {
  return IsOkAndHolds(MatchesTensor(
      llvm::SmallVector<int64_t>(expected_shape.begin(), expected_shape.end()),
      llvm::SmallVector<T>(expected_values.begin(), expected_values.end())));
}

template <typename OpT>
int CountOps(mlir::ModuleOp module) {
  int count = 0;
  module.walk([&count](OpT) { ++count; });
  return count;
}

template <typename T>
mlir::MlirOp MakeConstTensor(mlir::MlirBuilder& builder,
                             llvm::ArrayRef<int64_t> shape,
                             mlir::Type elem_type, llvm::ArrayRef<T> values) {
  auto type = mlir::RankedTensorType::get(shape, elem_type);
  return mlir::stablehlo::Constant(builder,
                                   mlir::DenseElementsAttr::get(type, values));
}

mlir::RankedTensorType MakeBoundedTensorType(mlir::MLIRContext& ctx,
                                             llvm::ArrayRef<int64_t> shape,
                                             llvm::ArrayRef<int64_t> bounds,
                                             mlir::Type elem_type) {
  auto encoding = mlir::stablehlo::TypeExtensionsAttr::get(&ctx, bounds);
  return mlir::RankedTensorType::get(shape, elem_type, encoding);
}

class MatmulTest : public testing::Test {
 protected:
  MatmulTest() {
    mlir::DialectRegistry registry;
    mlir::stablehlo::registerAllDialects(registry);
    context_.appendDialectRegistry(registry);
    context_.loadAllAvailableDialects();
  }

  mlir::MLIRContext context_;
};

TEST_F(MatmulTest, EvaluatesAllFiveRankCombinations) {
  // 1. 1D x 1D -> 0D
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs = MakeConstTensor<float>(fn, {3}, f32, {1.f, 2.f, 3.f});
    mlir::MlirOp rhs = MakeConstTensor<float>(fn, {3}, f32, {4.f, 5.f, 6.f});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({}, {32.f}));
  }
  // 2. 2D x 2D -> 2D
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        MakeConstTensor<float>(fn, {2, 3}, f32, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
    mlir::MlirOp rhs = MakeConstTensor<float>(
        fn, {3, 2}, f32, {7.f, 8.f, 9.f, 10.f, 11.f, 12.f});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({2, 2}, {58.f, 64.f, 139.f, 154.f}));
  }
  // 3. ND x 1D -> (N-1)D (2D x 1D and 3D x 1D)
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs = MakeConstTensor<float>(
        fn, {2, 2, 2}, f32, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    mlir::MlirOp rhs = MakeConstTensor<float>(fn, {2}, f32, {10.f, 20.f});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({2, 2}, {50.f, 110.f, 170.f, 230.f}));
  }
  // 4. 1D x ND -> (N-1)D (1D x 3D)
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs = MakeConstTensor<float>(fn, {2}, f32, {2.f, 3.f});
    mlir::MlirOp rhs = MakeConstTensor<float>(
        fn, {2, 2, 2}, f32, {1.f, 2.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({2, 2}, {14.f, 19.f, 36.f, 41.f}));
  }
  // 5. ND x ND identical batch prefix -> single dot_general, zero reshapes.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs = MakeConstTensor<float>(
        fn, {2, 2, 2}, f32, {1.f, 2.f, 3.f, 4.f, 2.f, 0.f, 0.f, 2.f});
    mlir::MlirOp rhs = MakeConstTensor<float>(
        fn, {2, 2, 2}, f32, {5.f, 6.f, 7.f, 8.f, 1.f, 3.f, 5.f, 7.f});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_EQ(CountOps<mlir::stablehlo::ReshapeOp>(module.get()), 0);
    EXPECT_EQ(CountOps<mlir::stablehlo::BroadcastInDimOp>(module.get()), 0);
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>(
                    {2, 2, 2}, {19.f, 22.f, 43.f, 50.f, 2.f, 6.f, 10.f, 14.f}));
  }
}

TEST_F(MatmulTest, StaticBatchedMatmulCoalescesWithoutBroadcast) {
  // 2D x 3D: [2, 2] x [2, 2, 2] -> [2, 2, 2] with zero BroadcastInDim ops.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        MakeConstTensor<float>(fn, {2, 2}, f32, {1.f, 2.f, 3.f, 4.f});
    mlir::MlirOp rhs = MakeConstTensor<float>(
        fn, {2, 2, 2}, f32, {1.f, 0.f, 0.f, 1.f, 2.f, 0.f, 0.f, 2.f});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_EQ(CountOps<mlir::stablehlo::BroadcastInDimOp>(module.get()), 0);
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({2, 2, 2},
                                   {1.f, 2.f, 3.f, 4.f, 2.f, 4.f, 6.f, 8.f}));
  }
  // Interleaved broadcasting: [2, 1, 2, 1, 2] x [1, 2, 2, 2, 1] -> [2, 2, 2, 1,
  // 1] (zero BroadcastInDim ops).
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    // lhs: [2, 1, 2, 1, 2] = 8 elements
    mlir::MlirOp lhs = MakeConstTensor<float>(
        fn, {2, 1, 2, 1, 2}, f32, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
    // rhs: [1, 2, 2, 2, 1] = 8 elements
    mlir::MlirOp rhs = MakeConstTensor<float>(
        fn, {1, 2, 2, 2, 1}, f32, {1.f, 1.f, 2.f, 2.f, 3.f, 3.f, 4.f, 4.f});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_EQ(CountOps<mlir::stablehlo::BroadcastInDimOp>(module.get()), 0);
    // out[a, b, c, 0, 0] = lhs[a,0,c] . rhs[0,b,c]
    // a=0,b=0,c=0: (1+2)*1=3   a=0,b=0,c=1: (3+4)*2=14
    // a=0,b=1,c=0: (1+2)*3=9   a=0,b=1,c=1: (3+4)*4=28
    // a=1,b=0,c=0: (5+6)*1=11  a=1,b=0,c=1: (7+8)*2=30
    // a=1,b=1,c=0: (5+6)*3=33  a=1,b=1,c=1: (7+8)*4=60
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({2, 2, 2, 1, 1}, {3.f, 14.f, 9.f, 28.f, 11.f,
                                                     30.f, 33.f, 60.f}));
  }
}

TEST_F(MatmulTest, LeadingDimFoldingChecksTileAlignment) {
  // Tile-aligned M = 8 (8 % 8 == 0): folds [2, 8, 4] -> [16, 4] and reshapes
  // output [16, 5] -> [2, 8, 5] (2 Reshape ops).
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    std::vector<float> lhs_vals(2 * 8 * 4);
    std::iota(lhs_vals.begin(), lhs_vals.end(), 1.f);
    std::vector<float> rhs_vals(4 * 5, 1.f);
    mlir::MlirOp lhs = MakeConstTensor<float>(fn, {2, 8, 4}, f32, lhs_vals);
    mlir::MlirOp rhs = MakeConstTensor<float>(fn, {4, 5}, f32, rhs_vals);
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::ReshapeOp>(module.get()), 2);
    auto out_type = mlir::cast<mlir::RankedTensorType>(out.getType());
    EXPECT_THAT(out_type.getShape(), ElementsAre(2, 8, 5));
    std::vector<float> expected;
    expected.reserve(2 * 8 * 5);
    for (int row = 0; row < 2 * 8; ++row) {
      const float row_sum = static_cast<float>(16 * row + 10);
      expected.insert(expected.end(), 5, row_sum);
    }
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({2, 8, 5}, expected));
  }
  // Non-tile-aligned M = 7 (7 % 8 != 0, e.g. seq lens 77, 197, 729, 1500):
  // keeps un-reshaped 3D dot_general (0 Reshape ops) to avoid TPU T(8,128)
  // relayout copy.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 7, 4}, f32));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({4, 5}, f32));
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::ReshapeOp>(module.get()), 0);
  }
  // Tile-aligned M = 8 with LeadingDimFolding::kNever: keeps 0 Reshape ops.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 8, 4}, f32));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({4, 5}, f32));
    MatmulShloOptions opts;
    opts.leading_dim_folding = LeadingDimFolding::kNever;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::ReshapeOp>(module.get()), 0);
  }
  // Tile-aligned M = 8 with transpose_rhs = kTransposeLastTwo: keeps 0 Reshape
  // ops to avoid TpuConvCanonicalizer 3D conv misclassification.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 8, 4}, f32));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({5, 4}, f32));
    MatmulShloOptions opts;
    opts.transpose_rhs = MatrixTranspose::kTransposeLastTwo;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::ReshapeOp>(module.get()), 0);
  }
  // Tile-aligned ND x 1D: [2, 8, 4] x [4] -> [2, 8] folds to 2D.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 8, 4}, f32));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({4}, f32));
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::ReshapeOp>(module.get()), 2);
    EXPECT_THAT(mlir::cast<mlir::RankedTensorType>(out.getType()).getShape(),
                ElementsAre(2, 8));
  }
}

TEST_F(MatmulTest, SupportsTransposeAndComplexConjugateOptions) {
  // Fused transpose_lhs & transpose_rhs (no TransposeOp emitted for 2D x 2D).
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    // lhs^T = [[1, 3], [2, 4]], rhs^T = [[5, 6], [7, 8]]^T = [[5, 7], [6, 8]]
    mlir::MlirOp lhs =
        MakeConstTensor<float>(fn, {2, 2}, f32, {1.f, 2.f, 3.f, 4.f});
    mlir::MlirOp rhs =
        MakeConstTensor<float>(fn, {2, 2}, f32, {5.f, 6.f, 7.f, 8.f});
    MatmulShloOptions opts;
    opts.transpose_lhs = MatrixTranspose::kTransposeLastTwo;
    opts.transpose_rhs = MatrixTranspose::kTransposeLastTwo;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_EQ(CountOps<mlir::stablehlo::TransposeOp>(module.get()), 0);
    // [1*5+3*6, 1*7+3*8; 2*5+4*6, 2*7+4*8] = [23, 31; 34, 46]
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({2, 2}, {23.f, 31.f, 34.f, 46.f}));
  }
  // Hermitian inner product (vdot semantics): conj(x) . y
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type c64 = mlir::ComplexType::get(fn.getOpBuilder().getF32Type());
    using C = std::complex<float>;
    mlir::MlirOp lhs =
        MakeConstTensor<C>(fn, {2}, c64, {C(1.f, 2.f), C(3.f, -1.f)});
    mlir::MlirOp rhs =
        MakeConstTensor<C>(fn, {2}, c64, {C(2.f, 1.f), C(4.f, 2.f)});
    MatmulShloOptions opts;
    opts.conjugate_lhs = ConjugateMode::kConjugate;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    // (1-2i)(2+i) + (3+i)(4+2i) = (4-3i) + (10+10i) = 14+7i
    EXPECT_THAT(EvaluateModule<C>(module.get()),
                EvaluatesTo<C>({}, {C(14.f, 7.f)}));
  }
  // Conjugate on real/unsigned tensors is a safe no-op.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type ui64 =
        mlir::IntegerType::get(&context_, 64, mlir::IntegerType::Unsigned);
    mlir::MlirOp lhs = MakeConstTensor<uint64_t>(fn, {2}, ui64, {3, 4});
    mlir::MlirOp rhs = MakeConstTensor<uint64_t>(fn, {2}, ui64, {5, 6});
    MatmulShloOptions opts;
    opts.conjugate_lhs = ConjugateMode::kConjugate;
    opts.conjugate_rhs = ConjugateMode::kConjugate;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<uint64_t>(module.get()),
                EvaluatesTo<uint64_t>({}, {39}));
  }
}

TEST_F(MatmulTest, PreferredElementTypePreservesNativeInt8AndFp8MixedDtype) {
  // Native i8 x i8 -> i32 without pre-casting operands.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type i8 = fn.getOpBuilder().getIntegerType(8);
    mlir::MlirOp lhs =
        MakeConstTensor<int8_t>(fn, {2, 2}, i8, {100, 100, -50, 2});
    mlir::MlirOp rhs = MakeConstTensor<int8_t>(fn, {2, 2}, i8, {2, -3, 4, 5});
    MatmulShloOptions opts;
    opts.preferred_element_type = mlir::ElementType::I32;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_EQ(CountOps<mlir::stablehlo::ConvertOp>(module.get()), 0);
    EXPECT_THAT(EvaluateModule<int32_t>(module.get()),
                EvaluatesTo<int32_t>({2, 2}, {600, 200, -92, 160}));
  }
  // Mixed FP8 e4m3fn x e5m2 -> f32 with explicit preferred_element_type.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type e4m3 = mlir::Float8E4M3FNType::get(&context_);
    mlir::Type e5m2 = mlir::Float8E5M2Type::get(&context_);
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 4}, e4m3));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({4, 3}, e5m2));
    EXPECT_THAT(
        BuildMatmulShlo(lhs, rhs, kDefaultPrecision),
        StatusIs(error::kInvalidArgument, HasSubstr("preferred_element_type")));
    MatmulShloOptions opts;
    opts.preferred_element_type = mlir::ElementType::F32;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_TRUE(mlir::cast<mlir::RankedTensorType>(out.getType())
                    .getElementType()
                    .isF32());
  }
}

TEST_F(MatmulTest, HandlesComplexF64BatchedBroadcasting) {
  mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
  mlir::func::FunctionBuilder fn(mb, "main");
  mlir::Type c128 = mlir::ComplexType::get(fn.getOpBuilder().getF64Type());
  using C = std::complex<double>;
  mlir::MlirOp lhs = MakeConstTensor<C>(
      fn, {2, 1, 2}, c128, {C(1., 1.), C(2., 0.), C(0., 1.), C(1., -1.)});
  mlir::MlirOp rhs =
      MakeConstTensor<C>(fn, {1, 2, 1}, c128, {C(3., 0.), C(0., 2.)});
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                          BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
  mlir::func::Return(fn, out);
  auto module = mb.build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));
  // batch 0: (1+i)*3 + 2*(2i) = 3+7i
  // batch 1: i*3 + (1-i)*(2i) = 2+5i
  EXPECT_THAT(EvaluateModule<C>(module.get()),
              EvaluatesTo<C>({2, 1, 1}, {C(3., 7.), C(2., 5.)}));
}

TEST_F(MatmulTest, HandlesZeroSizedDimensionsAndDynamicBounds) {
  // K == 0 -> zero-filled output of requested element type (including c128).
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 0}, f32));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({0, 3}, f32));
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_THAT(mlir::cast<mlir::RankedTensorType>(out.getType()).getShape(),
                ElementsAre(2, 3));
  }
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type c128 = mlir::ComplexType::get(fn.getOpBuilder().getF64Type());
    using C = std::complex<double>;
    mlir::MlirOp lhs = MakeConstTensor<C>(fn, {2, 0}, c128, {});
    mlir::MlirOp rhs = MakeConstTensor<C>(fn, {0, 2}, c128, {});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(
        EvaluateModule<C>(module.get()),
        EvaluatesTo<C>({2, 2}, {C(0., 0.), C(0., 0.), C(0., 0.), C(0., 0.)}));
  }
  // 1D x 1D with K == 0 -> scalar 0.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs = MakeConstTensor<float>(fn, {0}, f32, {});
    mlir::MlirOp rhs = MakeConstTensor<float>(fn, {0}, f32, {});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({}, {0.f}));
  }
  // Bounded dynamic M with K == 0 -> bounded dynamic zero-filled output.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs = mlir::func::Argument(
        fn, MakeBoundedTensorType(context_, {kDyn, 0}, {4, kDyn}, f32));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({0, 5}, f32));
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    auto out_type = mlir::cast<mlir::RankedTensorType>(out.getType());
    EXPECT_THAT(out_type.getShape(), ElementsAre(kDyn, 5));
    auto encoding =
        mlir::cast<mlir::stablehlo::TypeExtensionsAttr>(out_type.getEncoding());
    EXPECT_THAT(encoding.getBounds(), ElementsAre(4, kDyn));
  }
  // Zero batch dim paired with bounded dynamic batch dim keeps axis static 0.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({0, 2, 3}, f32));
    mlir::MlirOp rhs = mlir::func::Argument(
        fn,
        MakeBoundedTensorType(context_, {kDyn, 3, 4}, {5, kDyn, kDyn}, f32));
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_THAT(mlir::cast<mlir::RankedTensorType>(out.getType()).getShape(),
                ElementsAre(0, 2, 4));
  }
  // Static contracting dim exceeding bounded-dynamic upper bound is rejected
  // even when another axis is zero-sized (Defect #8 regression check).
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({0, 5}, f32));
    mlir::MlirOp rhs = mlir::func::Argument(
        fn, MakeBoundedTensorType(context_, {kDyn, 4}, {3, kDyn}, f32));
    EXPECT_THAT(BuildMatmulShlo(lhs, rhs, kDefaultPrecision),
                StatusIs(error::kInvalidArgument,
                         HasSubstr("exceeds bounded dynamic upper bound")));
  }
}

TEST_F(MatmulTest, PropagatesBoundedDynamicBroadcastingAndDotAlgorithm) {
  mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
  mlir::func::FunctionBuilder fn(mb, "main");
  mlir::OpBuilder& ob = fn.getOpBuilder();
  mlir::Type f32 = ob.getF32Type();
  mlir::Type bf16 = ob.getBF16Type();
  const auto alg = mlir::stablehlo::DotAlgorithmAttr::get(
      &context_, /*lhsPrecisionType=*/bf16, /*rhsPrecisionType=*/bf16,
      /*accumulationType=*/f32, /*lhsComponentCount=*/1,
      /*rhsComponentCount=*/1, /*numPrimitiveOperations=*/1,
      /*allowImpreciseAccumulation=*/false);

  mlir::MlirOp lhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3, 4}, {6, kDyn, kDyn}, f32));
  mlir::MlirOp rhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 4, 5}, {8, kDyn, kDyn}, f32));
  MatmulShloOptions opts;
  opts.algorithm = alg;
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                          BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
  mlir::func::Return(fn, out);
  auto module = mb.build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  auto dot_op = out.getValue().getDefiningOp<mlir::stablehlo::DotGeneralOp>();
  ASSERT_NE(dot_op, nullptr);
  EXPECT_THAT(dot_op.getAlgorithm(), Optional(Eq(alg)));
  auto out_type = mlir::cast<mlir::RankedTensorType>(out.getType());
  EXPECT_THAT(out_type.getShape(), ElementsAre(kDyn, 3, 5));
}

TEST_F(MatmulTest, RejectsInvalidRanksShapesAndAlgorithmOptions) {
  mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
  mlir::func::FunctionBuilder fn(mb, "main");
  mlir::OpBuilder& ob = fn.getOpBuilder();
  mlir::Type f32 = ob.getF32Type();
  mlir::MlirOp scalar =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({}, f32));
  mlir::MlirOp vec =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({3}, f32));
  EXPECT_THAT(BuildMatmulShlo(scalar, vec, kDefaultPrecision),
              StatusIs(error::kInvalidArgument, HasSubstr("at least 1D")));

  mlir::MlirOp m_bad_a =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 3, 4}, f32));
  mlir::MlirOp m_bad_b =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({5, 4, 6}, f32));
  EXPECT_THAT(BuildMatmulShlo(m_bad_a, m_bad_b, kDefaultPrecision),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("batch dimensions are not broadcastable")));

  mlir::MlirOp m_zero =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({0, 3}, f32));
  mlir::MlirOp m_r =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({3, 2}, f32));
  const auto alg = mlir::stablehlo::DotAlgorithmAttr::get(
      &context_, ob.getBF16Type(), ob.getBF16Type(), f32, 1, 1, 1, false);
  MatmulShloOptions alg_opts;
  alg_opts.algorithm = alg;
  EXPECT_THAT(
      BuildMatmulShlo(m_zero, m_r, kHighestPrecision, alg_opts),
      StatusIs(error::kInvalidArgument, HasSubstr("DEFAULT precision config")));

  mlir::MlirOp i64_zero = mlir::func::Argument(
      fn, mlir::RankedTensorType::get({0, 3}, ob.getI64Type()));
  mlir::MlirOp i64_r = mlir::func::Argument(
      fn, mlir::RankedTensorType::get({3, 2}, ob.getI64Type()));
  EXPECT_THAT(BuildMatmulShlo(i64_zero, i64_r, kDefaultPrecision, alg_opts),
              StatusIs(error::kInvalidArgument, HasSubstr("64-bit integer")));

  // Static contracting dim mismatch.
  mlir::MlirOp bad_k_lhs =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 3}, f32));
  mlir::MlirOp bad_k_rhs =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({5, 4}, f32));
  EXPECT_THAT(BuildMatmulShlo(bad_k_lhs, bad_k_rhs, kDefaultPrecision),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("contracting dimensions do not match")));

  // Static rhs contracting dim exceeding bounded-dynamic lhs upper bound.
  mlir::MlirOp dyn_k_lhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {2, kDyn}, {kDyn, 3}, f32));
  EXPECT_THAT(BuildMatmulShlo(dyn_k_lhs, bad_k_rhs, kDefaultPrecision),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("exceeds bounded dynamic upper bound")));

  // Mixing i64 with complex<f32>.
  mlir::MlirOp c64_rhs = mlir::func::Argument(
      fn, mlir::RankedTensorType::get({3, 2}, mlir::ComplexType::get(f32)));
  MatmulShloOptions c64_opts;
  c64_opts.preferred_element_type = mlir::ElementType::COMPLEXF32;
  EXPECT_THAT(BuildMatmulShlo(i64_zero, c64_rhs, kDefaultPrecision, c64_opts),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("cannot mix 64-bit integer and complex")));

  // Null DotAlgorithmAttr rejected even on zero-element inputs.
  MatmulShloOptions null_alg_opts;
  null_alg_opts.algorithm = mlir::stablehlo::DotAlgorithmAttr{};
  EXPECT_THAT(BuildMatmulShlo(m_zero, m_r, kDefaultPrecision, null_alg_opts),
              StatusIs(error::kInvalidArgument, HasSubstr("non-null")));
}

TEST_F(MatmulTest, ClampsZeroElementBroadcastBoundsAndSkipsDeadConjugation) {
  // Static batch 3 vs bounded-dynamic ?<=5 with K == 0 must clamp the runtime
  // dimension size against 3 via stablehlo.minimum.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({3, 2, 0}, f32));
    mlir::MlirOp rhs = mlir::func::Argument(
        fn,
        MakeBoundedTensorType(context_, {kDyn, 0, 4}, {5, kDyn, kDyn}, f32));
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::MinOp>(module.get()), 1);
    auto out_type = mlir::cast<mlir::RankedTensorType>(out.getType());
    EXPECT_THAT(out_type.getShape(), ElementsAre(kDyn, 2, 4));
    auto encoding =
        mlir::cast<mlir::stablehlo::TypeExtensionsAttr>(out_type.getEncoding());
    EXPECT_THAT(encoding.getBounds(), ElementsAre(3, kDyn, kDyn));
  }
  // Complex conjugation emits no Real/Imag/Neg ops on zero-element fast path.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type c64 = mlir::ComplexType::get(fn.getOpBuilder().getF32Type());
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 0}, c64));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({0, 3}, c64));
    MatmulShloOptions opts;
    opts.conjugate_lhs = ConjugateMode::kConjugate;
    opts.conjugate_rhs = ConjugateMode::kConjugate;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::RealOp>(module.get()), 0);
    EXPECT_EQ(CountOps<mlir::stablehlo::ImagOp>(module.get()), 0);
    EXPECT_EQ(CountOps<mlir::stablehlo::NegOp>(module.get()), 0);
  }
}

TEST_F(MatmulTest, CoalescesTrivialAndTransposedBatchedAndIgnores1dTranspose) {
  // ND x 1D ignores transpose_rhs and still folds when M % 8 == 0.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 8, 4}, f32));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({4}, f32));
    MatmulShloOptions opts;
    opts.transpose_rhs = MatrixTranspose::kTransposeLastTwo;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::ReshapeOp>(module.get()), 2);
  }
  // Coalesced 2D x 3D with transpose_lhs and transpose_rhs both enabled.
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    // lhs^T = [[1, 3], [2, 4]]
    mlir::MlirOp lhs =
        MakeConstTensor<float>(fn, {2, 2}, f32, {1.f, 2.f, 3.f, 4.f});
    // rhs batch 0 = [[1, 0], [0, 1]] (T=id), batch 1 = [[1, 2], [3, 4]]^T
    mlir::MlirOp rhs = MakeConstTensor<float>(
        fn, {2, 2, 2}, f32, {1.f, 0.f, 0.f, 1.f, 1.f, 2.f, 3.f, 4.f});
    MatmulShloOptions opts;
    opts.transpose_lhs = MatrixTranspose::kTransposeLastTwo;
    opts.transpose_rhs = MatrixTranspose::kTransposeLastTwo;
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision, opts));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_EQ(CountOps<mlir::stablehlo::BroadcastInDimOp>(module.get()), 0);
    // batch 0: [[1,3],[2,4]]
    // batch 1: [[1,3],[2,4]] @ [[1,3],[2,4]] = [[7,15],[10,22]]
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>(
                    {2, 2, 2}, {1.f, 3.f, 2.f, 4.f, 7.f, 15.f, 10.f, 22.f}));
  }
  // All-trivial batch prefix [1, 1, 2, 2] x [1, 2, 2] and kTrivial flanked by
  // kShared: [2, 1, 2, 1, 1] x [2, 1, 2, 1, 1].
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs =
        MakeConstTensor<float>(fn, {1, 1, 2, 2}, f32, {1.f, 2.f, 3.f, 4.f});
    mlir::MlirOp rhs =
        MakeConstTensor<float>(fn, {1, 2, 2}, f32, {2.f, 0.f, 0.f, 2.f});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({1, 1, 2, 2}, {2.f, 4.f, 6.f, 8.f}));
  }
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs = MakeConstTensor<float>(fn, {1, 2, 1, 2, 1, 1}, f32,
                                              {1.f, 2.f, 3.f, 4.f});
    mlir::MlirOp rhs = MakeConstTensor<float>(fn, {2, 1, 2, 1, 1}, f32,
                                              {10.f, 20.f, 30.f, 40.f});
    TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                            BuildMatmulShlo(lhs, rhs, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_EQ(CountOps<mlir::stablehlo::BroadcastInDimOp>(module.get()), 0);
    EXPECT_THAT(
        EvaluateModule<float>(module.get()),
        EvaluatesTo<float>({1, 2, 1, 2, 1, 1}, {10.f, 40.f, 90.f, 160.f}));
  }
}

}  // namespace
}  // namespace torch_tpu
