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

// ANY_OP_IMPL_FILENAME_OK=Unit test for shared dot_general helper library.

#include "csrc/ops/matmul/dot_general.h"

#include <complex>
#include <cstdint>
#include <memory>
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
#include "mlir/IR/Attributes.h"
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

mlir::RankedTensorType MakeBoundedTensorType(mlir::MLIRContext& ctx,
                                             llvm::ArrayRef<int64_t> shape,
                                             llvm::ArrayRef<int64_t> bounds,
                                             mlir::Type elem_type) {
  auto encoding = mlir::stablehlo::TypeExtensionsAttr::get(&ctx, bounds);
  return mlir::RankedTensorType::get(shape, elem_type, encoding);
}

template <typename T>
mlir::MlirOp MakeConstTensor(mlir::MlirBuilder& builder,
                             llvm::ArrayRef<int64_t> shape,
                             mlir::Type elem_type, llvm::ArrayRef<T> values) {
  auto type = mlir::RankedTensorType::get(shape, elem_type);
  return mlir::stablehlo::Constant(builder,
                                   mlir::DenseElementsAttr::get(type, values));
}

class DotGeneralTest : public testing::Test {
 protected:
  DotGeneralTest() {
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

TEST_F(DotGeneralTest, IsComplexF64IdentifiesOnlyComplexF64) {
  mlir::OpBuilder b(&context_);
  EXPECT_TRUE(IsComplexF64(mlir::ComplexType::get(b.getF64Type())));
  EXPECT_FALSE(IsComplexF64(mlir::ComplexType::get(b.getF32Type())));
  EXPECT_FALSE(IsComplexF64(b.getF64Type()));
  EXPECT_FALSE(IsComplexF64(b.getF32Type()));
  EXPECT_FALSE(IsComplexF64(b.getI64Type()));
}

TEST_F(DotGeneralTest, ResolvePreferredDotElementTypeHandlesComplexAndReal) {
  mlir::OpBuilder b(&context_);
  const mlir::Type f32 = b.getF32Type();
  const mlir::Type f64 = b.getF64Type();
  const mlir::Type c64 = mlir::ComplexType::get(f32);
  const mlir::Type c128 = mlir::ComplexType::get(f64);

  EXPECT_EQ(ResolvePreferredDotElementType(f32, f32, std::nullopt),
            std::nullopt);
  EXPECT_THAT(ResolvePreferredDotElementType(f32, f32, mlir::ElementType::F32),
              Optional(mlir::ElementType::F32));
  EXPECT_THAT(ResolvePreferredDotElementType(c64, c64, mlir::ElementType::F32),
              Optional(mlir::ElementType::COMPLEXF32));
  EXPECT_THAT(
      ResolvePreferredDotElementType(c128, c128, mlir::ElementType::F64),
      Optional(mlir::ElementType::COMPLEXF64));
  // Either operand being complex triggers float -> complex resolution.
  EXPECT_THAT(ResolvePreferredDotElementType(f32, c64, mlir::ElementType::F32),
              Optional(mlir::ElementType::COMPLEXF32));
  EXPECT_THAT(ResolvePreferredDotElementType(c128, f64, mlir::ElementType::F32),
              Optional(mlir::ElementType::COMPLEXF32));
  EXPECT_THAT(
      ResolvePreferredDotElementType(c64, c64, mlir::ElementType::COMPLEXF64),
      Optional(mlir::ElementType::COMPLEXF64));
  EXPECT_THAT(ResolvePreferredDotElementType(c64, c64, mlir::ElementType::I32),
              Optional(mlir::ElementType::I32));
}

TEST_F(DotGeneralTest, EvaluatesStaticDotMmAndBmm) {
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs = MakeConstTensor<float>(fn, {3}, f32, {1.f, 2.f, 3.f});
    mlir::MlirOp rhs = MakeConstTensor<float>(fn, {3}, f32, {4.f, 5.f, 6.f});
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        BuildTypedDotGeneral(lhs, rhs, {}, {}, {0}, {0}, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({}, {32.f}));
  }
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f32 = fn.getOpBuilder().getF32Type();
    mlir::MlirOp lhs = MakeConstTensor<float>(
        fn, {2, 2, 2}, f32, {1.f, 2.f, 3.f, 4.f, 2.f, 0.f, 0.f, 2.f});
    mlir::MlirOp rhs = MakeConstTensor<float>(
        fn, {2, 2, 2}, f32, {5.f, 6.f, 7.f, 8.f, 1.f, 3.f, 5.f, 7.f});
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        BuildTypedDotGeneral(lhs, rhs, {0}, {0}, {2}, {1}, kDefaultPrecision));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>(
                    {2, 2, 2}, {19.f, 22.f, 43.f, 50.f, 2.f, 6.f, 10.f, 14.f}));
  }
}

TEST_F(DotGeneralTest, PreservesAsymmetricPrecisionConfig) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp lhs =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 4}, f32));
  mlir::MlirOp rhs =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({4, 3}, f32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out,
      BuildTypedDotGeneral(
          lhs, rhs, {}, {}, {1}, {0},
          MatmulPrecisionPair{kHighestPrecision, kDefaultPrecision}));
  mlir::func::Return(fn, out);
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  auto dot_op = out.getValue().getDefiningOp<mlir::stablehlo::DotGeneralOp>();
  ASSERT_NE(dot_op, nullptr);
  ASSERT_TRUE(dot_op.getPrecisionConfig().has_value());
  const mlir::ArrayAttr prec_cfg = *dot_op.getPrecisionConfig();
  std::vector<mlir::stablehlo::Precision> precisions;
  for (mlir::Attribute attr : prec_cfg) {
    precisions.push_back(
        mlir::cast<mlir::stablehlo::PrecisionAttr>(attr).getValue());
  }
  EXPECT_THAT(precisions, ElementsAre(kHighestPrecision, kDefaultPrecision));
}

TEST_F(DotGeneralTest, Int8DotAccumulatesInInt32WithoutOperandConvert) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type i8 = fn.getOpBuilder().getIntegerType(8);
  mlir::MlirOp lhs =
      MakeConstTensor<int8_t>(fn, {2, 3}, i8, {1, -2, 3, 100, 100, 100});
  mlir::MlirOp rhs =
      MakeConstTensor<int8_t>(fn, {3, 2}, i8, {4, 5, -6, 7, 8, -9});
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out,
      BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision,
                           mlir::ElementType::I32));
  mlir::func::Return(fn, out);
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  // Must NOT pre-cast i8 operands to i32 (preserves native INT8 MXU lowering).
  EXPECT_EQ(CountOps<mlir::stablehlo::ConvertOp>(module.get()), 0);
  EXPECT_EQ(CountOps<mlir::stablehlo::DotGeneralOp>(module.get()), 1);
  auto out_type = mlir::cast<mlir::RankedTensorType>(out.getType());
  EXPECT_TRUE(out_type.getElementType().isSignlessInteger(32));
  EXPECT_THAT(EvaluateModule<int32_t>(module.get()),
              EvaluatesTo<int32_t>({2, 2}, {40, -36, 600, 300}));
}

TEST_F(DotGeneralTest, Int64EmulationUsesF64HighestAndPreserves53BitExactness) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type i64 = fn.getOpBuilder().getI64Type();
  // (1 << 24) + 1 exceeds float32 24-bit mantissa precision; squared is
  // ~2.81e14 < 2^53 so IEEE-754 f64 HIGHEST computes it exactly.
  constexpr int64_t kBig = (int64_t{1} << 24) + 1;
  mlir::MlirOp lhs = MakeConstTensor<int64_t>(fn, {1, 2}, i64, {kBig, 3});
  mlir::MlirOp rhs = MakeConstTensor<int64_t>(fn, {2, 1}, i64, {kBig, 5});
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out,
      BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision));
  mlir::func::Return(fn, out);
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  auto out_type = mlir::cast<mlir::RankedTensorType>(out.getType());
  EXPECT_TRUE(out_type.getElementType().isSignlessInteger(64));

  int num_dots = 0;
  module->walk([&num_dots](mlir::stablehlo::DotGeneralOp dot_op) {
    ++num_dots;
    EXPECT_TRUE(mlir::cast<mlir::RankedTensorType>(dot_op.getLhs().getType())
                    .getElementType()
                    .isF64());
    ASSERT_TRUE(dot_op.getPrecisionConfig().has_value());
    const mlir::ArrayAttr prec_cfg = *dot_op.getPrecisionConfig();
    for (mlir::Attribute attr : prec_cfg) {
      EXPECT_EQ(mlir::cast<mlir::stablehlo::PrecisionAttr>(attr).getValue(),
                kHighestPrecision);
    }
  });
  EXPECT_EQ(num_dots, 1);

  EXPECT_THAT(EvaluateModule<int64_t>(module.get()),
              EvaluatesTo<int64_t>({1, 1}, {kBig * kBig + 15}));
}

TEST_F(DotGeneralTest, Uint64EmulationPreservesUnsignedOutputType) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type ui64 =
      mlir::IntegerType::get(&context_, 64, mlir::IntegerType::Unsigned);
  constexpr uint64_t kVal = (uint64_t{1} << 25) + 7;
  mlir::MlirOp lhs = MakeConstTensor<uint64_t>(fn, {1, 2}, ui64, {kVal, 4});
  mlir::MlirOp rhs = MakeConstTensor<uint64_t>(fn, {2, 1}, ui64, {3, 5});
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out,
      BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision));
  mlir::func::Return(fn, out);
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  auto out_type = mlir::cast<mlir::RankedTensorType>(out.getType());
  EXPECT_TRUE(out_type.getElementType().isUnsignedInteger(64));
  EXPECT_THAT(EvaluateModule<uint64_t>(module.get()),
              EvaluatesTo<uint64_t>({1, 1}, {kVal * 3 + 20}));
}

TEST_F(DotGeneralTest, Int64PreferredElementTypeConvertsOutput) {
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type i64 = fn.getOpBuilder().getI64Type();
    mlir::MlirOp lhs = MakeConstTensor<int64_t>(fn, {1, 2}, i64, {2, 3});
    mlir::MlirOp rhs = MakeConstTensor<int64_t>(fn, {2, 1}, i64, {4, 5});
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision,
                             mlir::ElementType::F32));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<float>(module.get()),
                EvaluatesTo<float>({1, 1}, {23.f}));
  }
  {
    // Preferred F64 should skip emitting a redundant f64 -> f64 output convert.
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type i64 = fn.getOpBuilder().getI64Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 3}, i64));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({3, 4}, i64));
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision,
                             mlir::ElementType::F64));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::ConvertOp>(module.get()), 2);
    EXPECT_TRUE(mlir::cast<mlir::RankedTensorType>(out.getType())
                    .getElementType()
                    .isF64());
  }
  {
    // Mixed i64 x f64 with preferred F64 emits only 1 convert (lhs i64 -> f64).
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type i64 = fn.getOpBuilder().getI64Type();
    mlir::Type f64 = fn.getOpBuilder().getF64Type();
    mlir::MlirOp lhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 3}, i64));
    mlir::MlirOp rhs =
        mlir::func::Argument(fn, mlir::RankedTensorType::get({3, 4}, f64));
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision,
                             mlir::ElementType::F64));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    ASSERT_TRUE(mlir::succeeded(module->verify()));
    EXPECT_EQ(CountOps<mlir::stablehlo::ConvertOp>(module.get()), 1);
  }
}

TEST_F(DotGeneralTest, MixedDtypeGuardRequiresExplicitPreferredElementType) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::OpBuilder& ob = fn.getOpBuilder();
  mlir::Type f8_e4m3 = mlir::Float8E4M3FNType::get(&context_);
  mlir::Type f8_e5m2 = mlir::Float8E5M2Type::get(&context_);
  mlir::MlirOp lhs_fp8 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 4}, f8_e4m3));
  mlir::MlirOp rhs_fp8 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({4, 3}, f8_e5m2));

  EXPECT_THAT(
      BuildTypedDotGeneral(lhs_fp8, rhs_fp8, {}, {}, {1}, {0},
                           kDefaultPrecision),
      StatusIs(error::kInvalidArgument, HasSubstr("preferred_element_type")));

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out_fp8,
      BuildTypedDotGeneral(lhs_fp8, rhs_fp8, {}, {}, {1}, {0},
                           kDefaultPrecision, mlir::ElementType::F32));
  EXPECT_TRUE(mlir::cast<mlir::RankedTensorType>(out_fp8.getType())
                  .getElementType()
                  .isF32());

  // Mixing i64 and complex<f32> is rejected cleanly.
  mlir::MlirOp lhs_i64 = mlir::func::Argument(
      fn, mlir::RankedTensorType::get({2, 4}, ob.getI64Type()));
  mlir::MlirOp rhs_c64 = mlir::func::Argument(
      fn, mlir::RankedTensorType::get({4, 3},
                                      mlir::ComplexType::get(ob.getF32Type())));
  EXPECT_THAT(
      BuildTypedDotGeneral(lhs_i64, rhs_c64, {}, {}, {1}, {0},
                           kDefaultPrecision, mlir::ElementType::COMPLEXF32),
      StatusIs(error::kInvalidArgument,
               HasSubstr("cannot mix 64-bit integer and complex")));

  mlir::func::Return(fn, out_fp8);
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));
}

TEST_F(DotGeneralTest, ComplexF64DecomposesIntoFourRealDotsAndEvaluates) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type c128 = mlir::ComplexType::get(fn.getOpBuilder().getF64Type());
  using C = std::complex<double>;
  mlir::MlirOp lhs =
      MakeConstTensor<C>(fn, {1, 2}, c128, {C(1.0, 2.0), C(3.0, -4.0)});
  mlir::MlirOp rhs =
      MakeConstTensor<C>(fn, {2, 1}, c128, {C(5.0, -1.0), C(2.0, 6.0)});
  // (1+2i)(5-i) + (3-4i)(2+6i) = (7+9i) + (30+10i) = 37+19i
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out,
      BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision));
  mlir::func::Return(fn, out);
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  EXPECT_EQ(CountOps<mlir::stablehlo::DotGeneralOp>(module.get()), 4);
  EXPECT_THAT(EvaluateModule<C>(module.get()),
              EvaluatesTo<C>({1, 1}, {C(37.0, 19.0)}));
}

TEST_F(DotGeneralTest, ComplexF64ReconcilesBoundedDimsOnceNotFourTimes) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type c128 = mlir::ComplexType::get(fn.getOpBuilder().getF64Type());
  mlir::MlirOp lhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {2, kDyn}, {kDyn, 6}, c128));
  mlir::MlirOp rhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3}, {8, kDyn}, c128));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out,
      BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision));
  mlir::func::Return(fn, out);
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  // Exactly 4 real f64 dot_general ops, and only ONE minimum op (from a single
  // ValidateAndReconcileDotDimensions pass, not repeated 4x).
  EXPECT_EQ(CountOps<mlir::stablehlo::DotGeneralOp>(module.get()), 4);
  EXPECT_EQ(CountOps<mlir::stablehlo::MinOp>(module.get()), 1);
  EXPECT_EQ(CountOps<mlir::stablehlo::SliceOp>(module.get()), 1);
}

TEST_F(DotGeneralTest, ComplexF64PreferredElementTypeAndMixedRealOperand) {
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type c128 = mlir::ComplexType::get(fn.getOpBuilder().getF64Type());
    using C128 = std::complex<double>;
    using C64 = std::complex<float>;
    mlir::MlirOp lhs = MakeConstTensor<C128>(fn, {1, 1}, c128, {C128(2., 3.)});
    mlir::MlirOp rhs = MakeConstTensor<C128>(fn, {1, 1}, c128, {C128(4., -1.)});
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision,
                             mlir::ElementType::F32));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    // (2+3i)(4-i) = 11+10i, downcast to complex<f32>.
    EXPECT_THAT(EvaluateModule<C64>(module.get()),
                EvaluatesTo<C64>({1, 1}, {C64(11.f, 10.f)}));
  }
  {
    mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
    mlir::func::FunctionBuilder fn(mb, "main");
    mlir::Type f64 = fn.getOpBuilder().getF64Type();
    mlir::Type c128 = mlir::ComplexType::get(f64);
    using C128 = std::complex<double>;
    mlir::MlirOp lhs =
        MakeConstTensor<C128>(fn, {1, 2}, c128, {C128(1., 2.), C128(3., 4.)});
    mlir::MlirOp rhs = MakeConstTensor<double>(fn, {2, 1}, f64, {5., 6.});
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision,
                             mlir::ElementType::F64));
    mlir::func::Return(fn, out);
    auto module = mb.build();
    EXPECT_THAT(EvaluateModule<C128>(module.get()),
                EvaluatesTo<C128>({1, 1}, {C128(23., 34.)}));
  }
}

TEST_F(DotGeneralTest, BoundedDynamicRank0ScalarOutputVerifiesCleanly) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::Type c128 = mlir::ComplexType::get(fn.getOpBuilder().getF64Type());

  // 1D x 1D -> scalar tensor<f32>
  mlir::MlirOp lhs_1d = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn}, {8}, f32));
  mlir::MlirOp rhs_1d = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn}, {8}, f32));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp scalar_1d,
                          BuildTypedDotGeneral(lhs_1d, rhs_1d, {}, {}, {0}, {0},
                                               kDefaultPrecision));
  auto scalar_1d_type = mlir::cast<mlir::RankedTensorType>(scalar_1d.getType());
  EXPECT_EQ(scalar_1d_type.getRank(), 0);
  EXPECT_EQ(scalar_1d_type.getEncoding(), nullptr);

  // 2D x 2D full contraction -> scalar tensor<f32>
  mlir::MlirOp lhs_2d = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, kDyn}, {4, 8}, f32));
  mlir::MlirOp rhs_2d = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, kDyn}, {4, 8}, f32));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp scalar_2d,
                          BuildTypedDotGeneral(lhs_2d, rhs_2d, {}, {}, {0, 1},
                                               {0, 1}, kDefaultPrecision));
  auto scalar_2d_type = mlir::cast<mlir::RankedTensorType>(scalar_2d.getType());
  EXPECT_EQ(scalar_2d_type.getRank(), 0);
  EXPECT_EQ(scalar_2d_type.getEncoding(), nullptr);

  // complex<f64> 1D x 1D -> scalar tensor<complex<f64>>
  mlir::MlirOp lhs_c = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn}, {6}, c128));
  mlir::MlirOp rhs_c = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn}, {6}, c128));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp scalar_c,
      BuildTypedDotGeneral(lhs_c, rhs_c, {}, {}, {0}, {0}, kDefaultPrecision));
  auto scalar_c_type = mlir::cast<mlir::RankedTensorType>(scalar_c.getType());
  EXPECT_EQ(scalar_c_type.getRank(), 0);
  EXPECT_EQ(scalar_c_type.getEncoding(), nullptr);

  mlir::func::Return(fn, {scalar_1d, scalar_2d, scalar_c});
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));
}

TEST_F(DotGeneralTest, AttachesAndValidatesDotAlgorithmAttr) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::OpBuilder& ob = fn.getOpBuilder();
  const mlir::Type f32 = ob.getF32Type();
  const mlir::Type bf16 = ob.getBF16Type();
  const mlir::Type f64 = ob.getF64Type();
  const mlir::Type c128 = mlir::ComplexType::get(f64);
  const mlir::Type i64 = ob.getI64Type();

  const auto bf16_alg = mlir::stablehlo::DotAlgorithmAttr::get(
      &context_, /*lhsPrecisionType=*/bf16, /*rhsPrecisionType=*/bf16,
      /*accumulationType=*/f32, /*lhsComponentCount=*/1,
      /*rhsComponentCount=*/1, /*numPrimitiveOperations=*/1,
      /*allowImpreciseAccumulation=*/false);
  const auto f64_alg = mlir::stablehlo::DotAlgorithmAttr::get(
      &context_, /*lhsPrecisionType=*/f64, /*rhsPrecisionType=*/f64,
      /*accumulationType=*/f64, /*lhsComponentCount=*/1,
      /*rhsComponentCount=*/1, /*numPrimitiveOperations=*/1,
      /*allowImpreciseAccumulation=*/false);

  mlir::MlirOp lhs_f32 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 4}, f32));
  mlir::MlirOp rhs_f32 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({4, 3}, f32));

  // Null DotAlgorithmAttr is rejected.
  EXPECT_THAT(BuildTypedDotGeneral(lhs_f32, rhs_f32, {}, {}, {1}, {0},
                                   kDefaultPrecision, std::nullopt,
                                   mlir::stablehlo::DotAlgorithmAttr{}),
              StatusIs(error::kInvalidArgument, HasSubstr("non-null")));

  // Non-DEFAULT precision config with algorithm violates StableHLO
  // dot_general_c21 and is rejected.
  EXPECT_THAT(
      BuildTypedDotGeneral(lhs_f32, rhs_f32, {}, {}, {1}, {0},
                           kHighestPrecision, std::nullopt, bf16_alg),
      StatusIs(error::kInvalidArgument, HasSubstr("DEFAULT precision config")));

  // Emulated 64-bit integer path rejects DotAlgorithmAttr.
  mlir::MlirOp lhs_i64 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 4}, i64));
  mlir::MlirOp rhs_i64 =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({4, 3}, i64));
  EXPECT_THAT(BuildTypedDotGeneral(lhs_i64, rhs_i64, {}, {}, {1}, {0},
                                   kDefaultPrecision, std::nullopt, f64_alg),
              StatusIs(error::kInvalidArgument, HasSubstr("64-bit integer")));

  // Valid algorithm on f32 tensor verifies cleanly.
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out_f32,
      BuildTypedDotGeneral(lhs_f32, rhs_f32, {}, {}, {1}, {0},
                           kDefaultPrecision, std::nullopt, bf16_alg));
  auto dot_f32 =
      out_f32.getValue().getDefiningOp<mlir::stablehlo::DotGeneralOp>();
  ASSERT_NE(dot_f32, nullptr);
  EXPECT_THAT(dot_f32.getAlgorithm(), Optional(Eq(bf16_alg)));

  // Valid f64 algorithm propagates to all 4 decomposed real dot_generals.
  mlir::MlirOp lhs_c =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 4}, c128));
  mlir::MlirOp rhs_c =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({4, 3}, c128));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out_c,
      BuildTypedDotGeneral(lhs_c, rhs_c, {}, {}, {1}, {0}, kDefaultPrecision,
                           std::nullopt, f64_alg));

  mlir::func::Return(fn, {out_f32, out_c});
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));

  int f64_alg_count = 0;
  module->walk([&f64_alg, &f64_alg_count](mlir::stablehlo::DotGeneralOp op) {
    if (op.getAlgorithm() == f64_alg) {
      ++f64_alg_count;
    }
  });
  EXPECT_EQ(f64_alg_count, 4);
}

TEST_F(DotGeneralTest, PropagatesDimensionValidationErrors) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type f32 = fn.getOpBuilder().getF32Type();
  mlir::MlirOp lhs =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({2, 3}, f32));
  mlir::MlirOp rhs =
      mlir::func::Argument(fn, mlir::RankedTensorType::get({5, 4}, f32));
  EXPECT_THAT(
      BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision),
      StatusIs(error::kInvalidArgument,
               HasSubstr("contracting dimension sizes do not match")));
}

TEST_F(DotGeneralTest, MixedComplexF64AndInt64EvaluatesAndConverts) {
  mlir::ModuleBuilder mb(context_, mlir::UnknownLoc::get(&context_));
  mlir::func::FunctionBuilder fn(mb, "main");
  mlir::OpBuilder& ob = fn.getOpBuilder();
  mlir::Type c128 = mlir::ComplexType::get(ob.getF64Type());
  using C128 = std::complex<double>;
  mlir::MlirOp lhs =
      MakeConstTensor<C128>(fn, {1, 2}, c128, {C128(1., 2.), C128(3., -1.)});
  mlir::MlirOp rhs =
      MakeConstTensor<int64_t>(fn, {2, 1}, ob.getI64Type(), {2, 4});
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp out,
      BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0}, kDefaultPrecision,
                           mlir::ElementType::COMPLEXF64));
  mlir::func::Return(fn, out);
  auto module = mb.build();
  // (1+2i)*2 + (3-i)*4 = (2+4i) + (12-4i) = 14+0i
  EXPECT_THAT(EvaluateModule<C128>(module.get()),
              EvaluatesTo<C128>({1, 1}, {C128(14., 0.)}));
}

TEST_F(DotGeneralTest, BoundedDynamicInt64ScalarOutputVerifiesCleanly) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::Type i64 = fn.getOpBuilder().getI64Type();
  mlir::MlirOp lhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn}, {6}, i64));
  mlir::MlirOp rhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn}, {6}, i64));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp scalar,
      BuildTypedDotGeneral(lhs, rhs, {}, {}, {0}, {0}, kDefaultPrecision));
  auto scalar_type = mlir::cast<mlir::RankedTensorType>(scalar.getType());
  EXPECT_EQ(scalar_type.getRank(), 0);
  EXPECT_EQ(scalar_type.getEncoding(), nullptr);
  EXPECT_TRUE(scalar_type.getElementType().isSignlessInteger(64));
  mlir::func::Return(fn, scalar);
  auto module = module_builder_->build();
  ASSERT_TRUE(mlir::succeeded(module->verify()));
}

TEST_F(DotGeneralTest, RejectedInt64AlgorithmEmitsNoOrphanedReconciliationIr) {
  mlir::func::FunctionBuilder fn(*module_builder_, "main");
  mlir::OpBuilder& ob = fn.getOpBuilder();
  mlir::Type i64 = ob.getI64Type();
  mlir::Type f64 = ob.getF64Type();
  const auto f64_alg = mlir::stablehlo::DotAlgorithmAttr::get(
      &context_, f64, f64, f64, 1, 1, 1, false);
  // Mismatched bounded dims would emit slice/min ops if validation ran after
  // dimension reconciliation.
  mlir::MlirOp lhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {2, kDyn}, {kDyn, 6}, i64));
  mlir::MlirOp rhs = mlir::func::Argument(
      fn, MakeBoundedTensorType(context_, {kDyn, 3}, {8, kDyn}, i64));
  EXPECT_THAT(BuildTypedDotGeneral(lhs, rhs, {}, {}, {1}, {0},
                                   kDefaultPrecision, std::nullopt, f64_alg),
              StatusIs(error::kInvalidArgument, HasSubstr("64-bit integer")));
  mlir::func::Return(fn, lhs);
  auto module = module_builder_->build();
  EXPECT_EQ(CountOps<mlir::stablehlo::MinOp>(module.get()), 0);
  EXPECT_EQ(CountOps<mlir::stablehlo::SliceOp>(module.get()), 0);
  EXPECT_EQ(CountOps<mlir::stablehlo::SetDimensionSizeOp>(module.get()), 0);
}

}  // namespace
}  // namespace torch_tpu
