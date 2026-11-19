/*
 * Copyright 2025 Google LLC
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

#include "csrc/ops/op_builder_utils.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/ones.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_replace.h"
#include "absl/types/span.h"
#include "c10/core/DefaultDtype.h"
#include "c10/util/Exception.h"
#include "c10/util/StringUtil.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/eager_mode.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/DLTI/DLTI.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

using absl_testing::IsOk;
using absl_testing::StatusIs;
using ::testing::AllOf;
using testing::ElementsAre;
using testing::HasSubstr;
using ::testing::Not;
using ::testing::StartsWith;
using ::testing::UnorderedElementsAre;

class OpBuilderUtilsBuilder {
 public:
  OpBuilderUtilsBuilder()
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

mlir::ElementType GetDefaultMlirDType() {
  auto default_dtype =
      ConvertTo<mlir::ElementType>(c10::get_default_dtype_as_scalartype());
  if (!default_dtype.ok()) {
    return mlir::ElementType::F32;
  }
  return *default_dtype;
}

// Returns an `element_type` function argument of `shape` with `bound_dims` made
// bounded dynamic by set_dimension_size with runtime size arguments.
mlir::MlirOp MakeBoundedArg(
    mlir::func::FunctionBuilder& fb, const Dimensions& shape,
    absl::Span<const int64_t> bound_dims,
    const mlir::ElementType element_type = mlir::ElementType::F32) {
  mlir::OpBuilder& op_builder = fb.getOpBuilder();
  mlir::MlirOp op = mlir::func::Argument(
      fb, mlir::RankedTensorType::get(
              shape, mlir::getElementType(fb.getContext(), element_type)));
  for (int64_t dim : bound_dims) {
    mlir::MlirOp size = mlir::func::Argument(
        fb, mlir::RankedTensorType::get({}, op_builder.getI32Type()));
    op = mlir::stablehlo::SetDimensionSize(op, size, dim);
  }
  return op;
}

// TODO(b/433265252): add tests for broadcasting on MlirOps.

TEST(OpBuilderUtils, ConvertIfIntegers_TwoOperands_Int) {
  // Default dtype is captured at dispatch time.
  auto default_dtype = at::ScalarType::Float;
  TT_ASSERT_OK_AND_ASSIGN(auto default_mlir_type,
                          ConvertTo<mlir::ElementType>(default_dtype));

  // Then we convert to it at compile time.
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::MlirOp op1 = MakeScalarConstant(builder, 1, mlir::ElementType::I32);
  mlir::MlirOp op2 = MakeScalarConstant(builder, 1, mlir::ElementType::I32);

  TT_ASSERT_OK_AND_ASSIGN(ConvertedOps ops,
                          ConvertIfIntegers(op1, op2, default_mlir_type));

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::Type mlir_type,
      GetMlirType(builder.getContext(), GetDefaultMlirDType()));
  mlir::RankedTensorType default_type =
      mlir::RankedTensorType::get({}, mlir_type);
  EXPECT_EQ(ops.op1.getType(), default_type);
  EXPECT_EQ(ops.op2.getType(), default_type);
}

TEST(OpBuilderUtils, ConvertIfIntegers_TwoOperands_Float) {
  // Default dtype is captured at dispatch time.
  auto default_dtype = at::ScalarType::Float;
  TT_ASSERT_OK_AND_ASSIGN(auto default_mlir_type,
                          ConvertTo<mlir::ElementType>(default_dtype));

  // Then we convert to it at compile time.
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::RankedTensorType type =
      mlir::RankedTensorType::get({}, op_builder.getF64Type());
  mlir::MlirOp op1 = MakeScalarConstant(builder, 1, mlir::ElementType::F64);
  mlir::MlirOp op2 = MakeScalarConstant(builder, 1, mlir::ElementType::F64);

  TT_ASSERT_OK_AND_ASSIGN(ConvertedOps ops,
                          ConvertIfIntegers(op1, op2, default_mlir_type));
  EXPECT_EQ(ops.op1.getType(), type);
  EXPECT_EQ(ops.op2.getType(), type);
}

TEST(OpBuilderUtils, ConvertIfIntegers_TwoOperands_Int_Float) {
  // Default dtype is captured at dispatch time.
  auto default_dtype = at::ScalarType::Float;
  TT_ASSERT_OK_AND_ASSIGN(auto default_mlir_type,
                          ConvertTo<mlir::ElementType>(default_dtype));

  // Then we convert to it at compile time.
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::RankedTensorType int_type =
      mlir::RankedTensorType::get({}, op_builder.getI32Type());
  mlir::RankedTensorType float_type =
      mlir::RankedTensorType::get({}, op_builder.getF32Type());
  mlir::MlirOp op1 = MakeScalarConstant(builder, 1, int_type.getElementType());
  mlir::MlirOp op2 =
      MakeScalarConstant(builder, 1, float_type.getElementType());

  TT_ASSERT_OK_AND_ASSIGN(ConvertedOps ops,
                          ConvertIfIntegers(op1, op2, default_mlir_type));
  EXPECT_EQ(ops.op1.getType(), float_type);
  EXPECT_EQ(ops.op2.getType(), float_type);
}

TEST(OpBuilderUtils, ConvertIfIntegers_TwoOperands_Float_Int) {
  // Default dtype is captured at dispatch time.
  auto default_dtype = at::ScalarType::Float;
  TT_ASSERT_OK_AND_ASSIGN(auto default_mlir_type,
                          ConvertTo<mlir::ElementType>(default_dtype));

  // Then we convert to it at compile time.
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::RankedTensorType int_type =
      mlir::RankedTensorType::get({}, op_builder.getI32Type());
  mlir::RankedTensorType float_type =
      mlir::RankedTensorType::get({}, op_builder.getF32Type());
  mlir::MlirOp op1 =
      MakeScalarConstant(builder, 1, float_type.getElementType());
  mlir::MlirOp op2 = MakeScalarConstant(builder, 1, int_type.getElementType());

  TT_ASSERT_OK_AND_ASSIGN(ConvertedOps ops,
                          ConvertIfIntegers(op1, op2, default_mlir_type));
  EXPECT_EQ(ops.op1.getType(), float_type);
  EXPECT_EQ(ops.op2.getType(), float_type);
}

TEST(OpBuilderUtils, ConvertIfIntegers_TwoIntegerOperands) {
  // Default dtype is captured at dispatch time.
  auto default_dtype = at::ScalarType::Float;
  TT_ASSERT_OK_AND_ASSIGN(auto default_mlir_type,
                          ConvertTo<mlir::ElementType>(default_dtype));

  // Then we convert to it at compile time.
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::RankedTensorType int_type =
      mlir::RankedTensorType::get({}, op_builder.getI32Type());
  mlir::RankedTensorType float_type =
      mlir::RankedTensorType::get({}, op_builder.getF32Type());
  mlir::MlirOp op1 = MakeScalarConstant(builder, 1, int_type.getElementType());
  mlir::MlirOp op2 = MakeScalarConstant(builder, 1, int_type.getElementType());

  TT_ASSERT_OK_AND_ASSIGN(ConvertedOps ops,
                          ConvertIfIntegers(op1, op2, default_mlir_type));
  EXPECT_EQ(ops.op1.getType(), float_type);
  EXPECT_EQ(ops.op2.getType(), float_type);
}

TEST(OpBuilderUtils, ConvertIfInteger_OneOperand_Int) {
  // Default dtype is captured at dispatch time.
  auto default_dtype = at::ScalarType::Float;
  TT_ASSERT_OK_AND_ASSIGN(auto default_mlir_type,
                          ConvertTo<mlir::ElementType>(default_dtype));

  // Then we convert to it at compile time.
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::RankedTensorType type =
      mlir::RankedTensorType::get({}, op_builder.getI32Type());
  mlir::MlirOp op = MakeScalarConstant(builder, 1, type.getElementType());

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp converted_op,
                          ConvertIfInteger(op, default_mlir_type));

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::Type mlir_type,
      GetMlirType(builder.getContext(), GetDefaultMlirDType()));
  mlir::RankedTensorType default_type =
      mlir::RankedTensorType::get({}, mlir_type);
  EXPECT_EQ(converted_op.getType(), default_type);
}

TEST(OpBuilderUtils, ConvertIfInteger_OneOperand_Float) {
  // Default dtype is captured at dispatch time.
  auto default_dtype = at::ScalarType::Float;
  TT_ASSERT_OK_AND_ASSIGN(auto default_mlir_type,
                          ConvertTo<mlir::ElementType>(default_dtype));

  // Then we convert to it at compile time.
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::RankedTensorType type =
      mlir::RankedTensorType::get({}, op_builder.getF64Type());
  mlir::MlirOp op = MakeScalarConstant(builder, 1, type.getElementType());

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp converted_op,
                          ConvertIfInteger(op, default_mlir_type));
  EXPECT_EQ(converted_op.getType(), type);
}

TEST(OpBuilderUtils, GetMinFiniteValueAttr_Float32) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  auto result_attr = GetMinFiniteValueAttr(op_builder.getF32Type(), op_builder);
  std::string result_str;
  llvm::raw_string_ostream sstream(result_str);
  result_attr.print(sstream);
  EXPECT_EQ(result_str, "-3.40282347E+38 : f32");
}

TEST(OpBuilderUtils, GetMinFiniteValueAttr_Int32) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  auto result_attr = GetMinFiniteValueAttr(op_builder.getI32Type(), op_builder);
  std::string result_str;
  llvm::raw_string_ostream sstream(result_str);
  result_attr.print(sstream);
  EXPECT_EQ(result_str, "-2147483648 : i32");
}

TEST(OpBuilderUtils, GetMinFiniteValueAttr_Bool) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  auto result_attr = GetMinFiniteValueAttr(op_builder.getI1Type(), op_builder);
  std::string result_str;
  llvm::raw_string_ostream sstream(result_str);
  result_attr.print(sstream);
  EXPECT_EQ(result_str, "false");
}

TEST(OpBuilderUtils, GetMinFiniteValueAttr_UnsupportedType) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  auto result_attr =
      GetMinFiniteValueAttr(op_builder.getNoneType(), op_builder);
  EXPECT_EQ(result_attr, nullptr);
}

TEST(OpBuilderUtils, GetMaxFiniteValueAttr_Float32) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  auto result_attr = GetMaxFiniteValueAttr(op_builder.getF32Type(), op_builder);
  std::string result_str;
  llvm::raw_string_ostream sstream(result_str);
  result_attr.print(sstream);
  EXPECT_EQ(result_str, "3.40282347E+38 : f32");
}

TEST(OpBuilderUtils, GetMaxFiniteValueAttr_Int32) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  auto result_attr = GetMaxFiniteValueAttr(op_builder.getI32Type(), op_builder);
  std::string result_str;
  llvm::raw_string_ostream sstream(result_str);
  result_attr.print(sstream);
  EXPECT_EQ(result_str, "2147483647 : i32");
}

TEST(OpBuilderUtils, GetMaxFiniteValueAttr_Bool) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  auto result_attr = GetMaxFiniteValueAttr(op_builder.getI1Type(), op_builder);
  std::string result_str;
  llvm::raw_string_ostream sstream(result_str);
  result_attr.print(sstream);
  EXPECT_EQ(result_str, "true");
}

TEST(OpBuilderUtils, GetMaxFiniteValueAttr_UnsupportedType) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  auto result_attr =
      GetMaxFiniteValueAttr(op_builder.getNoneType(), op_builder);
  EXPECT_EQ(result_attr, nullptr);
}

enum class ReductionKind { kMax, kMin };

mlir::Attribute GetReductionIdentityAttr(ReductionKind kind, mlir::Type type,
                                         mlir::OpBuilder& builder) {
  return kind == ReductionKind::kMax
             ? GetMaxReductionIdentityAttr(type, builder)
             : GetMinReductionIdentityAttr(type, builder);
}

mlir::Type F32Type(mlir::OpBuilder& b) { return b.getF32Type(); }
// f8E4M3FN has no infinities, unlike f8E5M2.
mlir::Type F8E4M3FNType(mlir::OpBuilder& b) {
  return b.getType<mlir::Float8E4M3FNType>();
}
mlir::Type F8E5M2Type(mlir::OpBuilder& b) {
  return b.getType<mlir::Float8E5M2Type>();
}
mlir::Type I32Type(mlir::OpBuilder& b) { return b.getI32Type(); }
mlir::Type I1Type(mlir::OpBuilder& b) { return b.getI1Type(); }
mlir::Type NoneType(mlir::OpBuilder& b) { return b.getNoneType(); }

struct FloatReductionIdentityParams {
  std::string test_name;
  ReductionKind kind;
  mlir::Type (*make_type)(mlir::OpBuilder&);
  // Otherwise the identity is the largest finite magnitude.
  bool has_infinity;
};

class FloatReductionIdentityAttrTest
    : public testing::TestWithParam<FloatReductionIdentityParams> {};

TEST_P(FloatReductionIdentityAttrTest, ReturnsInfinityOrLargestFinite) {
  const FloatReductionIdentityParams& params = GetParam();
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::OpBuilder& op_builder = op_builder_utils_builder.get().getOpBuilder();
  auto result_attr = mlir::dyn_cast<mlir::FloatAttr>(GetReductionIdentityAttr(
      params.kind, params.make_type(op_builder), op_builder));
  ASSERT_TRUE(result_attr);
  const llvm::APFloat value = result_attr.getValue();
  EXPECT_EQ(value.isInfinity(), params.has_infinity);
  EXPECT_EQ(value.isLargest(), !params.has_infinity);
  // A max reduction starts at the lowest value, a min at the highest.
  EXPECT_EQ(value.isNegative(), params.kind == ReductionKind::kMax);
}

INSTANTIATE_TEST_SUITE_P(
    FloatReductionIdentityAttrTests, FloatReductionIdentityAttrTest,
    testing::ValuesIn<FloatReductionIdentityParams>({
        {"MaxFloat32", ReductionKind::kMax, F32Type, true},
        {"MaxFloat8E4M3FN", ReductionKind::kMax, F8E4M3FNType, false},
        {"MaxFloat8E5M2", ReductionKind::kMax, F8E5M2Type, true},
        {"MinFloat32", ReductionKind::kMin, F32Type, true},
        {"MinFloat8E4M3FN", ReductionKind::kMin, F8E4M3FNType, false},
        {"MinFloat8E5M2", ReductionKind::kMin, F8E5M2Type, true},
    }),
    [](const testing::TestParamInfo<FloatReductionIdentityAttrTest::ParamType>&
           info) { return info.param.test_name; });

struct OtherReductionIdentityParams {
  std::string test_name;
  ReductionKind kind;
  mlir::Type (*make_type)(mlir::OpBuilder&);
  // The printed identity, or empty if the type is not supported.
  std::string expected;
};

class OtherReductionIdentityAttrTest
    : public testing::TestWithParam<OtherReductionIdentityParams> {};

TEST_P(OtherReductionIdentityAttrTest, ReturnsLimitOrNull) {
  const OtherReductionIdentityParams& params = GetParam();
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::OpBuilder& op_builder = op_builder_utils_builder.get().getOpBuilder();
  const mlir::Attribute result_attr = GetReductionIdentityAttr(
      params.kind, params.make_type(op_builder), op_builder);
  if (params.expected.empty()) {
    EXPECT_EQ(result_attr, nullptr);
    return;
  }
  ASSERT_TRUE(result_attr);
  std::string result_str;
  llvm::raw_string_ostream sstream(result_str);
  result_attr.print(sstream);
  EXPECT_EQ(result_str, params.expected);
}

INSTANTIATE_TEST_SUITE_P(
    OtherReductionIdentityAttrTests, OtherReductionIdentityAttrTest,
    testing::ValuesIn<OtherReductionIdentityParams>({
        {"MaxInt32", ReductionKind::kMax, I32Type, "-2147483648 : i32"},
        {"MaxBool", ReductionKind::kMax, I1Type, "false"},
        {"MaxUnsupported", ReductionKind::kMax, NoneType, ""},
        {"MinInt32", ReductionKind::kMin, I32Type, "2147483647 : i32"},
        {"MinBool", ReductionKind::kMin, I1Type, "true"},
        {"MinUnsupported", ReductionKind::kMin, NoneType, ""},
    }),
    [](const testing::TestParamInfo<OtherReductionIdentityAttrTest::ParamType>&
           info) { return info.param.test_name; });

TEST(OpBuilderUtils, InferSize_Broadcastable_Check) {
  Dimensions dims1_broadcastable = {2, 1};
  Dimensions dims2_broadcastible = {1, 3};
  TT_ASSERT_OK_AND_ASSIGN(auto broadcastable_size,
                          InferSize(dims1_broadcastable, dims2_broadcastible));
  EXPECT_THAT(broadcastable_size, ElementsAre(2, 3));

  Dimensions dims1_non_broadcastable = {2};
  Dimensions dims2_non_broadcastable = {3};
  auto result = InferSize(dims1_non_broadcastable, dims2_non_broadcastable);
  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), error::kInvalidArgument);
  EXPECT_THAT(result.status().message(),
              HasSubstr(internal::ErrorSentinel::kPyTorch.Marker()));
  EXPECT_THAT(result.status().message(),
              testing::HasSubstr("must match the size of tensor"));
}

TEST(InferSize, WorksWithTwoTensors) {
  at::Tensor tensor1 = at::ones({2, 1});
  at::Tensor tensor2 = at::ones({1, 3});
  TT_ASSERT_OK_AND_ASSIGN(auto result, InferSize(tensor1, tensor2));
  EXPECT_THAT(result, ElementsAre(2, 3));
}

TEST(InferSize, WorksWithMoreThanTwoTensors) {
  at::Tensor tensor1 = at::ones({4, 2, 1});
  at::Tensor tensor2 = at::ones({1, 3});
  at::Tensor tensor3 = at::ones({1, 2, 1});
  TT_ASSERT_OK_AND_ASSIGN(auto result, InferSize(tensor1, tensor2, tensor3));
  EXPECT_THAT(result, ElementsAre(4, 2, 3));
}

TEST(InferSize, WorksWithDimsAndTensors) {
  at::Tensor tensor1 = at::ones({4, 2, 1});
  Dimensions dims2 = {1, 3};
  at::Tensor tensor3 = at::ones({1, 2, 1});
  TT_ASSERT_OK_AND_ASSIGN(auto result, InferSize(tensor1, dims2, tensor3));
  EXPECT_THAT(result, ElementsAre(4, 2, 3));
}

TEST(BroadcastIfNeeded, Scalar) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp op = MakeConstant(builder, 1.0f, op_builder.getF32Type(), {});
  Dimensions target_shape = {2, 3};
  TT_ASSERT_OK_AND_ASSIGN(auto result, BroadcastIfNeeded(op, target_shape));
  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  ASSERT_TRUE(result_type);
  EXPECT_THAT(result_type.getShape(), ElementsAre(2, 3));
}

TEST(BroadcastIfNeeded, SameShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp op =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {2, 3});
  Dimensions target_shape = {2, 3};
  TT_ASSERT_OK_AND_ASSIGN(auto result, BroadcastIfNeeded(op, target_shape));
  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  ASSERT_TRUE(result_type);
  EXPECT_THAT(result_type.getShape(), ElementsAre(2, 3));
}

TEST(BroadcastIfNeeded, BroadcastDim) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp op = MakeConstant(builder, 1.0f, op_builder.getF32Type(), {3});
  Dimensions target_shape = {2, 3};
  TT_ASSERT_OK_AND_ASSIGN(auto result, BroadcastIfNeeded(op, target_shape));
  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  ASSERT_TRUE(result_type);
  EXPECT_THAT(result_type.getShape(), ElementsAre(2, 3));
}

TEST(BroadcastIfNeeded, Broadcast1x3to2x3) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp op =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {1, 3});
  Dimensions target_shape = {2, 3};
  TT_ASSERT_OK_AND_ASSIGN(auto result, BroadcastIfNeeded(op, target_shape));
  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  ASSERT_TRUE(result_type);
  EXPECT_THAT(result_type.getShape(), ElementsAre(2, 3));
}

TEST(BroadcastIfNeeded, StablehloDims) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp op = MakeConstant(builder, 5, op_builder.getI32Type(), {1, 3});
  mlir::stablehlo::Dimensions target_shape = {{2}, {3}};
  TT_ASSERT_OK_AND_ASSIGN(auto result, BroadcastIfNeeded(op, target_shape));
  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  ASSERT_TRUE(result_type);
  EXPECT_THAT(result_type.getShape(), ElementsAre(2, 3));
}

TEST(BroadcastIfNeeded, StablehloDimsWithBoundOp) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp op = MakeConstant(builder, 5, op_builder.getI32Type(), {3});
  mlir::MlirOp bound_op =
      MakeConstant(builder, 5, op_builder.getI32Type(), {1});
  mlir::stablehlo::Dimensions target_shape = {{10, bound_op.getValue(), 0},
                                              {3}};
  TT_ASSERT_OK_AND_ASSIGN(auto result, BroadcastIfNeeded(op, target_shape));
  auto dims = GetDimensions(result);
  EXPECT_EQ(dims.size(), 2);
  EXPECT_EQ(dims[0].size, 10);  // check padded size
  EXPECT_EQ(dims[1].size, 3);   // check static size

  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  ASSERT_TRUE(result_type);
  EXPECT_TRUE(result_type.isDynamicDim(0));
  EXPECT_FALSE(result_type.isDynamicDim(1));
  EXPECT_EQ(result_type.getDimSize(1), 3);
}

// Expects that `status` is raised to Python as a `c10::Error`. In internal
// builds, raising it also checks that its message follows the TorchTPU error
// message guidelines (go/tt-error-guide), and aborts if it doesn't.
void ExpectRaisedAsC10Error(const absl::Status& status) {
  const TtError error(status,
                      c10::SourceLocation{__func__, __FILE__, __LINE__});
  EXPECT_THROW(TranslateToC10ErrorAndThrow(error), c10::Error);
}

TEST(BroadcastIfNeeded, Failure) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp op = MakeConstant(builder, 5, op_builder.getI32Type(), {2});
  mlir::stablehlo::Dimensions target_shape = {{3}};
  auto result = BroadcastIfNeeded(op, target_shape);
  EXPECT_THAT(result.status(),
              StatusIs(error::kInvalidArgument,
                       HasSubstr(absl::StrCat(
                           "failed to broadcast tensor",
                           internal::ErrorSentinel::kXla.Marker()))));
  ExpectRaisedAsC10Error(result.status());
}

TEST(BroadcastIfNeeded, ExplicitBroadcastDims) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp op =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {2, 3});
  mlir::MlirOp target =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {2, 5, 3});
  TT_ASSERT_OK_AND_ASSIGN(auto result, BroadcastIfNeeded(op, target, {0, 2}));
  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  ASSERT_TRUE(result_type);
  EXPECT_THAT(result_type.getShape(), ElementsAre(2, 5, 3));
}

TEST(BroadcastIfNeeded, ExplicitBroadcastDimsBothDynamic) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  mlir::MlirOp bound_op = MakeConstant(builder, 5, op_builder.getI32Type(), {});

  mlir::MlirOp base_input =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {10, 3});
  mlir::Value input_val = mlir::stablehlo::SetDimensionSizeOp::create(
      op_builder, op_builder.getUnknownLoc(), base_input.getValue(),
      bound_op.getValue(), 0);
  mlir::MlirOp input_op(builder, input_val);

  mlir::MlirOp base_target =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {10, 4, 3});
  mlir::Value target_val = mlir::stablehlo::SetDimensionSizeOp::create(
      op_builder, op_builder.getUnknownLoc(), base_target.getValue(),
      bound_op.getValue(), 0);
  mlir::MlirOp target_op(builder, target_val);

  TT_ASSERT_OK_AND_ASSIGN(auto result,
                          BroadcastIfNeeded(input_op, target_op, {0, 2}));

  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  ASSERT_TRUE(result_type);
  EXPECT_EQ(result_type.getRank(), 3);
  EXPECT_TRUE(result_type.isDynamicDim(0));
  EXPECT_FALSE(result_type.isDynamicDim(1));
  EXPECT_FALSE(result_type.isDynamicDim(2));
  EXPECT_EQ(result_type.getDimSize(1), 4);
  EXPECT_EQ(result_type.getDimSize(2), 3);

  auto dims = GetDimensions(result);
  EXPECT_EQ(dims.size(), 3);
  EXPECT_EQ(dims[0].size, 10);
  EXPECT_TRUE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[1].size, 4);
  EXPECT_EQ(dims[2].size, 3);
}

TEST(BroadcastIfNeeded, ExplicitBroadcastDimsFailure) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp op =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {2, 3});
  mlir::MlirOp target =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {2, 5, 3});
  // Mismatched rank size for broadcast_dimensions.
  auto result = BroadcastIfNeeded(op, target, {0});
  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), error::kInvalidArgument);
}

TEST(BroadcastIfNeeded,
     ExplicitBroadcastDimsBoundedInputToStaticTargetFailure) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  mlir::MlirOp bound_op = MakeConstant(builder, 5, op_builder.getI32Type(), {});

  mlir::MlirOp base_input =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {10, 3});
  mlir::Value input_val = mlir::stablehlo::SetDimensionSizeOp::create(
      op_builder, op_builder.getUnknownLoc(), base_input.getValue(),
      bound_op.getValue(), 0);
  mlir::MlirOp input_op(builder, input_val);

  // Target is static shape [10, 4, 3]
  mlir::MlirOp target_op =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {10, 4, 3});

  auto result = BroadcastIfNeeded(input_op, target_op, {0, 2});
  EXPECT_THAT(result.status(),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("cannot mix bounded and static dimensions")));
  ExpectRaisedAsC10Error(result.status());
}

TEST(BroadcastIfNeeded, ExplicitBroadcastDimsStaticInputToDynamicTarget) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  mlir::MlirOp bound_op = MakeConstant(builder, 5, op_builder.getI32Type(), {});

  // Input is static shape [3, 1]
  mlir::MlirOp input_op =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {3, 1});

  // Target shape: [3, 4, ?] with bound 10 on dim 2 (last dim)
  mlir::MlirOp base_target =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {3, 4, 10});
  mlir::Value target_val = mlir::stablehlo::SetDimensionSizeOp::create(
      op_builder, op_builder.getUnknownLoc(), base_target.getValue(),
      bound_op.getValue(), 2);
  mlir::MlirOp target_op(builder, target_val);

  // Map input dim 0 -> target dim 0, input dim 1 -> target dim 1 (non-numpy
  // alignment)
  TT_ASSERT_OK_AND_ASSIGN(auto result,
                          BroadcastIfNeeded(input_op, target_op, {0, 1}));

  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(result.getType());
  ASSERT_TRUE(result_type);
  EXPECT_EQ(result_type.getRank(), 3);
  EXPECT_FALSE(result_type.isDynamicDim(0));
  EXPECT_FALSE(result_type.isDynamicDim(1));
  EXPECT_TRUE(result_type.isDynamicDim(2));
  EXPECT_EQ(result_type.getDimSize(0), 3);
  EXPECT_EQ(result_type.getDimSize(1), 4);

  auto dims = GetDimensions(result);
  EXPECT_EQ(dims.size(), 3);
  EXPECT_EQ(dims[0].size, 3);
  EXPECT_EQ(dims[1].size, 4);
  EXPECT_EQ(dims[2].size, 10);
  EXPECT_TRUE(dims[2].boundOp.has_value());
}

TEST(CastIfNeeded, I32ToF32) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::RankedTensorType int_type =
      mlir::RankedTensorType::get({}, op_builder.getI32Type());
  mlir::MlirOp op = MakeScalarConstant(builder, 1, int_type.getElementType());
  TT_ASSERT_OK_AND_ASSIGN(auto result,
                          CastIfNeeded(op, mlir::ElementType::F32));
  mlir::RankedTensorType float_type =
      mlir::RankedTensorType::get({}, op_builder.getF32Type());
  EXPECT_EQ(result.getType(), float_type);
}

TEST(CastIfNeeded, ComplexSafeConversions) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::OpBuilder& op_builder = fb.getOpBuilder();
  mlir::MlirOp f64_op = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({2}, op_builder.getF64Type()));

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp c128_op,
                          CastIfNeeded(f64_op, mlir::ElementType::COMPLEXF64));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp c64_op,
                          CastIfNeeded(c128_op, mlir::ElementType::COMPLEXF32));
  mlir::func::Return(fb, c64_op);

  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(*module)));

  bool saw_real = false;
  bool saw_imag = false;
  bool saw_c128_complex = false;
  bool saw_c64_complex = false;
  const mlir::Type c128_type = mlir::ComplexType::get(op_builder.getF64Type());
  const mlir::Type c64_type = mlir::ComplexType::get(op_builder.getF32Type());

  module->walk([&](mlir::Operation* op) {
    if (auto convert_op = mlir::dyn_cast<mlir::stablehlo::ConvertOp>(op)) {
      const mlir::Type in_elem =
          mlir::cast<mlir::ShapedType>(convert_op.getOperand().getType())
              .getElementType();
      const mlir::Type out_elem =
          mlir::cast<mlir::ShapedType>(convert_op.getResult().getType())
              .getElementType();
      EXPECT_FALSE(mlir::isa<mlir::ComplexType>(in_elem));
      EXPECT_FALSE(mlir::isa<mlir::ComplexType>(out_elem));
    } else if (mlir::isa<mlir::stablehlo::RealOp>(op)) {
      saw_real = true;
    } else if (mlir::isa<mlir::stablehlo::ImagOp>(op)) {
      saw_imag = true;
    } else if (auto complex_op =
                   mlir::dyn_cast<mlir::stablehlo::ComplexOp>(op)) {
      const mlir::Type elem =
          mlir::cast<mlir::ShapedType>(complex_op.getResult().getType())
              .getElementType();
      if (elem == c128_type) saw_c128_complex = true;
      if (elem == c64_type) saw_c64_complex = true;
    }
  });
  EXPECT_TRUE(saw_real);
  EXPECT_TRUE(saw_imag);
  EXPECT_TRUE(saw_c128_complex);
  EXPECT_TRUE(saw_c64_complex);
}

TEST(InferSize, WorksWithDimsAndScalars) {
  at::Tensor tensor1 = at::ones({4, 2, 1});
  Dimensions dims2 = {1, 3};
  at::Scalar scalar3 = 1;
  TT_ASSERT_OK_AND_ASSIGN(auto result, InferSize(tensor1, dims2, scalar3));
  EXPECT_THAT(result, ElementsAre(4, 2, 3));
}

TEST(AnnotateBufferDonations, SmokeTest) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::OpBuilder& op_builder = fb.getOpBuilder();
  auto arg = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({}, op_builder.getF32Type()));
  mlir::func::Return(fb, arg);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  AnnotateBufferDonations(module.get(), {0});
  std::optional<mlir::ArrayAttr> arg_attrs =
      module->lookupSymbol<mlir::func::FuncOp>("main").getArgAttrs();

  EXPECT_TRUE(arg_attrs.has_value());
  EXPECT_EQ(arg_attrs.value().size(), 1);
  auto dict_attr = mlir::dyn_cast<mlir::DictionaryAttr>(arg_attrs.value()[0]);
  auto donor_attr = dict_attr.getAs<mlir::BoolAttr>("jax.buffer_donor");
  EXPECT_TRUE(donor_attr);             // dict has value
  EXPECT_TRUE(donor_attr.getValue());  // value is true
}

TEST(EagerModeTest, IsDeferNeverMode) {
  EXPECT_TRUE(IsDeferNeverMode(EagerMode::kDeferNever));
  EXPECT_TRUE(IsDeferNeverMode(EagerMode::kDeferNeverAndLaunchBlocking));
  EXPECT_FALSE(IsDeferNeverMode(EagerMode::kDeferAndFuse));
  EXPECT_FALSE(IsDeferNeverMode(EagerMode::kInternalDeferAll));
  EXPECT_FALSE(IsDeferNeverMode(EagerMode::kInternalCompileFxGraph));
}

TEST(EagerModeTest, SupportsInplaceBufferDonation) {
  EXPECT_TRUE(SupportsInplaceBufferDonation(EagerMode::kDeferNever));
  EXPECT_TRUE(
      SupportsInplaceBufferDonation(EagerMode::kDeferNeverAndLaunchBlocking));
  EXPECT_TRUE(SupportsInplaceBufferDonation(EagerMode::kDeferAndFuse));
  EXPECT_TRUE(SupportsInplaceBufferDonation(EagerMode::kInternalDeferAll));
  EXPECT_FALSE(
      SupportsInplaceBufferDonation(EagerMode::kInternalCompileFxGraph));
}

TEST(ReshapeFromStaticDimensions, StaticShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = mb.getOpBuilder();
  mlir::MlirOp op = MakeConstant(mb, 1.0f, op_builder.getF32Type(), {2, 3});
  Dimensions static_input_shape = {2, 3};
  Dimensions static_output_shape = {6};
  TT_ASSERT_OK_AND_ASSIGN(
      auto reshaped,
      ReshapeFromStaticDimensions(op, static_input_shape, static_output_shape));
  auto result_type = mlir::dyn_cast<mlir::RankedTensorType>(reshaped.getType());
  ASSERT_TRUE(result_type);
  EXPECT_THAT(result_type.getShape(), ElementsAre(6));
}

TEST(BroadcastIfNeeded, BroadcastLikeOtherOp) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = mb.getOpBuilder();
  mlir::MlirOp cst = MakeConstant(mb, 1.0f, op_builder.getF32Type(), {});
  mlir::MlirOp op = MakeConstant(mb, 2.0f, op_builder.getF32Type(), {2, 2});
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp cst_bcast, BroadcastIfNeeded(cst, op));
  mlir::RankedTensorType cst_bcast_type =
      mlir::cast<mlir::RankedTensorType>(cst_bcast.getType());
  EXPECT_THAT(cst_bcast_type.getShape(), ElementsAre(2, 2));
}

TEST(ApplyBroadcastIfNeeded, Span) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = mb.getOpBuilder();
  mlir::MlirOp op1 = MakeConstant(mb, 1.0f, op_builder.getF32Type(), {3, 1});
  mlir::MlirOp op2 = MakeConstant(mb, 2.0f, op_builder.getF32Type(), {1, 5});
  std::vector<mlir::MlirOp> ops = {op1, op2};
  TT_ASSERT_OK_AND_ASSIGN(const auto& bcast,
                          ApplyBroadcastIfNeeded(ops));  // NOLINT
  ASSERT_EQ(bcast.size(), 2);
  auto type1 = mlir::cast<mlir::RankedTensorType>(bcast[0].getType());
  auto type2 = mlir::cast<mlir::RankedTensorType>(bcast[1].getType());
  EXPECT_THAT(type1.getShape(), ElementsAre(3, 5));
  EXPECT_THAT(type2.getShape(), ElementsAre(3, 5));
}

TEST(ApplyBroadcastIfNeeded, DifferentRanks) {
  OpBuilderUtilsBuilder builder;
  mlir::ModuleBuilder& mb = builder.get();
  mlir::OpBuilder& op_builder = mb.getOpBuilder();
  mlir::MlirOp op1 = MakeConstant(mb, 1.0f, op_builder.getF32Type(), {5});
  mlir::MlirOp op2 = MakeConstant(mb, 2.0f, op_builder.getF32Type(), {2, 3, 1});

  TT_ASSERT_OK_AND_ASSIGN(
      const auto& bcast,
      ApplyBroadcastIfNeeded(std::vector<mlir::MlirOp>{op1, op2}));  // NOLINT
  ASSERT_EQ(bcast.size(), 2);
  auto type1 = mlir::cast<mlir::RankedTensorType>(bcast[0].getType());
  auto type2 = mlir::cast<mlir::RankedTensorType>(bcast[1].getType());
  EXPECT_THAT(type1.getShape(), ElementsAre(2, 3, 5));
  EXPECT_THAT(type2.getShape(), ElementsAre(2, 3, 5));
}

TEST(ApplyBroadcastIfNeeded, DynamicShape) {
  OpBuilderUtilsBuilder builder;
  mlir::ModuleBuilder& mb = builder.get();
  mlir::OpBuilder& op_builder = mb.getOpBuilder();

  // op1 has dynamic bounded shape [?x1] with upper bound 10 and dynamic size 5
  // on dim 0
  mlir::MlirOp bound_op = MakeConstant(mb, 5, op_builder.getI32Type(), {});
  mlir::MlirOp base_op1 =
      MakeConstant(mb, 1.0f, op_builder.getF32Type(), {10, 1});
  mlir::MlirOp op1 =
      mlir::stablehlo::SetDimensionSize(base_op1, bound_op, /*dim=*/0);

  // op2 has static shape [1, 4]
  mlir::MlirOp op2 = MakeConstant(mb, 2.0f, op_builder.getF32Type(), {1, 4});

  TT_ASSERT_OK_AND_ASSIGN(
      const auto& bcast,
      ApplyBroadcastIfNeeded(std::vector<mlir::MlirOp>{op1, op2}));  // NOLINT
  ASSERT_EQ(bcast.size(), 2);

  mlir::MlirOp bcast_op1 = bcast[0];
  mlir::MlirOp bcast_op2 = bcast[1];

  auto bcast_op1_type = mlir::cast<mlir::RankedTensorType>(bcast_op1.getType());
  auto bcast_op2_type = mlir::cast<mlir::RankedTensorType>(bcast_op2.getType());

  // Both tensors should now have dynamic shape [?x4]
  EXPECT_TRUE(bcast_op1_type.isDynamicDim(0));
  EXPECT_FALSE(bcast_op1_type.isDynamicDim(1));
  EXPECT_EQ(bcast_op1_type.getDimSize(1), 4);

  EXPECT_TRUE(bcast_op2_type.isDynamicDim(0));
  EXPECT_FALSE(bcast_op2_type.isDynamicDim(1));
  EXPECT_EQ(bcast_op2_type.getDimSize(1), 4);

  // Verify bounded dimensions metadata on broadcasted op1
  auto bcast_op1_dims = GetDimensions(bcast_op1);
  EXPECT_EQ(bcast_op1_dims.size(), 2);
  EXPECT_EQ(bcast_op1_dims[0].size, 10);
  EXPECT_TRUE(bcast_op1_dims[0].boundOp.has_value());
  EXPECT_EQ(bcast_op1_dims[1].size, 4);
  EXPECT_FALSE(bcast_op1_dims[1].boundOp.has_value());

  // Verify bounded dimensions metadata on broadcasted op2
  auto bcast_op2_dims = GetDimensions(bcast_op2);
  EXPECT_EQ(bcast_op2_dims.size(), 2);
  EXPECT_EQ(bcast_op2_dims[0].size, 10);
  EXPECT_TRUE(bcast_op2_dims[0].boundOp.has_value());
  EXPECT_EQ(bcast_op2_dims[1].size, 4);
  EXPECT_FALSE(bcast_op2_dims[1].boundOp.has_value());
}

// Returns a [?, trailing_dim] tensor with upper bound 10 on dimension 0.
mlir::MlirOp MakeBoundedTensor(mlir::MlirBuilder& builder,
                               const int64_t trailing_dim = 3) {
  mlir::OpBuilder& op_builder = builder.getOpBuilder();
  mlir::MlirOp size = MakeConstant(builder, 5, op_builder.getI32Type(), {});
  mlir::MlirOp padded =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {10, trailing_dim});
  return mlir::stablehlo::SetDimensionSize(padded, size, /*dim=*/0);
}

TEST(ApplyBroadcastIfNeeded, BoundedAndStaticDimensionsFailure) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::MlirOp bounded = MakeBoundedTensor(builder);
  mlir::MlirOp static_op =
      MakeConstant(builder, 2.0f, builder.getOpBuilder().getF32Type(), {10, 3});

  auto result = ApplyBroadcastIfNeeded(bounded, static_op);
  EXPECT_THAT(result.status(),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("cannot mix bounded and static dimensions")));
  ExpectRaisedAsC10Error(result.status());
}

TEST(ApplyBroadcastIfNeeded, SpanBoundedAndStaticDimensionsFailure) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::MlirOp bounded = MakeBoundedTensor(builder);
  mlir::MlirOp static_op =
      MakeConstant(builder, 2.0f, builder.getOpBuilder().getF32Type(), {10, 3});

  auto result = ApplyBroadcastIfNeeded(
      std::vector<mlir::MlirOp>{bounded, static_op});  // NOLINT
  EXPECT_THAT(
      result.status(),
      StatusIs(error::kInvalidArgument,
               AllOf(StartsWith("failed to broadcast tensors"),
                     HasSubstr(internal::ErrorSentinel::kXla.Marker()),
                     HasSubstr("cannot mix bounded and static dimensions"))));
  ExpectRaisedAsC10Error(result.status());
}

TEST(ApplyBroadcastIfNeeded, FileLineColLocWrapsDiagnostic) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  const mlir::Location loc = mlir::FileLineColLoc::get(
      builder.getOpBuilder().getContext(), "MyModel.py", 12, 4);
  mlir::MlirOp bounded = MakeBoundedTensor(builder);
  bounded.getValue().getDefiningOp()->setLoc(loc);
  mlir::MlirOp static_op =
      MakeConstant(builder, 2.0f, builder.getOpBuilder().getF32Type(), {10, 3});
  static_op.getValue().getDefiningOp()->setLoc(loc);

  const absl::StatusOr<std::vector<mlir::MlirOp>> result =
      ApplyBroadcastIfNeeded(std::vector<mlir::MlirOp>{
          bounded, static_op});  // NOLINT: tests span overload
  EXPECT_THAT(
      result.status(),
      StatusIs(error::kInvalidArgument,
               AllOf(StartsWith("failed to broadcast tensors"),
                     HasSubstr(internal::ErrorSentinel::kXla.Marker()),
                     HasSubstr("MyModel.py:12:4: error:"),
                     HasSubstr("cannot mix bounded and static dimensions"))));
  ExpectRaisedAsC10Error(result.status());
}

TEST(ApplyBroadcastIfNeeded, MultiOperandFailureJoinsShapesWithCommas) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  const mlir::Type f32 = builder.getOpBuilder().getF32Type();
  mlir::MlirOp op1 = MakeConstant(builder, 1.0f, f32, {1, 2});
  mlir::MlirOp op2 = MakeConstant(builder, 2.0f, f32, {2, 3});
  mlir::MlirOp op3 = MakeConstant(builder, 3.0f, f32, {1, 2});

  const absl::StatusOr<std::vector<mlir::MlirOp>> result =
      ApplyBroadcastIfNeeded(std::vector<mlir::MlirOp>{op1, op2, op3});
  EXPECT_THAT(
      result.status(),
      StatusIs(error::kInvalidArgument,
               AllOf(StartsWith("failed to broadcast tensors "
                                "with shapes [1, 2], [2, 3], and [1, 2]"),
                     HasSubstr(internal::ErrorSentinel::kXla.Marker()),
                     HasSubstr("incompatible shapes for broadcasting "
                               "2 and 3"))));
  ExpectRaisedAsC10Error(result.status());
}

TEST(ApplyBroadcastIfNeeded, DynamicDimensionWithStaticMismatchFormatsDyn) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::MlirOp bounded_3 = MakeBoundedTensor(builder, /*trailing_dim=*/3);
  mlir::MlirOp bounded_4 = MakeBoundedTensor(builder, /*trailing_dim=*/4);

  const absl::StatusOr<std::vector<mlir::MlirOp>> result =
      ApplyBroadcastIfNeeded(std::vector<mlir::MlirOp>{bounded_3, bounded_4});
  EXPECT_THAT(
      result.status(),
      StatusIs(
          error::kInvalidArgument,
          AllOf(StartsWith("failed to broadcast tensors "
                           "with shapes [dyn, 3] and [dyn, 4]"),
                HasSubstr(internal::ErrorSentinel::kXla.Marker()),
                HasSubstr("incompatible shapes for broadcasting 3 and 4"))));
  ExpectRaisedAsC10Error(result.status());
}

TEST(ApplyBroadcastIfNeeded, UnrankedOperandFailureOmitsShapes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const mlir::Type f32 = fb.getOpBuilder().getF32Type();
  mlir::MlirOp unranked =
      mlir::func::Argument(fb, mlir::UnrankedTensorType::get(f32));
  mlir::MlirOp ranked = MakeConstant(fb, 1.0f, f32, {2, 3});

  const absl::StatusOr<std::vector<mlir::MlirOp>> result =
      ApplyBroadcastIfNeeded(std::vector<mlir::MlirOp>{unranked, ranked});
  EXPECT_THAT(
      result.status(),
      StatusIs(error::kInvalidArgument,
               AllOf(StartsWith("failed to broadcast tensors"),
                     Not(HasSubstr("with shapes")),
                     HasSubstr(internal::ErrorSentinel::kXla.Marker()),
                     HasSubstr("expected ranked tensor type for broadcast"))));
  ExpectRaisedAsC10Error(result.status());
}

TEST(ApplyBroadcastIfNeeded, ScalarAndNonScalarFailureListsShapes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  const mlir::Type f32 = builder.getOpBuilder().getF32Type();
  mlir::MlirOp scalar = MakeConstant(builder, 1.0f, f32, {});
  mlir::MlirOp op1 = MakeConstant(builder, 2.0f, f32, {2, 3});
  mlir::MlirOp op2 = MakeConstant(builder, 3.0f, f32, {4, 5});

  const absl::StatusOr<std::vector<mlir::MlirOp>> result =
      ApplyBroadcastIfNeeded(std::vector<mlir::MlirOp>{scalar, op1, op2});
  EXPECT_THAT(result.status(),
              StatusIs(error::kInvalidArgument,
                       AllOf(StartsWith("failed to broadcast tensors "
                                        "with shapes [], [2, 3], and [4, 5]"),
                             HasSubstr(internal::ErrorSentinel::kXla.Marker()),
                             HasSubstr("incompatible shapes for broadcasting "
                                       "3 and 5"))));
  ExpectRaisedAsC10Error(result.status());
}

TEST(MakeConstant, UnsupportedElementTypeWithoutScalarTypeDoesNotCrash) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  const mlir::ElementType unmapped_types[] = {
      mlir::ElementType::F6E2M3FN,  mlir::ElementType::F6E3M2FN,
      mlir::ElementType::F8E3M4,    mlir::ElementType::F8E4M3B11FNUZ,
      mlir::ElementType::F8E5M3FNU,
  };
  for (const mlir::ElementType elem_type : unmapped_types) {
    SCOPED_TRACE(ToShortString(elem_type));
    const absl::StatusOr<mlir::MlirOp> result =
        MakeConstant(builder, at::Scalar(1.0), elem_type, {2, 2});
    EXPECT_THAT(result.status(),
                StatusIs(error::kInvalidArgument,
                         absl::StrCat("unsupported scalar constant dtype ",
                                      ToShortString(elem_type))));
    ExpectRaisedAsC10Error(result.status());
  }
}

TEST(GetVerifiedMinFiniteValue, RejectsNonFloatAndUnmappedElementTypes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  const mlir::RankedTensorType i32_tensor =
      mlir::RankedTensorType::get({2, 2}, op_builder.getI32Type());
  EXPECT_THAT(GetVerifiedMinFiniteValue(builder, i32_tensor).status(),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected floating-point input dtype, got "
                                 "int32")));

  const mlir::RankedTensorType index_tensor =
      mlir::RankedTensorType::get({2, 2}, op_builder.getIndexType());
  EXPECT_THAT(GetVerifiedMinFiniteValue(builder, index_tensor).status(),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected floating-point input dtype, got "
                                 "unsupported dtype")));
}

TEST(BroadcastIfNeeded, MultipleBoundedDimsVerifiesModule) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");

  // Broadcast [<=20, <=15] into [<=15, <=20, <=15] via explicit dims {1, 2}.
  mlir::MlirOp input = MakeBoundedArg(fb, {20, 15}, {0, 1});
  mlir::MlirOp target = MakeBoundedArg(fb, {15, 20, 15}, {0, 1, 2});

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp result,
                          BroadcastIfNeeded(input, target, {1, 2}));
  mlir::func::Return(fb, result);

  auto result_type = mlir::cast<mlir::RankedTensorType>(result.getType());
  ASSERT_EQ(result_type.getRank(), 3);
  EXPECT_TRUE(result_type.isDynamicDim(0));
  EXPECT_TRUE(result_type.isDynamicDim(1));
  EXPECT_TRUE(result_type.isDynamicDim(2));

  const mlir::stablehlo::Dimensions dims = GetDimensions(result);
  ASSERT_EQ(dims.size(), 3);
  EXPECT_EQ(dims[0].size, 15);
  EXPECT_EQ(dims[1].size, 20);
  EXPECT_EQ(dims[2].size, 15);
  EXPECT_TRUE(dims[0].boundOp.has_value());
  EXPECT_TRUE(dims[1].boundOp.has_value());
  EXPECT_TRUE(dims[2].boundOp.has_value());

  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(ApplyBroadcastIfNeeded, TernaryMultipleBoundedDimsVerifiesModule) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");

  // Matches clamp(self=[<=15, <=20, <=15], min=[<=20, <=15],
  // max=[<=15, 1, <=15]).
  mlir::MlirOp self = MakeBoundedArg(fb, {15, 20, 15}, {0, 1, 2});
  mlir::MlirOp min_op = MakeBoundedArg(fb, {20, 15}, {0, 1});
  mlir::MlirOp max_op = MakeBoundedArg(fb, {15, 1, 15}, {0, 2});

  TT_ASSERT_OK_AND_ASSIGN(auto bcast,
                          ApplyBroadcastIfNeeded(self, min_op, max_op));
  auto [self_b, min_b, max_b] = bcast;
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<mlir::MlirOp> span_bcast,
      ApplyBroadcastIfNeeded(std::vector<mlir::MlirOp>{self, min_op, max_op}));
  ASSERT_EQ(span_bcast.size(), 3);

  mlir::MlirOp clamped = mlir::stablehlo::Clamp(min_b, self_b, max_b);
  mlir::MlirOp span_sum_01 = mlir::stablehlo::Add(span_bcast[0], span_bcast[1]);
  mlir::MlirOp span_sum = mlir::stablehlo::Add(span_sum_01, span_bcast[2]);
  mlir::MlirOp ret = mlir::stablehlo::Add(clamped, span_sum);
  mlir::func::Return(fb, ret);

  const auto expected_type = mlir::cast<mlir::RankedTensorType>(self.getType());
  EXPECT_EQ(self_b.getType(), expected_type);
  EXPECT_EQ(min_b.getType(), expected_type);
  EXPECT_EQ(max_b.getType(), expected_type);
  EXPECT_EQ(clamped.getType(), expected_type);
  for (mlir::MlirOp op : span_bcast) {
    EXPECT_EQ(op.getType(), expected_type);
  }

  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(GetNumElements, StaticShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = mb.getOpBuilder();
  mlir::MlirOp op = MakeConstant(mb, 2.0f, op_builder.getF32Type(), {2, 2});
  absl::StatusOr<mlir::MlirOp> num_elements =
      GetNumElements(op, op_builder.getI32Type());
  ASSERT_TRUE(num_elements.ok());
  EXPECT_TRUE(mlir::isa<mlir::stablehlo::ConstantOp>(
      num_elements->getValue().getDefiningOp()));
}

TEST(GetNumElements, DynamicShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = mb.getOpBuilder();
  mlir::MlirOp op = MakeConstant(mb, 2.0f, op_builder.getF32Type(), {10});
  mlir::MlirOp dim_size = MakeConstant(mb, 5, op_builder.getI32Type(), {});
  mlir::MlirOp op_dyn =
      mlir::stablehlo::SetDimensionSize(op, dim_size, /*dim=*/0);
  absl::StatusOr<mlir::MlirOp> num_elements =
      GetNumElements(op_dyn, op_builder.getI32Type());
  ASSERT_TRUE(num_elements.ok());
  EXPECT_FALSE(mlir::isa<mlir::stablehlo::ConstantOp>(
      num_elements->getValue().getDefiningOp()));
}

// Helper for DynamicReshapeFromStaticDimensions tests.
struct ReshapeTestResult {
  absl::StatusOr<mlir::MlirOp> reshaped_op;
  mlir::OwningOpRef<mlir::ModuleOp> module;
};
ReshapeTestResult BuildReshapeGraph(
    Dimensions bounded_input_shape, absl::Span<const int64_t> bound_dims,
    Dimensions static_input_shape, Dimensions static_output_shape,
    OpBuilderUtilsBuilder& op_builder_utils_builder) {
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::OpBuilder& op_builder = fb.getOpBuilder();

  // Make op of shape [bounded_input_shape]
  auto arg = mlir::func::Argument(
      fb, mlir::RankedTensorType::get(bounded_input_shape,
                                      op_builder.getF32Type()));
  auto bounded_op = arg;
  for (int64_t bound_dim : bound_dims) {
    auto size = mlir::func::Argument(
        fb, mlir::RankedTensorType::get({}, op_builder.getI32Type()));
    bounded_op =
        mlir::stablehlo::SetDimensionSize(bounded_op, size, /*dim=*/bound_dim);
  }

  auto reshaped = ReshapeFromStaticDimensions(bounded_op, static_input_shape,
                                              static_output_shape);
  if (reshaped.ok()) {
    mlir::func::Return(fb, *reshaped);
  }
  return {reshaped, mb.build()};
}

struct DynamicReshapeParams {
  std::string test_name;
  Dimensions bounded_input_shape;
  Dimensions bound_dims;
  Dimensions static_input_shape;
  Dimensions static_output_shape;
  Dimensions expected_bounded_output_shape;
  std::vector<bool> expected_output_bounded;
  bool expect_dynamic = false;
};

class DynamicReshapeFromStaticDimensionsTest
    : public testing::TestWithParam<DynamicReshapeParams> {};

TEST_P(DynamicReshapeFromStaticDimensionsTest, ValidReshape) {
  const auto& params = GetParam();
  OpBuilderUtilsBuilder op_builder_utils_builder;
  ReshapeTestResult result = BuildReshapeGraph(
      params.bounded_input_shape, params.bound_dims, params.static_input_shape,
      params.static_output_shape, op_builder_utils_builder);
  TT_ASSERT_OK_AND_ASSIGN(auto reshaped_op, result.reshaped_op);

  EXPECT_EQ(static_cast<bool>(
                reshaped_op.getValue()
                    .getDefiningOp<mlir::stablehlo::DynamicReshapeOp>()),
            params.expect_dynamic);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(result.module.get())));

  // Check that the reshaped op has proper bounded dynamic dimensions.
  mlir::stablehlo::Dimensions reshaped_dims = GetDimensions(reshaped_op);
  for (int i = 0; i < params.expected_bounded_output_shape.size(); ++i) {
    ASSERT_EQ(reshaped_dims[i].size, params.expected_bounded_output_shape[i]);
    ASSERT_EQ(reshaped_dims[i].boundOp.has_value(),
              params.expected_output_bounded[i]);
  }
  std::cout << "module: " << DebugString(result.module.get()) << "\n";
}

INSTANTIATE_TEST_SUITE_P(
    DynamicReshapeFromStaticDimensionsTests,
    DynamicReshapeFromStaticDimensionsTest,
    testing::ValuesIn<DynamicReshapeParams>(
        {{"Collapse",
          /*bounded_input_shape=*/{2, 13, 5},
          /*bound_dims=*/{1},
          /*static_input_shape=*/{2, 3, 5},
          /*static_output_shape=*/{6, 5},
          /*expected_bounded_output_shape=*/{26, 5},
          /*expected_output_bounded=*/{true, false},
          /*expect_dynamic=*/true},
         {"Expand",
          /*bounded_input_shape=*/{6, 10},
          /*bound_dims=*/{1},
          /*static_input_shape=*/{6, 5},
          /*static_output_shape=*/{2, 3, 5},
          /*expected_bounded_output_shape=*/{2, 3, 10},
          /*expected_output_bounded=*/{false, false, true}},
         {"SqueezeNonDynDimBeforeBound",
          /*bounded_input_shape=*/{1, 2, 10},
          /*bound_dims=*/{2},
          /*static_input_shape=*/{1, 2, 5},
          /*static_output_shape=*/{2, 5},
          /*expected_bounded_output_shape=*/{2, 10},
          /*expected_output_bounded=*/{false, true}},
         {"SqueezeNonDynDimAfterBound",
          /*bounded_input_shape=*/{10, 2, 1},
          /*bound_dims=*/{0},
          /*static_input_shape=*/{5, 2, 1},
          /*static_output_shape=*/{5, 2},
          /*expected_bounded_output_shape=*/{10, 2},
          /*expected_output_bounded=*/{true, false}},
         {"UnsqueezeNonDynDim0",
          /*bounded_input_shape=*/{5, 10},
          /*bound_dims=*/{1},
          /*static_input_shape=*/{5, 2},
          /*static_output_shape=*/{1, 5, 2},
          /*expected_bounded_output_shape=*/{1, 5, 10},
          /*expected_output_bounded=*/{false, false, true}},
         {"SqueezeMultiple",
          /*bounded_input_shape=*/{1, 8, 1, 10, 1},
          /*bound_dims=*/{3},
          /*static_input_shape=*/{1, 8, 1, 5, 1},
          /*static_output_shape=*/{8, 5},
          /*expected_bounded_output_shape=*/{8, 10},
          /*expected_output_bounded=*/{false, true}},
         {"Flatten",
          /*bounded_input_shape=*/{1, 8, 1, 10, 1},
          /*bound_dims=*/{3},
          /*static_input_shape=*/{1, 8, 1, 5, 1},
          /*static_output_shape=*/{40},
          /*expected_bounded_output_shape=*/{80},
          /*expected_output_bounded=*/{true}},
         {"Unflatten",
          /*bounded_input_shape=*/{1, 1024},
          /*bound_dims=*/{1},
          /*static_input_shape=*/{1, 10},
          /*static_output_shape=*/{1, 1, 10, 1},
          /*expected_bounded_output_shape=*/{1, 1, 1024, 1},
          /*expected_output_bounded=*/{false, false, true, false}},
         {"CollapseMultipleBoundedDimsToMultipleBoundedDims",
          /*bounded_input_shape=*/{2, 10, 5, 10},
          /*bound_dims=*/{1, 3},
          /*static_input_shape=*/{2, 3, 5, 6},
          /*static_output_shape=*/{6, 30},
          /*expected_bounded_output_shape=*/{20, 50},
          /*expected_output_bounded=*/{true, true},
          /*expect_dynamic=*/true},
         {"CollapseMultipleBoundedDimstoSingleBoundedDim",
          /*bounded_input_shape=*/{2, 10, 5, 10},
          /*bound_dims=*/{1, 3},
          /*static_input_shape=*/{2, 3, 5, 6},
          /*static_output_shape=*/{2, 90},
          /*expected_bounded_output_shape=*/{2, 500},
          /*expected_output_bounded=*/{false, true},
          /*expect_dynamic=*/true},
         {"ExpandMultipleBoundedDimtoMultipleBoundedDims",
          /*bounded_input_shape=*/{2, 10, 20},
          /*bound_dims=*/{1, 2},
          /*static_input_shape=*/{2, 3, 6},
          /*static_output_shape=*/{2, 3, 1, 6, 1, 1},
          /*expected_bounded_output_shape=*/{2, 10, 1, 20, 1, 1},
          /*expected_output_bounded=*/
          {false, true, false, true, false, false},
          /*expect_dynamic=*/true},
         {"TransposeLikeSingleBoundedDim",
          /*bounded_input_shape=*/{1, 10, 1, 6, 5},
          /*bound_dims=*/{1},
          /*static_input_shape=*/{1, 4, 1, 6, 5},
          /*static_output_shape=*/{4, 6, 1, 1, 5},
          /*expected_bounded_output_shape=*/{10, 6, 1, 1, 5},
          /*expected_output_bounded=*/{true, false, false, false, false}},
         {"TransposeLikeMultipleBoundedDims",
          /*bounded_input_shape=*/{10, 1, 1, 10, 6, 5},
          /*bound_dims=*/{0, 3},
          /*static_input_shape=*/{4, 1, 1, 6, 6, 5},
          /*static_output_shape=*/{4, 6, 6, 5, 1, 1},
          /*expected_bounded_output_shape=*/{10, 10, 6, 5, 1, 1},
          /*expected_output_bounded=*/
          {true, true, false, false, false, false},
          /*expect_dynamic=*/true},
         {"TransposeLikeCrossRankExpand",
          /*bounded_input_shape=*/{4, 128, 1, 32},
          /*bound_dims=*/{1},
          /*static_input_shape=*/{4, 128, 1, 32},
          /*static_output_shape=*/{4, 1, 1, 128, 32},
          /*expected_bounded_output_shape=*/{4, 1, 1, 128, 32},
          /*expected_output_bounded=*/{false, false, false, true, false}},
         {"TransposeLikeCrossRankShrinkMultipleBoundedDims",
          /*bounded_input_shape=*/{10, 1, 1, 20, 32},
          /*bound_dims=*/{0, 3},
          /*static_input_shape=*/{6, 1, 1, 12, 32},
          /*static_output_shape=*/{6, 12, 1, 32},
          /*expected_bounded_output_shape=*/{10, 20, 1, 32},
          /*expected_output_bounded=*/{true, true, false, false},
          /*expect_dynamic=*/true}}),
    [](const testing::TestParamInfo<
        DynamicReshapeFromStaticDimensionsTest::ParamType>& info) {
      return info.param.test_name;
    });

TEST(DynamicReshapeFromStaticDimensions, ErrorReassociationNotFound) {
  Dimensions bounded_input_shape = {2, 3, 5, 10};
  int64_t bound_dim = 3;
  Dimensions static_input_shape = {2, 3, 5, 6};
  Dimensions static_output_shape = {3, 10, 6};
  OpBuilderUtilsBuilder op_builder_utils_builder;
  ReshapeTestResult result =
      BuildReshapeGraph(bounded_input_shape, {bound_dim}, static_input_shape,
                        static_output_shape, op_builder_utils_builder);
  ASSERT_FALSE(result.reshaped_op.ok());
  EXPECT_EQ(result.reshaped_op.status().code(), error::kInvalidArgument);
  EXPECT_THAT(result.reshaped_op.status().message(),
              testing::HasSubstr("unable to determine reassociation indices"));
}

TEST(DynamicReshapeFromStaticDimensions, ErrorExpandDynamicToMultiple) {
  Dimensions bounded_input_shape = {10, 6};
  int64_t bound_dim = 0;
  Dimensions static_input_shape = {4, 6};
  Dimensions static_output_shape = {2, 2, 6};
  OpBuilderUtilsBuilder op_builder_utils_builder;
  ReshapeTestResult result =
      BuildReshapeGraph(bounded_input_shape, {bound_dim}, static_input_shape,
                        static_output_shape, op_builder_utils_builder);
  ASSERT_FALSE(result.reshaped_op.ok());
  EXPECT_EQ(result.reshaped_op.status().code(), error::kInvalidArgument);
  EXPECT_THAT(
      result.reshaped_op.status().message(),
      testing::HasSubstr("splits into multiple non-unit output dimensions"));
}

TEST(DynamicReshapeFromStaticDimensions, ErrorNonTransposeLikeReshape) {
  Dimensions bounded_input_shape = {10, 1, 5};
  int64_t bound_dim = 0;
  Dimensions static_input_shape = {3, 1, 5};
  Dimensions static_output_shape = {5, 3, 1};
  OpBuilderUtilsBuilder op_builder_utils_builder;
  ReshapeTestResult result =
      BuildReshapeGraph(bounded_input_shape, {bound_dim}, static_input_shape,
                        static_output_shape, op_builder_utils_builder);
  ASSERT_FALSE(result.reshaped_op.ok());
  EXPECT_EQ(result.reshaped_op.status().code(), error::kInvalidArgument);
  EXPECT_THAT(
      result.reshaped_op.status().message(),
      testing::HasSubstr(
          "reshape reassociation not supported for same sized reshapes"));
}

TEST(DynamicReshapeFromStaticDimensions, ErrorTransposeLikeBoundedUnitDim) {
  Dimensions bounded_input_shape = {4, 1, 8};
  int64_t bound_dim = 1;
  Dimensions static_input_shape = {4, 1, 8};
  Dimensions static_output_shape = {4, 8, 1};
  OpBuilderUtilsBuilder op_builder_utils_builder;
  ReshapeTestResult result =
      BuildReshapeGraph(bounded_input_shape, {bound_dim}, static_input_shape,
                        static_output_shape, op_builder_utils_builder);
  ASSERT_FALSE(result.reshaped_op.ok());
  EXPECT_EQ(result.reshaped_op.status().code(), error::kInternal);
  EXPECT_THAT(
      result.reshaped_op.status().message(),
      testing::HasSubstr("bounded input dimension 1 has static size 1"));
  ExpectRaisedAsC10Error(result.reshaped_op.status());
}

TEST(DynamicReshapeFromStaticDimensions,
     ErrorTransposeLikeTrailingBoundedUnitDim) {
  // The output runs out of non-1 dimensions before the input does, so the
  // trailing bounded size-1 input dimension is only checked if the scan
  // continues until both shapes are exhausted.
  Dimensions bounded_input_shape = {4, 1, 32, 1};
  int64_t bound_dim = 3;
  Dimensions static_input_shape = {4, 1, 32, 1};
  Dimensions static_output_shape = {1, 4, 32};
  OpBuilderUtilsBuilder op_builder_utils_builder;
  ReshapeTestResult result =
      BuildReshapeGraph(bounded_input_shape, {bound_dim}, static_input_shape,
                        static_output_shape, op_builder_utils_builder);
  EXPECT_THAT(
      result.reshaped_op,
      StatusIs(error::kInternal,
               HasSubstr("bounded input dimension 3 has static size 1")));
}

// Returns the indices of the bounded dims of `op`.
Indices GetBoundedDims(mlir::MlirOp op) {
  Indices bounded_dims;
  mlir::stablehlo::Dimensions dims = GetDimensions(op);
  for (int64_t i = 0; i < static_cast<int64_t>(dims.size()); ++i) {
    if (dims[i].boundOp.has_value()) bounded_dims.push_back(i);
  }
  return bounded_dims;
}

// Broadcasts to more than one bounded dim, e.g. an attention mask
// [batch, 1, ?seq, ?seq] to [batch, heads, ?seq, ?seq].
TEST(ApplyBroadcastIfNeeded, MultipleBoundedResultDimensions) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp mask = MakeBoundedArg(fb, {1, 1, 8, 8}, /*bound_dims=*/{2, 3});
  mlir::MlirOp scale =
      MakeConstant(fb, 2.0f, fb.getOpBuilder().getF32Type(), {1, 4, 1, 1});

  using OpPair = std::array<mlir::MlirOp, 2>;
  TT_ASSERT_OK_AND_ASSIGN(OpPair bcast, ApplyBroadcastIfNeeded(mask, scale));
  mlir::func::Return(fb, {bcast[0], bcast[1]});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  EXPECT_THAT(GetStaticShape(bcast[0]), ElementsAre(1, 4, 8, 8));
  EXPECT_THAT(GetBoundedDims(bcast[0]), ElementsAre(2, 3));
  EXPECT_THAT(GetStaticShape(bcast[1]), ElementsAre(1, 4, 8, 8));
  EXPECT_THAT(GetBoundedDims(bcast[1]), ElementsAre(2, 3));
}

// Same as above, through the overload that takes a span of ops.
TEST(ApplyBroadcastIfNeeded, SpanMultipleBoundedResultDimensions) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp mask = MakeBoundedArg(fb, {1, 1, 8, 8}, /*bound_dims=*/{2, 3});
  mlir::MlirOp scores = MakeBoundedArg(fb, {1, 2, 8, 8}, /*bound_dims=*/{2, 3});

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<mlir::MlirOp> bcast,
      ApplyBroadcastIfNeeded(std::vector<mlir::MlirOp>{mask, scores}));
  mlir::func::Return(fb, {bcast[0], bcast[1]});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  EXPECT_THAT(GetStaticShape(bcast[0]), ElementsAre(1, 2, 8, 8));
  EXPECT_THAT(GetBoundedDims(bcast[0]), ElementsAre(2, 3));
  // `scores` already has the result shape, so it's returned unchanged.
  EXPECT_EQ(bcast[1].getValue(), scores.getValue());
}

TEST(BroadcastIfNeeded, MultipleBoundedResultDimensions) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp mean = MakeBoundedArg(fb, {1, 1, 8, 8}, /*bound_dims=*/{2, 3});
  mlir::MlirOp target = MakeBoundedArg(fb, {1, 4, 8, 8}, /*bound_dims=*/{2, 3});

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp bcast, BroadcastIfNeeded(mean, target));
  mlir::func::Return(fb, bcast);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  EXPECT_THAT(GetStaticShape(bcast), ElementsAre(1, 4, 8, 8));
  EXPECT_THAT(GetBoundedDims(bcast), ElementsAre(2, 3));
}

TEST(BroadcastIfNeeded, ExplicitBroadcastDimsMultipleBoundedResultDimensions) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {8, 8}, /*bound_dims=*/{0, 1});
  mlir::MlirOp target = MakeBoundedArg(fb, {8, 3, 8}, /*bound_dims=*/{0, 2});

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp bcast,
                          BroadcastIfNeeded(input, target, {0, 2}));
  mlir::func::Return(fb, bcast);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  EXPECT_THAT(GetStaticShape(bcast), ElementsAre(8, 3, 8));
  EXPECT_THAT(GetBoundedDims(bcast), ElementsAre(0, 2));
}

// A bounded dim broadcast to a static dim is still an error.
TEST(BroadcastIfNeeded, MultipleBoundedResultDimensionsBoundedToStaticFailure) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {4, 8}, /*bound_dims=*/{0});
  mlir::MlirOp target = MakeBoundedArg(fb, {8, 4, 8}, /*bound_dims=*/{0, 2});

  EXPECT_THAT(BroadcastIfNeeded(input, target, {1, 2}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("cannot mix bounded and static dimensions")));
}

// Moves a size-1 dim around two bounded dims: [1, 4, ?8, ?8] -> [4, ?8, ?8, 1].
TEST(Reshape, StaticAndBoundedDimsWithExplicitSizes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {1, 4, 8, 8}, /*bound_dims=*/{2, 3});
  const mlir::Type i32_type = fb.getOpBuilder().getI32Type();
  const mlir::stablehlo::Dimensions output_dims = {
      {.size = 4},
      {.size = 8, .boundOp = input.getValue(), .boundOpDim = 2},
      {.size = 8, .boundOp = input.getValue(), .boundOpDim = 3},
      {.size = 1},
  };
  const std::vector<mlir::MlirOp> output_sizes = {
      MakeScalarConstant(fb, 4, i32_type),
      mlir::stablehlo::GetDimensionSize(input, 2),
      mlir::stablehlo::GetDimensionSize(input, 3),
      MakeScalarConstant(fb, 1, i32_type),
  };

  mlir::MlirOp reshaped = Reshape(input, output_dims, output_sizes);
  mlir::func::Return(fb, reshaped);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  EXPECT_TRUE(
      reshaped.getValue().getDefiningOp<mlir::stablehlo::DynamicReshapeOp>())
      << DebugString(module.get());
  EXPECT_THAT(GetStaticShape(reshaped), ElementsAre(4, 8, 8, 1));
  EXPECT_THAT(GetBoundedDims(reshaped), ElementsAre(1, 2));
}

// Merges a static dim into a bounded dim, with the runtime size of the merged
// dim computed by the caller: [?8, ?8, 4] -> [?8, ?32].
TEST(Reshape, MergedBoundedDimWithExplicitSizes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {8, 8, 4}, /*bound_dims=*/{0, 1});
  const mlir::Type i32_type = fb.getOpBuilder().getI32Type();
  const mlir::stablehlo::Dimensions output_dims = {
      {.size = 8, .boundOp = input.getValue(), .boundOpDim = 0},
      {.size = 32, .boundOp = input.getValue()},
  };
  mlir::MlirOp dim1_size = mlir::stablehlo::GetDimensionSize(input, 1);
  mlir::MlirOp four = MakeScalarConstant(fb, 4, i32_type);
  const std::vector<mlir::MlirOp> output_sizes = {
      mlir::stablehlo::GetDimensionSize(input, 0),
      mlir::stablehlo::Mul(dim1_size, four),
  };

  mlir::MlirOp reshaped = Reshape(input, output_dims, output_sizes);
  mlir::func::Return(fb, reshaped);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  EXPECT_TRUE(
      reshaped.getValue().getDefiningOp<mlir::stablehlo::DynamicReshapeOp>())
      << DebugString(module.get());
  EXPECT_THAT(GetStaticShape(reshaped), ElementsAre(8, 32));
  EXPECT_THAT(GetBoundedDims(reshaped), ElementsAre(0, 1));
}

// Same reshape as StaticAndBoundedDimsWithExplicitSizes, with runtime sizes
// inferred from each dim's boundOp and boundOpDim.
TEST(Reshape, StaticAndBoundedDimsWithInferredRuntimeSizes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {1, 4, 8, 8}, /*bound_dims=*/{2, 3});
  const mlir::stablehlo::Dimensions output_dims = {
      {.size = 4},
      {.size = 8, .boundOp = input.getValue(), .boundOpDim = 2},
      {.size = 8, .boundOp = input.getValue(), .boundOpDim = 3},
      {.size = 1},
  };

  mlir::MlirOp reshaped = Reshape(input, output_dims);
  mlir::func::Return(fb, reshaped);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  auto dynamic_reshape =
      reshaped.getValue().getDefiningOp<mlir::stablehlo::DynamicReshapeOp>();
  ASSERT_TRUE(dynamic_reshape) << DebugString(module.get());
  EXPECT_THAT(GetStaticShape(reshaped), ElementsAre(4, 8, 8, 1));
  EXPECT_THAT(GetBoundedDims(reshaped), ElementsAre(1, 2));
  // The output shape operand holds one i32 size per result dim.
  EXPECT_EQ(mlir::cast<mlir::RankedTensorType>(
                dynamic_reshape.getOutputShape().getType())
                .getShape(),
            llvm::ArrayRef<int64_t>({4}));
}

TEST(GetStaticShape, ReturnsUpperBoundsForBoundedDims) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::func::FunctionBuilder fb(op_builder_utils_builder.get(), "main");
  mlir::MlirOp op = MakeBoundedArg(fb, {2, 13, 5}, /*bound_dims=*/{1});
  ASSERT_TRUE(GetTensorTypeOrDie(op).isDynamicDim(1));
  EXPECT_THAT(GetStaticShape(op), ElementsAre(2, 13, 5));
}

TEST(ValidateDynamicBoundsFitInt32,
     AllowsStaticAboveInt32MaxAndBoundedWithinInt32Max) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(
      fb, {int64_t{1} << 31, std::numeric_limits<int32_t>::max()},
      /*bound_dims=*/{1});
  EXPECT_THAT(ValidateDynamicBoundsFitInt32(input), IsOk());
}

TEST(ValidateDynamicBoundsFitInt32, RejectsBoundedDimAboveInt32Max) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input =
      MakeBoundedArg(fb, {4, int64_t{1} << 31}, /*bound_dims=*/{1});
  EXPECT_THAT(
      ValidateDynamicBoundsFitInt32(input),
      StatusIs(error::kInvalidArgument,
               HasSubstr("bounded dynamic dimension 1 upper bound 2147483648 "
                         "exceeds int32 maximum")));
}

TEST(MakeStaticAtBounds, BoundedDimsLiftedToStaticUpperBounds) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {2, 13, 5}, /*bound_dims=*/{1});
  StaticAtBounds static_operand = MakeStaticAtBounds(input);
  mlir::func::Return(fb, static_operand.op);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_TRUE(GetTensorTypeOrDie(static_operand.op).hasStaticShape());
  EXPECT_THAT(GetStaticShape(static_operand.op), ElementsAre(2, 13, 5));
  ASSERT_EQ(static_operand.runtime_sizes.size(), 3);
  EXPECT_FALSE(static_operand.runtime_sizes[0].has_value());
  ASSERT_TRUE(static_operand.runtime_sizes[1].has_value());
  EXPECT_FALSE(static_operand.runtime_sizes[2].has_value());
  auto set_size = static_operand.op.getValue()
                      .getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>();
  ASSERT_TRUE(set_size) << DebugString(module.get());
  EXPECT_EQ(set_size.getDimension(), 1);
}

TEST(RestoreDynamicDimSizes, RestoresBoundedDynamicDims) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {2, 13, 5}, /*bound_dims=*/{1});
  StaticAtBounds static_input = MakeStaticAtBounds(input);
  mlir::MlirOp restored =
      RestoreDynamicDimSizes(static_input.op, static_input.runtime_sizes);
  mlir::func::Return(fb, restored);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::RankedTensorType type = GetTensorTypeOrDie(restored);
  EXPECT_FALSE(type.isDynamicDim(0));
  EXPECT_TRUE(type.isDynamicDim(1));
  EXPECT_FALSE(type.isDynamicDim(2));
  EXPECT_THAT(GetStaticShape(restored), ElementsAre(2, 13, 5));
  const mlir::stablehlo::Dimensions dims = GetDimensions(restored);
  ASSERT_EQ(dims.size(), 3);
  EXPECT_FALSE(dims[0].boundOp.has_value());
  EXPECT_TRUE(dims[1].boundOp.has_value());
  EXPECT_FALSE(dims[2].boundOp.has_value());
  auto set_size =
      restored.getValue().getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>();
  ASSERT_TRUE(set_size) << DebugString(module.get());
  EXPECT_EQ(set_size.getDimension(), 1);
}

TEST(SetDividedDynamicDimSize, DividesBoundedDimAndLeavesStaticUnchanged) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp source = MakeBoundedArg(fb, {8, 32}, /*bound_dims=*/{1});
  mlir::MlirOp target = MakeBoundedArg(fb, {4, 16}, /*bound_dims=*/{});
  const mlir::stablehlo::Dimensions source_dims = GetDimensions(source);

  mlir::MlirOp unchanged = SetDividedDynamicDimSize(
      target, /*dim=*/0, source_dims[0], /*divisor=*/2);
  EXPECT_EQ(unchanged.getValue(), target.getValue());

  mlir::MlirOp divided = SetDividedDynamicDimSize(
      target, /*dim=*/1, source_dims[1], /*divisor=*/2);
  mlir::func::Return(fb, divided);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::RankedTensorType type = GetTensorTypeOrDie(divided);
  EXPECT_FALSE(type.isDynamicDim(0));
  EXPECT_TRUE(type.isDynamicDim(1));
  EXPECT_THAT(GetStaticShape(divided), ElementsAre(4, 16));
  auto set_size =
      divided.getValue().getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>();
  ASSERT_TRUE(set_size) << DebugString(module.get());
  EXPECT_EQ(set_size.getDimension(), 1);
  EXPECT_TRUE(set_size.getSize().getDefiningOp<mlir::stablehlo::DivOp>())
      << DebugString(module.get());
}

TEST(Slice, StaticInputCallsSliceDirectly) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {4, 6}, /*bound_dims=*/{});
  std::vector<std::optional<mlir::MlirOp>> out_runtime_sizes(2);
  mlir::MlirOp sliced =
      Slice(input, /*start_indices=*/{0, 0}, /*limit_indices=*/{4, 4},
            /*strides=*/{1, 1}, out_runtime_sizes);
  mlir::func::Return(fb, sliced);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_TRUE(GetTensorTypeOrDie(sliced).hasStaticShape());
  EXPECT_THAT(GetStaticShape(sliced), ElementsAre(4, 4));
  EXPECT_TRUE(sliced.getValue().getDefiningOp<mlir::stablehlo::SliceOp>())
      << DebugString(module.get());
}

TEST(Slice, BoundedDynamicInputRestoresRuntimeSizes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {2, 6, 4}, /*bound_dims=*/{0, 1});
  mlir::MlirOp batch_size = mlir::stablehlo::GetDimensionSize(input, 0);
  mlir::MlirOp row_size = mlir::stablehlo::GetDimensionSize(input, 1);
  mlir::MlirOp col_bound = MakeScalarConstant(fb, 4, mlir::ElementType::I32);
  mlir::MlirOp min_dim = mlir::stablehlo::Min(row_size, col_bound);
  std::vector<std::optional<mlir::MlirOp>> out_runtime_sizes = {
      batch_size, min_dim, std::nullopt};
  mlir::MlirOp sliced = Slice(input, /*start_indices=*/{0, 0, 0},
                              /*limit_indices=*/{2, 4, 4},
                              /*strides=*/{1, 1, 1}, out_runtime_sizes);
  mlir::func::Return(fb, sliced);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::RankedTensorType type = GetTensorTypeOrDie(sliced);
  EXPECT_TRUE(type.isDynamicDim(0));
  EXPECT_TRUE(type.isDynamicDim(1));
  EXPECT_FALSE(type.isDynamicDim(2));
  EXPECT_THAT(GetStaticShape(sliced), ElementsAre(2, 4, 4));
  auto set_size =
      sliced.getValue().getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>();
  ASSERT_TRUE(set_size) << DebugString(module.get());
  EXPECT_EQ(set_size.getDimension(), 1);
}

TEST(DynamicSlice, StaticInputCallsDynamicSliceDirectly) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {4, 6}, /*bound_dims=*/{});
  mlir::MlirOp zero = MakeScalarConstant(fb, 0, mlir::ElementType::I32);
  mlir::MlirOp two = MakeScalarConstant(fb, 2, mlir::ElementType::I32);
  mlir::MlirOp sliced = DynamicSlice(input, /*start_indices=*/{zero, two},
                                     /*slice_sizes=*/{4, 1});
  mlir::func::Return(fb, sliced);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_TRUE(GetTensorTypeOrDie(sliced).hasStaticShape());
  EXPECT_THAT(GetStaticShape(sliced), ElementsAre(4, 1));
  EXPECT_TRUE(
      sliced.getValue().getDefiningOp<mlir::stablehlo::DynamicSliceOp>())
      << DebugString(module.get());
}

TEST(DynamicSlice, BoundedDynamicInputPreservesFullBoundsAndDropsUnitSlice) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {4, 6, 8}, /*bound_dims=*/{0, 1, 2});
  mlir::MlirOp zero = MakeScalarConstant(fb, 0, mlir::ElementType::I32);
  mlir::MlirOp idx = MakeScalarConstant(fb, 2, mlir::ElementType::I32);
  mlir::MlirOp sliced = DynamicSlice(input, /*start_indices=*/{zero, idx, zero},
                                     /*slice_sizes=*/{4, 1, 8});
  mlir::func::Return(fb, sliced);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::RankedTensorType type = GetTensorTypeOrDie(sliced);
  EXPECT_TRUE(type.isDynamicDim(0));
  EXPECT_FALSE(type.isDynamicDim(1));
  EXPECT_TRUE(type.isDynamicDim(2));
  EXPECT_THAT(GetStaticShape(sliced), ElementsAre(4, 1, 8));

  auto set_dim2 =
      sliced.getValue().getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>();
  ASSERT_TRUE(set_dim2) << DebugString(module.get());
  EXPECT_EQ(set_dim2.getDimension(), 2);
  auto set_dim0 = set_dim2.getOperand()
                      .getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>();
  ASSERT_TRUE(set_dim0) << DebugString(module.get());
  EXPECT_EQ(set_dim0.getDimension(), 0);
  auto dyn_slice =
      set_dim0.getOperand().getDefiningOp<mlir::stablehlo::DynamicSliceOp>();
  ASSERT_TRUE(dyn_slice) << DebugString(module.get());
  EXPECT_EQ(dyn_slice.getOperand(), input.getValue());
}

TEST(BuildMaybeSlice, StaticDimTruncated) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {6, 5}, /*bound_dims=*/{});
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp sliced,
      BuildMaybeSlice(input, /*dimension=*/1, /*left_pad=*/-1,
                      /*right_pad=*/-2));
  mlir::func::Return(fb, sliced);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_TRUE(GetTensorTypeOrDie(sliced).hasStaticShape());
  EXPECT_THAT(GetStaticShape(sliced), ElementsAre(6, 2));
  EXPECT_TRUE(sliced.getValue().getDefiningOp<mlir::stablehlo::SliceOp>())
      << DebugString(module.get());
}

TEST(BuildMaybeSlice, BoundedDimTruncatedAtBoundAndRuntimeSize) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {6, 5}, /*bound_dims=*/{0, 1});
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp sliced,
      BuildMaybeSlice(input, /*dimension=*/1, /*left_pad=*/0,
                      /*right_pad=*/-1));
  mlir::func::Return(fb, sliced);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  // Both dimensions stay bounded, and the bound of dimension 1 shrinks.
  const mlir::stablehlo::Dimensions dims = GetDimensions(sliced);
  ASSERT_EQ(dims.size(), 2);
  EXPECT_EQ(dims[0].size, 6);
  EXPECT_TRUE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[1].size, 4);
  EXPECT_TRUE(dims[1].boundOp.has_value());
  // The runtime size of dimension 1 is the input runtime size minus 1, clamped
  // at 0.
  auto set_size =
      sliced.getValue().getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>();
  ASSERT_TRUE(set_size) << DebugString(module.get());
  EXPECT_EQ(set_size.getDimension(), 1);
  auto clamp = set_size.getSize().getDefiningOp<mlir::stablehlo::MaxOp>();
  ASSERT_TRUE(clamp) << DebugString(module.get());
  EXPECT_TRUE(clamp.getLhs().getDefiningOp<mlir::stablehlo::SubtractOp>())
      << DebugString(module.get());
}

TEST(BuildMaybeSlice, BoundedDimTruncatedOnBothSides) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {6, 5}, /*bound_dims=*/{1});
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp sliced,
      BuildMaybeSlice(input, /*dimension=*/1, /*left_pad=*/-1,
                      /*right_pad=*/-1));
  mlir::func::Return(fb, sliced);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::stablehlo::Dimensions dims = GetDimensions(sliced);
  ASSERT_EQ(dims.size(), 2);
  EXPECT_EQ(dims[0].size, 6);
  EXPECT_FALSE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[1].size, 3);
  EXPECT_TRUE(dims[1].boundOp.has_value());
  // The runtime size of dimension 1 shrinks by the truncation on both sides.
  auto set_size =
      sliced.getValue().getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>();
  ASSERT_TRUE(set_size) << DebugString(module.get());
  EXPECT_EQ(set_size.getDimension(), 1);
  auto clamp = set_size.getSize().getDefiningOp<mlir::stablehlo::MaxOp>();
  ASSERT_TRUE(clamp) << DebugString(module.get());
  auto shrunk = clamp.getLhs().getDefiningOp<mlir::stablehlo::SubtractOp>();
  ASSERT_TRUE(shrunk) << DebugString(module.get());
  auto truncation =
      shrunk.getRhs().getDefiningOp<mlir::stablehlo::ConstantOp>();
  ASSERT_TRUE(truncation) << DebugString(module.get());
  auto truncation_attr =
      mlir::dyn_cast<mlir::DenseIntElementsAttr>(truncation.getValue());
  ASSERT_TRUE(truncation_attr) << DebugString(module.get());
  EXPECT_EQ(truncation_attr.getSplatValue<int32_t>(), 2);
}

TEST(BuildMaybeSlice, StaticDimTruncatedToZeroLength) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {6, 5}, /*bound_dims=*/{});
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp sliced,
      BuildMaybeSlice(input, /*dimension=*/1, /*left_pad=*/-2,
                      /*right_pad=*/-3));
  mlir::func::Return(fb, sliced);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_THAT(GetStaticShape(sliced), ElementsAre(6, 0));
}

TEST(BuildMaybeSlice, OtherBoundedDimKept) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {6, 5}, /*bound_dims=*/{0});
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp sliced,
      BuildMaybeSlice(input, /*dimension=*/1, /*left_pad=*/-1,
                      /*right_pad=*/0));
  mlir::func::Return(fb, sliced);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::stablehlo::Dimensions dims = GetDimensions(sliced);
  ASSERT_EQ(dims.size(), 2);
  EXPECT_EQ(dims[0].size, 6);
  EXPECT_TRUE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[1].size, 4);
  EXPECT_FALSE(dims[1].boundOp.has_value());
}

TEST(BuildMaybeSlice, RejectsBoundedDimAboveInt32Max) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input =
      MakeBoundedArg(fb, {4, int64_t{1} << 31}, /*bound_dims=*/{1});
  EXPECT_THAT(
      BuildMaybeSlice(input, /*dimension=*/1, /*left_pad=*/-1,
                      /*right_pad=*/0)
          .status(),
      StatusIs(error::kInvalidArgument,
               HasSubstr("bounded dynamic dimension 1 upper bound 2147483648 "
                         "exceeds int32 maximum")));
}

TEST(ClampLike, StaticOperandEmitsClamp) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {4, 8}, /*bound_dims=*/{});
  mlir::MlirOp min = MakeConstantLike(input, -1.0);
  mlir::MlirOp max = MakeConstantLike(input, 1.0);
  mlir::MlirOp clamped = ClampLike(min, input, max);
  mlir::func::Return(fb, clamped);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_EQ(GetTensorTypeOrDie(clamped), GetTensorTypeOrDie(input));
  EXPECT_TRUE(clamped.getValue().getDefiningOp<mlir::stablehlo::ClampOp>())
      << DebugString(module.get());
}

TEST(ClampLike, BoundedOperandKeepsBounds) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {4, 8}, /*bound_dims=*/{0, 1});
  mlir::MlirOp min = MakeConstantLike(input, -1.0);
  mlir::MlirOp max = MakeConstantLike(input, 1.0);
  mlir::MlirOp clamped = ClampLike(min, input, max);
  mlir::func::Return(fb, clamped);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_EQ(GetTensorTypeOrDie(clamped), GetTensorTypeOrDie(input));
  auto min_op = clamped.getValue().getDefiningOp<mlir::stablehlo::MinOp>();
  ASSERT_TRUE(min_op) << DebugString(module.get());
  EXPECT_TRUE(min_op.getLhs().getDefiningOp<mlir::stablehlo::MaxOp>())
      << DebugString(module.get());
}

TEST(FillPastRuntimeSizes, ScalarFillValue) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {4, 8, 16}, /*bound_dims=*/{1});
  StaticAtBounds static_input = MakeStaticAtBounds(input);
  mlir::MlirOp fill_value =
      MakeScalarConstant(fb, -1.0f, fb.getOpBuilder().getF32Type());
  mlir::MlirOp filled = FillPastRuntimeSizes(static_input.op, fill_value,
                                             static_input.runtime_sizes);
  mlir::func::Return(fb, filled);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_TRUE(GetTensorTypeOrDie(filled).hasStaticShape());
  EXPECT_THAT(GetStaticShape(filled), ElementsAre(4, 8, 16));
  auto select_op = filled.getValue().getDefiningOp<mlir::stablehlo::SelectOp>();
  ASSERT_TRUE(select_op) << DebugString(module.get());
}

TEST(FillPastRuntimeSizes, SameShapeFillValue) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {4, 8}, /*bound_dims=*/{0});
  StaticAtBounds static_input = MakeStaticAtBounds(input);
  mlir::MlirOp fill_value =
      MakeConstant(fb, 0.0f, fb.getOpBuilder().getF32Type(), {4, 8});
  mlir::MlirOp filled = FillPastRuntimeSizes(static_input.op, fill_value,
                                             static_input.runtime_sizes);
  mlir::func::Return(fb, filled);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_TRUE(GetTensorTypeOrDie(filled).hasStaticShape());
  EXPECT_THAT(GetStaticShape(filled), ElementsAre(4, 8));
  auto select_op = filled.getValue().getDefiningOp<mlir::stablehlo::SelectOp>();
  ASSERT_TRUE(select_op) << DebugString(module.get());
}

TEST(FillPastRuntimeSizes, AllNulloptNoOp) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input =
      MakeConstant(fb, 1.0f, fb.getOpBuilder().getF32Type(), {4, 8});
  std::vector<std::optional<mlir::MlirOp>> runtime_sizes(2, std::nullopt);
  mlir::MlirOp fill_value =
      MakeScalarConstant(fb, 0.0f, fb.getOpBuilder().getF32Type());
  mlir::MlirOp filled = FillPastRuntimeSizes(input, fill_value, runtime_sizes);
  EXPECT_EQ(filled.getValue(), input.getValue());
}

TEST(ReshapeToStaticDimensions, SameShapeReturnsInput) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::func::FunctionBuilder fb(op_builder_utils_builder.get(), "main");
  mlir::MlirOp op = MakeBoundedArg(fb, {2, 13, 5}, /*bound_dims=*/{1});
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp reshaped,
                          ReshapeToStaticDimensions(op, {2, 13, 5}));
  EXPECT_EQ(reshaped.getValue(), op.getValue());
}

TEST(ReshapeToStaticDimensions, StaticShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::MlirOp op =
      MakeConstant(mb, 1.0f, mb.getOpBuilder().getF32Type(), {2, 3});
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp reshaped,
                          ReshapeToStaticDimensions(op, {6}));
  EXPECT_THAT(GetTensorTypeOrDie(reshaped).getShape(), ElementsAre(6));
}

TEST(ReshapeToStaticDimensions, CollapsePropagatesBoundedDim) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::func::FunctionBuilder fb(op_builder_utils_builder.get(), "main");
  mlir::MlirOp op = MakeBoundedArg(fb, {2, 13, 5}, /*bound_dims=*/{1});
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp reshaped,
                          ReshapeToStaticDimensions(op, {26, 5}));
  const mlir::stablehlo::Dimensions dims = GetDimensions(reshaped);
  ASSERT_EQ(dims.size(), 2);
  EXPECT_EQ(dims[0].size, 26);
  EXPECT_TRUE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[1].size, 5);
  EXPECT_FALSE(dims[1].boundOp.has_value());
}

TEST(ReshapeToStaticDimensions, ErrorExpandBoundedDimToMultiple) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::func::FunctionBuilder fb(op_builder_utils_builder.get(), "main");
  mlir::MlirOp op = MakeBoundedArg(fb, {10, 6}, /*bound_dims=*/{0});
  absl::StatusOr<mlir::MlirOp> reshaped =
      ReshapeToStaticDimensions(op, {2, 5, 6});
  ASSERT_FALSE(reshaped.ok());
  EXPECT_EQ(reshaped.status().code(), error::kInvalidArgument);
}

TEST(ReshapeToStaticDimensions, ErrorExpandBoundedDimOnlyToUnitDims) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::func::FunctionBuilder fb(op_builder_utils_builder.get(), "main");
  mlir::MlirOp op = MakeBoundedArg(fb, {4, 1}, /*bound_dims=*/{1});
  const absl::StatusOr<mlir::MlirOp> reshaped =
      ReshapeToStaticDimensions(op, {4, 1, 1});
  EXPECT_THAT(
      reshaped.status(),
      StatusIs(error::kInvalidArgument,
               HasSubstr("maps only to unit output dimensions [1, 2]")));
  ExpectRaisedAsC10Error(reshaped.status());
}

// Returns the stablehlo.iota op that produces `op`, looking through any
// set_dimension_size ops applied to it.
mlir::stablehlo::IotaOp GetUnderlyingIota(mlir::MlirOp op) {
  mlir::Value value = op.getValue();
  while (auto set_size =
             value.getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>()) {
    value = set_size.getOperand();
  }
  return value.getDefiningOp<mlir::stablehlo::IotaOp>();
}

TEST(Iota, StaticShapeUsesReferenceElementTypeByDefault) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::MlirOp reference =
      MakeConstant(mb, 1.0f, mb.getOpBuilder().getF32Type(), {2, 3, 4});

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp iota,
                          Iota(reference, /*iota_dimension=*/1));

  const mlir::RankedTensorType type = GetTensorTypeOrDie(iota);
  EXPECT_TRUE(type.hasStaticShape());
  EXPECT_THAT(type.getShape(), ElementsAre(2, 3, 4));
  EXPECT_TRUE(type.getElementType().isF32());
  mlir::stablehlo::IotaOp iota_op =
      iota.getValue().getDefiningOp<mlir::stablehlo::IotaOp>();
  ASSERT_TRUE(iota_op);
  EXPECT_EQ(iota_op.getIotaDimension(), 1);
}

TEST(Iota, StaticShapeUsesRequestedElementType) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::MlirOp reference =
      MakeConstant(mb, 1.0f, mb.getOpBuilder().getF32Type(), {2, 3});

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp iota,
      Iota(reference, /*iota_dimension=*/0, mb.getOpBuilder().getI32Type()));

  const mlir::RankedTensorType type = GetTensorTypeOrDie(iota);
  EXPECT_THAT(type.getShape(), ElementsAre(2, 3));
  EXPECT_TRUE(type.getElementType().isSignlessInteger(32));
}

TEST(Iota, BoundedDimsArePropagated) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp reference = MakeBoundedArg(fb, {2, 13, 5}, /*bound_dims=*/{1});

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp iota,
      Iota(reference, /*iota_dimension=*/2, fb.getOpBuilder().getI32Type()));
  mlir::func::Return(fb, iota);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  // The result is bounded in the same dimension as the reference, with the
  // reference's upper bound.
  const mlir::RankedTensorType type = GetTensorTypeOrDie(iota);
  EXPECT_FALSE(type.isDynamicDim(0));
  EXPECT_TRUE(type.isDynamicDim(1));
  EXPECT_FALSE(type.isDynamicDim(2));
  EXPECT_TRUE(type.getElementType().isSignlessInteger(32));
  EXPECT_THAT(GetStaticShape(iota), ElementsAre(2, 13, 5));
  const mlir::stablehlo::Dimensions dims = GetDimensions(iota);
  ASSERT_EQ(dims.size(), 3);
  EXPECT_FALSE(dims[0].boundOp.has_value());
  EXPECT_TRUE(dims[1].boundOp.has_value());
  EXPECT_FALSE(dims[2].boundOp.has_value());

  // The iota itself is static at the bound, and the runtime size is applied
  // with set_dimension_size.
  auto set_size =
      iota.getValue().getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>();
  ASSERT_TRUE(set_size) << DebugString(module.get());
  EXPECT_EQ(set_size.getDimension(), 1);
  mlir::stablehlo::IotaOp iota_op = GetUnderlyingIota(iota);
  ASSERT_TRUE(iota_op) << DebugString(module.get());
  EXPECT_TRUE(iota_op.getType().hasStaticShape());
  EXPECT_THAT(iota_op.getType().getShape(), ElementsAre(2, 13, 5));
  EXPECT_EQ(iota_op.getIotaDimension(), 2);
}

TEST(Iota, MultipleBoundedDimsArePropagated) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp reference =
      MakeBoundedArg(fb, {4, 8, 16}, /*bound_dims=*/{0, 2});

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp iota,
                          Iota(reference, /*iota_dimension=*/0));
  mlir::func::Return(fb, iota);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::RankedTensorType type = GetTensorTypeOrDie(iota);
  EXPECT_TRUE(type.isDynamicDim(0));
  EXPECT_FALSE(type.isDynamicDim(1));
  EXPECT_TRUE(type.isDynamicDim(2));
  EXPECT_THAT(GetStaticShape(iota), ElementsAre(4, 8, 16));
  int num_set_sizes = 0;
  module->walk([&](mlir::stablehlo::SetDimensionSizeOp) { ++num_set_sizes; });
  // Two from MakeBoundedArg on the reference, two from Iota.
  EXPECT_EQ(num_set_sizes, 4);
}

TEST(Iota, NegativeDimensionCountsFromTheEnd) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::MlirOp reference =
      MakeConstant(mb, 1.0f, mb.getOpBuilder().getF32Type(), {2, 3, 4});

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp last,
                          Iota(reference, /*iota_dimension=*/-1));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp first,
                          Iota(reference, /*iota_dimension=*/-3));

  mlir::stablehlo::IotaOp last_op = GetUnderlyingIota(last);
  mlir::stablehlo::IotaOp first_op = GetUnderlyingIota(first);
  ASSERT_TRUE(last_op);
  ASSERT_TRUE(first_op);
  EXPECT_EQ(last_op.getIotaDimension(), 2);
  EXPECT_EQ(first_op.getIotaDimension(), 0);
}

TEST(Iota, NegativeDimensionWithBoundedDims) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::func::FunctionBuilder fb(op_builder_utils_builder.get(), "main");
  mlir::MlirOp reference = MakeBoundedArg(fb, {2, 13, 5}, /*bound_dims=*/{1});

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp iota,
                          Iota(reference, /*iota_dimension=*/-2));

  mlir::stablehlo::IotaOp iota_op = GetUnderlyingIota(iota);
  ASSERT_TRUE(iota_op);
  EXPECT_EQ(iota_op.getIotaDimension(), 1);
  EXPECT_TRUE(GetTensorTypeOrDie(iota).isDynamicDim(1));
}

class IotaOutOfBoundsTest : public testing::TestWithParam<int64_t> {};

TEST_P(IotaOutOfBoundsTest, ReturnsInvalidArgument) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::MlirOp reference =
      MakeConstant(mb, 1.0f, mb.getOpBuilder().getF32Type(), {2, 3, 4});

  absl::StatusOr<mlir::MlirOp> iota = Iota(reference, GetParam());

  ASSERT_FALSE(iota.ok());
  EXPECT_EQ(iota.status().code(), error::kInvalidArgument);
  EXPECT_EQ(iota.status().message(), absl::StrCat("iota_dimension ", GetParam(),
                                                  " out of bounds for rank 3"));
}

INSTANTIATE_TEST_SUITE_P(IotaOutOfBoundsTests, IotaOutOfBoundsTest,
                         testing::Values(3, 10, -4, -10));

// Helper for Broadcast tests.
struct BroadcastTestResult {
  absl::StatusOr<mlir::MlirOp> broadcasted_op;
  mlir::OwningOpRef<mlir::ModuleOp> module;
};
BroadcastTestResult BuildBroadcastGraph(
    Dimensions input_shape, Dimensions output_shape, Dimensions bcast_dims,
    OpBuilderUtilsBuilder& op_builder_utils_builder) {
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::OpBuilder& op_builder = fb.getOpBuilder();

  // Make op of shape [input_shape]
  auto arg = mlir::func::Argument(
      fb, mlir::RankedTensorType::get(input_shape, op_builder.getF32Type()));

  auto broadcasted = Broadcast(arg, output_shape, bcast_dims);
  if (broadcasted.ok()) {
    mlir::func::Return(fb, *broadcasted);
  }
  return {broadcasted, mb.build()};
}

struct BroadcastParams {
  std::string test_name;
  Dimensions input_shape;
  Dimensions output_shape;
  Dimensions bcast_dims;
  Dimensions expected_output_shape;
};

class BroadcastTest : public testing::TestWithParam<BroadcastParams> {};

TEST_P(BroadcastTest, ValidBroadcast) {
  const auto& params = GetParam();
  OpBuilderUtilsBuilder op_builder_utils_builder;
  BroadcastTestResult result =
      BuildBroadcastGraph(params.input_shape, params.output_shape,
                          params.bcast_dims, op_builder_utils_builder);
  TT_ASSERT_OK_AND_ASSIGN(auto broadcasted_op, result.broadcasted_op);

  auto result_type =
      mlir::dyn_cast<mlir::RankedTensorType>(broadcasted_op.getType());
  ASSERT_TRUE(result_type);
  EXPECT_THAT(result_type.getShape(),
              testing::ElementsAreArray(params.expected_output_shape));
  std::cout << "module: " << DebugString(result.module.get()) << "\n";
}

INSTANTIATE_TEST_SUITE_P(
    BroadcastTests, BroadcastTest,
    testing::ValuesIn<BroadcastParams>({
        {"Scalar",
         /*input_shape=*/{},
         /*output_shape=*/{2, 3},
         /*bcast_dims=*/{},
         /*expected_output_shape=*/{2, 3}},
        {"Dim3To2x3",
         /*input_shape=*/{3},
         /*output_shape=*/{2, 3},
         /*bcast_dims=*/{1},
         /*expected_output_shape=*/{2, 3}},
        {"1x3To2x3",
         /*input_shape=*/{1, 3},
         /*output_shape=*/{2, 3},
         /*bcast_dims=*/{0, 1},
         /*expected_output_shape=*/{2, 3}},
        {"8x10x128_To_1x8x2x10x128",
         /*input_shape=*/{8, 10, 128},
         /*output_shape=*/{1, 8, 2, 10, 128},
         /*bcast_dims=*/{1, 3, 4},
         /*expected_output_shape=*/{1, 8, 2, 10, 128}},
    }),
    [](const testing::TestParamInfo<BroadcastTest::ParamType>& info) {
      return info.param.test_name;
    });

TEST(BroadcastTest, InvalidRank) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  BroadcastTestResult result =
      BuildBroadcastGraph(/*input_shape=*/{2, 1}, /*output_shape=*/{2},
                          /*bcast_dims=*/{}, op_builder_utils_builder);
  ASSERT_FALSE(result.broadcasted_op.ok());
  EXPECT_EQ(result.broadcasted_op.status().code(), error::kInvalidArgument);
  EXPECT_THAT(result.broadcasted_op.status().message(),
              testing::HasSubstr("must not be more than output rank"));
}

// Helper for DynamicBroadcast tests.
struct DynamicBroadcastTestResult {
  absl::StatusOr<mlir::MlirOp> broadcasted_op;
  mlir::OwningOpRef<mlir::ModuleOp> module;
};
DynamicBroadcastTestResult BuildDynamicBroadcastGraph(
    Dimensions bounded_input_shape, absl::Span<const int64_t> bound_dims,
    Dimensions output_shape, Dimensions bcast_dims,
    OpBuilderUtilsBuilder& op_builder_utils_builder) {
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::OpBuilder& op_builder = fb.getOpBuilder();

  // Make op of shape [bounded_input_shape]
  auto arg = mlir::func::Argument(
      fb, mlir::RankedTensorType::get(bounded_input_shape,
                                      op_builder.getF32Type()));
  auto bounded_op = arg;
  for (int64_t bound_dim : bound_dims) {
    auto size = mlir::func::Argument(
        fb, mlir::RankedTensorType::get({}, op_builder.getI32Type()));
    bounded_op =
        mlir::stablehlo::SetDimensionSize(bounded_op, size, /*dim=*/bound_dim);
  }

  auto broadcasted = Broadcast(bounded_op, output_shape, bcast_dims);
  if (broadcasted.ok()) {
    mlir::func::Return(fb, *broadcasted);
  }
  return {broadcasted, mb.build()};
}

struct DynamicBroadcastParams {
  std::string test_name;
  Dimensions bounded_input_shape;
  Dimensions bound_dims;
  Dimensions output_shape;
  Dimensions bcast_dims;
  Dimensions expected_bounded_output_shape;
  std::vector<bool> expected_output_bounded;
};

class DynamicBroadcastTest
    : public testing::TestWithParam<DynamicBroadcastParams> {};

TEST_P(DynamicBroadcastTest, ValidBroadcast) {
  const auto& params = GetParam();
  OpBuilderUtilsBuilder op_builder_utils_builder;
  DynamicBroadcastTestResult result = BuildDynamicBroadcastGraph(
      params.bounded_input_shape, params.bound_dims, params.output_shape,
      params.bcast_dims, op_builder_utils_builder);
  TT_ASSERT_OK_AND_ASSIGN(auto broadcasted_op, result.broadcasted_op);

  // Check that the broadcasted op has proper bounded dynamic dimensions.
  mlir::stablehlo::Dimensions broadcasted_dims = GetDimensions(broadcasted_op);
  for (int i = 0; i < params.expected_bounded_output_shape.size(); ++i) {
    ASSERT_EQ(broadcasted_dims[i].size,
              params.expected_bounded_output_shape[i]);
    ASSERT_EQ(broadcasted_dims[i].boundOp.has_value(),
              params.expected_output_bounded[i]);
  }
  std::cout << "module: " << DebugString(result.module.get()) << "\n";
}

INSTANTIATE_TEST_SUITE_P(
    DynamicBroadcastTests, DynamicBroadcastTest,
    testing::ValuesIn<DynamicBroadcastParams>({
        {"Bcast10to2x10",  // ? -> 2x?
         /*bounded_input_shape=*/{10},
         /*bound_dims=*/{0},
         /*output_shape=*/{2, 10},
         /*bcast_dims=*/{1},
         /*expected_bounded_output_shape=*/{2, 10},
         /*expected_output_bounded=*/{false, true}},
        {"Bcast1x10to2x10",  // ?x10 -> 2x10
         /*bounded_input_shape=*/{1, 10},
         /*bound_dims=*/{1},
         /*output_shape=*/{2, 10},
         /*bcast_dims=*/{0, 1},
         /*expected_bounded_output_shape=*/{2, 10},
         /*expected_output_bounded=*/{false, true}},
        {"Bcast10x1to10x5",  // 10x? -> 10x5
         /*bounded_input_shape=*/{10, 1},
         /*bound_dims=*/{0},
         /*output_shape=*/{10, 5},
         /*bcast_dims=*/{0, 1},
         /*expected_bounded_output_shape=*/{10, 5},
         /*expected_output_bounded=*/{true, false}},
        {"Bcast8x10x128to1x8x2x10x3x128",  // 8x?x128 -> 1x8x2x?x3x128
         /*bounded_input_shape=*/{8, 100, 128},
         /*bound_dims=*/{1},
         /*output_shape=*/{1, 8, 2, 10, 3, 128},
         /*bcast_dims=*/{1, 3, 5},
         /*expected_bounded_output_shape=*/{1, 8, 2, 100, 3, 128},
         /*expected_output_bounded=*/{false, false, false, true, false, false}},
    }),
    [](const testing::TestParamInfo<DynamicBroadcastTest::ParamType>& info) {
      return info.param.test_name;
    });

TEST(OpBuilderUtils, SerializeBytecode) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::func::Return(fb, {});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  TT_ASSERT_OK_AND_ASSIGN(std::string bytecode,
                          SerializeBytecode(module.get()));

  // Check for the MLIR magic string that denotes bytecode.
  EXPECT_THAT(bytecode, testing::HasSubstr("\x4D\x4C\xEF\x52"));
}

TEST(OpBuilderUtils, SerializePortableArtifact) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::func::Return(fb, {});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  TT_ASSERT_OK_AND_ASSIGN(std::string artifact,
                          SerializePortableArtifact(module.get()));

  // Check for the MLIR magic string that denotes bytecode.
  EXPECT_THAT(artifact, testing::HasSubstr("\x4D\x4C\xEF\x52"));
  // Check for the StableHLO_v1 producer string to indicate versioned StableHLO.
  EXPECT_THAT(artifact, testing::HasSubstr("StableHLO_v1."));
}

TEST(OpBuilderUtils, MakeZeroSizedTensor_MlirType_DefaultShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  TT_ASSERT_OK_AND_ASSIGN(
      auto op, MakeZeroSizedTensor(builder, op_builder.getF32Type()));
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(op.getType());
  ASSERT_TRUE(type);
  EXPECT_TRUE(type.getElementType().isF32());
  EXPECT_THAT(type.getShape(), ElementsAre(0));
}

TEST(OpBuilderUtils, MakeZeroSizedTensor_MlirType_CustomShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  TT_ASSERT_OK_AND_ASSIGN(
      auto op,
      MakeZeroSizedTensor(builder, op_builder.getI32Type(), {2, 0, 3}));
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(op.getType());
  ASSERT_TRUE(type);
  EXPECT_TRUE(type.getElementType().isSignlessInteger(32));
  EXPECT_THAT(type.getShape(), ElementsAre(2, 0, 3));
}

TEST(OpBuilderUtils, MakeZeroSizedTensor_MlirType_InvalidShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  auto op_or = MakeZeroSizedTensor(builder, op_builder.getI32Type(), {2, 1, 3});
  EXPECT_FALSE(op_or.ok());
  EXPECT_EQ(op_or.status().code(), error::kInvalidArgument);
  EXPECT_THAT(
      op_or.status().message(),
      testing::HasSubstr("must contain at least one dimension of size 0"));
}

TEST(OpBuilderUtils, MakeZeroSizedTensor_MlirElementType_DefaultShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();

  TT_ASSERT_OK_AND_ASSIGN(auto op,
                          MakeZeroSizedTensor(builder, mlir::ElementType::F32));
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(op.getType());
  ASSERT_TRUE(type);
  EXPECT_TRUE(type.getElementType().isF32());
  EXPECT_THAT(type.getShape(), ElementsAre(0));
}

TEST(OpBuilderUtils, MakeZeroSizedTensor_MlirElementType_CustomShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();

  TT_ASSERT_OK_AND_ASSIGN(
      auto op, MakeZeroSizedTensor(builder, mlir::ElementType::I32, {2, 0, 3}));
  auto type = mlir::dyn_cast<mlir::RankedTensorType>(op.getType());
  ASSERT_TRUE(type);
  EXPECT_TRUE(type.getElementType().isSignlessInteger(32));
  EXPECT_THAT(type.getShape(), ElementsAre(2, 0, 3));
}

TEST(OpBuilderUtils, MakeZeroSizedTensor_MlirElementType_InvalidShape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();

  auto op_or = MakeZeroSizedTensor(builder, mlir::ElementType::I32, {2, 1, 3});
  EXPECT_FALSE(op_or.ok());
  EXPECT_EQ(op_or.status().code(), error::kInvalidArgument);
  EXPECT_THAT(
      op_or.status().message(),
      testing::HasSubstr("must contain at least one dimension of size 0"));
}

TEST(OpBuilderUtils, GetBatchDimensions) {
  EXPECT_THAT(GetBatchDimensions(0, 0), ElementsAre());
  EXPECT_THAT(GetBatchDimensions(1, 0), ElementsAre());
  EXPECT_THAT(GetBatchDimensions(2, 0), ElementsAre(1));
  EXPECT_THAT(GetBatchDimensions(2, 1), ElementsAre(0));
  EXPECT_THAT(GetBatchDimensions(3, 1), ElementsAre(0, 2));
  EXPECT_THAT(GetBatchDimensions(4, 2), ElementsAre(0, 1, 3));
}

TEST(OpBuilderUtils, SliceBatchDimensions_NoSliceNeeded) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  const mlir::MlirOp self =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {3, 4});
  const mlir::RankedTensorType index_type =
      mlir::RankedTensorType::get({3, 2}, op_builder.getI64Type());

  const mlir::MlirOp sliced = SliceBatchDimensions(self, /*dim=*/1, index_type);
  const mlir::RankedTensorType sliced_type = GetTensorTypeOrDie(sliced);
  EXPECT_THAT(sliced_type.getShape(), ElementsAre(3, 4));
}

TEST(OpBuilderUtils, SliceBatchDimensions_SliceNeeded) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  const mlir::MlirOp self =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {4, 5});
  const mlir::RankedTensorType index_type =
      mlir::RankedTensorType::get({2, 3}, op_builder.getI64Type());

  const mlir::MlirOp sliced = SliceBatchDimensions(self, /*dim=*/1, index_type);
  const mlir::RankedTensorType sliced_type = GetTensorTypeOrDie(sliced);
  EXPECT_THAT(sliced_type.getShape(), ElementsAre(2, 5));
}

TEST(OpBuilderUtils, SliceBatchDimensions_ZeroDimBatch) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::MlirBuilder& builder = op_builder_utils_builder.get();
  mlir::OpBuilder& op_builder = builder.getOpBuilder();

  const mlir::MlirOp self =
      MakeConstant(builder, 1.0f, op_builder.getF32Type(), {3, 5});
  const mlir::RankedTensorType index_type =
      mlir::RankedTensorType::get({0, 2}, op_builder.getI64Type());

  const mlir::MlirOp sliced = SliceBatchDimensions(self, /*dim=*/1, index_type);
  const mlir::RankedTensorType sliced_type = GetTensorTypeOrDie(sliced);
  EXPECT_THAT(sliced_type.getShape(), ElementsAre(0, 5));
}

TEST(OpBuilderUtils, Squeeze_PreservesBoundedDynamism) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::OpBuilder& op_builder = fb.getOpBuilder();

  // Create bounded input tensor of shape [1, 2, ?] with bound 10 on dim 2:
  // tensor<1x2x?xf32, #stablehlo.type_extensions<bounds = [?, ?, 10]>>
  const auto bounds_attr = mlir::DenseI64ArrayAttr::get(
      op_builder.getContext(),
      {mlir::ShapedType::kDynamic, mlir::ShapedType::kDynamic, int64_t{10}});
  const auto encoding = mlir::stablehlo::TypeExtensionsAttr::get(
      op_builder.getContext(), bounds_attr);
  const auto input_type = mlir::RankedTensorType::get(
      {1, 2, mlir::ShapedType::kDynamic}, op_builder.getF32Type(), encoding);
  const auto input = mlir::func::Argument(fb, input_type);

  // Squeeze static dimension 0.
  TT_ASSERT_OK_AND_ASSIGN(const mlir::MlirOp squeezed, Squeeze(input, {0}));

  const mlir::RankedTensorType result_type = GetTensorTypeOrDie(squeezed);
  EXPECT_EQ(result_type.getRank(), 2);
  EXPECT_TRUE(result_type.isDynamicDim(1));

  // Verify that the bounds attribute is preserved on the squeezed output.
  const auto result_encoding =
      mlir::dyn_cast_or_null<mlir::stablehlo::TypeExtensionsAttr>(
          result_type.getEncoding());
  ASSERT_NE(result_encoding, nullptr);
  EXPECT_THAT(result_encoding.getBounds(),
              ElementsAre(mlir::ShapedType::kDynamic, int64_t{10}));

  // Verify that GetDimensions sees the bounded dimension with bound 10.
  const mlir::stablehlo::Dimensions dims = GetDimensions(squeezed);
  ASSERT_EQ(dims.size(), 2);
  EXPECT_EQ(dims[0].size, 2);
  EXPECT_FALSE(dims[0].boundOp.has_value());
  EXPECT_EQ(dims[1].size, 10);
  EXPECT_TRUE(dims[1].boundOp.has_value());
}

TEST(Reshape, DispatchesStaticAndDynamicReshapeForMultiBoundedModule) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");

  // Simulate keepdim restoration: [<=20, <=10, <=15] reduced over dim 1 gives
  // [<=20, <=15], reshaped back to [<=20, 1, <=15].
  mlir::MlirOp full = MakeBoundedArg(fb, {20, 10, 15}, {0, 1, 2});
  mlir::MlirOp reduced = MakeBoundedArg(fb, {20, 15}, {0, 1});
  mlir::stablehlo::Dimensions keepdim_dims = GetDimensions(full);
  keepdim_dims[1] = {1};
  mlir::MlirOp kept = Reshape(reduced, keepdim_dims);
  EXPECT_TRUE(
      kept.getValue().getDefiningOp<mlir::stablehlo::DynamicReshapeOp>());

  const mlir::stablehlo::Dimensions kept_dims = GetDimensions(kept);
  ASSERT_EQ(kept_dims.size(), 3);
  EXPECT_EQ(kept_dims[0].size, 20);
  EXPECT_TRUE(kept_dims[0].boundOp.has_value());
  EXPECT_EQ(kept_dims[1].size, 1);
  EXPECT_FALSE(kept_dims[1].boundOp.has_value());
  EXPECT_EQ(kept_dims[2].size, 15);
  EXPECT_TRUE(kept_dims[2].boundOp.has_value());

  // Non-unit-dim reshape: split trailing static dim 6 into [2, 3] alongside
  // multiple bounded dims [<=20, <=15, 6] -> [<=20, <=15, 2, 3].
  mlir::MlirOp with_static = MakeBoundedArg(fb, {20, 15, 6}, {0, 1});
  mlir::stablehlo::Dimensions split_dims = GetDimensions(with_static);
  split_dims.pop_back();
  split_dims.push_back({2});
  split_dims.push_back({3});
  mlir::MlirOp split = Reshape(with_static, split_dims);
  EXPECT_TRUE(
      split.getValue().getDefiningOp<mlir::stablehlo::DynamicReshapeOp>());
  const mlir::stablehlo::Dimensions split_out_dims = GetDimensions(split);
  ASSERT_EQ(split_out_dims.size(), 4);
  EXPECT_EQ(split_out_dims[0].size, 20);
  EXPECT_TRUE(split_out_dims[0].boundOp.has_value());
  EXPECT_EQ(split_out_dims[1].size, 15);
  EXPECT_TRUE(split_out_dims[1].boundOp.has_value());
  EXPECT_EQ(split_out_dims[2].size, 2);
  EXPECT_FALSE(split_out_dims[2].boundOp.has_value());
  EXPECT_EQ(split_out_dims[3].size, 3);
  EXPECT_FALSE(split_out_dims[3].boundOp.has_value());

  // Single non-degenerate bounded dim uses static stablehlo.reshape.
  mlir::MlirOp single_bounded = MakeBoundedArg(fb, {20, 6}, {0});
  mlir::stablehlo::Dimensions single_split = GetDimensions(single_bounded);
  single_split.pop_back();
  single_split.push_back({2});
  single_split.push_back({3});
  mlir::MlirOp single_reshaped = Reshape(single_bounded, single_split);
  EXPECT_TRUE(
      single_reshaped.getValue().getDefiningOp<mlir::stablehlo::ReshapeOp>());

  // Squeeze and Unsqueeze with multiple bounded dimensions and a degenerate
  // middle bounded dimension [<=20, <=1, <=15] also produce valid StableHLO.
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp squeezed, Squeeze(kept, {1}));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp unsqueezed, Unsqueeze(squeezed, 1));
  mlir::MlirOp degen = MakeBoundedArg(fb, {20, 1, 15}, {1});
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp degen_unsq, Unsqueeze(degen, 1));
  EXPECT_TRUE(
      degen_unsq.getValue().getDefiningOp<mlir::stablehlo::DynamicReshapeOp>());

  const mlir::stablehlo::Dimensions degen_dims = GetDimensions(degen_unsq);
  ASSERT_EQ(degen_dims.size(), 4);
  EXPECT_FALSE(degen_dims[1].boundOp.has_value());
  EXPECT_TRUE(degen_dims[2].boundOp.has_value());
  EXPECT_EQ(degen_dims[2].size, 1);

  mlir::MlirOp unit_2d = MakeBoundedArg(fb, {1, 1}, {});
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp scalar_squeezed,
                          Squeeze(unit_2d, {0, 1}));
  EXPECT_TRUE(
      scalar_squeezed.getValue().getDefiningOp<mlir::stablehlo::ReshapeOp>());
  EXPECT_EQ(
      mlir::cast<mlir::RankedTensorType>(scalar_squeezed.getType()).getRank(),
      0);

  mlir::MlirOp bounded_scalar = Reshape(MakeBoundedArg(fb, {1}, {0}), {});
  EXPECT_TRUE(
      bounded_scalar.getValue().getDefiningOp<mlir::stablehlo::ReshapeOp>());
  EXPECT_EQ(
      mlir::cast<mlir::RankedTensorType>(bounded_scalar.getType()).getRank(),
      0);

  mlir::func::Return(fb, {unsqueezed, split, single_reshaped, degen_unsq,
                          scalar_squeezed, bounded_scalar});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

struct SingleBoundedReshapeParams {
  std::string test_name;
  Dimensions in_shape;
  Dimensions in_bounded_dims;
  Dimensions out_shape;
  Dimensions out_bounded_dims;
  bool expect_dynamic = false;
};

class SingleBoundedReshapeTest
    : public testing::TestWithParam<SingleBoundedReshapeParams> {};

TEST_P(SingleBoundedReshapeTest, SelectsStaticOrDynamicReshape) {
  const auto& params = GetParam();
  OpBuilderUtilsBuilder builder;
  mlir::ModuleBuilder& mb = builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");

  mlir::MlirOp input =
      MakeBoundedArg(fb, params.in_shape, params.in_bounded_dims);
  mlir::stablehlo::Dimensions out_dims;
  if (params.out_bounded_dims.empty()) {
    for (int64_t size : params.out_shape) {
      out_dims.push_back({.size = size});
    }
  } else {
    out_dims = GetDimensions(
        MakeBoundedArg(fb, params.out_shape, params.out_bounded_dims));
  }
  mlir::MlirOp reshaped = Reshape(input, out_dims);
  EXPECT_EQ(static_cast<bool>(
                reshaped.getValue()
                    .getDefiningOp<mlir::stablehlo::DynamicReshapeOp>()),
            params.expect_dynamic);
  EXPECT_EQ(GetStaticShape(reshaped), params.out_shape);
  EXPECT_EQ(GetBoundedDims(reshaped), params.out_bounded_dims);

  mlir::func::Return(fb, {reshaped});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

INSTANTIATE_TEST_SUITE_P(
    SingleBoundedReshapeTests, SingleBoundedReshapeTest,
    testing::ValuesIn<SingleBoundedReshapeParams>({
        {"SplitNonOuter", {640}, {0}, {5, 128}, {1}, true},
        {"SplitLeading", {640}, {0}, {128, 5}, {0}, true},
        {"CombineSplit", {4, 6}, {0}, {12, 2}, {0}, true},
        {"StaticUnitSqueezed", {1, 4}, {1}, {4}, {0}, false},
        {"SamePrefixProduct", {2, 3, 4}, {2}, {6, 4}, {1}, false},
        {"DifferentPrefixProduct", {2, 4, 3}, {1}, {6, 4}, {1}, true},
        {"LeadingZeroDim", {0, 4}, {1}, {0, 1, 4}, {2}, true},
        {"TrailingZeroDim", {4, 0}, {0}, {4, 1, 0}, {0}, true},
        {"OverflowingPrefixProduct",
         {1'000'000'000, 1'000'000'000, 10, 4},
         {3},
         {10, 1'000'000'000, 1'000'000'000, 4},
         {3},
         true},
        {"UnboundedOutputDims", {4}, {0}, {4}, {}, false},
        {"DegenerateBoundOneToUnboundedOutputDims", {1}, {0}, {1}, {}, false},
    }),
    [](const testing::TestParamInfo<SingleBoundedReshapeParams>& info) {
      return info.param.test_name;
    });

TEST(Flatten, BoundedUpperBoundUsesInt64Product) {
  OpBuilderUtilsBuilder builder;
  mlir::ModuleBuilder& mb = builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp large_bounded = MakeBoundedArg(fb, {65536, 65536}, {0});
  mlir::MlirOp flattened = Flatten(large_bounded);
  EXPECT_THAT(GetStaticShape(flattened), ElementsAre(int64_t{65536} * 65536));
  EXPECT_THAT(GetBoundedDims(flattened), ElementsAre(0));
  mlir::func::Return(fb, {flattened});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}
// A convolution of operands and result with configurable dimension numbers and
// optional result_dims. Operand shapes are the bounds of their bounded
// dimensions.
struct ConvolutionLikeParams {
  std::string test_name;
  Dimensions lhs_shape;
  Dimensions lhs_bounded_dims;
  Dimensions rhs_shape;
  Dimensions rhs_bounded_dims;
  int64_t input_batch_dim = 0;
  int64_t input_feature_dim = 1;
  int64_t kernel_input_feature_dim = 1;
  int64_t kernel_output_feature_dim = 0;
  int64_t output_batch_dim = 0;
  int64_t output_feature_dim = 1;
  // Window attributes, absent if empty.
  Dimensions strides;
  // Low and high padding of each spatial dimension.
  Dimensions padding;
  Dimensions lhs_dilation;
  Dimensions rhs_dilation;
  bool window_reversal = false;
  int64_t feature_group_count = 1;
  int64_t batch_group_count = 1;
  // Optional result_dims passed to ConvolutionLike.
  Dimensions result_shape;
  Dimensions result_bounded_dims;
  // Expected result shape, with bounds for bounded dimensions.
  Dimensions expected_result_shape;
  std::vector<bool> expected_result_bounded;
  // Expected substring of the error message of unsupported bounds.
  std::string expected_error;
};

absl::StatusOr<mlir::MlirOp> CallConvolutionLike(
    mlir::func::FunctionBuilder& fb, const ConvolutionLikeParams& params,
    mlir::RankedTensorType result_type, mlir::MlirOp lhs, mlir::MlirOp rhs) {
  mlir::MlirBuilder& builder = lhs.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const int64_t num_spatial_dims = params.lhs_shape.size() - 2;
  Dimensions spatial_dims;
  for (int64_t i = 0; i < num_spatial_dims; ++i) {
    spatial_dims.push_back(i + 2);
  }
  const auto dimension_numbers = mlir::stablehlo::ConvDimensionNumbersAttr::get(
      &ctx, params.input_batch_dim, params.input_feature_dim, spatial_dims,
      params.kernel_input_feature_dim, params.kernel_output_feature_dim,
      spatial_dims, params.output_batch_dim, params.output_feature_dim,
      spatial_dims);

  auto array_attr = [&](const Dimensions& values) {
    return values.empty() ? mlir::DenseI64ArrayAttr()
                          : mlir::DenseI64ArrayAttr::get(&ctx, values);
  };
  mlir::DenseIntElementsAttr padding;
  if (!params.padding.empty()) {
    padding = mlir::DenseIntElementsAttr::get(
        mlir::RankedTensorType::get({num_spatial_dims, 2},
                                    builder.getOpBuilder().getI64Type()),
        mlir::ArrayRef<int64_t>(params.padding));
  }
  mlir::DenseBoolArrayAttr window_reversal;
  if (params.window_reversal) {
    window_reversal = mlir::DenseBoolArrayAttr::get(
        &ctx, llvm::SmallVector<bool>(num_spatial_dims, true));
  }
  std::optional<mlir::stablehlo::Dimensions> result_dims;
  if (!params.result_shape.empty()) {
    result_dims = GetDimensions(
        MakeBoundedArg(fb, params.result_shape, params.result_bounded_dims));
  }
  return ConvolutionLike(
      result_type, lhs, rhs, dimension_numbers, params.feature_group_count,
      params.batch_group_count, array_attr(params.strides), padding,
      array_attr(params.lhs_dilation), array_attr(params.rhs_dilation),
      window_reversal, /*precision_config=*/mlir::ArrayAttr(), result_dims);
}

TEST(ConvolutionLike, StaticOperandsUseResultType) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const ConvolutionLikeParams params = {
      .lhs_shape = {1, 4, 8},
      .rhs_shape = {4, 1, 3},
      .padding = {2, 2},
      .feature_group_count = 4,
  };
  const mlir::MlirOp lhs = MakeBoundedArg(fb, params.lhs_shape, {});
  const mlir::MlirOp rhs = MakeBoundedArg(fb, params.rhs_shape, {});
  const auto result_type =
      mlir::RankedTensorType::get({1, 4, 10}, fb.getOpBuilder().getF32Type());

  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::MlirOp result,
      CallConvolutionLike(fb, params, result_type, lhs, rhs));

  EXPECT_TRUE(mlir::isa<mlir::stablehlo::ConvolutionOp>(
      result.getValue().getDefiningOp()));
  EXPECT_EQ(result.getType(), result_type);
}

TEST(ConvolutionLike, StaticOperandsUseStaticResultDims) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const ConvolutionLikeParams params = {
      .lhs_shape = {1, 4, 8},
      .rhs_shape = {4, 1, 3},
      .padding = {2, 2},
      .feature_group_count = 4,
      .result_shape = {1, 4, 10},
  };
  const mlir::MlirOp lhs = MakeBoundedArg(fb, params.lhs_shape, {});
  const mlir::MlirOp rhs = MakeBoundedArg(fb, params.rhs_shape, {});
  const auto placeholder_result_type =
      mlir::RankedTensorType::get({1, 1, 1}, fb.getOpBuilder().getF32Type());

  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::MlirOp result,
      CallConvolutionLike(fb, params, placeholder_result_type, lhs, rhs));

  EXPECT_TRUE(mlir::isa<mlir::stablehlo::ConvolutionOp>(
      result.getValue().getDefiningOp()));
  EXPECT_EQ(result.getType(), mlir::RankedTensorType::get(
                                  {1, 4, 10}, fb.getOpBuilder().getF32Type()));
}

class ConvolutionLikeBoundedTest
    : public testing::TestWithParam<ConvolutionLikeParams> {};

TEST_P(ConvolutionLikeBoundedTest, BoundsResultOfStaticConvolution) {
  const ConvolutionLikeParams& params = GetParam();
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const mlir::MlirOp lhs =
      MakeBoundedArg(fb, params.lhs_shape, params.lhs_bounded_dims);
  const mlir::MlirOp rhs =
      MakeBoundedArg(fb, params.rhs_shape, params.rhs_bounded_dims);
  // Only the element type of the result type is used for bounded operands.
  const auto result_type = mlir::RankedTensorType::get(
      Dimensions(params.lhs_shape.size(), 1), fb.getOpBuilder().getF32Type());

  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::MlirOp result,
      CallConvolutionLike(fb, params, result_type, lhs, rhs));
  mlir::func::Return(fb, result);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  // XLA only sees a static convolution.
  int num_convolutions = 0;
  module->walk([&](mlir::stablehlo::ConvolutionOp convolution) {
    ++num_convolutions;
    EXPECT_TRUE(convolution.getLhs().getType().hasStaticShape())
        << DebugString(convolution);
    EXPECT_TRUE(convolution.getRhs().getType().hasStaticShape())
        << DebugString(convolution);
    EXPECT_TRUE(convolution.getType().hasStaticShape())
        << DebugString(convolution);
  });
  EXPECT_EQ(num_convolutions, 1);

  EXPECT_EQ(GetElementTypeOrSelf(result), fb.getOpBuilder().getF32Type());
  const mlir::stablehlo::Dimensions result_dims = GetDimensions(result);
  ASSERT_EQ(result_dims.size(), params.expected_result_shape.size());
  for (int i = 0; i < result_dims.size(); ++i) {
    EXPECT_EQ(result_dims[i].size, params.expected_result_shape[i])
        << "dimension " << i;
    EXPECT_EQ(result_dims[i].boundOp.has_value(),
              params.expected_result_bounded[i])
        << "dimension " << i;
  }
}

INSTANTIATE_TEST_SUITE_P(
    ConvolutionLikeBoundedTests, ConvolutionLikeBoundedTest,
    testing::ValuesIn<ConvolutionLikeParams>({
        {
            // Causal depthwise convolution of LFM2 and Mamba models.
            .test_name = "CausalDepthwiseBoundedLength",
            .lhs_shape = {1, 4, 68},
            .lhs_bounded_dims = {2},
            .rhs_shape = {4, 1, 3},
            .padding = {2, 2},
            .feature_group_count = 4,
            .expected_result_shape = {1, 4, 70},
            .expected_result_bounded = {false, false, true},
        },
        {
            .test_name = "StridedBoundedBatch",
            .lhs_shape = {8, 3, 10},
            .lhs_bounded_dims = {0},
            .rhs_shape = {5, 3, 3},
            .strides = {2},
            .padding = {1, 1},
            .expected_result_shape = {8, 5, 5},
            .expected_result_bounded = {true, false, false},
        },
        {
            .test_name = "StridedBoundedBatchAndLength",
            .lhs_shape = {4, 2, 9},
            .lhs_bounded_dims = {0, 2},
            .rhs_shape = {3, 2, 2},
            .strides = {3},
            .expected_result_shape = {4, 3, 3},
            .expected_result_bounded = {true, false, true},
        },
        {
            .test_name = "StridedDilatedBoundedLength",
            .lhs_shape = {2, 3, 17},
            .lhs_bounded_dims = {2},
            .rhs_shape = {4, 3, 3},
            .strides = {2},
            .padding = {1, 0},
            .rhs_dilation = {2},
            .expected_result_shape = {2, 4, 7},
            .expected_result_bounded = {false, false, true},
        },
        {
            .test_name = "NegativePaddingBoundedLength",
            .lhs_shape = {1, 1, 10},
            .lhs_bounded_dims = {2},
            .rhs_shape = {1, 1, 3},
            .padding = {-2, 1},
            .expected_result_shape = {1, 1, 7},
            .expected_result_bounded = {false, false, true},
        },
        {
            // Transposed convolution with stride 3.
            .test_name = "LhsDilatedBoundedLength",
            .lhs_shape = {1, 2, 10},
            .lhs_bounded_dims = {2},
            .rhs_shape = {5, 2, 4},
            .padding = {2, 3},
            .lhs_dilation = {3},
            .window_reversal = true,
            .expected_result_shape = {1, 5, 30},
            .expected_result_bounded = {false, false, true},
        },
        {
            .test_name = "BoundedHeightAndWidth",
            .lhs_shape = {1, 2, 6, 7},
            .lhs_bounded_dims = {2, 3},
            .rhs_shape = {3, 2, 3, 3},
            .padding = {1, 1, 1, 1},
            .expected_result_shape = {1, 3, 6, 7},
            .expected_result_bounded = {false, false, true, true},
        },
        {
            // Backward w.r.t. input of a strided dilated convolution.
            .test_name = "BackwardInputWithResultDims",
            .lhs_shape = {2, 4, 8},
            .lhs_bounded_dims = {2},
            .rhs_shape = {4, 3, 3},
            .kernel_input_feature_dim = 0,
            .kernel_output_feature_dim = 1,
            .padding = {3, 3},
            .lhs_dilation = {2},
            .rhs_dilation = {2},
            .window_reversal = true,
            .result_shape = {2, 3, 17},
            .result_bounded_dims = {2},
            .expected_result_shape = {2, 3, 17},
            .expected_result_bounded = {false, false, true},
        },
        {
            // Backward w.r.t. weight of a grouped strided convolution with
            // bounded spatial dimensions on both operands.
            .test_name = "BackwardWeightBoundedSpatial",
            .lhs_shape = {2, 4, 17},
            .lhs_bounded_dims = {2},
            .rhs_shape = {2, 6, 8},
            .rhs_bounded_dims = {2},
            .input_batch_dim = 1,
            .input_feature_dim = 0,
            .kernel_input_feature_dim = 0,
            .kernel_output_feature_dim = 1,
            .output_batch_dim = 1,
            .output_feature_dim = 0,
            .strides = {2},
            .padding = {1, 1},
            .rhs_dilation = {2},
            .batch_group_count = 2,
            .result_shape = {6, 2, 3},
            .expected_result_shape = {6, 2, 3},
            .expected_result_bounded = {false, false, false},
        },
        {
            // Backward w.r.t. weight with bounded batch (contracting feature)
            // dimension on both operands.
            .test_name = "BackwardWeightBoundedBatch",
            .lhs_shape = {8, 4, 10},
            .lhs_bounded_dims = {0},
            .rhs_shape = {8, 6, 5},
            .rhs_bounded_dims = {0},
            .input_batch_dim = 1,
            .input_feature_dim = 0,
            .kernel_input_feature_dim = 0,
            .kernel_output_feature_dim = 1,
            .output_batch_dim = 1,
            .output_feature_dim = 0,
            .rhs_dilation = {2},
            .batch_group_count = 2,
            .result_shape = {6, 2, 2},
            .expected_result_shape = {6, 2, 2},
            .expected_result_bounded = {false, false, false},
        },
        {
            // Backward w.r.t. input of a strided dilated convolution whose
            // grad_output bound (32) is looser than the one implied by the
            // input bound (17), which needs a strongly negative high padding.
            .test_name = "BackwardInputLooseBoundNegativePadding",
            .lhs_shape = {2, 4, 32},
            .lhs_bounded_dims = {2},
            .rhs_shape = {4, 3, 3},
            .kernel_input_feature_dim = 0,
            .kernel_output_feature_dim = 1,
            .padding = {1, -28},
            .lhs_dilation = {2},
            .rhs_dilation = {2},
            .window_reversal = true,
            .result_shape = {2, 3, 32},
            .result_bounded_dims = {2},
            .expected_result_shape = {2, 3, 32},
            .expected_result_bounded = {false, false, true},
        },
        {
            // Static operands only bounded through result_dims.
            .test_name = "StaticOperandsBoundedResultDims",
            .lhs_shape = {1, 4, 8},
            .rhs_shape = {4, 1, 3},
            .padding = {2, 2},
            .feature_group_count = 4,
            .result_shape = {1, 4, 10},
            .result_bounded_dims = {2},
            .expected_result_shape = {1, 4, 10},
            .expected_result_bounded = {false, false, true},
        },
    }),
    [](const testing::TestParamInfo<ConvolutionLikeBoundedTest::ParamType>&
           info) { return info.param.test_name; });

TEST(ConvolutionLike, MismatchedResultDimsReturnsNotImplementedError) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const ConvolutionLikeParams params = {
      .lhs_shape = {1, 4, 8},
      .lhs_bounded_dims = {2},
      .rhs_shape = {4, 1, 3},
      .padding = {2, 2},
      .feature_group_count = 4,
      .result_shape = {1, 4, 9},
      .result_bounded_dims = {2},
  };
  const mlir::MlirOp lhs =
      MakeBoundedArg(fb, params.lhs_shape, params.lhs_bounded_dims);
  const mlir::MlirOp rhs = MakeBoundedArg(fb, params.rhs_shape, {});
  const auto result_type =
      mlir::RankedTensorType::get({1, 1, 1}, fb.getOpBuilder().getF32Type());

  const absl::StatusOr<mlir::MlirOp> result =
      CallConvolutionLike(fb, params, result_type, lhs, rhs);

  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), error::kPythonNotImplementedError);
  EXPECT_THAT(
      result.status().message(),
      testing::HasSubstr(
          "expected the convolution result shape inferred at the upper bounds "
          "of the lhs operand of a float32 tensor with shape [1, 4, 8] and the "
          "rhs operand of a float32 tensor with shape [4, 1, 3] to be [1, 4, "
          "9], got [1, 4, 10]; only the batch and spatial dimensions of the "
          "input (and of grad_output in convolution_backward) may be bounded "
          "dynamic"));
}

class ConvolutionLikeUnsupportedTest
    : public testing::TestWithParam<ConvolutionLikeParams> {};

TEST_P(ConvolutionLikeUnsupportedTest, ReturnsNotImplementedError) {
  const ConvolutionLikeParams& params = GetParam();
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const mlir::MlirOp lhs =
      MakeBoundedArg(fb, params.lhs_shape, params.lhs_bounded_dims);
  const mlir::MlirOp rhs =
      MakeBoundedArg(fb, params.rhs_shape, params.rhs_bounded_dims);
  const auto result_type = mlir::RankedTensorType::get(
      Dimensions(params.lhs_shape.size(), 1), fb.getOpBuilder().getF32Type());

  const absl::StatusOr<mlir::MlirOp> result =
      CallConvolutionLike(fb, params, result_type, lhs, rhs);

  ASSERT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), error::kPythonNotImplementedError);
  EXPECT_THAT(
      result.status().message(),
      testing::AllOf(testing::HasSubstr(params.expected_error),
                     testing::EndsWith(
                         "; only the batch and spatial dimensions of the input "
                         "(and of grad_output in convolution_backward) may be "
                         "bounded dynamic")));
}

INSTANTIATE_TEST_SUITE_P(
    ConvolutionLikeUnsupportedTests, ConvolutionLikeUnsupportedTest,
    testing::ValuesIn<ConvolutionLikeParams>({
        {
            .test_name = "BoundedInputFeatureOnly",
            .lhs_shape = {1, 4, 8},
            .lhs_bounded_dims = {1},
            .rhs_shape = {4, 4, 3},
            .expected_error =
                "expected the contracted feature dimensions of a convolution "
                "to be both static or both bounded dynamic, got dimension 1 of "
                "the lhs operand of type tensor<1x?x8xf32, "
                "#stablehlo.bounds<?, 4, ?>> and dimension 1 of the rhs "
                "operand of type tensor<4x4x3xf32>",
        },
        {
            .test_name = "BoundedKernelInputFeatureOnly",
            .lhs_shape = {1, 4, 8},
            .rhs_shape = {4, 4, 3},
            .rhs_bounded_dims = {1},
            .expected_error =
                "expected the contracted feature dimensions of a convolution "
                "to be both static or both bounded dynamic, got dimension 1 of "
                "the lhs operand of type tensor<1x4x8xf32> and dimension 1 of "
                "the rhs operand of type tensor<4x?x3xf32, "
                "#stablehlo.bounds<?, 4, ?>>",
        },
        {
            .test_name = "BoundedMatchingFeatureWithFeatureGroups",
            .lhs_shape = {1, 4, 8},
            .lhs_bounded_dims = {1},
            .rhs_shape = {4, 2, 3},
            .rhs_bounded_dims = {1},
            .feature_group_count = 2,
            .expected_error =
                "expected the bounded dynamic contracted feature dimensions of "
                "a convolution to have equal upper bounds and "
                "feature_group_count 1, got upper bound 4 in dimension 1 of "
                "the lhs operand of type tensor<1x?x8xf32, "
                "#stablehlo.bounds<?, 4, ?>>, upper bound 2 in dimension 1 of "
                "the rhs operand of type tensor<4x?x3xf32, "
                "#stablehlo.bounds<?, 2, ?>> and feature_group_count 2",
        },
        {
            .test_name = "BoundedMatchingFeatureWithDifferentBounds",
            .lhs_shape = {1, 4, 8},
            .lhs_bounded_dims = {1},
            .rhs_shape = {4, 8, 3},
            .rhs_bounded_dims = {1},
            .expected_error =
                "got upper bound 4 in dimension 1 of the lhs operand of type "
                "tensor<1x?x8xf32, #stablehlo.bounds<?, 4, ?>>, upper bound 8 "
                "in dimension 1 of the rhs operand of type tensor<4x?x3xf32, "
                "#stablehlo.bounds<?, 8, ?>> and feature_group_count 1",
        },
        {
            .test_name = "BoundedKernelOutputFeature",
            .lhs_shape = {1, 4, 8},
            .rhs_shape = {4, 4, 3},
            .rhs_bounded_dims = {0},
            .expected_error =
                "expected a static size in the output feature dimension 0 of "
                "the rhs operand of a convolution, got rhs type "
                "tensor<?x4x3xf32, #stablehlo.bounds<4, ?, ?>>",
        },
        {
            .test_name = "BoundedKernelSpatialWithoutResultDims",
            .lhs_shape = {1, 4, 8},
            .rhs_shape = {4, 4, 3},
            .rhs_bounded_dims = {2},
            .expected_error =
                "expected static spatial dimensions of the rhs operand of a "
                "convolution, got a bounded dynamic size in dimension 2 of the "
                "rhs operand of type tensor<4x4x?xf32, "
                "#stablehlo.bounds<?, ?, 3>>",
        },
        {
            .test_name = "BoundedBatchWithBatchGroups",
            .lhs_shape = {8, 4, 8},
            .lhs_bounded_dims = {0},
            .rhs_shape = {4, 4, 3},
            .batch_group_count = 2,
            .expected_error =
                "expected a static size in dimension 0 of the lhs operand of a "
                "convolution with batch_group_count 2, got lhs type "
                "tensor<?x4x8xf32, #stablehlo.bounds<8, ?, ?>>",
        },
    }),
    [](const testing::TestParamInfo<ConvolutionLikeUnsupportedTest::ParamType>&
           info) { return info.param.test_name; });

TEST(BuildFillUninitialized, FiniteOnlyFloatTypesUseMaxFiniteValue) {
  struct TestCase {
    mlir::ElementType element_type;
    double expected_value;
  };
  const std::vector<TestCase> test_cases = {
      {mlir::ElementType::F4E2M1FN, 6.0},
      {mlir::ElementType::F6E2M3FN, 7.5},
      {mlir::ElementType::F6E3M2FN, 28.0},
  };

  for (const auto& tc : test_cases) {
    OpBuilderUtilsBuilder builder_holder;
    mlir::ModuleBuilder& mb = builder_holder.get();
    mlir::MlirOp op = BuildFillUninitialized(mb, tc.element_type, {2, 4});
    auto const_op = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(
        op.getValue().getDefiningOp());
    ASSERT_TRUE(const_op != nullptr);
    auto dense_attr =
        mlir::dyn_cast<mlir::DenseElementsAttr>(const_op.getValue());
    ASSERT_TRUE(dense_attr != nullptr);
    ASSERT_TRUE(dense_attr.isSplat());
    EXPECT_DOUBLE_EQ(
        dense_attr.getSplatValue<llvm::APFloat>().convertToDouble(),
        tc.expected_value);
  }
}

TEST(BuildFillUninitialized, StandardFloatTypesUseNaN) {
  OpBuilderUtilsBuilder builder_holder;
  mlir::ModuleBuilder& mb = builder_holder.get();
  mlir::MlirOp op = BuildFillUninitialized(mb, mlir::ElementType::F32, {2, 4});
  auto const_op = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(
      op.getValue().getDefiningOp());
  ASSERT_TRUE(const_op != nullptr);
  auto dense_attr =
      mlir::dyn_cast<mlir::DenseElementsAttr>(const_op.getValue());
  ASSERT_TRUE(dense_attr != nullptr);
  ASSERT_TRUE(dense_attr.isSplat());
  EXPECT_TRUE(dense_attr.getSplatValue<llvm::APFloat>().isNaN());
}

TEST(InferBroadcastDimensions, BroadcastsSingletonToBoundedDimension) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp lhs = MakeBoundedArg(fb, {1, 4}, {});
  mlir::MlirOp rhs = MakeBoundedArg(fb, {6, 1}, {0});
  mlir::func::Return(fb, {lhs, rhs});

  const mlir::stablehlo::Dimensions lhs_dims = GetDimensions(lhs);
  const mlir::stablehlo::Dimensions rhs_dims = GetDimensions(rhs);
  TT_ASSERT_OK_AND_ASSIGN(const mlir::stablehlo::Dimensions bcast_dims,
                          InferBroadcastDimensions(lhs_dims, rhs_dims));
  ASSERT_EQ(bcast_dims.size(), 2);
  EXPECT_EQ(bcast_dims[0].size, 6);
  EXPECT_EQ(bcast_dims[0].boundOp, rhs.getValue());
  EXPECT_EQ(bcast_dims[1].size, 4);
  EXPECT_FALSE(bcast_dims[1].boundOp.has_value());
}

TEST(InferBroadcastDimensions, ExpandsRankWhenOperandHasFewerDims) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp rhs = MakeBoundedArg(fb, {6, 4}, {0});
  mlir::func::Return(fb, rhs);

  const mlir::stablehlo::Dimensions rhs_dims = GetDimensions(rhs);
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::stablehlo::Dimensions bcast_dims,
      InferBroadcastDimensions(/*lhs_dims=*/{}, /*rhs_dims=*/rhs_dims));
  ASSERT_EQ(bcast_dims.size(), 2);
  EXPECT_EQ(bcast_dims[0].size, 6);
  EXPECT_EQ(bcast_dims[0].boundOp, rhs.getValue());
  EXPECT_EQ(bcast_dims[1].size, 4);
  EXPECT_FALSE(bcast_dims[1].boundOp.has_value());
}

TEST(InferBroadcastDimensions, RejectsIncompatibleSizes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp lhs = MakeBoundedArg(fb, {4}, {});
  mlir::MlirOp rhs = MakeBoundedArg(fb, {6}, {});
  mlir::func::Return(fb, {lhs, rhs});

  const mlir::stablehlo::Dimensions lhs_dims = GetDimensions(lhs);
  const mlir::stablehlo::Dimensions rhs_dims = GetDimensions(rhs);
  EXPECT_THAT(
      InferBroadcastDimensions(lhs_dims, rhs_dims),
      StatusIs(
          error::kInvalidArgument,
          HasSubstr("expected compatible shapes for broadcasting, got 4 and "
                    "6")));
}

TEST(InferBroadcastDimensions, RejectsMixedStaticAndBoundedDim) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp lhs = MakeBoundedArg(fb, {2, 6}, {});
  mlir::MlirOp rhs = MakeBoundedArg(fb, {6}, {0});
  mlir::func::Return(fb, {lhs, rhs});

  const mlir::stablehlo::Dimensions lhs_dims = GetDimensions(lhs);
  const mlir::stablehlo::Dimensions rhs_dims = GetDimensions(rhs);
  EXPECT_THAT(
      InferBroadcastDimensions(lhs_dims, rhs_dims),
      StatusIs(error::kInvalidArgument,
               "cannot mix bounded and static dimensions in broadcast at "
               "output dimension 1: lhs dimension 1 is static (size 6) and "
               "rhs dimension 0 is bounded (size 6)"));
}

TEST(InferBroadcastDimensions, RejectsMixedBoundedLhsAndStaticRhsAcrossRanks) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp lhs = MakeBoundedArg(fb, {6}, {0});
  mlir::MlirOp rhs = MakeBoundedArg(fb, {2, 6}, {});
  mlir::func::Return(fb, {lhs, rhs});

  const mlir::stablehlo::Dimensions lhs_dims = GetDimensions(lhs);
  const mlir::stablehlo::Dimensions rhs_dims = GetDimensions(rhs);
  EXPECT_THAT(
      InferBroadcastDimensions(lhs_dims, rhs_dims),
      StatusIs(error::kInvalidArgument,
               "cannot mix bounded and static dimensions in broadcast at "
               "output dimension 1: lhs dimension 0 is bounded (size 6) and "
               "rhs dimension 1 is static (size 6)"));
}

TEST(GetNonzeroMask, ComplexStaticTypesProduceVerifiedPredMask) {
  for (mlir::ElementType elem_type :
       {mlir::ElementType::COMPLEXF32, mlir::ElementType::COMPLEXF64}) {
    OpBuilderUtilsBuilder op_builder_utils_builder;
    mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
    mlir::func::FunctionBuilder fb(mb, "main");
    mlir::Type tensor_type =
        mlir::makeTensorType(fb.getContext(), {2, 3}, elem_type);
    mlir::MlirOp arg = mlir::func::Argument(fb, tensor_type);

    mlir::MlirOp mask = GetNonzeroMask(arg);
    mlir::func::Return(fb, mask);
    mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

    ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
        << DebugString(module.get());
    const mlir::RankedTensorType mask_type = GetTensorTypeOrDie(mask);
    EXPECT_TRUE(IsBooleanType(mask_type));
    EXPECT_THAT(mask_type.getShape(), ElementsAre(2, 3));
    EXPECT_TRUE(mask.getValue().getDefiningOp<mlir::stablehlo::OrOp>())
        << DebugString(module.get());
  }
}

TEST(GetNonzeroMask, ComplexBoundedDynamicPreservesBounds) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::OpBuilder& op_builder = fb.getOpBuilder();
  mlir::Type c64_type = mlir::ComplexType::get(op_builder.getF32Type());
  mlir::MlirOp base =
      mlir::func::Argument(fb, mlir::RankedTensorType::get({8, 3}, c64_type));
  mlir::MlirOp size = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({}, op_builder.getI32Type()));
  mlir::MlirOp bounded =
      mlir::stablehlo::SetDimensionSize(base, size, /*dim=*/0);

  mlir::MlirOp mask = GetNonzeroMask(bounded);
  mlir::func::Return(fb, mask);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  const mlir::RankedTensorType mask_type = GetTensorTypeOrDie(mask);
  EXPECT_TRUE(IsBooleanType(mask_type));
  EXPECT_THAT(GetStaticShape(mask), ElementsAre(8, 3));
  EXPECT_THAT(GetBoundedDims(mask), ElementsAre(0));
}

TEST(GetNonzeroMask, Bf16MasksExponentBits) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::Type tensor_type =
      mlir::makeTensorType(fb.getContext(), {2, 3}, mlir::ElementType::BF16);
  mlir::MlirOp arg = mlir::func::Argument(fb, tensor_type);

  mlir::MlirOp mask = GetNonzeroMask(arg);
  mlir::func::Return(fb, mask);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  const mlir::RankedTensorType mask_type = GetTensorTypeOrDie(mask);
  EXPECT_TRUE(IsBooleanType(mask_type));
  EXPECT_THAT(mask_type.getShape(), ElementsAre(2, 3));

  auto compare_op = mask.getValue().getDefiningOp<mlir::stablehlo::CompareOp>();
  ASSERT_TRUE(compare_op) << DebugString(module.get());
  EXPECT_EQ(compare_op.getComparisonDirection(),
            mlir::stablehlo::ComparisonDirection::NE);
  auto and_op = compare_op.getLhs().getDefiningOp<mlir::stablehlo::AndOp>();
  ASSERT_TRUE(and_op) << DebugString(module.get());
  auto bitcast_op =
      and_op.getLhs().getDefiningOp<mlir::stablehlo::BitcastConvertOp>();
  ASSERT_TRUE(bitcast_op) << DebugString(module.get());
  EXPECT_TRUE(mlir::cast<mlir::RankedTensorType>(bitcast_op.getType())
                  .getElementType()
                  .isInteger(16));
  auto mask_const =
      and_op.getRhs().getDefiningOp<mlir::stablehlo::ConstantOp>();
  ASSERT_TRUE(mask_const) << DebugString(module.get());
  auto mask_attr = mlir::cast<mlir::DenseElementsAttr>(mask_const.getValue());
  EXPECT_EQ(mask_attr.getSplatValue<int16_t>(), 0x7F80);
}

TEST(GetNonzeroMask, Bf16BoundedDynamicPreservesBounds) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::OpBuilder& op_builder = fb.getOpBuilder();
  mlir::MlirOp base = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({8, 3}, op_builder.getBF16Type()));
  mlir::MlirOp size = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({}, op_builder.getI32Type()));
  mlir::MlirOp bounded =
      mlir::stablehlo::SetDimensionSize(base, size, /*dim=*/0);

  mlir::MlirOp mask = GetNonzeroMask(bounded);
  mlir::func::Return(fb, mask);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();

  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());
  const mlir::RankedTensorType mask_type = GetTensorTypeOrDie(mask);
  EXPECT_TRUE(IsBooleanType(mask_type));
  EXPECT_THAT(GetStaticShape(mask), ElementsAre(8, 3));
  EXPECT_THAT(GetBoundedDims(mask), ElementsAre(0));
}

TEST(UnsqueezeTest, MultiBoundedDimsUsesDynamicReshape) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp arg = MakeBoundedArg(fb, {8, 16}, {0, 1});
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp unsqueezed, Unsqueeze(arg, 1));
  mlir::func::Return(fb, unsqueezed);

  mlir::RankedTensorType out_type = GetTensorTypeOrDie(unsqueezed);
  EXPECT_EQ(out_type.getRank(), 3);
  EXPECT_TRUE(out_type.isDynamicDim(0));
  EXPECT_FALSE(out_type.isDynamicDim(1));
  EXPECT_EQ(out_type.getDimSize(1), 1);
  EXPECT_TRUE(out_type.isDynamicDim(2));
  EXPECT_EQ(GetStaticShape(unsqueezed), (Dimensions{8, 1, 16}));
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(ComplexSafeConvertElementTypeTest, HandlesComplexConversions) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::RankedTensorType c64_type = mlir::RankedTensorType::get(
      {4},
      mlir::getElementType(mb.getContext(), mlir::ElementType::COMPLEXF32));
  mlir::RankedTensorType c128_type = mlir::RankedTensorType::get(
      {4},
      mlir::getElementType(mb.getContext(), mlir::ElementType::COMPLEXF64));
  mlir::RankedTensorType i32_type = mlir::RankedTensorType::get(
      {4}, mlir::getElementType(mb.getContext(), mlir::ElementType::I32));
  mlir::MlirOp c64_arg = mlir::func::Argument(fb, c64_type);
  mlir::MlirOp c128_arg = mlir::func::Argument(fb, c128_type);
  mlir::MlirOp i32_arg = mlir::func::Argument(fb, i32_type);
  mlir::MlirOp bounded_f32 = MakeBoundedArg(fb, {8}, {0});

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp i32_to_f32,
      ComplexSafeConvertElementType(i32_arg, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp i32_to_c64,
      ComplexSafeConvertElementType(i32_arg, mlir::ElementType::COMPLEXF32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp c64_to_f32,
      ComplexSafeConvertElementType(c64_arg, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp c64_to_i32,
      ComplexSafeConvertElementType(c64_arg, mlir::ElementType::I32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp c64_to_pred,
      ComplexSafeConvertElementType(c64_arg, mlir::ElementType::PRED));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp c128_to_f64,
      ComplexSafeConvertElementType(c128_arg, mlir::ElementType::F64));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp c128_to_f32,
      ComplexSafeConvertElementType(c128_arg, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp c128_to_pred,
      ComplexSafeConvertElementType(c128_arg, mlir::ElementType::PRED));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp bounded_c64,
                          ComplexSafeConvertElementType(
                              bounded_f32, mlir::ElementType::COMPLEXF32));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp bounded_pred,
      ComplexSafeConvertElementType(bounded_c64, mlir::ElementType::PRED));
  mlir::func::Return(
      fb, {i32_to_f32, i32_to_c64, c64_to_f32, c64_to_i32, c64_to_pred,
           c128_to_f64, c128_to_f32, c128_to_pred, bounded_c64, bounded_pred});

  EXPECT_EQ(GetElementTypeOrDie(i32_to_f32), mlir::ElementType::F32);
  EXPECT_TRUE(mlir::isa<mlir::stablehlo::ConvertOp>(
      i32_to_f32.getValue().getDefiningOp()));
  EXPECT_EQ(GetElementTypeOrDie(i32_to_c64), mlir::ElementType::COMPLEXF32);
  EXPECT_EQ(GetElementTypeOrDie(c64_to_f32), mlir::ElementType::F32);
  EXPECT_TRUE(mlir::isa<mlir::stablehlo::RealOp>(
      c64_to_f32.getValue().getDefiningOp()));
  EXPECT_EQ(GetElementTypeOrDie(c64_to_i32), mlir::ElementType::I32);
  auto c64_to_i32_op = mlir::dyn_cast<mlir::stablehlo::ConvertOp>(
      c64_to_i32.getValue().getDefiningOp());
  ASSERT_TRUE(c64_to_i32_op != nullptr);
  EXPECT_TRUE(mlir::isa<mlir::stablehlo::RealOp>(
      c64_to_i32_op.getOperand().getDefiningOp()));
  EXPECT_EQ(GetElementTypeOrDie(c64_to_pred), mlir::ElementType::PRED);
  EXPECT_TRUE(
      mlir::isa<mlir::stablehlo::OrOp>(c64_to_pred.getValue().getDefiningOp()));
  EXPECT_EQ(GetElementTypeOrDie(c128_to_f64), mlir::ElementType::F64);
  EXPECT_TRUE(mlir::isa<mlir::stablehlo::RealOp>(
      c128_to_f64.getValue().getDefiningOp()));
  EXPECT_EQ(GetElementTypeOrDie(c128_to_f32), mlir::ElementType::F32);
  EXPECT_EQ(GetElementTypeOrDie(c128_to_pred), mlir::ElementType::PRED);
  EXPECT_TRUE(mlir::isa<mlir::stablehlo::OrOp>(
      c128_to_pred.getValue().getDefiningOp()));
  EXPECT_TRUE(GetTensorTypeOrDie(bounded_c64).isDynamicDim(0));
  EXPECT_TRUE(GetTensorTypeOrDie(bounded_pred).isDynamicDim(0));
  EXPECT_TRUE(mlir::isa<mlir::stablehlo::OrOp>(
      bounded_pred.getValue().getDefiningOp()));
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(ResolveDynamicIndexTest, ResolvesNegativeDynamicAndStaticIndices) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp arg = MakeBoundedArg(fb, {8, 5}, {0});

  mlir::MlirOp dyn_neg = ResolveDynamicIndex(arg, /*dim=*/0, /*raw_index=*/-1,
                                             /*wrapped_index=*/7);
  mlir::MlirOp static_neg = ResolveDynamicIndex(
      arg, /*dim=*/1, /*raw_index=*/-1, /*wrapped_index=*/4);
  mlir::MlirOp dyn_pos = ResolveDynamicIndex(arg, /*dim=*/0, /*raw_index=*/2,
                                             /*wrapped_index=*/2);
  mlir::func::Return(fb, {dyn_neg, static_neg, dyn_pos});

  EXPECT_EQ(GetElementTypeOrDie(dyn_neg), mlir::ElementType::I64);
  EXPECT_TRUE(
      mlir::isa<mlir::stablehlo::MaxOp>(dyn_neg.getValue().getDefiningOp()));

  auto expect_i64_scalar_constant = [](mlir::MlirOp op, int64_t expected) {
    EXPECT_EQ(GetElementTypeOrDie(op), mlir::ElementType::I64);
    auto const_op = mlir::dyn_cast<mlir::stablehlo::ConstantOp>(
        op.getValue().getDefiningOp());
    ASSERT_TRUE(const_op != nullptr);
    auto dense_attr =
        mlir::dyn_cast<mlir::DenseElementsAttr>(const_op.getValue());
    ASSERT_TRUE(dense_attr != nullptr);
    ASSERT_TRUE(dense_attr.isSplat());
    EXPECT_EQ(dense_attr.getSplatValue<int64_t>(), expected);
  };
  expect_i64_scalar_constant(static_neg, 4);
  expect_i64_scalar_constant(dyn_pos, 2);

  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(ClampToTargetBoundsTest, ClampsLargerBoundedOperandToStaticAndBounded) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp src_bounded = MakeBoundedArg(fb, {10, 1}, {0});
  mlir::MlirOp target_static = MakeBoundedArg(fb, {4, 5}, {});
  mlir::MlirOp target_bounded = MakeBoundedArg(fb, {6, 5}, {0});

  mlir::MlirOp clamped_static = ClampToTargetBounds(src_bounded, target_static);
  mlir::MlirOp clamped_bounded =
      ClampToTargetBounds(src_bounded, target_bounded);
  mlir::func::Return(fb, {clamped_static, clamped_bounded});

  EXPECT_TRUE(GetTensorTypeOrDie(clamped_static).hasStaticShape());
  EXPECT_EQ(GetStaticShape(clamped_static), (Dimensions{4, 1}));
  EXPECT_TRUE(GetTensorTypeOrDie(clamped_bounded).isDynamicDim(0));
  EXPECT_EQ(GetStaticShape(clamped_bounded), (Dimensions{6, 1}));
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(ClampToTargetBoundsTest, ReturnsOperandUnchangedWhenWithinTargetBounds) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp src_bounded = MakeBoundedArg(fb, {4, 1}, {0});
  mlir::MlirOp target_bounded = MakeBoundedArg(fb, {6, 5}, {0});

  mlir::MlirOp result = ClampToTargetBounds(src_bounded, target_bounded);
  mlir::func::Return(fb, result);

  EXPECT_EQ(result.getValue(), src_bounded.getValue());
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(RunBatchedMatrixOpAtStaticBounds, KeepsSingleColumnMinRowsColsStatic) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  // M is bounded (<= 8), N is static 1, so min(M, N) is statically 1.
  mlir::MlirOp input = MakeBoundedArg(fb, {6, 8, 1}, {0, 1});

  const std::array<MatrixOutputSpec, 2> specs = {
      MatrixOutputSpec{
          .trailing_dims = {MatrixDimKind::kRows, MatrixDimKind::kMinRowsCols}},
      MatrixOutputSpec{.trailing_dims = {MatrixDimKind::kMinRowsCols}},
  };
  TT_ASSERT_OK_AND_ASSIGN(
      auto qr_outs,
      RunBatchedMatrixOpAtStaticBounds<2>(
          input, specs,
          [](mlir::MlirOp static_in) -> absl::StatusOr<MlirOpResults<2>> {
            EXPECT_TRUE(GetTensorTypeOrDie(static_in).hasStaticShape());
            mlir::MlirOp s = mlir::stablehlo::Reshape(
                mlir::stablehlo::Slice(static_in, {0, 0, 0}, {6, 1, 1},
                                       {1, 1, 1}),
                {6, 1});
            return MlirOpResults<2>{static_in, s};
          }));
  auto [q_out, s_out] = qr_outs;
  mlir::func::Return(fb, {q_out, s_out});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::stablehlo::Dimensions q_dims = GetDimensions(q_out);
  ASSERT_EQ(q_dims.size(), 3);
  EXPECT_TRUE(q_dims[0].boundOp.has_value());
  EXPECT_TRUE(q_dims[1].boundOp.has_value());
  EXPECT_EQ(q_dims[2].size, 1);
  EXPECT_FALSE(q_dims[2].boundOp.has_value());

  const mlir::stablehlo::Dimensions s_dims = GetDimensions(s_out);
  ASSERT_EQ(s_dims.size(), 2);
  EXPECT_TRUE(s_dims[0].boundOp.has_value());
  EXPECT_EQ(s_dims[1].size, 1);
  EXPECT_FALSE(s_dims[1].boundOp.has_value());
}

TEST(RunBatchedMatrixOpAtStaticBounds, RestoresBoundedMinRowsColsViaMin) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {6, 8, 4}, {0, 1, 2});

  const std::array<MatrixOutputSpec, 2> specs = {
      MatrixOutputSpec{
          .trailing_dims = {MatrixDimKind::kRows, MatrixDimKind::kMinRowsCols}},
      MatrixOutputSpec{.trailing_dims = {MatrixDimKind::kMinRowsCols}},
  };
  TT_ASSERT_OK_AND_ASSIGN(
      auto qr_outs,
      RunBatchedMatrixOpAtStaticBounds<2>(
          input, specs,
          [](mlir::MlirOp static_in) -> absl::StatusOr<MlirOpResults<2>> {
            EXPECT_TRUE(GetTensorTypeOrDie(static_in).hasStaticShape());
            mlir::MlirOp q = mlir::stablehlo::Slice(static_in, {0, 0, 0},
                                                    {6, 8, 4}, {1, 1, 1});
            mlir::MlirOp s = mlir::stablehlo::Reshape(
                mlir::stablehlo::Slice(static_in, {0, 0, 0}, {6, 4, 1},
                                       {1, 1, 1}),
                {6, 4});
            return MlirOpResults<2>{q, s};
          }));
  auto [q_out, s_out] = qr_outs;
  mlir::func::Return(fb, {q_out, s_out});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  int num_mins = 0;
  module->walk([&](mlir::stablehlo::MinOp) { ++num_mins; });
  EXPECT_GE(num_mins, 1);

  const mlir::stablehlo::Dimensions q_dims = GetDimensions(q_out);
  ASSERT_EQ(q_dims.size(), 3);
  EXPECT_EQ(q_dims[0].size, 6);
  EXPECT_TRUE(q_dims[0].boundOp.has_value());
  EXPECT_EQ(q_dims[1].size, 8);
  EXPECT_TRUE(q_dims[1].boundOp.has_value());
  EXPECT_EQ(q_dims[2].size, 4);
  EXPECT_TRUE(q_dims[2].boundOp.has_value());

  const mlir::stablehlo::Dimensions s_dims = GetDimensions(s_out);
  ASSERT_EQ(s_dims.size(), 2);
  EXPECT_EQ(s_dims[0].size, 6);
  EXPECT_TRUE(s_dims[0].boundOp.has_value());
  EXPECT_EQ(s_dims[1].size, 4);
  EXPECT_TRUE(s_dims[1].boundOp.has_value());
}

TEST(RunBatchedMatrixOpAtStaticBounds, SkipsMinWhenUnusedOrRedundant) {
  // Case 1: No output spec uses kMinRowsCols -> no MinOp emitted.
  {
    OpBuilderUtilsBuilder op_builder_utils_builder;
    mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
    mlir::func::FunctionBuilder fb(mb, "main");
    mlir::MlirOp input = MakeBoundedArg(fb, {6, 8, 4}, {0, 1, 2});
    const std::array<MatrixOutputSpec, 1> specs = {
        MatrixOutputSpec{
            .trailing_dims = {MatrixDimKind::kRows, MatrixDimKind::kCols}},
    };
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        RunBatchedMatrixOpAtStaticBounds<1>(
            input, specs,
            [](mlir::MlirOp static_in) -> absl::StatusOr<mlir::MlirOp> {
              return static_in;
            }));
    mlir::func::Return(fb, {out});
    mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
        << DebugString(module.get());

    int num_mins = 0;
    module->walk([&](mlir::stablehlo::MinOp) { ++num_mins; });
    EXPECT_EQ(num_mins, 0);
  }

  // Case 2: M is bounded (<= 4) and N is static 8 (m_bound <= n_bound), so
  // min(M, N) == M without emitting a MinOp.
  {
    OpBuilderUtilsBuilder op_builder_utils_builder;
    mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
    mlir::func::FunctionBuilder fb(mb, "main");
    mlir::MlirOp input = MakeBoundedArg(fb, {6, 4, 8}, {0, 1});
    const std::array<MatrixOutputSpec, 1> specs = {
        MatrixOutputSpec{.trailing_dims = {MatrixDimKind::kMinRowsCols}},
    };
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        RunBatchedMatrixOpAtStaticBounds<1>(
            input, specs,
            [](mlir::MlirOp static_in) -> absl::StatusOr<mlir::MlirOp> {
              return mlir::stablehlo::Reshape(
                  mlir::stablehlo::Slice(static_in, {0, 0, 0}, {6, 4, 1},
                                         {1, 1, 1}),
                  {6, 4});
            }));
    mlir::func::Return(fb, {out});
    mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
        << DebugString(module.get());

    int num_mins = 0;
    module->walk([&](mlir::stablehlo::MinOp) { ++num_mins; });
    EXPECT_EQ(num_mins, 0);

    const mlir::stablehlo::Dimensions dims = GetDimensions(out);
    ASSERT_EQ(dims.size(), 2);
    EXPECT_EQ(dims[0].size, 6);
    EXPECT_TRUE(dims[0].boundOp.has_value());
    EXPECT_EQ(dims[1].size, 4);
    EXPECT_TRUE(dims[1].boundOp.has_value());
  }

  // Case 3: M is static 8 and N is bounded (<= 4) (n_bound <= m_bound), so
  // min(M, N) == N without emitting a MinOp.
  {
    OpBuilderUtilsBuilder op_builder_utils_builder;
    mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
    mlir::func::FunctionBuilder fb(mb, "main");
    mlir::MlirOp input = MakeBoundedArg(fb, {6, 8, 4}, {0, 2});
    const std::array<MatrixOutputSpec, 1> specs = {
        MatrixOutputSpec{.trailing_dims = {MatrixDimKind::kMinRowsCols}},
    };
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        RunBatchedMatrixOpAtStaticBounds<1>(
            input, specs,
            [](mlir::MlirOp static_in) -> absl::StatusOr<mlir::MlirOp> {
              return mlir::stablehlo::Reshape(
                  mlir::stablehlo::Slice(static_in, {0, 0, 0}, {6, 1, 4},
                                         {1, 1, 1}),
                  {6, 4});
            }));
    mlir::func::Return(fb, {out});
    mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
        << DebugString(module.get());

    int num_mins = 0;
    module->walk([&](mlir::stablehlo::MinOp) { ++num_mins; });
    EXPECT_EQ(num_mins, 0);

    const mlir::stablehlo::Dimensions dims = GetDimensions(out);
    ASSERT_EQ(dims.size(), 2);
    EXPECT_EQ(dims[0].size, 6);
    EXPECT_TRUE(dims[0].boundOp.has_value());
    EXPECT_EQ(dims[1].size, 4);
    EXPECT_TRUE(dims[1].boundOp.has_value());
  }
}

TEST(RunBatchedMatrixOpAtStaticBounds,
     RestoresBoundedMinRowsColsWhenOneMatrixDimIsStatic) {
  // Case 1: M is bounded (<= 8) and N is static 4 -> emits MinOp with constant
  // N bound and restores bound 4 on kMinRowsCols.
  {
    OpBuilderUtilsBuilder op_builder_utils_builder;
    mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
    mlir::func::FunctionBuilder fb(mb, "main");
    mlir::MlirOp input = MakeBoundedArg(fb, {6, 8, 4}, {0, 1});
    const std::array<MatrixOutputSpec, 1> specs = {
        MatrixOutputSpec{.trailing_dims = {MatrixDimKind::kMinRowsCols}},
    };
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        RunBatchedMatrixOpAtStaticBounds<1>(
            input, specs,
            [](mlir::MlirOp static_in) -> absl::StatusOr<mlir::MlirOp> {
              return mlir::stablehlo::Reshape(
                  mlir::stablehlo::Slice(static_in, {0, 0, 0}, {6, 4, 1},
                                         {1, 1, 1}),
                  {6, 4});
            }));
    mlir::func::Return(fb, {out});
    mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
        << DebugString(module.get());

    int num_mins = 0;
    module->walk([&](mlir::stablehlo::MinOp) { ++num_mins; });
    EXPECT_EQ(num_mins, 1);

    const mlir::stablehlo::Dimensions dims = GetDimensions(out);
    ASSERT_EQ(dims.size(), 2);
    EXPECT_EQ(dims[0].size, 6);
    EXPECT_TRUE(dims[0].boundOp.has_value());
    EXPECT_EQ(dims[1].size, 4);
    EXPECT_TRUE(dims[1].boundOp.has_value());
  }

  // Case 2: M is static 4 and N is bounded (<= 8) -> emits MinOp with constant
  // M bound and restores bound 4 on kMinRowsCols.
  {
    OpBuilderUtilsBuilder op_builder_utils_builder;
    mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
    mlir::func::FunctionBuilder fb(mb, "main");
    mlir::MlirOp input = MakeBoundedArg(fb, {6, 4, 8}, {0, 2});
    const std::array<MatrixOutputSpec, 1> specs = {
        MatrixOutputSpec{.trailing_dims = {MatrixDimKind::kMinRowsCols}},
    };
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::MlirOp out,
        RunBatchedMatrixOpAtStaticBounds<1>(
            input, specs,
            [](mlir::MlirOp static_in) -> absl::StatusOr<mlir::MlirOp> {
              return mlir::stablehlo::Reshape(
                  mlir::stablehlo::Slice(static_in, {0, 0, 0}, {6, 4, 1},
                                         {1, 1, 1}),
                  {6, 4});
            }));
    mlir::func::Return(fb, {out});
    mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
    ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
        << DebugString(module.get());

    int num_mins = 0;
    module->walk([&](mlir::stablehlo::MinOp) { ++num_mins; });
    EXPECT_EQ(num_mins, 1);

    const mlir::stablehlo::Dimensions dims = GetDimensions(out);
    ASSERT_EQ(dims.size(), 2);
    EXPECT_EQ(dims[0].size, 6);
    EXPECT_TRUE(dims[0].boundOp.has_value());
    EXPECT_EQ(dims[1].size, 4);
    EXPECT_TRUE(dims[1].boundOp.has_value());
  }
}

TEST(RunBatchedMatrixOpAtStaticBounds, ZeroesInputPastRuntimeSizes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {6, 8, 4}, {1, 2});

  const std::array<MatrixOutputSpec, 1> specs = {
      MatrixOutputSpec{
          .trailing_dims = {MatrixDimKind::kRows, MatrixDimKind::kCols}},
  };
  std::optional<mlir::MlirOp> builder_input;
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp out,
                          RunBatchedMatrixOpAtStaticBounds<1>(
                              input, specs,
                              [&builder_input](mlir::MlirOp static_in)
                                  -> absl::StatusOr<mlir::MlirOp> {
                                builder_input = static_in;
                                return static_in;
                              }));
  mlir::func::Return(fb, {out});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  // `static_builder` must see the static input with elements past the runtime
  // sizes replaced by zero, i.e. `select(in_bounds, static_input, zeros)`.
  ASSERT_TRUE(builder_input.has_value());
  EXPECT_TRUE(GetTensorTypeOrDie(*builder_input).hasStaticShape());
  auto select =
      builder_input->getValue().getDefiningOp<mlir::stablehlo::SelectOp>();
  ASSERT_TRUE(select) << DebugString(module.get());
  EXPECT_TRUE(
      select.getOnTrue().getDefiningOp<mlir::stablehlo::SetDimensionSizeOp>())
      << DebugString(module.get());
  int num_compares = 0;
  module->walk([&](mlir::stablehlo::CompareOp) { ++num_compares; });
  EXPECT_EQ(num_compares, 2);
}

TEST(RunBatchedMatrixOpAtStaticBounds, RunsStaticInputDirectly) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {3, 5, 4}, {});

  const std::array<MatrixOutputSpec, 2> specs = {
      MatrixOutputSpec{.trailing_dims = {MatrixDimKind::kStatic},
                       .batch_mode = MatrixBatchMode::kNoBatchDims},
      MatrixOutputSpec{
          .trailing_dims = {MatrixDimKind::kMinRowsCols, MatrixDimKind::kCols}},
  };
  TT_ASSERT_OK_AND_ASSIGN(
      auto outs,
      RunBatchedMatrixOpAtStaticBounds<2>(
          input, specs,
          [](mlir::MlirOp static_in) -> absl::StatusOr<MlirOpResults<2>> {
            EXPECT_TRUE(GetTensorTypeOrDie(static_in).hasStaticShape());
            mlir::MlirOp empty_q = MakeConstant(
                static_in.getBuilder(), 0.0f,
                static_in.getBuilder().getOpBuilder().getF32Type(), {0});
            mlir::MlirOp r = mlir::stablehlo::Slice(static_in, {0, 0, 0},
                                                    {3, 4, 4}, {1, 1, 1});
            return MlirOpResults<2>{empty_q, r};
          }));
  auto [q_out, r_out] = outs;
  mlir::func::Return(fb, {q_out, r_out});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  int num_set_dim_sizes = 0;
  module->walk(
      [&](mlir::stablehlo::SetDimensionSizeOp) { ++num_set_dim_sizes; });
  EXPECT_EQ(num_set_dim_sizes, 0);
  EXPECT_TRUE(GetTensorTypeOrDie(q_out).hasStaticShape());
  EXPECT_TRUE(GetTensorTypeOrDie(r_out).hasStaticShape());
}

TEST(RunBatchedMatrixOpAtStaticBounds, RestoresNoBatchStaticAndColsSpecs) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input = MakeBoundedArg(fb, {6, 8, 4}, {0, 1, 2});

  const std::array<MatrixOutputSpec, 2> specs = {
      MatrixOutputSpec{.trailing_dims = {MatrixDimKind::kStatic},
                       .batch_mode = MatrixBatchMode::kNoBatchDims},
      MatrixOutputSpec{
          .trailing_dims = {MatrixDimKind::kMinRowsCols, MatrixDimKind::kCols}},
  };
  TT_ASSERT_OK_AND_ASSIGN(
      auto outs,
      RunBatchedMatrixOpAtStaticBounds<2>(
          input, specs,
          [](mlir::MlirOp static_in) -> absl::StatusOr<MlirOpResults<2>> {
            mlir::MlirOp empty_q = MakeConstant(
                static_in.getBuilder(), 0.0f,
                static_in.getBuilder().getOpBuilder().getF32Type(), {0});
            mlir::MlirOp r = mlir::stablehlo::Slice(static_in, {0, 0, 0},
                                                    {6, 4, 4}, {1, 1, 1});
            return MlirOpResults<2>{empty_q, r};
          }));
  auto [q_out, r_out] = outs;
  mlir::func::Return(fb, {q_out, r_out});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  const mlir::stablehlo::Dimensions q_dims = GetDimensions(q_out);
  ASSERT_EQ(q_dims.size(), 1);
  EXPECT_EQ(q_dims[0].size, 0);
  EXPECT_FALSE(q_dims[0].boundOp.has_value());

  const mlir::stablehlo::Dimensions r_dims = GetDimensions(r_out);
  ASSERT_EQ(r_dims.size(), 3);
  EXPECT_EQ(r_dims[0].size, 6);
  EXPECT_TRUE(r_dims[0].boundOp.has_value());
  EXPECT_EQ(r_dims[1].size, 4);
  EXPECT_TRUE(r_dims[1].boundOp.has_value());
  EXPECT_EQ(r_dims[2].size, 4);
  EXPECT_TRUE(r_dims[2].boundOp.has_value());
}

TEST(RunBatchedMatrixOpAtStaticBounds, RejectsBoundedDimAboveInt32Max) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp input =
      MakeBoundedArg(fb, {4, int64_t{1} << 31}, /*bound_dims=*/{1});

  const std::array<MatrixOutputSpec, 1> specs = {
      MatrixOutputSpec{
          .trailing_dims = {MatrixDimKind::kRows, MatrixDimKind::kCols}},
  };
  bool builder_called = false;
  EXPECT_THAT(
      RunBatchedMatrixOpAtStaticBounds<1>(
          input, specs,
          [&](mlir::MlirOp static_in) -> absl::StatusOr<MlirOpResults<1>> {
            builder_called = true;
            return MlirOpResults<1>{static_in};
          }),
      StatusIs(error::kInvalidArgument,
               HasSubstr("bounded dynamic dimension 1 upper bound 2147483648 "
                         "exceeds int32 maximum")));
  EXPECT_FALSE(builder_called);
}

class FingerprintModuleForCacheKeyTest : public testing::Test {
 protected:
  FingerprintModuleForCacheKeyTest() {
    mlir::DialectRegistry registry;
    mlir::stablehlo::registerAllDialects(registry);
    registry.insert<mlir::func::FuncDialect, mlir::DLTIDialect>();
    ctx_.appendDialectRegistry(registry);
    ctx_.loadAllAvailableDialects();
  }

  absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> ParseTestModule(
      std::string_view mlir_text) {
    mlir::OwningOpRef<mlir::ModuleOp> mod =
        mlir::parseSourceString<mlir::ModuleOp>(
            llvm::StringRef(mlir_text.data(), mlir_text.size()),
            mlir::ParserConfig{&ctx_});
    TT_RET_CHECK(mod.get() != nullptr, error::kInvalidArgument)
        << "failed to parse test MLIR module:\n"
        << mlir_text;
    return mod;
  }

  mlir::MLIRContext ctx_;
};

TEST_F(FingerprintModuleForCacheKeyTest,
       IgnoresLocationsAndModuleSymNameAndVisibility) {
  // Guard that `ModuleOp`'s inherent attribute list only contains attributes
  // explicitly handled or excluded by `FingerprintModuleForCacheKey`.
  EXPECT_THAT(mlir::ModuleOp::getAttributeNames(),
              UnorderedElementsAre("sym_name", "sym_visibility", "dlti"));

  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> unnamed,
                          ParseTestModule(R"mlir(
    module {
      func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %0 = stablehlo.add %x, %x : tensor<2x3xf32>
        return %0 : tensor<2x3xf32>
      }
    }
  )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> site_a,
                          ParseTestModule(R"mlir(
    module @tt_jit_site_a {
      func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %0 = stablehlo.add %x, %x : tensor<2x3xf32> loc("site_a")
        return %0 : tensor<2x3xf32>
      }
    }
  )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> site_b,
                          ParseTestModule(R"mlir(
    module @tt_jit_site_b {
      func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %0 = stablehlo.add %x, %x : tensor<2x3xf32> loc("site_b")
        return %0 : tensor<2x3xf32>
      }
    }
  )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> private_mod,
                          ParseTestModule(R"mlir(
    module @tt_jit_site_c {
      func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %0 = stablehlo.add %x, %x : tensor<2x3xf32>
        return %0 : tensor<2x3xf32>
      }
    }
  )mlir"));
  private_mod->setSymVisibility("private");
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> different_op,
                          ParseTestModule(R"mlir(
    module {
      func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %0 = stablehlo.multiply %x, %x : tensor<2x3xf32>
        return %0 : tensor<2x3xf32>
      }
    }
  )mlir"));

  const FingerprintType fp_unnamed = FingerprintModuleForCacheKey(*unnamed);
  EXPECT_EQ(FingerprintModuleForCacheKey(*site_a), fp_unnamed);
  EXPECT_EQ(FingerprintModuleForCacheKey(*site_b), fp_unnamed);
  EXPECT_EQ(FingerprintModuleForCacheKey(*private_mod), fp_unnamed);
  EXPECT_NE(FingerprintModuleForCacheKey(*different_op), fp_unnamed);
}

TEST_F(FingerprintModuleForCacheKeyTest,
       DistinguishesDltiAndDiscardableModuleAttrs) {
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> plain,
                          ParseTestModule(R"mlir(
    module {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        return %x : tensor<2xf32>
      }
    }
  )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> with_dlti_a,
                          ParseTestModule(R"mlir(
    module <{dlti = #dlti.map<"chip" = "v5">}> {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        return %x : tensor<2xf32>
      }
    }
  )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> with_dlti_b,
                          ParseTestModule(R"mlir(
    module <{dlti = #dlti.map<"chip" = "v6">}> {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        return %x : tensor<2xf32>
      }
    }
  )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> with_discardable_a,
      ParseTestModule(R"mlir(
    module attributes {mhlo.frontend_attributes = {a = "1"}} {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        return %x : tensor<2xf32>
      }
    }
  )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> with_discardable_b,
      ParseTestModule(R"mlir(
    module attributes {mhlo.frontend_attributes = {a = "2"}} {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        return %x : tensor<2xf32>
      }
    }
  )mlir"));

  const FingerprintType fp_plain = FingerprintModuleForCacheKey(*plain);
  const FingerprintType fp_dlti_a = FingerprintModuleForCacheKey(*with_dlti_a);
  const FingerprintType fp_dlti_b = FingerprintModuleForCacheKey(*with_dlti_b);
  const FingerprintType fp_attr_a =
      FingerprintModuleForCacheKey(*with_discardable_a);
  const FingerprintType fp_attr_b =
      FingerprintModuleForCacheKey(*with_discardable_b);

  EXPECT_NE(fp_dlti_a, fp_plain);
  EXPECT_NE(fp_dlti_b, fp_plain);
  EXPECT_NE(fp_dlti_a, fp_dlti_b);
  EXPECT_NE(fp_attr_a, fp_plain);
  EXPECT_NE(fp_attr_b, fp_plain);
  EXPECT_NE(fp_attr_a, fp_attr_b);
  EXPECT_NE(fp_dlti_a, fp_attr_a);
}

TEST_F(FingerprintModuleForCacheKeyTest,
       DistinguishesDenseConstantsAndMultiBlockTailEdits) {
  // Dense constant (64 elements > 16 default threshold) differing only at the
  // last element, guarding against accidental small elision limits.
  auto make_large_const_module = [](int last_val) {
    std::string elems;
    for (int i = 0; i < 64; ++i) {
      if (i > 0) {
        absl::StrAppend(&elems, ", ");
      }
      absl::StrAppend(&elems, i == 63 ? last_val : i);
    }
    return absl::StrCat(
        "module { func.func @main() -> tensor<64xi32> { "
        "%c = stablehlo.constant dense<[",
        elems, "]> : tensor<64xi32> return %c : tensor<64xi32> } }");
  };
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> large_a,
                          ParseTestModule(make_large_const_module(63)));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> large_b,
                          ParseTestModule(make_large_const_module(999)));
  EXPECT_NE(FingerprintModuleForCacheKey(*large_a),
            FingerprintModuleForCacheKey(*large_b));

  // Multi-block streaming (> 8192 location-free printed bytes) to exercise
  // multiple 4096-byte FingerprintOstream chunk flushes and tail sensitivity.
  auto make_long_module = [](int tail_const) {
    std::string body =
        "module { func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {\n";
    std::string prev = "%x";
    for (int i = 0; i < 200; ++i) {
      const std::string cur = absl::StrCat("%v", i);
      absl::StrAppend(&body, "  ", cur, " = stablehlo.add ", prev, ", ", prev,
                      " : tensor<2x3xf32>\n");
      prev = cur;
    }
    absl::StrAppend(&body, "  %tail = stablehlo.constant dense<", tail_const,
                    ".0> : tensor<2x3xf32>\n");
    absl::StrAppend(&body, "  %out = stablehlo.add ", prev,
                    ", %tail : tensor<2x3xf32>\n");
    absl::StrAppend(&body, "  return %out : tensor<2x3xf32>\n} }\n");
    return body;
  };
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> long_a1,
                          ParseTestModule(make_long_module(1)));
  ASSERT_GT(DebugString(*long_a1, DebugStringOptions::kDisableDebugInfo).size(),
            8192);
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> long_a2,
                          ParseTestModule(make_long_module(1)));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> long_b,
                          ParseTestModule(make_long_module(2)));
  EXPECT_EQ(FingerprintModuleForCacheKey(*long_a1),
            FingerprintModuleForCacheKey(*long_a2));
  EXPECT_NE(FingerprintModuleForCacheKey(*long_a1),
            FingerprintModuleForCacheKey(*long_b));
}

TEST_F(FingerprintModuleForCacheKeyTest, IgnoresAsmPrinterCommandLineOptions) {
  // The module has a large dense constant, locations (including a `NameLoc`
  // result), regions, two functions, value users, and an aliasable attribute,
  // so each option below changes how it prints with default flags.
  constexpr std::string_view kModuleTemplate = R"mlir(
    module {
      func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
        %c = stablehlo.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xf32> loc("const")
        %y = stablehlo.add %x, %c : tensor<4xf32>
        %z = func.call @helper(%y) {test.map = affine_map<(d0) -> (d0 + OFFSET)>} : (tensor<4xf32>) -> tensor<4xf32>
        return %z : tensor<4xf32>
      }
      func.func private @helper(%x: tensor<4xf32>) -> tensor<4xf32> {
        %y = stablehlo.multiply %x, %x : tensor<4xf32>
        return %y : tensor<4xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> mod,
      ParseTestModule(absl::StrReplaceAll(kModuleTemplate, {{"OFFSET", "1"}})));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> other_map_mod,
      ParseTestModule(absl::StrReplaceAll(kModuleTemplate, {{"OFFSET", "2"}})));
  const FingerprintType expected_fp = FingerprintModuleForCacheKey(*mod);
  const FingerprintType other_map_fp =
      FingerprintModuleForCacheKey(*other_map_mod);
  ASSERT_NE(expected_fp, other_map_fp);
  // Prints the body ops like `FingerprintModuleForCacheKey`, but with default
  // `OpPrintingFlags`, which apply registered command-line options.
  const auto print_with_default_flags = [&mod] {
    std::string text;
    llvm::raw_string_ostream os(text);
    mlir::AsmState state(*mod, mlir::OpPrintingFlags());
    for (mlir::Operation& op : mod->getBody()->getOperations()) {
      op.print(os, state);
    }
    return text;
  };
  const std::string default_text = print_with_default_flags();

  mlir::registerAsmPrinterCLOptions();
  auto& options = llvm::cl::getRegisteredOptions();
  constexpr std::array<std::pair<std::string_view, std::string_view>, 9>
      kOptions = {{
          {"mlir-elide-elementsattrs-if-larger",
           "--mlir-elide-elementsattrs-if-larger=1"},
          {"mlir-print-elementsattrs-with-hex-if-larger",
           "--mlir-print-elementsattrs-with-hex-if-larger=1"},
          {"mlir-print-debuginfo", "--mlir-print-debuginfo"},
          {"mlir-print-op-generic", "--mlir-print-op-generic"},
          {"mlir-print-skip-regions", "--mlir-print-skip-regions"},
          {"mlir-print-value-users", "--mlir-print-value-users"},
          {"mlir-print-unique-ssa-ids", "--mlir-print-unique-ssa-ids"},
          {"mlir-use-nameloc-as-prefix", "--mlir-use-nameloc-as-prefix"},
          {"mlir-print-always-use-aliases", "--mlir-print-always-use-aliases"},
      }};
  for (const auto& [name, flag] : kOptions) {
    SCOPED_TRACE(flag);
    const auto option = options.find(llvm::StringRef(name.data(), name.size()));
    ASSERT_NE(option, options.end());
    const std::string flag_str(flag);
    const std::array<const char*, 2> argv = {"op_builder_utils_test",
                                             flag_str.c_str()};
    std::string errors;
    llvm::raw_string_ostream errors_os(errors);
    ASSERT_TRUE(llvm::cl::ParseCommandLineOptions(static_cast<int>(argv.size()),
                                                  argv.data(), /*Overview=*/"",
                                                  &errors_os))
        << errors;
    const absl::Cleanup reset_option = [&option] { option->second->reset(); };
    EXPECT_NE(print_with_default_flags(), default_text);
    EXPECT_EQ(FingerprintModuleForCacheKey(*mod), expected_fp);
    EXPECT_EQ(FingerprintModuleForCacheKey(*other_map_mod), other_map_fp);
  }
}

TEST_F(FingerprintModuleForCacheKeyTest,
       IgnoresAssumeVerifiedCommandLineOption) {
  // `func.return` without the result that `@main` declares fails verification,
  // so default flags print this module in generic form unless
  // `--mlir-print-assume-verified` skips the verifier.
  constexpr std::string_view kInvalidModule = R"mlir(
    module {
      func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
        func.return
      }
    }
  )mlir";
  mlir::OwningOpRef<mlir::ModuleOp> mod =
      mlir::parseSourceString<mlir::ModuleOp>(
          llvm::StringRef(kInvalidModule.data(), kInvalidModule.size()),
          mlir::ParserConfig(&ctx_, /*verifyAfterParse=*/false));
  ASSERT_NE(mod.get(), nullptr);
  const auto print_with_default_flags = [&mod] {
    std::string text;
    llvm::raw_string_ostream os(text);
    mlir::AsmState state(*mod, mlir::OpPrintingFlags());
    for (mlir::Operation& op : mod->getBody()->getOperations()) {
      op.print(os, state);
    }
    return text;
  };
  const std::string default_text = print_with_default_flags();
  ASSERT_THAT(default_text, HasSubstr("\"func.return\""));
  const FingerprintType expected_fp = FingerprintModuleForCacheKey(*mod);

  mlir::registerAsmPrinterCLOptions();
  auto& options = llvm::cl::getRegisteredOptions();
  const auto option = options.find("mlir-print-assume-verified");
  ASSERT_NE(option, options.end());
  const std::array<const char*, 2> argv = {"op_builder_utils_test",
                                           "--mlir-print-assume-verified"};
  std::string errors;
  llvm::raw_string_ostream errors_os(errors);
  ASSERT_TRUE(llvm::cl::ParseCommandLineOptions(
      static_cast<int>(argv.size()), argv.data(), /*Overview=*/"", &errors_os))
      << errors;
  const absl::Cleanup reset_option = [&option] { option->second->reset(); };
  EXPECT_NE(print_with_default_flags(), default_text);
  EXPECT_EQ(FingerprintModuleForCacheKey(*mod), expected_fp);
}

TEST_F(FingerprintModuleForCacheKeyTest,
       HandlesEmptyModuleAndExactBlockMultipleLength) {
  // Empty module (0 top-level ops) produces a stable fingerprint distinct from
  // one carrying discardable module attributes.
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> empty_a,
                          ParseTestModule("module {}"));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> empty_b,
                          ParseTestModule("module {}"));
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> empty_with_attr,
      ParseTestModule(
          R"mlir(module attributes {mhlo.frontend_attributes = {tag = "1"}} {})mlir"));
  EXPECT_EQ(FingerprintModuleForCacheKey(*empty_a),
            FingerprintModuleForCacheKey(*empty_b));
  EXPECT_NE(FingerprintModuleForCacheKey(*empty_a),
            FingerprintModuleForCacheKey(*empty_with_attr));

  // Construct two modules whose printed representation in
  // `FingerprintModuleForCacheKey` is an exact 4096-byte multiple (so
  // `FingerprintOstream::Finish()` sees `buf_len_ == 0`), differing only in the
  // final padding character.
  auto make_exact_block_module = [&](char last_char, size_t pad_len) {
    std::string pad(pad_len, 'a');
    if (!pad.empty()) {
      pad.back() = last_char;
    }
    return ParseTestModule(
        absl::StrCat("module attributes {mhlo.frontend_attributes = {pad = \"",
                     pad, "\"}} {}"));
  };
  auto printed_length = [](mlir::ModuleOp mod) -> size_t {
    std::string printed;
    llvm::raw_string_ostream os(printed);
    mlir::OpPrintingFlags flags;
    flags.enableDebugInfo(false).alwaysUseAliases(false);
    mlir::AsmState state(mod, flags);
    os << "module attributes ";
    mod->getDiscardableAttrDictionary().print(os, state);
    os << " {\n}\n";
    return printed.size();
  };
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> base_mod,
                          make_exact_block_module('a', /*pad_len=*/0));
  const size_t base_len = printed_length(*base_mod);
  ASSERT_LT(base_len, 4096);
  const size_t exact_block_pad_len = 4096 - base_len;
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> exact_a1,
                          make_exact_block_module('a', exact_block_pad_len));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> exact_a2,
                          make_exact_block_module('a', exact_block_pad_len));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> exact_b,
                          make_exact_block_module('b', exact_block_pad_len));
  ASSERT_EQ(printed_length(*exact_a1), 4096);

  EXPECT_EQ(FingerprintModuleForCacheKey(*exact_a1),
            FingerprintModuleForCacheKey(*exact_a2));
  EXPECT_NE(FingerprintModuleForCacheKey(*exact_a1),
            FingerprintModuleForCacheKey(*exact_b));

  // Exercise a single write larger than the 4096-byte streaming block so
  // `FingerprintOstream::write_impl` loops across multiple block flushes.
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> multi_a1,
                          make_exact_block_module('a', /*pad_len=*/5000));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> multi_a2,
                          make_exact_block_module('a', /*pad_len=*/5000));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> multi_b,
                          make_exact_block_module('b', /*pad_len=*/5000));
  EXPECT_EQ(FingerprintModuleForCacheKey(*multi_a1),
            FingerprintModuleForCacheKey(*multi_a2));
  EXPECT_NE(FingerprintModuleForCacheKey(*multi_a1),
            FingerprintModuleForCacheKey(*multi_b));

  // Unescaped identifier > 4096 bytes streams via a single contiguous
  // `write_impl` call (unlike escaped StringAttr), exercising the exact
  // `buf_.size() - buf_len_` chunk cap and post-block hashing past offset 4120.
  auto make_long_symbol_module = [](char tail_char) {
    std::string sym(4200, 'a');
    sym.back() = tail_char;
    return absl::StrCat(
        "module { func.func private @", sym,
        "() -> () { return } func.func @main() -> () { return } }");
  };
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> sym_a,
                          ParseTestModule(make_long_symbol_module('a')));
  TT_ASSERT_OK_AND_ASSIGN(const mlir::OwningOpRef<mlir::ModuleOp> sym_b,
                          ParseTestModule(make_long_symbol_module('b')));
  EXPECT_NE(FingerprintModuleForCacheKey(*sym_a),
            FingerprintModuleForCacheKey(*sym_b));
}

TEST(ComputePhiloxStepCountTest, RoundsUpTo128BitStepsAndRejectsOverflow) {
  using absl_testing::IsOkAndHolds;

  EXPECT_THAT(ComputePhiloxStepCount(/*num_elements=*/0, /*bit_width=*/32),
              IsOkAndHolds(uint64_t{0}));
  EXPECT_THAT(ComputePhiloxStepCount(/*num_elements=*/1, /*bit_width=*/32),
              IsOkAndHolds(uint64_t{1}));
  EXPECT_THAT(ComputePhiloxStepCount(/*num_elements=*/4, /*bit_width=*/32),
              IsOkAndHolds(uint64_t{1}));
  EXPECT_THAT(ComputePhiloxStepCount(/*num_elements=*/5, /*bit_width=*/32),
              IsOkAndHolds(uint64_t{2}));
  EXPECT_THAT(ComputePhiloxStepCount(/*num_elements=*/8, /*bit_width=*/64),
              IsOkAndHolds(uint64_t{4}));
  EXPECT_THAT(ComputePhiloxStepCount(std::numeric_limits<int64_t>::max(),
                                     /*bit_width=*/2),
              IsOkAndHolds(uint64_t{1} << 57));
  EXPECT_THAT(ComputePhiloxStepCount(std::numeric_limits<int64_t>::max(),
                                     /*bit_width=*/64),
              Not(IsOk()));
}

TEST(BuildRngStepOffsetShloTest, EmitsUi64StepIncrement) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const mlir::RankedTensorType state_type = mlir::makeTensorType(
      *fb.getOpBuilder().getContext(), {2}, mlir::ElementType::UI64);
  mlir::MlirOp state = mlir::func::Argument(fb, state_type);

  mlir::MlirOp direct_offset = BuildRngStepOffsetShlo(state, /*step_offset=*/5);

  auto add_op = mlir::dyn_cast_or_null<mlir::stablehlo::AddOp>(
      direct_offset.getValue().getDefiningOp());
  ASSERT_TRUE(add_op);
  EXPECT_EQ(add_op.getLhs(), state.getValue());
  auto cst_op = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
      add_op.getRhs().getDefiningOp());
  ASSERT_TRUE(cst_op);
  EXPECT_EQ(cst_op.getType(), state_type);
  const auto attr = mlir::cast<mlir::DenseElementsAttr>(cst_op.getValue());
  const std::vector<uint64_t> values(attr.value_begin<uint64_t>(),
                                     attr.value_end<uint64_t>());
  EXPECT_THAT(values, ElementsAre(uint64_t{0}, uint64_t{5}));

  mlir::func::Return(fb, direct_offset);
  const mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(MakeUninitializedBufferTest,
     EmitsDistinctSideEffectFreeAllocateBufferOps) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const mlir::RankedTensorType tensor_type = mlir::makeTensorType(
      *fb.getOpBuilder().getContext(), {2, 4}, mlir::ElementType::BF16);

  mlir::MlirOp buf1 = MakeUninitializedBuffer(fb, tensor_type);
  mlir::MlirOp buf2 = MakeUninitializedBuffer(fb, tensor_type);
  const mlir::RankedTensorType scalar_type = mlir::makeTensorType(
      *fb.getOpBuilder().getContext(), /*shape=*/{}, mlir::ElementType::BF16);
  mlir::MlirOp scalar_buf = MakeUninitializedBuffer(fb, scalar_type);

  auto op1 = mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
      buf1.getValue().getDefiningOp());
  auto op2 = mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
      buf2.getValue().getDefiningOp());
  auto scalar_op = mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
      scalar_buf.getValue().getDefiningOp());
  ASSERT_TRUE(op1);
  ASSERT_TRUE(op2);
  ASSERT_TRUE(scalar_op);
  EXPECT_EQ(op1.getCallTargetName(), "AllocateBuffer");
  EXPECT_EQ(op2.getCallTargetName(), "AllocateBuffer");
  EXPECT_EQ(scalar_op.getCallTargetName(), "AllocateBuffer");
  EXPECT_EQ(op1->getNumOperands(), 0);
  EXPECT_EQ(op2->getNumOperands(), 0);
  EXPECT_EQ(scalar_op->getNumOperands(), 0);
  EXPECT_FALSE(op1.getHasSideEffect());
  EXPECT_FALSE(op2.getHasSideEffect());
  EXPECT_FALSE(scalar_op.getHasSideEffect());
  EXPECT_EQ(buf1.getType(), tensor_type);
  EXPECT_EQ(buf2.getType(), tensor_type);
  EXPECT_EQ(scalar_buf.getType(), scalar_type);
  EXPECT_NE(buf1.getValue(), buf2.getValue());

  mlir::func::Return(fb, {buf1, buf2, scalar_buf});
  const mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(MakeUninitializedBufferTest,
     EmitsEmptyConstantForZeroElementStaticShapes) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MLIRContext& ctx = *fb.getOpBuilder().getContext();

  const mlir::RankedTensorType f32_empty =
      mlir::makeTensorType(ctx, {0, 4}, mlir::ElementType::F32);
  const mlir::RankedTensorType i32_empty =
      mlir::makeTensorType(ctx, {2, 0}, mlir::ElementType::I32);
  const mlir::RankedTensorType c64_empty =
      mlir::makeTensorType(ctx, {0}, mlir::ElementType::COMPLEXF32);
  const mlir::RankedTensorType pred_empty =
      mlir::makeTensorType(ctx, {0}, mlir::ElementType::PRED);
  const mlir::RankedTensorType ui8_empty =
      mlir::makeTensorType(ctx, {0, 3}, mlir::ElementType::UI8);
  const mlir::RankedTensorType bf16_empty =
      mlir::makeTensorType(ctx, {0, 2}, mlir::ElementType::BF16);
  const mlir::RankedTensorType f8_empty =
      mlir::makeTensorType(ctx, {0}, mlir::ElementType::F8E4M3FN);
  const mlir::RankedTensorType overflow_guard_empty = mlir::makeTensorType(
      ctx, {0, int64_t{1} << 32, int64_t{1} << 32}, mlir::ElementType::F32);

  mlir::MlirOp buf_f32 = MakeUninitializedBuffer(fb, f32_empty);
  mlir::MlirOp buf_i32 = MakeUninitializedBuffer(fb, i32_empty);
  mlir::MlirOp buf_c64 = MakeUninitializedBuffer(fb, c64_empty);
  mlir::MlirOp buf_pred = MakeUninitializedBuffer(fb, pred_empty);
  mlir::MlirOp buf_ui8 = MakeUninitializedBuffer(fb, ui8_empty);
  mlir::MlirOp buf_bf16 = MakeUninitializedBuffer(fb, bf16_empty);
  mlir::MlirOp buf_f8 = MakeUninitializedBuffer(fb, f8_empty);
  mlir::MlirOp buf_huge = MakeUninitializedBuffer(fb, overflow_guard_empty);

  for (const auto& [op, expected_type] :
       {std::pair{buf_f32, f32_empty}, std::pair{buf_i32, i32_empty},
        std::pair{buf_c64, c64_empty}, std::pair{buf_pred, pred_empty},
        std::pair{buf_ui8, ui8_empty}, std::pair{buf_bf16, bf16_empty},
        std::pair{buf_f8, f8_empty},
        std::pair{buf_huge, overflow_guard_empty}}) {
    auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
        op.getValue().getDefiningOp());
    ASSERT_TRUE(cst);
    EXPECT_EQ(op.getType(), expected_type);
  }

  mlir::func::Return(fb, {buf_f32, buf_i32, buf_c64, buf_pred, buf_ui8,
                          buf_bf16, buf_f8, buf_huge});
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
  int alloc_count = 0;
  module.get().walk([&](mlir::stablehlo::CustomCallOp cc) {
    if (cc.getCallTargetName() == "AllocateBuffer") {
      ++alloc_count;
    }
  });
  EXPECT_EQ(alloc_count, 0);
}

TEST(MakeUninitializedBufferDeathTest, DiesOnNullTensorType) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  EXPECT_DEATH((void)MakeUninitializedBuffer(fb, mlir::RankedTensorType()),
               "Expected non-null tensor_type\\. This is a TorchTPU bug\\.");
}

TEST(MakeUninitializedBufferDeathTest, DiesOnDynamicTensorType) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const mlir::RankedTensorType dynamic_type = mlir::RankedTensorType::get(
      {mlir::ShapedType::kDynamic, 4}, fb.getOpBuilder().getF32Type());
  EXPECT_DEATH((void)MakeUninitializedBuffer(fb, dynamic_type),
               "Expected statically shaped tensor_type for AllocateBuffer\\. "
               "This is a TorchTPU bug\\.");
}

TEST(MakeUninitializedBufferDeathTest, DiesOnEncodedTensorType) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const mlir::RankedTensorType encoded_type = mlir::RankedTensorType::get(
      {4}, fb.getOpBuilder().getF32Type(), fb.getOpBuilder().getUnitAttr());
  EXPECT_DEATH((void)MakeUninitializedBuffer(fb, encoded_type),
               "Expected unencoded tensor_type for AllocateBuffer\\. "
               "This is a TorchTPU bug\\.");
}

bool IsI64SplatConstantValue(const mlir::Value value, const int64_t expected) {
  if (auto bcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
          value.getDefiningOp())) {
    return IsI64SplatConstantValue(bcast.getOperand(), expected);
  }
  if (auto dyn_bcast =
          mlir::dyn_cast_or_null<mlir::stablehlo::DynamicBroadcastInDimOp>(
              value.getDefiningOp())) {
    return IsI64SplatConstantValue(dyn_bcast.getOperand(), expected);
  }
  if (auto set_dim =
          mlir::dyn_cast_or_null<mlir::stablehlo::SetDimensionSizeOp>(
              value.getDefiningOp())) {
    return IsI64SplatConstantValue(set_dim.getOperand(), expected);
  }
  auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
      value.getDefiningOp());
  if (!cst) {
    return false;
  }
  const auto dense = mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
  return dense && dense.isSplat() &&
         dense.getElementType().isSignlessInteger(64) &&
         dense.getSplatValue<llvm::APInt>().getSExtValue() == expected;
}

bool TracesToValueThroughBroadcast(const mlir::Value value,
                                   const mlir::Value expected) {
  if (value == expected) {
    return true;
  }
  if (auto bcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
          value.getDefiningOp())) {
    return TracesToValueThroughBroadcast(bcast.getOperand(), expected);
  }
  if (auto dyn_bcast =
          mlir::dyn_cast_or_null<mlir::stablehlo::DynamicBroadcastInDimOp>(
              value.getDefiningOp())) {
    return TracesToValueThroughBroadcast(dyn_bcast.getOperand(), expected);
  }
  if (auto set_dim =
          mlir::dyn_cast_or_null<mlir::stablehlo::SetDimensionSizeOp>(
              value.getDefiningOp())) {
    return TracesToValueThroughBroadcast(set_dim.getOperand(), expected);
  }
  return false;
}

void ExpectInRangeSelectGuard(const mlir::Value narrowed_or_safe,
                              const mlir::Value indices,
                              const mlir::Value upper_bound,
                              const int64_t expected_sentinel,
                              const bool expect_i32_convert) {
  mlir::Value select_val = narrowed_or_safe;
  if (expect_i32_convert) {
    auto conv = mlir::dyn_cast_or_null<mlir::stablehlo::ConvertOp>(
        narrowed_or_safe.getDefiningOp());
    ASSERT_TRUE(conv) << "expected ConvertOp(i64 -> i32)";
    EXPECT_TRUE(mlir::cast<mlir::RankedTensorType>(conv.getResult().getType())
                    .getElementType()
                    .isSignlessInteger(32));
    select_val = conv.getOperand();
  }
  auto select_op = mlir::dyn_cast_or_null<mlir::stablehlo::SelectOp>(
      select_val.getDefiningOp());
  ASSERT_TRUE(select_op) << "expected SelectOp range guard";
  EXPECT_EQ(select_op.getOnTrue(), indices);
  EXPECT_TRUE(
      IsI64SplatConstantValue(select_op.getOnFalse(), expected_sentinel));

  auto and_op = mlir::dyn_cast_or_null<mlir::stablehlo::AndOp>(
      select_op.getPred().getDefiningOp());
  ASSERT_TRUE(and_op) << "expected AndOp(ge_zero, lt_upper)";
  bool has_ge_zero = false;
  bool has_lt_upper = false;
  for (const mlir::Value side : {and_op.getLhs(), and_op.getRhs()}) {
    auto cmp = mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(
        side.getDefiningOp());
    ASSERT_TRUE(cmp);
    EXPECT_EQ(cmp.getLhs(), indices);
    if (cmp.getComparisonDirection() ==
            mlir::stablehlo::ComparisonDirection::GE &&
        IsI64SplatConstantValue(cmp.getRhs(), 0)) {
      has_ge_zero = true;
    } else if (cmp.getComparisonDirection() ==
                   mlir::stablehlo::ComparisonDirection::LT &&
               TracesToValueThroughBroadcast(cmp.getRhs(), upper_bound)) {
      has_lt_upper = true;
    }
  }
  EXPECT_TRUE(has_ge_zero);
  EXPECT_TRUE(has_lt_upper);
}

TEST(GuardIndicesI64Test, StaticAndScalarRangeMaskAndNarrowing) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MLIRContext& ctx = *fb.getOpBuilder().getContext();
  const mlir::RankedTensorType idx_type =
      mlir::makeTensorType(ctx, {2, 3}, mlir::ElementType::I64);
  const mlir::RankedTensorType scalar_i64_type =
      mlir::makeTensorType(ctx, {}, mlir::ElementType::I64);
  mlir::MlirOp indices = mlir::func::Argument(fb, idx_type);
  mlir::MlirOp scalar_indices = mlir::func::Argument(fb, scalar_i64_type);
  mlir::MlirOp limit = mlir::func::Argument(fb, scalar_i64_type);

  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp narrowed,
      GuardAndNarrowIndicesI64(indices, limit, /*invalid_sentinel=*/-1));
  const mlir::RankedTensorType narrowed_type = GetTensorTypeOrDie(narrowed);
  EXPECT_EQ(narrowed_type.getShape(), llvm::ArrayRef<int64_t>({2, 3}));
  EXPECT_TRUE(narrowed_type.getElementType().isSignlessInteger(32));
  ExpectInRangeSelectGuard(narrowed.getValue(), indices.getValue(),
                           limit.getValue(), /*expected_sentinel=*/-1,
                           /*expect_i32_convert=*/true);

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp scalar_narrowed,
                          GuardAndNarrowIndicesI64(scalar_indices, limit,
                                                   /*invalid_sentinel=*/-1));
  const mlir::RankedTensorType scalar_narrowed_type =
      GetTensorTypeOrDie(scalar_narrowed);
  EXPECT_TRUE(scalar_narrowed_type.getShape().empty());
  EXPECT_TRUE(scalar_narrowed_type.getElementType().isSignlessInteger(32));
  ExpectInRangeSelectGuard(scalar_narrowed.getValue(),
                           scalar_indices.getValue(), limit.getValue(),
                           /*expected_sentinel=*/-1,
                           /*expect_i32_convert=*/true);

  constexpr int64_t kOutOfI32Sentinel = int64_t{1} << 32;
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp mask,
                          BuildInRangeMaskI64(indices, limit));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp kept_i64,
      MaskAndNarrowIndicesI64(indices, mask, kOutOfI32Sentinel,
                              IndexBitWidth::kKeepI64));
  const mlir::RankedTensorType kept_type = GetTensorTypeOrDie(kept_i64);
  EXPECT_EQ(kept_type.getShape(), llvm::ArrayRef<int64_t>({2, 3}));
  EXPECT_TRUE(kept_type.getElementType().isSignlessInteger(64));
  ExpectInRangeSelectGuard(kept_i64.getValue(), indices.getValue(),
                           limit.getValue(), kOutOfI32Sentinel,
                           /*expect_i32_convert=*/false);

  mlir::func::Return(fb, {narrowed, scalar_narrowed, kept_i64});
  const mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(GuardIndicesI64Test, BoundedDynamicMultiDimAndDynamicLimit) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MLIRContext& ctx = *fb.getOpBuilder().getContext();
  const mlir::RankedTensorType bound_idx_type =
      mlir::makeTensorType(ctx, {4, 6}, mlir::ElementType::I64);
  const mlir::RankedTensorType scalar_i32 =
      mlir::makeTensorType(ctx, {}, mlir::ElementType::I32);
  mlir::MlirOp indices_arg = mlir::func::Argument(fb, bound_idx_type);
  mlir::MlirOp dyn_d0 = mlir::func::Argument(fb, scalar_i32);
  mlir::MlirOp dyn_d1 = mlir::func::Argument(fb, scalar_i32);
  mlir::MlirOp indices_dyn0 =
      mlir::stablehlo::SetDimensionSize(indices_arg, dyn_d0, /*dim=*/0);
  mlir::MlirOp indices_dyn =
      mlir::stablehlo::SetDimensionSize(indices_dyn0, dyn_d1, /*dim=*/1);
  mlir::MlirOp dyn_limit = mlir::stablehlo::ConvertElementType(
      mlir::stablehlo::GetDimensionSize(indices_dyn, /*dimension=*/1),
      mlir::getElementType(ctx, mlir::ElementType::I64));

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp guarded_i32,
                          GuardAndNarrowIndicesI64(indices_dyn, dyn_limit,
                                                   /*invalid_sentinel=*/-1));
  const mlir::RankedTensorType out_i32_type = GetTensorTypeOrDie(guarded_i32);
  EXPECT_TRUE(out_i32_type.getElementType().isSignlessInteger(32));
  EXPECT_EQ(out_i32_type.getShape(),
            llvm::ArrayRef<int64_t>(
                {mlir::ShapedType::kDynamic, mlir::ShapedType::kDynamic}));
  const auto ext_i32 =
      mlir::dyn_cast_or_null<mlir::stablehlo::TypeExtensionsAttr>(
          out_i32_type.getEncoding());
  ASSERT_TRUE(ext_i32);
  EXPECT_EQ(ext_i32.getBounds(), llvm::ArrayRef<int64_t>({4, 6}));
  ExpectInRangeSelectGuard(guarded_i32.getValue(), indices_dyn.getValue(),
                           dyn_limit.getValue(), /*expected_sentinel=*/-1,
                           /*expect_i32_convert=*/true);

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp mask,
                          BuildInRangeMaskI64(indices_dyn, dyn_limit));
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::MlirOp guarded_i64,
      MaskAndNarrowIndicesI64(indices_dyn, mask, /*invalid_sentinel=*/-100,
                              IndexBitWidth::kKeepI64));
  const mlir::RankedTensorType out_i64_type = GetTensorTypeOrDie(guarded_i64);
  EXPECT_TRUE(out_i64_type.getElementType().isSignlessInteger(64));
  EXPECT_EQ(out_i64_type.getShape(),
            llvm::ArrayRef<int64_t>(
                {mlir::ShapedType::kDynamic, mlir::ShapedType::kDynamic}));
  const auto ext_i64 =
      mlir::dyn_cast_or_null<mlir::stablehlo::TypeExtensionsAttr>(
          out_i64_type.getEncoding());
  ASSERT_TRUE(ext_i64);
  EXPECT_EQ(ext_i64.getBounds(), llvm::ArrayRef<int64_t>({4, 6}));
  ExpectInRangeSelectGuard(guarded_i64.getValue(), indices_dyn.getValue(),
                           dyn_limit.getValue(), /*expected_sentinel=*/-100,
                           /*expect_i32_convert=*/false);

  mlir::func::Return(fb, {guarded_i32, guarded_i64});
  const mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module.get())));
}

TEST(OffsetsToGroupSizes, StaticAndBoundedOffsetsPreserveShapeAndBounds) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp static_offs =
      MakeBoundedArg(fb, {4}, {}, mlir::ElementType::I64);
  mlir::MlirOp unsigned_offs =
      MakeBoundedArg(fb, {4}, {}, mlir::ElementType::UI32);
  mlir::MlirOp bounded_offs =
      MakeBoundedArg(fb, {6}, {0}, mlir::ElementType::I32);
  mlir::MlirOp empty_offs = MakeBoundedArg(fb, {0}, {}, mlir::ElementType::I64);

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp static_sizes,
                          OffsetsToGroupSizes(static_offs));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp unsigned_sizes,
                          OffsetsToGroupSizes(unsigned_offs));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp bounded_sizes,
                          OffsetsToGroupSizes(bounded_offs));
  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp empty_sizes,
                          OffsetsToGroupSizes(empty_offs));
  mlir::func::Return(
      fb, {static_sizes, unsigned_sizes, bounded_sizes, empty_sizes});
  const mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  EXPECT_EQ(GetTensorTypeOrDie(static_sizes),
            mlir::RankedTensorType::get({4}, fb.getOpBuilder().getI32Type()));
  EXPECT_EQ(GetTensorTypeOrDie(unsigned_sizes),
            mlir::RankedTensorType::get({4}, fb.getOpBuilder().getI32Type()));
  EXPECT_THAT(GetStaticShape(bounded_sizes), ElementsAre(6));
  EXPECT_THAT(GetBoundedDims(bounded_sizes), ElementsAre(0));
  EXPECT_TRUE(GetElementTypeOrSelf(bounded_sizes).isSignlessInteger(32));
  EXPECT_EQ(GetTensorTypeOrDie(empty_sizes),
            mlir::RankedTensorType::get({0}, fb.getOpBuilder().getI32Type()));
}

TEST(OffsetsToGroupSizes, RejectsBoundExceedingInt32Max) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  const int64_t too_large =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
  const auto encoding = mlir::stablehlo::TypeExtensionsAttr::get(
      &fb.getContext(), llvm::ArrayRef<int64_t>{too_large});
  mlir::MlirOp offs = mlir::func::Argument(
      fb,
      mlir::RankedTensorType::get({mlir::ShapedType::kDynamic},
                                  fb.getOpBuilder().getI32Type(), encoding));

  EXPECT_THAT(
      OffsetsToGroupSizes(offs),
      StatusIs(error::kInvalidArgument, HasSubstr("exceeds int32 maximum")));
}

TEST(OffsetsToGroupSizes, RejectsNon1DOffsets) {
  OpBuilderUtilsBuilder op_builder_utils_builder;
  mlir::ModuleBuilder& mb = op_builder_utils_builder.get();
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::MlirOp offs = MakeBoundedArg(fb, {2, 2}, {}, mlir::ElementType::I32);

  EXPECT_THAT(
      OffsetsToGroupSizes(offs),
      StatusIs(error::kInvalidArgument, HasSubstr("expected offs to be 1D")));
}
}  // namespace
}  // namespace torch_tpu
