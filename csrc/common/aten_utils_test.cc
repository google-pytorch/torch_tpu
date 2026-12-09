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

#include "csrc/common/aten_utils.h"

#include <cmath>
#include <cstdint>
#include <limits>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/empty.h"
#include "absl/hash/hash_testing.h"
#include "absl/status/status_matchers.h"
#include "c10/core/SymInt.h"
#include "c10/core/SymIntArrayRef.h"
#include "c10/util/DimVector.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "torch/headeronly/core/ScalarType.h"
#include "torch/headeronly/util/BFloat16.h"
#include "torch/headeronly/util/complex.h"

namespace torch_tpu {
namespace {

using absl_testing::IsOk;
using absl_testing::StatusIs;
using testing::HasSubstr;

TEST(AtenUtilsTest, ConcreteSizeToDimensionsConvertsConcreteSizes) {
  const c10::SymDimVector sizes = {c10::SymInt(2), c10::SymInt(0),
                                   c10::SymInt(5)};
  TT_ASSERT_OK_AND_ASSIGN(const Dimensions dims,
                          ConcreteSizeToDimensions(sizes));
  EXPECT_EQ(dims, (Dimensions{2, 0, 5}));

  const c10::SymDimVector rank7_sizes = {
      c10::SymInt(1), c10::SymInt(2), c10::SymInt(3), c10::SymInt(4),
      c10::SymInt(5), c10::SymInt(6), c10::SymInt(7)};
  TT_ASSERT_OK_AND_ASSIGN(const Dimensions rank7_dims,
                          ConcreteSizeToDimensions(rank7_sizes));
  EXPECT_EQ(rank7_dims, (Dimensions{1, 2, 3, 4, 5, 6, 7}));

  TT_ASSERT_OK_AND_ASSIGN(const Dimensions empty_dims,
                          ConcreteSizeToDimensions(c10::SymIntArrayRef()));
  EXPECT_EQ(empty_dims, Dimensions());
}

TEST(AtenUtilsTest, InferComputationDtypeFloatingPointAndComplex) {
  EXPECT_EQ(InferComputationDtype(at::ScalarType::BFloat16),
            at::ScalarType::Float);
  TT_ASSERT_OK_AND_ASSIGN(const mlir::ElementType bf16_comp,
                          InferComputationDtype(mlir::ElementType::BF16));
  EXPECT_EQ(bf16_comp, mlir::ElementType::F32);

  EXPECT_EQ(InferComputationDtype(at::ScalarType::Half), at::ScalarType::Float);
  TT_ASSERT_OK_AND_ASSIGN(const mlir::ElementType f16_comp,
                          InferComputationDtype(mlir::ElementType::F16));
  EXPECT_EQ(f16_comp, mlir::ElementType::F32);

  EXPECT_EQ(InferComputationDtype(at::ScalarType::Float),
            at::ScalarType::Float);
  TT_ASSERT_OK_AND_ASSIGN(const mlir::ElementType f32_comp,
                          InferComputationDtype(mlir::ElementType::F32));
  EXPECT_EQ(f32_comp, mlir::ElementType::F32);

  EXPECT_EQ(InferComputationDtype(at::ScalarType::Double),
            at::ScalarType::Double);
  TT_ASSERT_OK_AND_ASSIGN(const mlir::ElementType f64_comp,
                          InferComputationDtype(mlir::ElementType::F64));
  EXPECT_EQ(f64_comp, mlir::ElementType::F64);

  EXPECT_EQ(InferComputationDtype(at::ScalarType::Float4_e2m1fn_x2),
            at::ScalarType::Float);
  TT_ASSERT_OK_AND_ASSIGN(const mlir::ElementType fp4_comp,
                          InferComputationDtype(mlir::ElementType::F4E2M1FN));
  EXPECT_EQ(fp4_comp, mlir::ElementType::F32);

  EXPECT_EQ(InferComputationDtype(at::ScalarType::ComplexFloat),
            at::ScalarType::ComplexFloat);
  TT_ASSERT_OK_AND_ASSIGN(const mlir::ElementType cf32_comp,
                          InferComputationDtype(mlir::ElementType::COMPLEXF32));
  EXPECT_EQ(cf32_comp, mlir::ElementType::COMPLEXF32);

  EXPECT_EQ(InferComputationDtype(at::ScalarType::ComplexDouble),
            at::ScalarType::ComplexDouble);
  TT_ASSERT_OK_AND_ASSIGN(const mlir::ElementType cf64_comp,
                          InferComputationDtype(mlir::ElementType::COMPLEXF64));
  EXPECT_EQ(cf64_comp, mlir::ElementType::COMPLEXF64);
}

TEST(AtenUtilsTest, InferComputationDtypeIntegralAndUnsigned) {
  for (const at::ScalarType scalar_type : {
           at::ScalarType::Bool,
           at::ScalarType::Int2,
           at::ScalarType::Int4,
           at::ScalarType::Char,
           at::ScalarType::Short,
           at::ScalarType::Int,
           at::ScalarType::Long,
           at::ScalarType::UInt2,
           at::ScalarType::UInt4,
           at::ScalarType::Byte,
           at::ScalarType::UInt16,
           at::ScalarType::UInt32,
           at::ScalarType::UInt64,
       }) {
    EXPECT_EQ(InferComputationDtype(scalar_type), scalar_type);
  }

  for (const mlir::ElementType elem_type : {
           mlir::ElementType::PRED,
           mlir::ElementType::I2,
           mlir::ElementType::I4,
           mlir::ElementType::I8,
           mlir::ElementType::I16,
           mlir::ElementType::I32,
           mlir::ElementType::I64,
           mlir::ElementType::UI2,
           mlir::ElementType::UI4,
           mlir::ElementType::UI8,
           mlir::ElementType::UI16,
           mlir::ElementType::UI32,
           mlir::ElementType::UI64,
       }) {
    TT_ASSERT_OK_AND_ASSIGN(const mlir::ElementType comp_type,
                            InferComputationDtype(elem_type));
    EXPECT_EQ(comp_type, elem_type);
  }
}

TEST(AtenUtilsTest, CastScalarToDtypeHandlesRoundingOverflowAndWrapping) {
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(1.1), at::ScalarType::Float).toDouble(),
      static_cast<double>(static_cast<float>(1.1)));
  EXPECT_TRUE(std::isinf(
      CastScalarToDtype(at::Scalar(1e5), at::ScalarType::Half).toDouble()));
  EXPECT_GT(CastScalarToDtype(at::Scalar(1e5), at::ScalarType::Half).toDouble(),
            0.0);
  EXPECT_TRUE(std::isinf(
      CastScalarToDtype(at::Scalar(-1e5), at::ScalarType::Half).toDouble()));
  EXPECT_LT(
      CastScalarToDtype(at::Scalar(-1e5), at::ScalarType::Half).toDouble(),
      0.0);
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(1e40), at::ScalarType::Float).toDouble(),
      std::numeric_limits<double>::infinity());
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(-1e40), at::ScalarType::Float).toDouble(),
      -std::numeric_limits<double>::infinity());
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(1e40), at::ScalarType::BFloat16).toDouble(),
      std::numeric_limits<double>::infinity());
  // Values beyond the `float` range round to nearest: `FLT_MAX` below half a
  // unit in the last place, infinity from there on.
  constexpr double kFloatMax = std::numeric_limits<float>::max();
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(0x1.fffffe8p+127), at::ScalarType::Float)
          .toDouble(),
      kFloatMax);
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(-0x1.fffffe8p+127), at::ScalarType::Float)
          .toDouble(),
      -kFloatMax);
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(0x1.ffffffp+127), at::ScalarType::Float)
          .toDouble(),
      std::numeric_limits<double>::infinity());
  EXPECT_TRUE(std::isnan(
      CastScalarToDtype(at::Scalar(std::numeric_limits<double>::quiet_NaN()),
                        at::ScalarType::Half)
          .toDouble()));
  EXPECT_EQ(CastScalarToDtype(at::Scalar(int64_t{1000}), at::ScalarType::Char)
                .toLong(),
            -24);
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(int64_t{-1}), at::ScalarType::Byte).toLong(),
      255);
  EXPECT_TRUE(
      CastScalarToDtype(at::Scalar(true), at::ScalarType::Float).isBoolean());
  // `at::Scalar` stores unsigned values up to `INT64_MAX` as `int64`, so cast
  // a larger one to exercise `uint64` scalars.
  constexpr uint64_t kAboveInt64Max = (uint64_t{1} << 63) + 70000;
  ASSERT_EQ(at::Scalar(kAboveInt64Max).type(), at::ScalarType::UInt64);
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(kAboveInt64Max), at::ScalarType::UInt16)
          .toLong(),
      4464);
  EXPECT_EQ(CastScalarToDtype(at::Scalar(kAboveInt64Max), at::ScalarType::Long)
                .toLong(),
            std::numeric_limits<int64_t>::min() + 70000);
  EXPECT_EQ(CastScalarToDtype(at::Scalar(int64_t{-1}), at::ScalarType::UInt32)
                .toLong(),
            int64_t{std::numeric_limits<uint32_t>::max()});
  EXPECT_EQ(CastScalarToDtype(at::Scalar(int64_t{-1}), at::ScalarType::UInt64)
                .toUInt64(),
            std::numeric_limits<uint64_t>::max());
  EXPECT_EQ(CastScalarToDtype(at::Scalar(int64_t{100000}), at::ScalarType::Half)
                .toDouble(),
            std::numeric_limits<double>::infinity());
  // Floating-point scalars aren't cast to integral dtypes.
  EXPECT_EQ(CastScalarToDtype(at::Scalar(1e40), at::ScalarType::Int).toDouble(),
            1e40);
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(1.1), at::ScalarType::BFloat16).toDouble(),
      static_cast<double>(c10::BFloat16(1.1)));
  EXPECT_TRUE(CastScalarToDtype(at::Scalar(c10::complex<double>(1.0, 2.0)),
                                at::ScalarType::Float)
                  .isComplex());
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(3.5), at::ScalarType::Double).toDouble(),
      3.5);
  EXPECT_EQ(
      CastScalarToDtype(at::Scalar(int64_t{5}), at::ScalarType::Bool).toLong(),
      5);
}

TEST(AtenUtilsTest, CastScalarToDtypeComplexFloatSaturationAndPrecision) {
  constexpr double kFloatMax = std::numeric_limits<float>::max();
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();

  const auto saturated_inf =
      CastScalarToDtype(at::Scalar(c10::complex<double>(1e40, -1e40)),
                        at::ScalarType::ComplexFloat)
          .toComplexDouble();
  EXPECT_EQ(saturated_inf.real(), kInf);
  EXPECT_EQ(saturated_inf.imag(), -kInf);

  const auto saturated_max =
      CastScalarToDtype(
          at::Scalar(c10::complex<double>(0x1.fffffe8p+127, -0x1.fffffe8p+127)),
          at::ScalarType::ComplexFloat)
          .toComplexDouble();
  EXPECT_EQ(saturated_max.real(), kFloatMax);
  EXPECT_EQ(saturated_max.imag(), -kFloatMax);

  const double high_prec_real = 1.0 + 1e-12;
  const double high_prec_imag = -2.0 - 1e-12;
  const auto narrowed_c64 =
      CastScalarToDtype(
          at::Scalar(c10::complex<double>(high_prec_real, high_prec_imag)),
          at::ScalarType::ComplexFloat)
          .toComplexDouble();
  EXPECT_EQ(narrowed_c64.real(),
            static_cast<double>(static_cast<float>(high_prec_real)));
  EXPECT_EQ(narrowed_c64.imag(),
            static_cast<double>(static_cast<float>(high_prec_imag)));

  // Non-finite and signed-zero components pass through without corruption.
  const auto special_c64 =
      CastScalarToDtype(at::Scalar(c10::complex<double>(kNan, -kInf)),
                        at::ScalarType::ComplexFloat)
          .toComplexDouble();
  EXPECT_TRUE(std::isnan(special_c64.real()));
  EXPECT_EQ(special_c64.imag(), -kInf);

  const auto neg_zero_and_pos_inf =
      CastScalarToDtype(at::Scalar(c10::complex<double>(-0.0, kInf)),
                        at::ScalarType::ComplexFloat)
          .toComplexDouble();
  EXPECT_EQ(neg_zero_and_pos_inf.real(), 0.0);
  EXPECT_TRUE(std::signbit(neg_zero_and_pos_inf.real()));
  EXPECT_EQ(neg_zero_and_pos_inf.imag(), kInf);

  // Real floating-point scalars cast to ComplexFloat saturate and become
  // complex scalars; integral scalars are returned unchanged to avoid double
  // rounding (int64 -> double -> float).
  const at::Scalar real_to_c64_scalar =
      CastScalarToDtype(at::Scalar(1e40), at::ScalarType::ComplexFloat);
  ASSERT_TRUE(real_to_c64_scalar.isComplex());
  const auto real_to_c64 = real_to_c64_scalar.toComplexDouble();
  EXPECT_EQ(real_to_c64.real(), kInf);
  EXPECT_EQ(real_to_c64.imag(), 0.0);

  constexpr int64_t kDoubleRoundingInt =
      (int64_t{1} << 60) + (int64_t{1} << 36) + 1;
  const at::Scalar int_to_c64 = CastScalarToDtype(
      at::Scalar(kDoubleRoundingInt), at::ScalarType::ComplexFloat);
  EXPECT_TRUE(int_to_c64.isIntegral(/*includeBool=*/false));
  EXPECT_EQ(int_to_c64.toLong(), kDoubleRoundingInt);
}

TEST(AtenUtilsTest, IsShellDtypeIdentifiesShellAndNonShellDtypes) {
  for (const at::ScalarType shell_dtype : {
           at::ScalarType::Float4_e2m1fn_x2,
           at::ScalarType::Bits1x8,
           at::ScalarType::Bits2x4,
           at::ScalarType::Bits4x2,
           at::ScalarType::Bits8,
           at::ScalarType::Bits16,
           at::ScalarType::UInt1,
           at::ScalarType::UInt2,
           at::ScalarType::UInt3,
           at::ScalarType::UInt4,
           at::ScalarType::UInt5,
           at::ScalarType::UInt6,
           at::ScalarType::UInt7,
           at::ScalarType::Int1,
           at::ScalarType::Int2,
           at::ScalarType::Int3,
           at::ScalarType::Int4,
           at::ScalarType::Int5,
           at::ScalarType::Int6,
           at::ScalarType::Int7,
       }) {
    EXPECT_TRUE(IsShellDtype(shell_dtype)) << shell_dtype;
  }

  for (const at::ScalarType non_shell_dtype : {
           at::ScalarType::Bool,
           at::ScalarType::Byte,
           at::ScalarType::Char,
           at::ScalarType::Short,
           at::ScalarType::Int,
           at::ScalarType::Long,
           at::ScalarType::UInt16,
           at::ScalarType::UInt32,
           at::ScalarType::UInt64,
           at::ScalarType::Half,
           at::ScalarType::BFloat16,
           at::ScalarType::Float,
           at::ScalarType::Double,
           at::ScalarType::Float8_e4m3fn,
           at::ScalarType::Float8_e5m2,
           at::ScalarType::Float8_e8m0fnu,
           at::ScalarType::ComplexFloat,
           at::ScalarType::ComplexDouble,
       }) {
    EXPECT_FALSE(IsShellDtype(non_shell_dtype)) << non_shell_dtype;
  }
}

TEST(AtenUtilsTest, ValidateOutDtypeShellDtypesAndOrdering) {
  // Same-dtype shell pass-through is allowed regardless of
  // allow_out_dtype_cast.
  for (const at::ScalarType shell_dtype : {
           at::ScalarType::Float4_e2m1fn_x2,
           at::ScalarType::Bits8,
           at::ScalarType::Int4,
           at::ScalarType::UInt2,
       }) {
    const at::Tensor out =
        at::empty({4}, at::TensorOptions().dtype(shell_dtype));
    EXPECT_THAT(
        ValidateOutDtype(out, shell_dtype, /*allow_out_dtype_cast=*/true),
        IsOk());
    EXPECT_THAT(
        ValidateOutDtype(out, shell_dtype, /*allow_out_dtype_cast=*/false),
        IsOk());
  }

  // Shell-as-output casts that c10::canCast permits raise NotImplementedError.
  EXPECT_THAT(
      ValidateOutDtype(at::empty({4}, at::TensorOptions().dtype(
                                          at::ScalarType::Float4_e2m1fn_x2)),
                       at::ScalarType::Float),
      StatusIs(
          error::kPythonNotImplementedError,
          HasSubstr(
              "casting from float32 to float4_e2m1fn_x2 is not supported")));
  EXPECT_THAT(
      ValidateOutDtype(
          at::empty({4}, at::TensorOptions().dtype(at::ScalarType::Bits8)),
          at::ScalarType::Float),
      StatusIs(error::kPythonNotImplementedError,
               HasSubstr("casting from float32 to bits8 is not supported")));
  EXPECT_THAT(
      ValidateOutDtype(
          at::empty({4}, at::TensorOptions().dtype(at::ScalarType::Int4)),
          at::ScalarType::Int),
      StatusIs(error::kPythonNotImplementedError,
               HasSubstr("casting from int32 to int4 is not supported")));
  EXPECT_THAT(
      ValidateOutDtype(
          at::empty({4}, at::TensorOptions().dtype(at::ScalarType::UInt2)),
          at::ScalarType::Int),
      StatusIs(error::kPythonNotImplementedError,
               HasSubstr("casting from int32 to uint2 is not supported")));

  EXPECT_THAT(
      ValidateOutDtype(
          at::empty({4}, at::TensorOptions().dtype(at::ScalarType::Int4)),
          at::ScalarType::Float),
      StatusIs(error::kPythonNotImplementedError,
               HasSubstr("casting from float32 to int4 is not supported")));

  // Shell-as-source casts that c10::canCast permits raise NotImplementedError.
  const at::Tensor float_out =
      at::empty({4}, at::TensorOptions().dtype(at::ScalarType::Float));
  EXPECT_THAT(
      ValidateOutDtype(float_out, at::ScalarType::Float4_e2m1fn_x2),
      StatusIs(
          error::kPythonNotImplementedError,
          HasSubstr(
              "casting from float4_e2m1fn_x2 to float32 is not supported")));
  EXPECT_THAT(
      ValidateOutDtype(float_out, at::ScalarType::Bits8),
      StatusIs(error::kPythonNotImplementedError,
               HasSubstr("casting from bits8 to float32 is not supported")));
  EXPECT_THAT(
      ValidateOutDtype(float_out, at::ScalarType::Int4),
      StatusIs(error::kPythonNotImplementedError,
               HasSubstr("casting from int4 to float32 is not supported")));

  // c10::canCast runs before the shell-dtype check, so casts forbidden by
  // canCast keep returning kInvalidArgument (RuntimeError).
  EXPECT_THAT(
      ValidateOutDtype(at::empty({4}, at::TensorOptions().dtype(
                                          at::ScalarType::Float4_e2m1fn_x2)),
                       at::ScalarType::ComplexFloat),
      StatusIs(error::kInvalidArgument, HasSubstr("can't be cast")));
  EXPECT_THAT(
      ValidateOutDtype(
          at::empty({4}, at::TensorOptions().dtype(at::ScalarType::Int)),
          at::ScalarType::Float4_e2m1fn_x2),
      StatusIs(error::kInvalidArgument, HasSubstr("can't be cast")));
  EXPECT_THAT(
      ValidateOutDtype(
          at::empty({4}, at::TensorOptions().dtype(at::ScalarType::Bool)),
          at::ScalarType::Float4_e2m1fn_x2),
      StatusIs(error::kInvalidArgument, HasSubstr("can't be cast")));
  EXPECT_THAT(
      ValidateOutDtype(
          at::empty({4}, at::TensorOptions().dtype(at::ScalarType::Int4)),
          at::ScalarType::ComplexFloat),
      StatusIs(error::kInvalidArgument, HasSubstr("can't be cast")));

  // allow_out_dtype_cast=false still enforces exact dtype equality first.
  EXPECT_THAT(
      ValidateOutDtype(at::empty({4}, at::TensorOptions().dtype(
                                          at::ScalarType::Float4_e2m1fn_x2)),
                       at::ScalarType::Float, /*allow_out_dtype_cast=*/false),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected the output dtype to be float32, got "
                         "float4_e2m1fn_x2")));
}

TEST(AtenUtilsTest, ValidateNoOutOverlapRejectsInternalAndInputOverlap) {
  const at::Tensor base =
      at::empty({6}, at::TensorOptions().dtype(at::ScalarType::Float));
  const at::Tensor disjoint =
      at::empty({2}, at::TensorOptions().dtype(at::ScalarType::Float));
  EXPECT_THAT(ValidateNoOutOverlap(disjoint,
                                   {base.slice(0, 0, 2), base.slice(0, 4, 6)}),
              IsOk());

  const at::Tensor expanded =
      at::empty({1}, at::TensorOptions().dtype(at::ScalarType::Float))
          .expand({2});
  EXPECT_THAT(ValidateNoOutOverlap(expanded, {base}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("more than one element of the written-to "
                                 "tensor refers to a single memory location")));

  EXPECT_THAT(
      ValidateNoOutOverlap(base, {disjoint, base}),
      StatusIs(
          error::kInvalidArgument,
          HasSubstr("some elements of the input tensor and the "
                    "written-to tensor refer to a single memory location")));
  EXPECT_THAT(
      ValidateNoOutOverlap(base.slice(0, 2, 4),
                           {disjoint, base.slice(0, 0, 4)}),
      StatusIs(
          error::kInvalidArgument,
          HasSubstr("some elements of the input tensor and the "
                    "written-to tensor refer to a single memory location")));
}

TEST(AtenUtilsTest, HashableScalarDistinguishesSignedZeroAndNaNSign) {
  const double qnan = std::numeric_limits<double>::quiet_NaN();
  const double neg_qnan = std::copysign(qnan, -1.0);
  const HashableScalar pos_zero{at::Scalar(0.0), at::ScalarType::Double};
  const HashableScalar neg_zero{at::Scalar(-0.0), at::ScalarType::Double};
  const HashableScalar pos_nan{at::Scalar(qnan), at::ScalarType::Double};
  const HashableScalar pos_nan_copy{at::Scalar(qnan), at::ScalarType::Double};
  const HashableScalar neg_nan{at::Scalar(neg_qnan), at::ScalarType::Double};

  const HashableScalar complex_pos_zero{
      at::Scalar(c10::complex<double>(0.0, 0.0)),
      at::ScalarType::ComplexDouble};
  const HashableScalar complex_neg_real_zero{
      at::Scalar(c10::complex<double>(-0.0, 0.0)),
      at::ScalarType::ComplexDouble};
  const HashableScalar complex_neg_imag_zero{
      at::Scalar(c10::complex<double>(0.0, -0.0)),
      at::ScalarType::ComplexDouble};
  const HashableScalar complex_pos_nan{
      at::Scalar(c10::complex<double>(qnan, 1.0)),
      at::ScalarType::ComplexDouble};
  const HashableScalar complex_pos_nan_copy{
      at::Scalar(c10::complex<double>(qnan, 1.0)),
      at::ScalarType::ComplexDouble};
  const HashableScalar complex_neg_nan{
      at::Scalar(c10::complex<double>(neg_qnan, 1.0)),
      at::ScalarType::ComplexDouble};

  EXPECT_NE(pos_zero, neg_zero);
  EXPECT_EQ(pos_nan, pos_nan_copy);
  EXPECT_NE(pos_nan, neg_nan);
  EXPECT_NE(complex_pos_zero, complex_neg_real_zero);
  EXPECT_NE(complex_pos_zero, complex_neg_imag_zero);
  EXPECT_EQ(complex_pos_nan, complex_pos_nan_copy);
  EXPECT_NE(complex_pos_nan, complex_neg_nan);

  EXPECT_TRUE(absl::VerifyTypeImplementsAbslHashCorrectly({
      pos_zero,
      neg_zero,
      pos_nan,
      pos_nan_copy,
      neg_nan,
      complex_pos_zero,
      complex_neg_real_zero,
      complex_neg_imag_zero,
      complex_pos_nan,
      complex_pos_nan_copy,
      complex_neg_nan,
  }));
}

TEST(AtenUtilsTest, ValidateScalarCanCastAcceptsValidAndRejectsOverflow) {
  EXPECT_THAT(ValidateScalarCanCast(at::Scalar(42), at::ScalarType::Char),
              IsOk());
  EXPECT_THAT(ValidateScalarCanCast(at::Scalar(1.5), at::ScalarType::Float),
              IsOk());
  EXPECT_THAT(ValidateScalarCanCast(at::Scalar(c10::complex<double>(1.0, 2.0)),
                                    at::ScalarType::ComplexFloat),
              IsOk());

  EXPECT_THAT(
      ValidateScalarCanCast(at::Scalar(1000), at::ScalarType::Char),
      StatusIs(error::kInvalidArgument,
               HasSubstr(
                   "value cannot be converted to type int8 without overflow")));
  EXPECT_THAT(
      ValidateScalarCanCast(at::Scalar(1e40), at::ScalarType::Float),
      StatusIs(
          error::kInvalidArgument,
          HasSubstr(
              "value cannot be converted to type float32 without overflow")));
  EXPECT_THAT(
      ValidateScalarCanCast(at::Scalar(c10::complex<double>(1.0, 2.0)),
                            at::ScalarType::Double),
      StatusIs(
          error::kInvalidArgument,
          HasSubstr(
              "value cannot be converted to type float64 without overflow")));
  EXPECT_THAT(ValidateScalarCanCast(at::Scalar(1.0), at::ScalarType::Bits8),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("unsupported cast of float64 scalar")));
}
}  // namespace
}  // namespace torch_tpu
