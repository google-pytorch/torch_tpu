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

#include "csrc/experimental/precompiled_kernels/kernel_utils.h"

#include <cstdint>
#include <limits>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/libtpu_version.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/experimental/precompiled_kernels/mosaic_custom_call.h"
#include "csrc/ops/op_names.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_opcode.h"
#include "xla/layout.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using ::mlir::ElementType;
using ::testing::ElementsAre;

TEST(KernelUtilsTest, Default1DTileMinor) {
  EXPECT_EQ(Default1DTileMinor(-1), kLanes);
  EXPECT_EQ(Default1DTileMinor(0), kLanes);
  EXPECT_EQ(Default1DTileMinor(1), kLanes);
  EXPECT_EQ(Default1DTileMinor(127), kLanes);
  EXPECT_EQ(Default1DTileMinor(128), kLanes);
  EXPECT_EQ(Default1DTileMinor(129), 256);
  EXPECT_EQ(Default1DTileMinor(256), 256);
  EXPECT_EQ(Default1DTileMinor(257), 512);
  EXPECT_EQ(Default1DTileMinor(512), 512);
  EXPECT_EQ(Default1DTileMinor(513), kTile);
  EXPECT_EQ(Default1DTileMinor(1024), kTile);
  EXPECT_EQ(Default1DTileMinor(1025), kTile);
  EXPECT_EQ(Default1DTileMinor(std::numeric_limits<int64_t>::max()), kTile);
}

TEST(KernelUtilsTest, Vector32RowViewShape) {
  const xla::Layout layout = MakeS32RowViewShape().layout();
  for (const auto [k, rows] : {std::pair<int64_t, int64_t>{0, 0},
                               {1, 1},
                               {128, 1},
                               {129, 2},
                               {256, 2},
                               {257, 4},
                               {512, 4},
                               {513, 8},
                               {1024, 8},
                               {1025, 16}}) {
    SCOPED_TRACE(k);
    TT_ASSERT_OK_AND_ASSIGN(
        const xla::Shape shape,
        Vector32RowViewShape(Shape({k}, ElementType::I32), layout));
    EXPECT_EQ(shape.element_type(), xla::S32);
    EXPECT_THAT(shape.dimensions(), ElementsAre(rows, kLanes));
    EXPECT_EQ(shape.layout(), layout);
  }
}

TEST(KernelUtilsTest, ElementsPerWord) {
  EXPECT_EQ(ElementsPerWord(xla::S64), 1);
  EXPECT_EQ(ElementsPerWord(xla::F32), 1);
  EXPECT_EQ(ElementsPerWord(xla::BF16), 2);
  EXPECT_EQ(ElementsPerWord(xla::F16), 2);
  EXPECT_EQ(ElementsPerWord(xla::S8), 4);
  EXPECT_EQ(ElementsPerWord(xla::PRED), 4);
}

TEST(KernelUtilsTest, Default1DTileMinorOfPackedTypes) {
  EXPECT_EQ(Default1DTileMinor(xla::S32, 1), kLanes);
  EXPECT_EQ(Default1DTileMinor(xla::BF16, 1), 256);
  EXPECT_EQ(Default1DTileMinor(xla::BF16, 300), 512);
  EXPECT_EQ(Default1DTileMinor(xla::U8, 1), 512);
  EXPECT_EQ(Default1DTileMinor(xla::U8, 1025), kTile);
}

TEST(KernelUtilsTest, Default1DLayoutOfPackedTypes) {
  EXPECT_EQ(Default1DLayout(xla::S32, 256), Default1DLayout(256));
  EXPECT_EQ(Default1DLayout(xla::BF16, 512),
            xla::Layout({0}, {xla::Tile({512}), xla::Tile({kLanes}),
                              xla::Tile({2, 1})}));
  EXPECT_EQ(Default1DLayout(xla::PRED, kTile),
            xla::Layout({0}, {xla::Tile({kTile}), xla::Tile({kLanes}),
                              xla::Tile({4, 1})}));
}

TEST(KernelUtilsTest, Vector32RowViewShapeOfPackedTypes) {
  const xla::Layout layout = MakeS32RowViewShape().layout();
  // 16-bit: T(256) to T(1024) tiles, two 128-element rows per 128 words.
  // 8-bit: T(512) and T(1024) tiles, four rows per 128 words.
  for (const auto [dtype, k, rows] :
       {std::tuple{ElementType::BF16, int64_t{1}, int64_t{1}},
        {ElementType::BF16, 256, 1},
        {ElementType::BF16, 257, 2},
        {ElementType::BF16, 1025, 8},
        {ElementType::I8, 1, 1},
        {ElementType::I8, 513, 2},
        {ElementType::I8, 1025, 4}}) {
    SCOPED_TRACE(k);
    TT_ASSERT_OK_AND_ASSIGN(const xla::Shape shape,
                            Vector32RowViewShape(Shape({k}, dtype), layout));
    EXPECT_EQ(shape.element_type(), xla::S32);
    EXPECT_THAT(shape.dimensions(), ElementsAre(rows, kLanes));
  }
}

TEST(KernelUtilsTest, Vector32RowViewShapeRejectsOtherShapes) {
  const xla::Layout layout = MakeS32RowViewShape().layout();
  EXPECT_FALSE(
      Vector32RowViewShape(Shape({2, 128}, ElementType::I32), layout).ok());
  EXPECT_FALSE(Vector32RowViewShape(Shape({}, ElementType::I32), layout).ok());
  EXPECT_FALSE(
      Vector32RowViewShape(Shape({128}, ElementType::I64), layout).ok());
}

TEST(KernelUtilsTest, KernelInputType) {
  EXPECT_EQ(KernelInputType(xla::F16), xla::S16);
  EXPECT_EQ(KernelInputType(xla::PRED), xla::U8);
  for (const xla::PrimitiveType type :
       {xla::F32, xla::BF16, xla::S32, xla::S16, xla::S8, xla::U8, xla::S64}) {
    EXPECT_EQ(KernelInputType(type), type) << type;
  }
}

TEST(KernelUtilsTest, MakeKernelInputTypeTransform) {
  EXPECT_EQ(MakeKernelInputTypeTransform(xla::F32), nullptr);
  EXPECT_EQ(MakeKernelInputTypeTransform(xla::U8), nullptr);
  for (const auto [type, kernel_type] :
       {std::pair{xla::F16, xla::S16}, std::pair{xla::PRED, xla::U8}}) {
    const xla::Shape input =
        MakeUnboundedShape(type, /*rank=*/1, {xla::Tile({kTile})});
    xla::HloComputation::Builder builder("main");
    xla::HloInstruction* const parameter = builder.AddInstruction(
        xla::HloInstruction::CreateParameter(0, input, "p0"));
    std::vector<xla::HloInstruction*> operands = {parameter};
    OperandsTransform transform = MakeKernelInputTypeTransform(type);
    ASSERT_NE(transform, nullptr);
    transform(builder, absl::MakeSpan(operands));

    // The parameter is bitcast to the kernel's type, with its dimensions and
    // layout.
    ASSERT_EQ(operands[0]->opcode(), xla::HloOpcode::kBitcast);
    EXPECT_EQ(operands[0]->operand(0), parameter);
    xla::Shape expected = input;
    expected.set_element_type(kernel_type);
    EXPECT_TRUE(xla::Shape::Equal()(operands[0]->shape(), expected))
        << operands[0]->shape();
  }

  // Non-zero operand_idx bitcasts only the targeted operand.
  const xla::Shape f32_input =
      MakeUnboundedShape(xla::F32, /*rank=*/1, {xla::Tile({kTile})});
  const xla::Shape pred_input =
      MakeUnboundedShape(xla::PRED, /*rank=*/1, {xla::Tile({kTile})});
  xla::HloComputation::Builder builder("main");
  xla::HloInstruction* const p0 = builder.AddInstruction(
      xla::HloInstruction::CreateParameter(0, f32_input, "p0"));
  xla::HloInstruction* const p1 = builder.AddInstruction(
      xla::HloInstruction::CreateParameter(1, pred_input, "p1"));
  std::vector<xla::HloInstruction*> operands = {p0, p1};
  OperandsTransform transform =
      MakeKernelInputTypeTransform(xla::PRED, /*operand_idx=*/1);
  ASSERT_NE(transform, nullptr);
  transform(builder, absl::MakeSpan(operands));
  EXPECT_EQ(operands[0], p0);
  ASSERT_EQ(operands[1]->opcode(), xla::HloOpcode::kBitcast);
  EXPECT_EQ(operands[1]->operand(0), p1);
  xla::Shape expected = pred_input;
  expected.set_element_type(xla::U8);
  EXPECT_TRUE(xla::Shape::Equal()(operands[1]->shape(), expected))
      << operands[1]->shape();
}

TEST(KernelUtilsTest, UnaryOpExtentlessKeyDistinguishesSignature) {
  const ExtentlessKey nonzero_1d =
      UnaryOpExtentlessKey(OpName::kNonzero, /*in_rank=*/1, ElementType::F32,
                           /*out_rank=*/2, ElementType::I64);
  const ExtentlessKey nonzero_2d =
      UnaryOpExtentlessKey(OpName::kNonzero, /*in_rank=*/2, ElementType::F32,
                           /*out_rank=*/2, ElementType::I64);
  const ExtentlessKey unique_1d = UnaryOpExtentlessKey(
      OpName::kUniqueValuesFromSorted, /*in_rank=*/1, ElementType::I32,
      /*out_rank=*/1, ElementType::I32);
  EXPECT_EQ(nonzero_1d, UnaryOpExtentlessKey(OpName::kNonzero, /*in_rank=*/1,
                                             ElementType::F32, /*out_rank=*/2,
                                             ElementType::I64));
  EXPECT_NE(nonzero_1d, nonzero_2d);
  EXPECT_NE(nonzero_1d, unique_1d);
}

TEST(KernelUtilsTest,
     MakeUnboundedDynamicKernelCacheKeyDistinguishesExtentlessKeyAndId) {
  const ExtentlessKey base_extentless(
      FingerprintCat(OpName::kNonzero, ElementType::F32, int64_t{2}));
  const ExtentlessKey other_op_extentless(
      FingerprintCat(OpName::kMmOut, ElementType::F32, int64_t{2}));
  const ExtentlessKey other_spec_extentless(
      FingerprintCat(OpName::kNonzero, ElementType::F32, int64_t{3}));

  const CompilationCacheKey base =
      MakeUnboundedDynamicKernelCacheKey(base_extentless, /*id_key=*/1);
  EXPECT_EQ(base.id_key(), 1);
  EXPECT_EQ(base,
            MakeUnboundedDynamicKernelCacheKey(base_extentless, /*id_key=*/1));
  EXPECT_NE(base, MakeUnboundedDynamicKernelCacheKey(other_op_extentless,
                                                     /*id_key=*/1));
  EXPECT_NE(base, MakeUnboundedDynamicKernelCacheKey(other_spec_extentless,
                                                     /*id_key=*/1));
  EXPECT_NE(base,
            MakeUnboundedDynamicKernelCacheKey(base_extentless, /*id_key=*/2));
}

class UnboundedDynamicBitcastTest : public testing::Test {
 protected:
  void SetUp() override { ResetLibtpuVersionForTesting(); }
  void TearDown() override { ResetLibtpuVersionForTesting(); }
};

TEST_F(UnboundedDynamicBitcastTest, SupportedWithoutLibtpuVersion) {
  // An unset libtpu version is `Version::Max()`.
  EXPECT_TRUE(IsUnboundedDynamicBitcastSupported());
}

TEST_F(UnboundedDynamicBitcastTest, UnsupportedBeforeLibtpu0054Dev20261125) {
  SetLibtpuVersion("0.0.54.dev20261124");
  EXPECT_FALSE(IsUnboundedDynamicBitcastSupported());
}

TEST_F(UnboundedDynamicBitcastTest, SupportedFromLibtpu0054Dev20261125) {
  SetLibtpuVersion("0.0.54.dev20261125");
  EXPECT_TRUE(IsUnboundedDynamicBitcastSupported());
}

TEST(KernelUtilsTest, IsUnaryRequestWithoutOpParams) {
  const std::vector<Shape> one = {Shape({4}, ElementType::F32)};
  const std::vector<Shape> two = {Shape({4}, ElementType::F32),
                                  Shape({4}, ElementType::F32)};
  const OpParamCacheKeys empty_params = OpParamCacheKeys::Empty();
  TT_ASSERT_OK_AND_ASSIGN(
      const OpParamCacheKeys params,
      *OpParamCacheKeysBuilder().SetParam("dim", int64_t{0}));
  const auto is_unary = [](const std::vector<Shape>& inputs,
                           const std::vector<Shape>& outputs,
                           const OpParamCacheKeys* op_params) {
    return IsUnaryRequestWithoutOpParams({.op_name = OpName::kNonzero,
                                          .input_shapes = inputs,
                                          .output_shapes = outputs,
                                          .op_param_cache_keys = op_params});
  };
  EXPECT_TRUE(is_unary(one, one, nullptr));
  EXPECT_TRUE(is_unary(one, one, &empty_params));
  EXPECT_FALSE(is_unary(one, one, &params));
  EXPECT_FALSE(is_unary(two, one, nullptr));
  EXPECT_FALSE(is_unary(one, two, nullptr));
}

TEST(KernelUtilsDeathTest,
     MakeUnboundedDynamicKernelCacheKeyRejectsNegativeIdKey) {
  EXPECT_DEATH(
      static_cast<void>(MakeUnboundedDynamicKernelCacheKey(
          ExtentlessKey(FingerprintCat(OpName::kNonzero, int64_t{1})),
          /*id_key=*/-1)),
      "Unbounded dynamic kernel id_key must be non-negative, got -1\\. This is "
      "a TorchTPU bug\\.");
}

}  // namespace
}  // namespace torch_tpu
