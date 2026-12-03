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
#include <utility>

#include "csrc/common/cache_key.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/ops/op_names.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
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

}  // namespace
}  // namespace torch_tpu
