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

#include "csrc/common/utils.h"

#include <cstddef>
#include <cstdint>
#include <limits>

#include "csrc/common/dimension_types.h"
#include "gtest/gtest.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

TEST(PercAsStr, ComputesPercentage) {
  EXPECT_EQ(PercAsStr(50, 100), "50.0%");
  EXPECT_EQ(PercAsStr(1, 3), "33.3%");
  EXPECT_EQ(PercAsStr(0, 100), "0.0%");
  EXPECT_EQ(PercAsStr(10, 0), "NA");
}

TEST(FilterIndices, FiltersCorrectly) {
  Indices even = FilterIndices(6, [](size_t i) { return i % 2 == 0; });
  EXPECT_EQ(even, (Indices{0, 2, 4}));
}

TEST(LayoutPredicates, StandardAndPhysicalContiguity) {
  EXPECT_TRUE(
      IsStandardContiguousLayout(Dimensions{2, 3}, Dimensions{3, 1}, 0));
  EXPECT_FALSE(
      IsStandardContiguousLayout(Dimensions{1, 3}, Dimensions{12, 1}, 0));
  EXPECT_TRUE(
      IsPhysicallyContiguousLayout(Dimensions{1, 3}, Dimensions{12, 1}, 0));
  EXPECT_TRUE(
      IsPhysicallyContiguousLayout(Dimensions{0, 3}, Dimensions{99, 1}, 0));
  EXPECT_FALSE(
      IsPhysicallyContiguousLayout(Dimensions{2, 3}, Dimensions{1, 2}, 0));
  EXPECT_FALSE(
      IsPhysicallyContiguousLayout(Dimensions{1, 3}, Dimensions{3, 1}, 1));

  // Large dimensions must not trigger signed int64_t overflow UB.
  constexpr int64_t kHalfMax = std::numeric_limits<int64_t>::max() / 2;
  EXPECT_TRUE(
      IsStandardContiguousLayout(Dimensions{kHalfMax, 4}, Dimensions{4, 1}, 0));
  EXPECT_TRUE(IsPhysicallyContiguousLayout(Dimensions{kHalfMax, 4},
                                           Dimensions{4, 1}, 0));
  EXPECT_FALSE(IsStandardContiguousLayout(Dimensions{2, kHalfMax, 4},
                                          Dimensions{1, 4, 1}, 0));
  EXPECT_FALSE(IsPhysicallyContiguousLayout(Dimensions{2, kHalfMax, 4},
                                            Dimensions{1, 4, 1}, 0));
  EXPECT_FALSE(
      IsStandardContiguousLayout(Dimensions{-1, 3}, Dimensions{3, 1}, 0));
  EXPECT_FALSE(
      IsPhysicallyContiguousLayout(Dimensions{-1, 0}, Dimensions{3, 1}, 0));
  EXPECT_FALSE(
      IsPhysicallyContiguousLayout(Dimensions{1, 3}, Dimensions{-5, 1}, 0));
  EXPECT_FALSE(
      IsPhysicallyContiguousLayout(Dimensions{0, 3}, Dimensions{-1, 1}, 0));
}

TEST(LayoutPredicates, FindFp4PackedDim) {
  EXPECT_EQ(FindFp4PackedDim(Dimensions{1, 4}, Dimensions{4, 1}), 1);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{1, 4}, Dimensions{16, 1}), 1);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{1, 4}, Dimensions{1, 1}), 0);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{1, 1}, Dimensions{1, 1}), 1);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{1, 1}, Dimensions{2, 2}), -1);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{0, 4}, Dimensions{4, 1}), 1);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{0, 4}, Dimensions{8, 1}), 1);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{0, 4}, Dimensions{4, 2}), -1);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{4, 2}, Dimensions{1, 4}), 0);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{}, Dimensions{}), -1);
  EXPECT_EQ(FindFp4PackedDim(Dimensions{1, 4}, Dimensions{1}), -1);
}

TEST(LayoutPredicates, CanRestrideMetadataOnly) {
  constexpr at::ScalarType kF32 = at::ScalarType::Float;
  constexpr at::ScalarType kFp4 = at::ScalarType::Float4_e2m1fn_x2;

  // Non-FP4: physically contiguous layouts with zero offset succeed.
  EXPECT_TRUE(CanRestrideMetadataOnly(kF32, Dimensions{1, 4}, Dimensions{4, 1},
                                      0, Dimensions{1, 1}, 0));
  EXPECT_TRUE(CanRestrideContiguousMetadataOnly(kF32, Dimensions{1, 4},
                                                Dimensions{1, 1}, 0));
  EXPECT_TRUE(CanRestrideContiguousMetadataOnly(kF32, Dimensions{0, 4},
                                                Dimensions{1, 0}, 0));
  EXPECT_TRUE(
      CanRestrideContiguousMetadataOnly(kF32, Dimensions{}, Dimensions{}, 0));
  EXPECT_FALSE(CanRestrideContiguousMetadataOnly(kF32, Dimensions{2, 4},
                                                 Dimensions{1, 2}, 0));
  EXPECT_FALSE(CanRestrideContiguousMetadataOnly(kF32, Dimensions{1, 4},
                                                 Dimensions{4, 1}, 1));

  // FP4: packed dimension must be valid and unchanged.
  EXPECT_TRUE(CanRestrideContiguousMetadataOnly(kFp4, Dimensions{1, 4},
                                                Dimensions{8, 1}, 0));
  EXPECT_FALSE(CanRestrideContiguousMetadataOnly(kFp4, Dimensions{1, 4},
                                                 Dimensions{1, 1}, 0));
  EXPECT_TRUE(CanRestrideContiguousMetadataOnly(kFp4, Dimensions{0, 4},
                                                Dimensions{8, 1}, 0));
  EXPECT_FALSE(CanRestrideContiguousMetadataOnly(kFp4, Dimensions{0, 4},
                                                 Dimensions{1, 0}, 0));
  EXPECT_FALSE(CanRestrideContiguousMetadataOnly(kFp4, Dimensions{0, 4},
                                                 Dimensions{4, 2}, 0));
  EXPECT_TRUE(CanRestrideContiguousMetadataOnly(kFp4, Dimensions{1, 0},
                                                Dimensions{1, 1}, 0));
  EXPECT_FALSE(CanRestrideContiguousMetadataOnly(kFp4, Dimensions{1, 0},
                                                 Dimensions{2, 1}, 0));
  EXPECT_FALSE(
      CanRestrideContiguousMetadataOnly(kFp4, Dimensions{}, Dimensions{}, 0));
  EXPECT_FALSE(CanRestrideMetadataOnly(kFp4, Dimensions{1, 4}, Dimensions{4, 1},
                                       0, Dimensions{1, 1}, 0));
  EXPECT_TRUE(CanRestrideMetadataOnly(kFp4, Dimensions{1, 4}, Dimensions{8, 1},
                                      0, Dimensions{16, 1}, 0));
}

}  // namespace
}  // namespace torch_tpu
