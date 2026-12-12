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

#include "csrc/distributed/types.h"

#include <vector>

#include "csrc/common/fingerprint_utils.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

TEST(DeviceGroupListTest, SubgroupsFingerprintGoldenValues) {
  DeviceGroupList dgl0;
  EXPECT_EQ(Fingerprint(dgl0), 0ULL);

  DeviceGroupList dgl1({{0, 1, 2, 3}});
  EXPECT_EQ(Fingerprint(dgl1), 5550725823952181179ULL);

  DeviceGroupList dgl2({{0, 1}, {2, 3}});
  EXPECT_EQ(Fingerprint(dgl2), 14421527645074699692ULL);
}

TEST(DeviceGroupListTest, Normalization) {
  DeviceGroupList dgl1({{0, 1}, {2, 3}});

  // Test normalization of subgroup order.
  DeviceGroupList dgl2({{2, 3}, {0, 1}});
  EXPECT_EQ(dgl2, dgl1);
  EXPECT_EQ(Fingerprint(dgl2), Fingerprint(dgl1));

  // Test deduplication of identical subgroups.
  DeviceGroupList dgl3({{2, 3}, {0, 1}, {2, 3}});
  EXPECT_EQ(dgl3, dgl1);
  EXPECT_EQ(Fingerprint(dgl3), Fingerprint(dgl1));

  // Test that inner device order is preserved.
  DeviceGroupList dgl4({{1, 0}, {2, 3}});
  EXPECT_NE(dgl4, dgl1);
}

TEST(DeviceGroupListTest, EqualityAndInequality) {
  DeviceGroupList dgl1({{0, 1}, {2, 3}});
  DeviceGroupList dgl2({{0, 1}, {2, 3}});
  DeviceGroupList dgl3({{0, 2}, {1, 3}});
  EXPECT_EQ(dgl1, dgl2);
  EXPECT_NE(dgl1, dgl3);
}

TEST(DeviceGroupListTest, PreservesOrderWhenNormalizeIsFalse) {
  const std::vector<DeviceGroup> expected = {{6, 7}, {0, 5}, {1, 4}, {3, 2}};
  const DeviceGroupList dgl(
      std::vector<DeviceGroup>{{6, 7}, {0, 5}, {1, 4}, {3, 2}},
      /*normalize=*/false);
  EXPECT_EQ(dgl.groups(), expected);
}

TEST(DeviceGroupListTest, VirtualFoldIsPartOfTheFingerprint) {
  const DeviceGroupList dgl({{0, 1, 2, 3, 4, 5, 6, 7}});
  EXPECT_EQ(dgl.virtual_fold(), 1);

  const DeviceGroupList folded = dgl.WithVirtualFold(2);
  EXPECT_EQ(folded.virtual_fold(), 2);
  // The logical groups are untouched; only the fold (and so the fingerprint,
  // the compilation cache key) differs.
  EXPECT_EQ(folded.groups(), dgl.groups());
  EXPECT_NE(Fingerprint(folded), Fingerprint(dgl));
  EXPECT_NE(Fingerprint(folded), Fingerprint(dgl.WithVirtualFold(4)));
  EXPECT_EQ(Fingerprint(dgl.WithVirtualFold(1)), Fingerprint(dgl));
  EXPECT_EQ(Fingerprint(dgl.WithVirtualFold(2)), Fingerprint(folded));
  // Folded lists do not compare equal to their unfolded original.
  EXPECT_NE(folded, dgl);
  EXPECT_EQ(folded.WithVirtualFold(1), dgl);
}

}  // namespace
}  // namespace torch_tpu
