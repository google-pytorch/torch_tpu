// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "csrc/ops/op_names.h"

#include <set>
#include <string>

#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

TEST(OpNamesTest, AllToStringResultsAreUnique) {
  std::set<std::string> seen_names;
  for (int i = static_cast<int>(OpName::kMinOpMinus1) + 1;
       i < static_cast<int>(OpName::kMaxOpPlus1); ++i) {
    const OpName op = static_cast<OpName>(i);
    const std::string name(ToString(op));
    EXPECT_TRUE(seen_names.insert(name).second)
        << "Duplicate OpName string: " << name << " for enum value " << i;
  }
}

TEST(OpNamesTest, IsDistributedOp) {
  EXPECT_TRUE(IsDistributedOp(OpName::kDistributedAllReduce));
  EXPECT_TRUE(IsDistributedOp(OpName::kRaggedAllToAll));
  EXPECT_TRUE(IsDistributedOp(OpName::kRaggedAllToAllOut));
  EXPECT_FALSE(IsDistributedOp(OpName::kAddTensor));
}

TEST(OpNamesTest, OpSideEffectsHelpersAndStreamOutput) {
  EXPECT_EQ(testing::PrintToString(OpSideEffects::kNone), "kNone");
  EXPECT_EQ(testing::PrintToString(OpSideEffects::kLocal), "kLocal");
  EXPECT_EQ(testing::PrintToString(OpSideEffects::kCollective), "kCollective");

  EXPECT_FALSE(HasSideEffects(OpSideEffects::kNone));
  EXPECT_TRUE(HasSideEffects(OpSideEffects::kLocal));
  EXPECT_TRUE(HasSideEffects(OpSideEffects::kCollective));

  EXPECT_FALSE(HasCollectives(OpSideEffects::kNone));
  EXPECT_FALSE(HasCollectives(OpSideEffects::kLocal));
  EXPECT_TRUE(HasCollectives(OpSideEffects::kCollective));

  EXPECT_EQ(MergeOpSideEffects(OpSideEffects::kNone, OpSideEffects::kLocal),
            OpSideEffects::kLocal);
  EXPECT_EQ(
      MergeOpSideEffects(OpSideEffects::kLocal, OpSideEffects::kCollective),
      OpSideEffects::kCollective);
  EXPECT_EQ(
      MergeOpSideEffects(OpSideEffects::kCollective, OpSideEffects::kNone),
      OpSideEffects::kCollective);
}

}  // namespace
}  // namespace torch_tpu
