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

#include <cstdlib>
#include <optional>
#include <string_view>

#include "csrc/common/excess_precision.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

TEST(CompilationExcessPrecisionEnvTest, VerifiesEnvVarInfluence) {
  const char* expected_env = std::getenv("EXPECTED_VALUE");
  ASSERT_NE(expected_env, nullptr) << "EXPECTED_VALUE env var must be set";
  const bool expected = (std::string_view(expected_env) == "true");

  // Exercise the unmemoized reader first so we verify it parses XLA_FLAGS
  // before `GetAllowExcessPrecision()` memoizes or expands `${RANK}`.
  EXPECT_EQ(GetAllowExcessPrecisionUnmemoized(), expected);
  if (const char* expect_rank = std::getenv("EXPECT_UNEXPANDED_RANK");
      expect_rank != nullptr && std::string_view(expect_rank) == "true") {
    const char* raw_xla_flags = std::getenv("XLA_FLAGS");
    ASSERT_NE(raw_xla_flags, nullptr);
    EXPECT_THAT(raw_xla_flags, testing::HasSubstr("${RANK}"));
    const char* raw_libtpu_args = std::getenv("LIBTPU_INIT_ARGS");
    ASSERT_NE(raw_libtpu_args, nullptr);
    EXPECT_THAT(raw_libtpu_args, testing::HasSubstr("${RANK}"));
  }

  EXPECT_EQ(GetAllowExcessPrecision(), expected);
  EXPECT_EQ(GetAllowExcessPrecisionUnmemoized(), expected);
}

TEST(ExcessPrecisionFlagParserTest, ParsesRawXlaFlagsTokensAndEdgeCases) {
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(std::nullopt));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(""));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(" \t\r\n "));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_dump_to=/tmp/xla_allow_excess_precision"));

  EXPECT_TRUE(
      ParseAllowExcessPrecisionFromRawXlaFlags("--xla_allow_excess_precision"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--noxla_allow_excess_precision"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=true"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=false"));

  // Last valid flag wins across flag variants.
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=true --noxla_allow_excess_precision"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--noxla_allow_excess_precision\t--xla_allow_excess_precision"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=false\n--xla_allow_excess_precision=1"));

  // Invalid `=value` leaves the prior state untouched (defaulting to false).
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=invalid"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=true --xla_allow_excess_precision=bad"));
}

}  // namespace
}  // namespace torch_tpu
