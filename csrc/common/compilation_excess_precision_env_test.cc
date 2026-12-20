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
#include <fstream>
#include <ios>
#include <optional>
#include <string>
#include <string_view>

#include "csrc/common/excess_precision.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

using testing::HasSubstr;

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
    EXPECT_THAT(raw_xla_flags, HasSubstr("${RANK}"));
    const char* raw_libtpu_args = std::getenv("LIBTPU_INIT_ARGS");
    ASSERT_NE(raw_libtpu_args, nullptr);
    EXPECT_THAT(raw_libtpu_args, HasSubstr("${RANK}"));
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
  // XLA registers `xla_allow_excess_precision` without a `--no` prefix.
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--noxla_allow_excess_precision"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=true"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=TRUE"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=False"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=0"));

  // Last valid flag wins across flag variants; invalid/unregistered flags leave
  // prior state untouched.
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=true --xla_allow_excess_precision=false"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=true --noxla_allow_excess_precision"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=false\t--xla_allow_excess_precision=0"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=false\n--xla_allow_excess_precision=1"));

  // Only `true`/`false`/`1`/`0` (matching `tsl::Flags::ParseBoolFlag`) are
  // accepted; `yes`/`no`/`t`/`f` or invalid strings leave prior state intact.
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=yes"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=t"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=invalid"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=true --xla_allow_excess_precision=no"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=true --xla_allow_excess_precision=bad"));

  // Quoted values immediately after `=` are unquoted to match XLA's parser,
  // while flag-like tokens inside another quoted flag value are ignored.
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=\"true\""));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision='1'"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=\"false\""));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_dump_to=\"/tmp/a --xla_allow_excess_precision=true b\""));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_dump_to='/tmp/a --xla_allow_excess_precision b'"));
  // An apostrophe in an unquoted path must not open a quoted span and swallow
  // following flags.
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_dump_to=/tmp/alice's_dir --xla_allow_excess_precision=true"));
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_dump_to=/tmp/alice's_dir --xla_dump_hlo_to=/tmp/${RANK} "
      "--xla_allow_excess_precision=\"true\""));
  // XLA's ParseArgvFromString stops at the first token not starting with `-`.
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "--xla_allow_excess_precision=true positional_token "
      "--xla_allow_excess_precision=false"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "positional_token --xla_allow_excess_precision=true"));
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(
      "\"--xla_allow_excess_precision=true\""));

  // Flag-file path indirection (matching XLA's `SetArgvFromEnv`).
  const std::string flag_file_path =
      testing::TempDir() + "/xla_excess_precision_flags.txt";
  {
    std::ofstream out(flag_file_path, std::ios::binary);
    out << "--xla_dump_to=/tmp/out --xla_allow_excess_precision=true\n";
  }
  EXPECT_TRUE(ParseAllowExcessPrecisionFromRawXlaFlags(flag_file_path));
  {
    std::ofstream out(flag_file_path, std::ios::binary);
    out << "--xla_allow_excess_precision=false\n";
  }
  EXPECT_FALSE(ParseAllowExcessPrecisionFromRawXlaFlags(flag_file_path));
}

}  // namespace
}  // namespace torch_tpu
