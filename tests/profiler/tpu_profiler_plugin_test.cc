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

#include "csrc/internal/profiler/tpu_profiler_plugin.h"

// clang-format off
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/string_view.h"
#include <kineto/ActivityType.h>
#include <kineto/Config.h>
#include <kineto/GenericTraceActivity.h>
#include <kineto/IActivityProfiler.h>
#include "csrc/common/error_utils.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
// clang-format on

namespace torch_tpu {

namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::IsEmpty;

TEST(TpuProfilerPluginTest, BasicSanity) {
  TpuProfiler profiler;

  // 1. Check name
  EXPECT_EQ(profiler.name(), "tpu_profiler");

  // 2. Check available activities
  const auto& activities = profiler.availableActivities();
  EXPECT_NE(activities.find(libkineto::ActivityType::PRIVATEUSE1_RUNTIME),
            activities.end());

  // 3. Configure session
  libkineto::Config config;
  std::set<libkineto::ActivityType> active_types = {
      libkineto::ActivityType::PRIVATEUSE1_RUNTIME};
  auto session = profiler.configure(active_types, config);
  ASSERT_NE(session, nullptr);

  // 4. Start and Stop
  session->start();
  session->stop();

  // We expect some errors since we are not running on a real TPU
  EXPECT_TRUE(session->errors().empty());
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsValid) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;
  opts.set_device_tracer_level(1);
  opts.set_host_tracer_level(2);
  opts.set_python_tracer_level(0);

  EXPECT_TRUE(UpdateProfileOptions("device_tracer_level:3,host_tracer_level:3,"
                                   "python_tracer_level:1",
                                   opts, run_dir)
                  .ok());

  EXPECT_EQ(opts.device_tracer_level(), 3);
  EXPECT_EQ(opts.host_tracer_level(), 3);
  EXPECT_EQ(opts.python_tracer_level(), 1);
  EXPECT_TRUE(run_dir.empty());
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsPythonTracerLevelSet) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;
  std::optional<std::string> worker_rank;
  bool python_tracer_level_set = true;

  EXPECT_TRUE(UpdateProfileOptions("host_tracer_level:3", opts, run_dir,
                                   worker_rank, python_tracer_level_set)
                  .ok());
  EXPECT_FALSE(python_tracer_level_set);

  // An explicit value is detected even if it equals the default.
  EXPECT_TRUE(UpdateProfileOptions("python_tracer_level:0", opts, run_dir,
                                   worker_rank, python_tracer_level_set)
                  .ok());
  EXPECT_TRUE(python_tracer_level_set);
  EXPECT_EQ(opts.python_tracer_level(), 0);
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsRunDir) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  EXPECT_TRUE(
      UpdateProfileOptions("device_tracer_level:3,run_dir:/home/user/tb_logs,"
                           "host_tracer_level:3",
                           opts, run_dir)
          .ok());

  EXPECT_EQ(opts.device_tracer_level(), 3);
  EXPECT_EQ(opts.host_tracer_level(), 3);
  EXPECT_EQ(run_dir, "/home/user/tb_logs");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsRunDirGcs) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  EXPECT_TRUE(
      UpdateProfileOptions("run_dir:gs://my-bucket/my-dir", opts, run_dir)
          .ok());

  EXPECT_EQ(run_dir, "gs://my-bucket/my-dir");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsWhitespace) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;
  opts.set_device_tracer_level(1);
  opts.set_host_tracer_level(2);
  opts.set_python_tracer_level(0);

  EXPECT_TRUE(UpdateProfileOptions(
                  " device_tracer_level : 3 ,  host_tracer_level : 3 , "
                  " python_tracer_level : 1 ",
                  opts, run_dir)
                  .ok());

  EXPECT_EQ(opts.device_tracer_level(), 3);
  EXPECT_EQ(opts.host_tracer_level(), 3);
  EXPECT_EQ(opts.python_tracer_level(), 1);
  EXPECT_TRUE(run_dir.empty());
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsInvalidFormat) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status = UpdateProfileOptions("invalid_format", opts, run_dir);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), error::kInvalidArgument);
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsUnknownOption) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status = UpdateProfileOptions("unknown_option:1", opts, run_dir);
  EXPECT_TRUE(status.ok());

  const auto& advanced_config = opts.advanced_configuration();
  auto it = advanced_config.find("unknown_option");
  ASSERT_TRUE(it != advanced_config.end());
  EXPECT_EQ(it->second.int64_value(), 1);
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsAdvancedOptionBasicTypes) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status =
      UpdateProfileOptions("bool_opt:true,int_opt:42", opts, run_dir);
  EXPECT_TRUE(status.ok());

  const auto& advanced_config = opts.advanced_configuration();

  auto it_bool = advanced_config.find("bool_opt");
  ASSERT_TRUE(it_bool != advanced_config.end());
  EXPECT_TRUE(it_bool->second.bool_value());

  auto it_int = advanced_config.find("int_opt");
  ASSERT_TRUE(it_int != advanced_config.end());
  EXPECT_EQ(it_int->second.int64_value(), 42);
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsEscapedQuotes) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  // Using R-strings to avoid backslash escape confusion in C++ source
  absl::Status status =
      UpdateProfileOptions(R"(str_single_quote_opt:"val \" ue",)"
                           R"(str_escaped_opt:"a \"nested\" quote")",
                           opts, run_dir);
  EXPECT_TRUE(status.ok());

  const auto& advanced_config = opts.advanced_configuration();

  auto it_escaped = advanced_config.find("str_escaped_opt");
  ASSERT_TRUE(it_escaped != advanced_config.end());
  EXPECT_EQ(it_escaped->second.string_value(), R"(a "nested" quote)");

  auto it_single = advanced_config.find("str_single_quote_opt");
  ASSERT_TRUE(it_single != advanced_config.end());
  EXPECT_EQ(it_single->second.string_value(), R"(val " ue)");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsCommasInValue) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status = UpdateProfileOptions(
      R"(str_comma_opt:"a \"nested\", comma")", opts, run_dir);
  EXPECT_TRUE(status.ok());

  const auto& advanced_config = opts.advanced_configuration();

  auto it_comma = advanced_config.find("str_comma_opt");
  ASSERT_TRUE(it_comma != advanced_config.end());
  EXPECT_EQ(it_comma->second.string_value(), R"(a "nested", comma)");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsColonsInValue) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status =
      UpdateProfileOptions("str_colon_opt:\"a:b\"", opts, run_dir);
  EXPECT_TRUE(status.ok());

  const auto& advanced_config = opts.advanced_configuration();

  auto it_colon = advanced_config.find("str_colon_opt");
  ASSERT_TRUE(it_colon != advanced_config.end());
  EXPECT_EQ(it_colon->second.string_value(), "a:b");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsBackslashesInValue) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status =
      UpdateProfileOptions(R"(str_bs_opt:"some\\path")", opts, run_dir);
  EXPECT_TRUE(status.ok());

  const auto& advanced_config = opts.advanced_configuration();

  auto it_bs = advanced_config.find("str_bs_opt");
  ASSERT_TRUE(it_bs != advanced_config.end());
  EXPECT_EQ(it_bs->second.string_value(), R"(some\path)");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsNonAsciiRejected) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  // Pass a UTF-8 character (e.g. micro sign 'µ' or similar non-ASCII)
  absl::Status status =
      UpdateProfileOptions("custom_opt:\"value_µ\"", opts, run_dir);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(),
            "expected custom_config to contain only ASCII characters, got "
            "'custom_opt:\"value_µ\"' where 'µ' is not ASCII");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsInvalidValue) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status =
      UpdateProfileOptions("device_tracer_level:abc", opts, run_dir);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(),
            "expected the value of parameter device_tracer_level to be an "
            "integer, got 'abc'");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsMalformedAdvancedValue) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status =
      UpdateProfileOptions("unknown_option:abc", opts, run_dir);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(),
            "expected the advanced option 'unknown_option' to be a "
            "quoted string, Boolean (true/false), or integer, got 'abc'");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsUnmatchedQuote) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status =
      UpdateProfileOptions("unknown_option:\"abc", opts, run_dir);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(),
            "expected the advanced option 'unknown_option' to be a "
            "quoted string, Boolean (true/false), or integer, got '\"abc'");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsUnmatchedClosingQuote) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status =
      UpdateProfileOptions("unknown_option:abc\"", opts, run_dir);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(),
            "expected the advanced option 'unknown_option' to be a "
            "quoted string, Boolean (true/false), or integer, got 'abc\"'");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsInvalidEscapeSequence) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status = UpdateProfileOptions(
      R"(unknown_option:"value with \x invalid escape")", opts, run_dir);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(),
            "invalid escape sequence: \\x (only \\\\ and \\\" are supported)");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsTrailingBackslash) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  absl::Status status =
      UpdateProfileOptions(R"(unknown_option:"value\")", opts, run_dir);
  EXPECT_FALSE(status.ok());
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(), "trailing backslash in string");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsWorkerRank) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;
  std::optional<std::string> worker_rank;
  bool python_tracer_level_set = false;

  // 1. worker_rank present as integer (unquoted)
  EXPECT_TRUE(UpdateProfileOptions("device_tracer_level:3,worker_rank:2,"
                                   "host_tracer_level:3",
                                   opts, run_dir, worker_rank,
                                   python_tracer_level_set)
                  .ok());
  EXPECT_EQ(opts.device_tracer_level(), 3);
  EXPECT_EQ(opts.host_tracer_level(), 3);
  EXPECT_TRUE(worker_rank.has_value());
  EXPECT_EQ(*worker_rank, "2");

  // 2. worker_rank present as string (quoted)
  EXPECT_TRUE(
      UpdateProfileOptions("device_tracer_level:3,worker_rank:\"worker_A\","
                           "host_tracer_level:3",
                           opts, run_dir, worker_rank, python_tracer_level_set)
          .ok());
  EXPECT_EQ(opts.device_tracer_level(), 3);
  EXPECT_EQ(opts.host_tracer_level(), 3);
  EXPECT_TRUE(worker_rank.has_value());
  EXPECT_EQ(*worker_rank, "worker_A");

  // 3. worker_rank missing
  EXPECT_TRUE(UpdateProfileOptions("device_tracer_level:1", opts, run_dir,
                                   worker_rank, python_tracer_level_set)
                  .ok());
  EXPECT_FALSE(worker_rank.has_value());

  // 4. worker_rank as raw string (unquoted)
  EXPECT_TRUE(UpdateProfileOptions("worker_rank:abc", opts, run_dir,
                                   worker_rank, python_tracer_level_set)
                  .ok());
  EXPECT_TRUE(worker_rank.has_value());
  EXPECT_EQ(*worker_rank, "abc");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsWorkerRankUnmatchedQuote) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;
  std::optional<std::string> worker_rank;
  bool python_tracer_level_set = false;

  EXPECT_THAT(UpdateProfileOptions(R"(worker_rank:"abc)", opts, run_dir,
                                   worker_rank, python_tracer_level_set),
              StatusIs(error::kInvalidArgument,
                       "expected the value of parameter worker_rank to have "
                       "no unescaped '\"' other than enclosing quotes, got "
                       "'\"abc'"));
  EXPECT_EQ(worker_rank, std::nullopt);
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsSessionId) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  EXPECT_THAT(UpdateProfileOptions(
                  R"(device_tracer_level:3,session_id:"2026_09_28_06_00_00")",
                  opts, run_dir),
              IsOk());
  EXPECT_EQ(opts.device_tracer_level(), 3);
  EXPECT_EQ(opts.session_id(), "2026_09_28_06_00_00");
  EXPECT_FALSE(opts.advanced_configuration().contains("session_id"));
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsSessionIdUnquoted) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  EXPECT_THAT(UpdateProfileOptions("session_id:my_run", opts, run_dir), IsOk());
  EXPECT_EQ(opts.session_id(), "my_run");
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsSessionIdMissing) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  EXPECT_THAT(UpdateProfileOptions("device_tracer_level:1", opts, run_dir),
              IsOk());
  EXPECT_THAT(opts.session_id(), IsEmpty());
}

TEST(TpuProfilerPluginTest, UpdateProfileOptionsSessionIdEscapedQuotes) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  EXPECT_THAT(UpdateProfileOptions(R"(session_id:"a \"b\" c")", opts, run_dir),
              IsOk());
  EXPECT_EQ(opts.session_id(), R"(a "b" c)");
}

class UpdateProfileOptionsSessionIdUnescapedQuoteTest
    : public testing::TestWithParam<std::string_view> {};

TEST_P(UpdateProfileOptionsSessionIdUnescapedQuoteTest,
       ReturnsInvalidArgument) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  EXPECT_THAT(UpdateProfileOptions(GetParam(), opts, run_dir),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected the value of parameter session_id "
                                 "to have no unescaped '\"' other than "
                                 "enclosing quotes")));
  EXPECT_THAT(opts.session_id(), IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(
    TpuProfilerPluginTest, UpdateProfileOptionsSessionIdUnescapedQuoteTest,
    testing::Values(R"(session_id:"my_run,device_tracer_level:0)",
                    R"(session_id:")", R"(session_id:abc")",
                    R"(session_id:"a" "b")",
                    R"(session_id:"a"extra"b,device_tracer_level:0,")"));

class UpdateProfileOptionsInvalidSessionIdTest
    : public testing::TestWithParam<std::string_view> {};

TEST_P(UpdateProfileOptionsInvalidSessionIdTest, ReturnsInvalidArgument) {
  tensorflow::ProfileOptions opts;
  std::string run_dir;

  EXPECT_THAT(UpdateProfileOptions(GetParam(), opts, run_dir),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected session_id to be a non-empty single "
                                 "path component without control characters")));
  EXPECT_THAT(opts.session_id(), IsEmpty());
}

INSTANTIATE_TEST_SUITE_P(
    TpuProfilerPluginTest, UpdateProfileOptionsInvalidSessionIdTest,
    testing::Values(R"(session_id:"")", R"(session_id:".")",
                    R"(session_id:"..")", R"(session_id:"a/b")",
                    R"(session_id:"../escape")", R"(session_id:"a\\b")",
                    "session_id:", "session_id:\"a\tb\"",
                    std::string_view("session_id:\"..\0x\"", 17)));

TEST(TpuProfilerPluginTest, SanitizeStatString) {
  EXPECT_EQ(SanitizeStatString("plain_stat_value"), "plain_stat_value");
  EXPECT_EQ(SanitizeStatString(""), "");

  EXPECT_EQ(SanitizeStatString("\"quoted\""), "'quoted'");
  EXPECT_EQ(SanitizeStatString("foo \"bar\" baz"), "foo 'bar' baz");
  EXPECT_EQ(SanitizeStatString("\"\""), "''");

  EXPECT_EQ(SanitizeStatString("line1\nline2\r\nline3"), "line1line2line3");
  EXPECT_EQ(SanitizeStatString("\n\r\n"), "");

  EXPECT_EQ(
      SanitizeStatString("{\n  \"shape\": [1, 2],\n  \"dtype\": \"f32\"\n}"),
      "{  'shape': [1, 2],  'dtype': 'f32'}");
}

TEST(TpuProfilerPluginTest, AddActivityStringMetadata) {
  libkineto::GenericTraceActivity activity;

  AddActivityStringMetadata(activity, "op_name", "aten::add");
  EXPECT_EQ(activity.getMetadataValue("op_name"), "aten::add");

  AddActivityStringMetadata(activity, "details",
                            "name: \"linear\"\nparams: 1024\r\n");
  EXPECT_EQ(activity.getMetadataValue("details"), "name: 'linear'params: 1024");
}

}  // namespace
}  // namespace torch_tpu
