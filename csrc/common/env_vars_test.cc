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

#include "csrc/common/env_vars.h"

#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "c10/util/Exception.h"
#include "csrc/common/thread_pool.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/debug_options_flags.h"
#include "xla/xla.pb.h"

namespace torch_tpu {
namespace {

using testing::ContainsRegex;
using testing::ElementsAre;

// RAII helper struct that intercepts and records c10/PyTorch warnings (e.g.,
// from TORCH_WARN or TORCH_WARN_ONCE) within a test scope.
//
// How it works:
// 1. On construction, it saves the existing active c10 warning handler
//    (`prev_`) and registers `this` as the current handler via
//    `c10::WarningUtils::set_warning_handler(this)`.
// 2. When any warning macro (such as `TORCH_WARN_ONCE`) is triggered, c10
//    invokes `process(const c10::Warning& warning)`. Instead of logging to
//    stderr, `WarningCapture` appends the warning string (`warning.msg()`) to
//    its internal `messages_` vector.
// 3. On destruction, it restores the original warning handler (`prev_`),
//    preventing any side effects from leaking to subsequent tests.
class WarningCapture : public c10::WarningHandler {
 public:
  WarningCapture() : prev_(c10::WarningUtils::get_warning_handler()) {
    c10::WarningUtils::set_warning_handler(this);
  }

  ~WarningCapture() override { c10::WarningUtils::set_warning_handler(prev_); }

  // Called by c10 when a warning is emitted. We record the message string for
  // test assertion inspection.
  void process(const c10::Warning& warning) override {
    messages_.push_back(warning.msg());
  }

  const std::vector<std::string>& messages() const { return messages_; }

 private:
  // The warning handler that was active before this capture scope was created.
  c10::WarningHandler* prev_ = nullptr;

  // All captured warning messages in the order they were emitted.
  std::vector<std::string> messages_;
};

// Tests that only the first read of TORCH_TPU_TIER2_COMPILATION_CACHE triggers
// a warning.
TEST(EnvVarsTest, Tier2CompilationCacheWarnsOnce) {
  setenv(kTorchTpuTier2CompilationCacheEnvVar, "my_cache", 1);

  WarningCapture warnings;
  EXPECT_TRUE(warnings.messages().empty());

  // First call should trigger the warning.
  EXPECT_TRUE(GetEnvOnce<kTorchTpuTier2CompilationCacheEnvVar>().has_value());
  EXPECT_THAT(warnings.messages(),
              ElementsAre(ContainsRegex(
                  "TORCH_TPU_TIER2_COMPILATION_CACHE .* experimental")));

  // Second call should NOT trigger another warning.
  EXPECT_TRUE(GetEnvOnce<kTorchTpuTier2CompilationCacheEnvVar>().has_value());
  EXPECT_EQ(warnings.messages().size(), 1);
}

TEST(EnvVarsTest, InternalDisableInplaceBufferDonationNoWarning) {
  setenv(kTorchTpuInternalDisableInplaceBufferDonationEnvVar, "1", 1);

  WarningCapture warnings;
  EXPECT_TRUE(warnings.messages().empty());

  const auto val =
      GetBooleanEnvOnce<kTorchTpuInternalDisableInplaceBufferDonationEnvVar>();
  EXPECT_TRUE(val.has_value());
  EXPECT_TRUE(*val);
  EXPECT_TRUE(warnings.messages().empty());
}

TEST(EnvVarsTest, GetBooleanEnvOnceUnsetReturnsNullopt) {
  unsetenv(kTorchTpuInternalSplitRngStateUpdate);
  EXPECT_EQ(GetBooleanEnvOnce<kTorchTpuInternalSplitRngStateUpdate>(),
            std::nullopt);
}

TEST(EnvVarsTest, GetBooleanEnvOnceParsesFalseFromZero) {
  setenv(kTorchTpuEnableDebugChecksEnvVar, "0", 1);
  EXPECT_EQ(GetBooleanEnvOnce<kTorchTpuEnableDebugChecksEnvVar>(), false);
}

TEST(EnvVarsTest, GetBooleanEnvOnceParsesTrueFromString) {
  setenv(kTorchTpuInternalEnableReassociateNormWeightsEnvVar, "true", 1);
  EXPECT_EQ(
      GetBooleanEnvOnce<kTorchTpuInternalEnableReassociateNormWeightsEnvVar>(),
      true);
}

TEST(EnvVarsTest, GetBooleanEnvOnceParsesFalseFromString) {
  setenv(kTorchTpuDeferAndFuseEnvVar, "false", 1);
  EXPECT_EQ(GetBooleanEnvOnce<kTorchTpuDeferAndFuseEnvVar>(), false);
}

TEST(EnvVarsTest, GetBooleanEnvOnceReturnsNulloptOnInvalidValue) {
  setenv(kTorchTpuLaunchBlockingEnvVar, "invalid_boolean", 1);
  EXPECT_EQ(GetBooleanEnvOnce<kTorchTpuLaunchBlockingEnvVar>(), std::nullopt);
}

TEST(EnvVarsTest, GetIntegerEnvOnceUnsetReturnsNullopt) {
  unsetenv(kMasterPortEnvVar);
  EXPECT_EQ((GetIntegerEnvOnce<kMasterPortEnvVar>()), std::nullopt);
}

TEST(EnvVarsTest, GetIntegerEnvOnceParsesValidInt) {
  setenv(kLocalRankEnvVar, "42", 1);
  EXPECT_EQ((GetIntegerEnvOnce<kLocalRankEnvVar>()), 42);
}

TEST(EnvVarsTest, GetIntegerEnvOnceParsesNegativeInt) {
  setenv(kRankEnvVar, "-1", 1);
  EXPECT_EQ((GetIntegerEnvOnce<kRankEnvVar>()), -1);
}

TEST(EnvVarsTest, GetIntegerEnvOnceParsesInt64) {
  setenv(kTpuPremappedBufferSizeEnvVar, "10737418240", 1);
  EXPECT_EQ((GetIntegerEnvOnce<kTpuPremappedBufferSizeEnvVar>()),
            10737418240LL);
}

TEST(EnvVarsTest, GetIntegerEnvOnceReturnsNulloptOnInvalidValue) {
  setenv(kTorchTpuHandshakePortEnvVar, "invalid_int", 1);
  EXPECT_EQ((GetIntegerEnvOnce<kTorchTpuHandshakePortEnvVar>()), std::nullopt);
}

// Sets the env vars that reference ${RANK}, runs `read_first`, and checks that
// the rank is expanded both in the memoized values and in the process
// environment that libtpu and XLA read.
template <typename ReadFirst>
void CheckRankIsExpandedOnFirstRead(ReadFirst read_first) {
  SafeSetEnv<kXlaFlagsEnvVar>("--xla_disable_hlo_passes=some_pass_${RANK}");
  SafeSetEnv<kLibtpuInitArgsEnvVar>("some_args_${RANK}");
  SafeSetEnv<kRankEnvVar>("1234");

  read_first();

  ABSL_CHECK_EQ(ExpandAndGetXlaFlagsEnvVarOnce().value_or(""),
                "--xla_disable_hlo_passes=some_pass_1234");
  ABSL_CHECK_EQ(ExpandAndGetLibtpuInitArgsEnvVarOnce().value_or(""),
                "some_args_1234");
  const char* const xla_flags = std::getenv(kXlaFlagsEnvVar);
  ABSL_CHECK_NE(xla_flags, nullptr);
  ABSL_CHECK_EQ(std::string(xla_flags),
                "--xla_disable_hlo_passes=some_pass_1234");
  const char* const libtpu_init_args = std::getenv(kLibtpuInitArgsEnvVar);
  ABSL_CHECK_NE(libtpu_init_args, nullptr);
  ABSL_CHECK_EQ(std::string(libtpu_init_args), "some_args_1234");
  const xla::DebugOptions debug_opts = xla::GetDebugOptionsFromFlags();
  ABSL_CHECK_EQ(debug_opts.xla_disable_hlo_passes_size(), 1);
  ABSL_CHECK_EQ(debug_opts.xla_disable_hlo_passes(0), "some_pass_1234");
}

// The rank is expanded and memoized at most once per process, and other tests
// in this binary read RANK, so the tests below run in a subprocess where the
// env vars are set before anything reads them. They use the "threadsafe" style,
// which re-executes the test binary, since the "fast" style forks the current
// process and inherits its memoized env vars.

TEST(EnvVarsDeathTest, ExpandAndGetXlaFlagsEnvVarOnceExpandsRank) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        CheckRankIsExpandedOnFirstRead(
            [] { static_cast<void>(ExpandAndGetXlaFlagsEnvVarOnce()); });
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");
}

TEST(EnvVarsDeathTest, ExpandAndGetLibtpuInitArgsEnvVarOnceExpandsRank) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        CheckRankIsExpandedOnFirstRead(
            [] { static_cast<void>(ExpandAndGetLibtpuInitArgsEnvVarOnce()); });
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");
}

TEST(EnvVarsDeathTest, EnsureRankIsExpandedInEnvVarsExpandsRank) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        CheckRankIsExpandedOnFirstRead([] { EnsureRankIsExpandedInEnvVars(); });
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");
}

TEST(EnvVarsDeathTest, EnsureRankIsExpandedResetsAfterDevicelessXlaFlagsInit) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        SafeSetEnv<kXlaFlagsEnvVar>(
            "--xla_disable_hlo_passes=some_pass_${RANK}");
        SafeSetEnv<kRankEnvVar>("1234");
        // Simulate deviceless compilation triggering XLA's one-time flags parse
        // before `${RANK}` was expanded.
        RunWithSanitizedDevicelessXlaFlags(
            [] { static_cast<void>(xla::GetDebugOptionsFromFlags()); });

        EnsureRankIsExpandedInEnvVars();

        const xla::DebugOptions debug_opts = xla::GetDebugOptionsFromFlags();
        ABSL_CHECK_EQ(debug_opts.xla_disable_hlo_passes_size(), 1);
        ABSL_CHECK_EQ(debug_opts.xla_disable_hlo_passes(0), "some_pass_1234");
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");
}

TEST(EnvVarsTest, StripRankPlaceholderTokensPreservesOtherFlags) {
  EXPECT_EQ(StripRankPlaceholderTokens(
                "--xla_dump_to=/tmp/aot_${RANK} --xla_disable_hlo_passes=foo"),
            "--xla_disable_hlo_passes=foo");
  EXPECT_EQ(StripRankPlaceholderTokens(
                "--xla_dump_to /tmp/aot_${RANK} --xla_disable_hlo_passes=foo"),
            "--xla_disable_hlo_passes=foo");
  EXPECT_EQ(StripRankPlaceholderTokens("--xla_dump_to=/tmp/aot_${RANK}"), "");
  EXPECT_EQ(StripRankPlaceholderTokens("--xla_disable_hlo_passes=foo"),
            "--xla_disable_hlo_passes=foo");
  EXPECT_EQ(StripRankPlaceholderTokens("--xla_dump_to=\"/tmp/my dir_${RANK}\" "
                                       "--xla_disable_hlo_passes=foo"),
            "--xla_disable_hlo_passes=foo");
  EXPECT_EQ(StripRankPlaceholderTokens("--xla_dump_to=\"/tmp/${RANK} dir\" "
                                       "--xla_disable_hlo_passes=foo"),
            "--xla_disable_hlo_passes=foo");
  EXPECT_EQ(StripRankPlaceholderTokens("--xla_dump_to '/tmp/my dir_${RANK}' "
                                       "--xla_disable_hlo_passes=\"foo bar\""),
            "--xla_disable_hlo_passes=\"foo bar\"");
  EXPECT_EQ(StripRankPlaceholderTokens(
                "--xla_dump_to=\"/tmp/a \\\"${RANK}\\\" dir\" "
                "--xla_disable_hlo_passes=\"keep \\\"it\\\"\""),
            "--xla_disable_hlo_passes=\"keep \\\"it\\\"\"");
  // An apostrophe inside an unquoted path must not open a quoted span and
  // swallow a following rank-templated flag.
  EXPECT_EQ(StripRankPlaceholderTokens(
                "--xla_disable_hlo_passes=alice's_pass "
                "--xla_dump_to=/tmp/aot_${RANK} --xla_allow_excess_precision"),
            "--xla_disable_hlo_passes=alice's_pass "
            "--xla_allow_excess_precision");
  // Non-empty XLA_FLAGS not starting with '-' (after leading whitespace) is a
  // single flag-file path, which must be cleared wholly rather than split on
  // spaces when it contains `${RANK}`.
  EXPECT_EQ(StripRankPlaceholderTokens("  /tmp/my dir/flags_${RANK}.txt"), "");
  EXPECT_EQ(StripRankPlaceholderTokens("  /tmp/my dir/flags.txt"),
            "  /tmp/my dir/flags.txt");
  EXPECT_EQ(StripRankPlaceholderTokens("   \t\n "), "");
}

TEST(EnvVarsDeathTest,
     RunWithSanitizedDevicelessXlaFlagsSynchronizesWithRankExpansion) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        SafeSetEnv<kXlaFlagsEnvVar>(
            "--xla_dump_to=/tmp/aot_${RANK} --xla_disable_hlo_passes=foo");
        SafeSetEnv<kLibtpuInitArgsEnvVar>("--log_dir=/tmp/libtpu_${RANK}");
        SafeSetEnv<kRankEnvVar>("7");

        absl::Notification inside_deviceless;
        absl::Notification allow_finish;
        absl::Notification reader_started;
        absl::Notification expand_done;
        {
          ThreadPool pool("env_vars", /*num_threads=*/2);
          pool.Schedule([&] {
            RunWithSanitizedDevicelessXlaFlags([&] {
              // Re-entrant unmemoized reads and nested sanitization must not
              // self-deadlock while XLA_FLAGS is temporarily sanitized.
              const std::optional<std::string> inner_flags =
                  ReadXlaFlagsWithoutMemoizing();
              ABSL_CHECK(inner_flags.has_value());
              ABSL_CHECK_EQ(*inner_flags, "--xla_disable_hlo_passes=foo");
              RunWithSanitizedDevicelessXlaFlags([&] {
                ABSL_CHECK_EQ(ReadXlaFlagsWithoutMemoizing().value_or(""),
                              "--xla_disable_hlo_passes=foo");
              });
              static_cast<void>(xla::GetDebugOptionsFromFlags());
              inside_deviceless.Notify();
              allow_finish.WaitForNotification();
            });
          });

          inside_deviceless.WaitForNotification();
          pool.Schedule([&] {
            reader_started.Notify();
            const std::optional<std::string>& expanded =
                ExpandAndGetXlaFlagsEnvVarOnce();
            ABSL_CHECK(expanded.has_value());
            ABSL_CHECK_EQ(*expanded,
                          "--xla_dump_to=/tmp/aot_7 "
                          "--xla_disable_hlo_passes=foo");
            ABSL_CHECK_EQ(
                GetPreExpansionXlaFlagsEnvVarOnce().value_or(""),
                "--xla_dump_to=/tmp/aot_${RANK} --xla_disable_hlo_passes=foo");
            ABSL_CHECK_EQ(
                GetPreExpansionLibtpuInitArgsEnvVarOnce().value_or(""),
                "--log_dir=/tmp/libtpu_${RANK}");
            expand_done.Notify();
          });
          // Handshake with the reader thread before asserting it cannot
          // complete until RunWithSanitizedDevicelessXlaFlags() restores.
          reader_started.WaitForNotification();
          ABSL_CHECK(!expand_done.WaitForNotificationWithTimeout(
              absl::Milliseconds(20)));
          allow_finish.Notify();
          expand_done.WaitForNotification();
        }

        const xla::DebugOptions debug_opts = xla::GetDebugOptionsFromFlags();
        ABSL_CHECK_EQ(debug_opts.xla_dump_to(), "/tmp/aot_7");
        ABSL_CHECK_EQ(debug_opts.xla_disable_hlo_passes_size(), 1);
        ABSL_CHECK_EQ(debug_opts.xla_disable_hlo_passes(0), "foo");
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");
}

TEST(EnvVarsTest, ReadEnvVarWithoutMemoizingDoesNotMemoize) {
  SafeSetEnv<kLibtpuInitArgsEnvVar>("--foo=1");
  EXPECT_EQ(ReadEnvVarWithoutMemoizing(kLibtpuInitArgsEnvVar), "--foo=1");
  SafeSetEnv<kLibtpuInitArgsEnvVar>("--foo=2");
  EXPECT_EQ(ReadEnvVarWithoutMemoizing(kLibtpuInitArgsEnvVar), "--foo=2");
  SafeUnsetEnv<kLibtpuInitArgsEnvVar>();
  EXPECT_EQ(ReadEnvVarWithoutMemoizing(kLibtpuInitArgsEnvVar), std::nullopt);
}

TEST(EnvVarsTest, SetEnvBeforeGetEnvOnceSucceeds) {
  SafeSetEnv<kTorchTpuInternalDumpMlirPassesToEnvVar>("print");
  EXPECT_EQ(GetEnvOnce<kTorchTpuInternalDumpMlirPassesToEnvVar>(), "print");
}

TEST(EnvVarsTest, UnsetEnvBeforeGetEnvOnceSucceeds) {
  SafeSetEnv<kNnodesEnvVar>("2");
  SafeUnsetEnv<kNnodesEnvVar>();
  EXPECT_EQ(GetIntegerEnvOnce<kNnodesEnvVar>(), std::nullopt);
}

TEST(EnvVarsDeathTest, SetEnvAfterGetEnvOnceCrashes) {
  EXPECT_DEATH(
      {
        static_cast<void>(GetEnvOnce<kTorchTpuSpmdHandshakeStageEnvVar>());
        SafeSetEnv<kTorchTpuSpmdHandshakeStageEnvVar>("OFF");
      },
      "TORCH_TPU_SPMD_HANDSHAKE_STAGE.*GetEnvOnce");
}

TEST(EnvVarsDeathTest, UnsetEnvAfterGetIntegerEnvOnceCrashes) {
  EXPECT_DEATH(
      {
        static_cast<void>(GetIntegerEnvOnce<kWorldSizeEnvVar>());
        SafeUnsetEnv<kWorldSizeEnvVar>();
      },
      "WORLD_SIZE.*GetEnvOnce");
}

}  // namespace
}  // namespace torch_tpu
