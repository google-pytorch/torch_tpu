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

// Tests for error_utils.

#include "csrc/common/error_utils.h"

#include <ftw.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdlib>
#include <fstream>
#include <ios>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/cord.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/util/Exception.h"
#include "c10/util/StringUtil.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_test_utils.h"
#include "csrc/common/status_builder.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

using testing::AllOf;
using testing::ElementsAre;
using testing::HasSubstr;
using testing::Not;
using testing::Pair;
using testing::Pointee;

// Per
// https://docs.pytorch.org/docs/stable/debugging_environment_variables.html,
// this disables C++ context in pytorch errors. This can be done only once per
// process as pytorch caches the value of this variable.
static const auto kInitShowCppContext = []() {
  setenv("TORCH_SHOW_CPP_STACKTRACES", "0", /*overwrite=*/1);
  // Trigger TorchTPU's one-time warning for TORCH_SHOW_CPP_STACKTRACES during
  // static initialization before any test or ScopedLogSink starts.
  static_cast<void>(TorchShowCppStacktraces());
  return 0;
}();

// Tests for TT_ERROR.

TEST(Error, CanStreamMessagesIntoError) {
  const absl::Status error = TT_ERROR(error::kInternal) << "message " << 42;
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "message 42");
}

TEST(Error, CanBeReturnedFromFunction) {
  const auto test = [&]() -> absl::Status {
    return TT_ERROR(error::kInvalidArgument)
           << "dimension size is negative: " << -42;
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInvalidArgument);
  EXPECT_EQ(error.message(), "dimension size is negative: -42");
}

TEST(ErrorDeathTest, CrashesIfEmptyMessageIsStreamed) {
  const auto test = []() -> absl::Status {
    return TT_ERROR(error::kInvalidArgument) << "";
  };
  EXPECT_DEATH(test().IgnoreError(), "empty.*message.*stream");
}

// Tests for TT_RET_CHECK.

TEST(RetCheck, DoesNothingOnTrue) {
  bool cond = true;
  const auto test = [&]() -> absl::Status {
    // This should NOT return.
    TT_RET_CHECK(cond, error::kInvalidArgument) << "cond is false";
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(RetCheck, ReturnsErrorOnFalse) {
  bool cond = false;
  const auto test = [&]() -> absl::Status {
    // This should return.
    TT_RET_CHECK(cond, error::kInvalidArgument) << "Unexpected cond: " << cond;
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInvalidArgument);
  EXPECT_EQ(error.message(), "Unexpected cond: 0");
}

TEST(RetCheck, EvaluatesConditionOnceOnSuccess) {
  int count = 1;
  const auto test = [&]() -> absl::Status {
    // This should not return.
    TT_RET_CHECK(++count, error::kInvalidArgument) << "Failed";
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
  EXPECT_EQ(count, 2);  // Incremented once.
}

TEST(RetCheck, EvaluatesConditionOnceOnFailure) {
  int count = 1;
  const auto test = [&]() -> absl::Status {
    // This should return.
    TT_RET_CHECK(++count < 0, error::kInvalidArgument) << "Failed";
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInvalidArgument);
  EXPECT_EQ(error.message(), "Failed");
  EXPECT_EQ(count, 2);  // Incremented once.
}

TEST(RetCheck, EvaluatesMessageOnceOnFailure) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    // This should return.
    TT_RET_CHECK(false, error::kInvalidArgument)
        << "Failure count: " << ++count;
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInvalidArgument);
  EXPECT_EQ(error.message(), "Failure count: 1");
  EXPECT_EQ(count, 1);  // Incremented once.
}

TEST(RetCheck, SkipsEvaluatingMessageOnSuccess) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    // This should not return.
    TT_RET_CHECK(true, error::kInvalidArgument) << "Failure count: " << ++count;
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
  EXPECT_EQ(count, 0);  // Never incremented.
}

TEST(RetCheck, BehavesLikeSingleStatement) {
  int count = 0;
  int else_count = 0;
  const auto test = [&]() -> absl::Status {
    if (true)
      // If TT_RET_CHECK is expanded to multiple C++ statements, the
      // following will fail to compile as the `else` will have no matching
      // `if`:
      TT_RET_CHECK(++count, error::kInvalidArgument) << "cond is false";
    else             // Do nothing.
      ++else_count;  // NOLINT - intended for testing macro syntax.
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
  EXPECT_EQ(count, 1);  // Incremented once.
  EXPECT_EQ(else_count, 0);
}

TEST(RetCheckTest, DoesNotCrashIfEmptyMessageOnSuccess) {
  const auto test = []() -> absl::Status {
    // When the condition is true, no Status is created, so the check for
    // non-empty message is not triggered.
    TT_RET_CHECK(true, error::kInvalidArgument) << "";
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(RetCheckDeathTest, CrashesIfEmptyMessageOnFailure) {
  const auto test = []() -> absl::Status {
    TT_RET_CHECK(false, error::kInvalidArgument) << "";
    return absl::OkStatus();
  };
  EXPECT_DEATH(test().IgnoreError(), "empty.*message.*stream");
}

// Tests for TT_ASSIGN_OR_RETURN.

TEST(AssignOrReturn, AssignsToExistingVariableOnOk) {
  const auto test = [&]() -> absl::Status {
    int y = 0;
    absl::StatusOr<int> x = 1;
    TT_ASSIGN_OR_RETURN(y, x);
    EXPECT_EQ(y, 1);
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(AssignOrReturn, AssignsToNewVariableOnOk) {
  const auto test = [&]() -> absl::Status {
    absl::StatusOr<int> x = 1;
    TT_ASSIGN_OR_RETURN(int y, x);
    EXPECT_EQ(y, 1);
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(AssignOrReturn, AssignsFromConstToExistingVariableOnOk) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = 1;
    int y = 0;
    TT_ASSIGN_OR_RETURN(y, x);
    EXPECT_EQ(y, 1);
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(AssignOrReturn, AssignsFromConstToNewVariableOnOk) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = 1;
    TT_ASSIGN_OR_RETURN(int y, x);
    EXPECT_EQ(y, 1);
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(AssignOrReturn, AssignsToNewConstVariableOnOk) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = 1;
    TT_ASSIGN_OR_RETURN(const int y, x);
    EXPECT_EQ(y, 1);
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(AssignOrReturn, AssignsToExistingMoveOnlyVariableOnOk) {
  const auto test = [&]() -> absl::Status {
    absl::StatusOr<std::unique_ptr<int>> x = std::make_unique<int>(1);
    std::unique_ptr<int> y;
    TT_ASSIGN_OR_RETURN(y, std::move(x));
    EXPECT_THAT(y, Pointee(1));
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(AssignOrReturn, AssignsToNewMoveOnlyVariableOnOk) {
  const auto test = [&]() -> absl::Status {
    absl::StatusOr<std::unique_ptr<int>> x = std::make_unique<int>(1);
    TT_ASSIGN_OR_RETURN(std::unique_ptr<int> y, std::move(x));
    EXPECT_THAT(y, Pointee(1));
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(AssignOrReturn, ReturnsErrorOnFailure) {
  const auto test = [&]() -> absl::Status {
    absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_RETURN(int y, x);
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error");
}

TEST(AssignOrReturn, AcceptsParenthesizedLhs) {
  const auto test = [&]() -> absl::Status {
    const std::map<int, int> map = {{1, 2}, {3, 4}};
    const absl::StatusOr<std::map<int, int>> x = map;
    // The type std::map<int, int> contains a comma not protected by
    // parentheses. Therefore we must put the lhs in parentheses to satisfy the
    // preprocessor.
    TT_ASSIGN_OR_RETURN((const std::map<int, int> y), x);
    EXPECT_THAT(y, ElementsAre(Pair(1, 2), Pair(3, 4)));
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(AssignOrReturn, AcceptsErrorExpression) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_RETURN(int y, x, _);
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error");
}

TEST(AssignOrReturn, ErrorExpressionDoesNotHaveToReference_) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_RETURN(int y, x, TT_ERROR(error::kInternal) << "your error");
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "your error");
}

TEST(AssignOrReturn, AcceptsErrorExpressionWithAppend) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_RETURN(int y, x, _ << " has more info: " << 42);
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error has more info: 42");
}

TEST(AssignOrReturn, CanAppendEmptyMessage) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_RETURN(int y, x, _ << "");
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error");
}

TEST(AssignOrReturn, AcceptsErrorExpressionWithPrepend) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_RETURN(int y, x,
                        _.SetPrepend() << "Failed " << 42 << " times with: ");
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "Failed 42 times with: my error");
}

TEST(AssignOrReturn, CanPrependEmptyMessage) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_RETURN(int y, x, _.SetPrepend() << "");
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error");
}

TEST(AssignOrReturn, AcceptsErrorExpressionWithOverride) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_RETURN(int y, x,
                        _.SetOverride() << "Failed " << 42 << " times");
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "Failed 42 times");
}

TEST(AssignOrReturnDeathTest, CrashesIfOverriddenWithEmptyMessage) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_RETURN(int y, x, _.SetOverride() << "");
    static_cast<void>(y);
    return absl::OkStatus();
  };
  EXPECT_DEATH(test().IgnoreError(), "empty.*message.*stream");
}

TEST(AssignOrReturn, SkipsEvaluatingErrorExpressionOnOk) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    TT_ASSIGN_OR_RETURN(int y, absl::StatusOr<int>(1),
                        _ << " - with count: " << ++count);
    static_cast<void>(y);
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
  EXPECT_EQ(count, 0);
}

TEST(AssignOrReturn, EvaluatesErrorExpressionOnceOnError) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    TT_ASSIGN_OR_RETURN(
        int y, absl::StatusOr<int>(absl::Status(error::kInternal, "my error")),
        _ << " with count: " << ++count);
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error with count: 1");
  EXPECT_EQ(count, 1);  // Incremented once.
}

TEST(AssignOrReturn, CanAssignToStructuredBindings) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<std::pair<int, int>> x = std::make_pair(1, 2);
    TT_ASSIGN_OR_RETURN((auto [first, second]), x);
    EXPECT_EQ(first, 1);
    EXPECT_EQ(second, 2);
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
}

TEST(AssignOrReturn, EvaluatesExpressionOnceOnOk) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = 42;
    TT_ASSIGN_OR_RETURN(const int y, [&] {
      ++count;
      return x;
    }());
    EXPECT_EQ(y, 42);
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
  EXPECT_EQ(count, 1);  // Incremented once.
}

TEST(AssignOrReturn, EvaluatesExpressionOnceOnError) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = TT_ERROR(error::kInternal) << "my error";
    TT_ASSIGN_OR_RETURN(int y, [&] {
      ++count;
      return x;
    }());
    static_cast<void>(y);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error");
  EXPECT_EQ(count, 1);  // Incremented once.
}

// Tests for TT_ASSIGN_OR_THROW.

TEST(AssignOrThrow, AssignsToExistingVariableOnOk) {
  absl::StatusOr<int> x = 1;
  int y = 0;
  TT_ASSIGN_OR_THROW(y, x);
  EXPECT_EQ(y, 1);
}

TEST(AssignOrThrow, AssignsToNewVariableOnOk) {
  absl::StatusOr<int> x = 1;
  TT_ASSIGN_OR_THROW(int y, x);
  EXPECT_EQ(y, 1);
}

TEST(AssignOrThrow, AssignsFromConstToExistingVariableOnOk) {
  const absl::StatusOr<int> x = 1;
  int y = 0;
  TT_ASSIGN_OR_THROW(y, x);
  EXPECT_EQ(y, 1);
}

TEST(AssignOrThrow, AssignsFromConstToNewVariableOnOk) {
  const absl::StatusOr<int> x = 1;
  TT_ASSIGN_OR_THROW(int y, x);
  EXPECT_EQ(y, 1);  // NOLINT
}

TEST(AssignOrThrow, AssignsToNewConstVariableOnOk) {
  const absl::StatusOr<int> x = 1;
  TT_ASSIGN_OR_THROW(const int y, x);
  EXPECT_EQ(y, 1);  // NOLINT
}

TEST(AssignOrThrow, AssignsToExistingMoveOnlyVariableOnOk) {
  absl::StatusOr<std::unique_ptr<int>> x = std::make_unique<int>(1);
  std::unique_ptr<int> y;
  TT_ASSIGN_OR_THROW(y, std::move(x));
  ASSERT_NE(y, nullptr);
  EXPECT_EQ(*y, 1);
}

TEST(AssignOrThrow, AssignsToNewMoveOnlyVariableOnOk) {
  absl::StatusOr<std::unique_ptr<int>> x = std::make_unique<int>(1);
  TT_ASSIGN_OR_THROW(std::unique_ptr<int> y, std::move(x));
  ASSERT_NE(y, nullptr);
  EXPECT_EQ(*y, 1);
}

void AssignOrThrowError() {
  absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
  TT_ASSIGN_OR_THROW(int y, x);
  static_cast<void>(y);
}

TEST(AssignOrThrow, ThrowsRuntimeErrorOnError) {
  EXPECT_THAT(AssignOrThrowError, ThrowsTtError("my error"));
}

TEST(AssignOrThrow, AcceptsParenthesizedLhs) {
  const std::map<int, int> map = {{1, 2}, {3, 4}};
  const absl::StatusOr<std::map<int, int>> x = map;
  // The type std::map<int, int> contains a comma not protected by parentheses.
  // Therefore we must put the lhs in parentheses to satisfy the preprocessor.
  TT_ASSIGN_OR_THROW((const std::map<int, int> y), x);
  EXPECT_THAT(y, ElementsAre(Pair(1, 2), Pair(3, 4)));
}

void AssignOrThrowErrorWithExpression() {
  const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
  TT_ASSIGN_OR_THROW(int y, x, _);
  static_cast<void>(y);
}

TEST(AssignOrThrow, AcceptsErrorExpression) {
  EXPECT_THAT(AssignOrThrowErrorWithExpression, ThrowsTtError("my error"));
}

void AssignOrThrowExpressionNo_() {
  const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
  // This error expression doesn't reference the _ variable.
  TT_ASSIGN_OR_THROW(int y, x, TT_ERROR(error::kInternal) << "your error");
  static_cast<void>(y);
}

TEST(AssignOrThrow, ErrorExpressionDoesNotHaveToReference_) {
  EXPECT_THAT(AssignOrThrowExpressionNo_, ThrowsTtError("your error"));
}

void AssignOrThrowErrorWithAppend() {
  const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
  TT_ASSIGN_OR_THROW(int y, x, _ << " has more info: " << 42);
  static_cast<void>(y);
}

TEST(AssignOrThrow, AcceptsErrorExpressionWithAppend) {
  EXPECT_THAT(AssignOrThrowErrorWithAppend,
              ThrowsTtError("my error has more info: 42"));
}

void AssignOrThrowErrorWithPrepend() {
  const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
  TT_ASSIGN_OR_THROW(int y, x,
                     _.SetPrepend() << "Failed " << 42 << " times with: ");
  static_cast<void>(y);
}

TEST(AssignOrThrow, AcceptsErrorExpressionWithPrepend) {
  EXPECT_THAT(AssignOrThrowErrorWithPrepend,
              ThrowsTtError("Failed 42 times with: my error"));
}

void AssignOrThrowErrorWithOverride() {
  const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
  TT_ASSIGN_OR_THROW(int y, x, _.SetOverride() << "Failed " << 42 << " times");
  static_cast<void>(y);
}

TEST(AssignOrThrow, AcceptsErrorExpressionWithOverride) {
  EXPECT_THAT(AssignOrThrowErrorWithOverride, ThrowsTtError("Failed 42 times"));
}

void AssignOrThrowWithOk(int& count) {
  TT_ASSIGN_OR_THROW(int y, absl::StatusOr<int>(1),
                     _ << " - with count: " << ++count);
  static_cast<void>(y);
}

TEST(AssignOrThrow, SkipsEvaluatingErrorExpressionOnOk) {
  int count = 0;
  const auto test = [&]() { AssignOrThrowWithOk(count); };
  test();
  EXPECT_EQ(count, 0);
}

void AssignOrThrowWithError(int& count) {
  TT_ASSIGN_OR_THROW(
      int y, absl::StatusOr<int>(absl::Status(error::kInternal, "my error")),
      _ << " with count: " << ++count);
  static_cast<void>(y);
}

TEST(AssignOrThrow, EvaluatesErrorExpressionOnceOnError) {
  int count = 0;
  const auto test = [&]() { AssignOrThrowWithError(count); };
  EXPECT_THAT(test, ThrowsTtError("my error with count: 1"));
  EXPECT_EQ(count, 1);  // Incremented once.
}

TEST(AssignOrThrow, CanAssignToStructuredBindings) {
  const absl::StatusOr<std::pair<int, int>> x = std::make_pair(1, 2);
  TT_ASSIGN_OR_THROW((auto [first, second]), x);
  EXPECT_EQ(first, 1);
  EXPECT_EQ(second, 2);
}

TEST(AssignOrThrow, EvaluatesExpressionOnceOnOk) {
  const absl::StatusOr<int> x = 42;
  int count = 0;
  TT_ASSIGN_OR_THROW(const int y, [&] {
    ++count;
    return x;
  }());
  EXPECT_EQ(y, 42);
  EXPECT_EQ(count, 1);  // Incremented once.
}

void AssignOrThrowExpression(int& count) {
  const absl::StatusOr<int> x = TT_ERROR(error::kInternal) << "my error";
  TT_ASSIGN_OR_THROW((const int y), [&] {
    ++count;
    return x;
  }());
  static_cast<void>(y);
}

TEST(AssignOrThrow, EvaluatesExpressionOnceOnError) {
  int count = 0;
  const auto test = [&] { AssignOrThrowExpression(count); };
  EXPECT_THAT(test, ThrowsTtError("my error"));
  EXPECT_EQ(count, 1);  // Incremented once.
}

// Tests for TT_ASSIGN_OR_CRASH.

TEST(AssignOrCrash, AssignsToExistingVariableOnOk) {
  absl::StatusOr<int> x = 1;
  int y = 0;
  TT_ASSIGN_OR_CRASH(y, x);
  EXPECT_EQ(y, 1);
}

TEST(AssignOrCrash, AssignsToNewVariableOnOk) {
  absl::StatusOr<int> x = 1;
  TT_ASSIGN_OR_CRASH(int y, x);
  EXPECT_EQ(y, 1);
}

TEST(AssignOrCrash, AssignsFromConstToExistingVariableOnOk) {
  const absl::StatusOr<int> x = 1;
  int y = 0;
  TT_ASSIGN_OR_CRASH(y, x);
  EXPECT_EQ(y, 1);
}

TEST(AssignOrCrash, AssignsFromConstToNewVariableOnOk) {
  const absl::StatusOr<int> x = 1;
  TT_ASSIGN_OR_CRASH(int y, x);
  EXPECT_EQ(y, 1);
}

TEST(AssignOrCrash, AssignsToNewConstVariableOnOk) {
  const absl::StatusOr<int> x = 1;
  TT_ASSIGN_OR_CRASH(const int y, x);
  EXPECT_EQ(y, 1);
}

TEST(AssignOrCrash, AssignsToExistingMoveOnlyVariableOnOk) {
  absl::StatusOr<std::unique_ptr<int>> x = std::make_unique<int>(1);
  std::unique_ptr<int> y;
  TT_ASSIGN_OR_CRASH(y, std::move(x));
  ASSERT_NE(y, nullptr);
  EXPECT_EQ(*y, 1);
}

TEST(AssignOrCrash, AssignsToNewMoveOnlyVariableOnOk) {
  absl::StatusOr<std::unique_ptr<int>> x = std::make_unique<int>(1);
  TT_ASSIGN_OR_CRASH(std::unique_ptr<int> y, std::move(x));
  ASSERT_NE(y, nullptr);
  EXPECT_EQ(*y, 1);
}

TEST(AssignOrCrashDeathTest, CrashesOnError) {
  const auto test = [] {
    absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_CRASH(int y, x);
    static_cast<void>(y);
  };
  EXPECT_DEATH(test(), "my error");
}

TEST(AssignOrCrash, AcceptsParenthesizedLhs) {
  const std::map<int, int> map = {{1, 2}, {3, 4}};
  const absl::StatusOr<std::map<int, int>> x = map;
  TT_ASSIGN_OR_CRASH((const std::map<int, int> y), x);
  EXPECT_THAT(y, ElementsAre(Pair(1, 2), Pair(3, 4)));
}

TEST(AssignOrCrashDeathTest, AcceptsErrorExpression) {
  const auto test = [] {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_CRASH(int y, x, _);
    static_cast<void>(y);
  };
  EXPECT_DEATH(test(), "my error");
}

TEST(AssignOrCrashDeathTest, ErrorExpressionDoesNotHaveToReference_) {
  const auto test = [] {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_CRASH(int y, x, TT_ERROR(error::kInternal) << "your error");
    static_cast<void>(y);
  };
  EXPECT_DEATH(test(), "your error");
}

TEST(AssignOrCrashDeathTest, AcceptsErrorExpressionWithAppend) {
  const auto test = [] {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_CRASH(int y, x, _ << " has more info: " << 42);
    static_cast<void>(y);
  };
  EXPECT_DEATH(test(), "my error has more info: 42");
}

TEST(AssignOrCrashDeathTest, AcceptsErrorExpressionWithPrepend) {
  const auto test = [] {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_CRASH(int y, x,
                       _.SetPrepend() << "Failed " << 42 << " times with: ");
    static_cast<void>(y);
  };
  EXPECT_DEATH(test(), "Failed 42 times with: my error");
}

TEST(AssignOrCrashDeathTest, AcceptsErrorExpressionWithOverride) {
  const auto test = [] {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    TT_ASSIGN_OR_CRASH(int y, x,
                       _.SetOverride() << "Failed " << 42 << " times");
    static_cast<void>(y);
  };
  EXPECT_DEATH(test(), "Failed 42 times");
}

TEST(AssignOrCrash, SkipsEvaluatingErrorExpressionOnOk) {
  int count = 0;
  const auto test = [&] {
    TT_ASSIGN_OR_CRASH(int y, absl::StatusOr<int>(1),
                       _ << " - with count: " << ++count);
    static_cast<void>(y);
  };
  test();
  EXPECT_EQ(count, 0);
}

TEST(AssignOrCrashDeathTest, EvaluatesErrorExpressionOnceOnError) {
  int count = 0;
  const auto test = [&] {
    TT_ASSIGN_OR_CRASH(
        int y, absl::StatusOr<int>(absl::Status(error::kInternal, "my error")),
        _ << " with count: " << ++count);
    static_cast<void>(y);
  };
  EXPECT_DEATH(test(), "my error with count: 1");
}

TEST(AssignOrCrash, CanAssignToStructuredBindings) {
  const absl::StatusOr<std::pair<int, int>> x = std::make_pair(1, 2);
  TT_ASSIGN_OR_CRASH((auto [first, second]), x);
  EXPECT_EQ(first, 1);
  EXPECT_EQ(second, 2);
}

TEST(AssignOrCrash, EvaluatesExpressionOnceOnOk) {
  const absl::StatusOr<int> x = 42;
  int count = 0;
  TT_ASSIGN_OR_CRASH(const int y, [&] {
    ++count;
    return x;
  }());
  EXPECT_EQ(y, 42);
  EXPECT_EQ(count, 1);  // Incremented once.
}

TEST(AssignOrCrashDeathTest, EvaluatesExpressionOnceOnError) {
  int count = 0;
  const auto test = [&] {
    const absl::StatusOr<int> x = TT_ERROR(error::kInternal) << "my error";
    TT_ASSIGN_OR_CRASH((const int y), [&] {
      ++count;
      return x;
    }());
    static_cast<void>(y);
  };
  EXPECT_DEATH(test(), "my error");
}

// Tests for TT_RETURN_IF_ERROR.

TEST(ReturnIfError, ProceedsOnOkStatus) {
  bool early_return = true;
  const auto test = [&]() -> absl::Status {
    // This should NOT return.
    TT_RETURN_IF_ERROR(absl::OkStatus());
    early_return = false;
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
  EXPECT_FALSE(early_return);
}

TEST(ReturnIfError, ProceedsOnOkStatusOr) {
  bool early_return = true;
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = 1;
    // This should NOT return.
    TT_RETURN_IF_ERROR(x);
    early_return = false;
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
  EXPECT_FALSE(early_return);
}

TEST(ReturnIfError, ReturnsOnErrorStatus) {
  const auto test = [&]() -> absl::Status {
    // This should return.
    TT_RETURN_IF_ERROR(absl::Status(error::kInternal, "my error"));
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error");
}

TEST(ReturnIfError, ReturnsOnErrorStatusOr) {
  const auto test = [&]() -> absl::Status {
    const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
    // This should return.
    TT_RETURN_IF_ERROR(x);
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error");
}

TEST(ReturnIfError, BehavesLikeSingleStatement) {
  const auto test = [&]() -> absl::Status {
    if (true)
      // If TT_RETURN_IF_ERROR is expanded to multiple C++ statements, the
      // following will fail to compile as the `else` will have no matching
      // `if`:
      TT_RETURN_IF_ERROR(absl::Status(error::kInternal, "my error"));
    else  // Do nothing.
      ;   // NOLINT - intended for testing macro syntax.
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error");
}

TEST(ReturnIfError, CanAppendMoreInfo) {
  const auto test = [&]() -> absl::Status {
    TT_RETURN_IF_ERROR(absl::Status(error::kInternal, "my error"))
        << " has more info: " << 42;
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error has more info: 42");
}

TEST(ReturnIfError, CanPrependMoreInfo) {
  const auto test = [&]() -> absl::Status {
    TT_RETURN_IF_ERROR(absl::Status(error::kInternal, "my error")).SetPrepend()
        << "Failed " << 42 << " times with: ";
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "Failed 42 times with: my error");
}

TEST(ReturnIfError, CanOverrideMessage) {
  const auto test = [&]() -> absl::Status {
    TT_RETURN_IF_ERROR(absl::Status(error::kInternal, "my error")).SetOverride()
        << "Failed " << 42 << " times";
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "Failed 42 times");
}

TEST(ReturnIfError, EvaluatesStatusOnceOnOk) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    // This should NOT return.
    TT_RETURN_IF_ERROR([&] {
      ++count;
      return absl::OkStatus();
    }()) << "error";
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
  EXPECT_EQ(count, 1);  // Incremented once.
}

TEST(ReturnIfError, EvaluatesStatusOnceOnError) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    // This should return.
    TT_RETURN_IF_ERROR([&] {
      ++count;
      return absl::Status(error::kInternal, "my error");
    }()) << ": unexpected";
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error: unexpected");
  EXPECT_EQ(count, 1);  // Incremented once.
}

TEST(ReturnIfError, SkipsEvaluatingMessageOnOk) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    // This should NOT return.
    TT_RETURN_IF_ERROR(absl::OkStatus()) << ": unexpected " << ++count;
    return absl::OkStatus();
  };
  EXPECT_EQ(test(), absl::OkStatus());
  EXPECT_EQ(count, 0);  // Not incremented.
}

TEST(ReturnIfError, EvaluatesMessageOnceOnError) {
  int count = 0;
  const auto test = [&]() -> absl::Status {
    // This should return.
    TT_RETURN_IF_ERROR(absl::Status(error::kInternal, "my error"))
        << ": unexpected " << ++count;
    return absl::OkStatus();
  };
  const absl::Status error = test();
  EXPECT_EQ(error.code(), error::kInternal);
  EXPECT_EQ(error.message(), "my error: unexpected 1");
  EXPECT_EQ(count, 1);  // Incremented once.
}

TEST(ErrorDeathTest, GetEnableDebugChecksEnabledByDefaultInDebugMode) {
  EXPECT_EXIT(
      {
        SetEagerMode(EagerMode::kDeferNeverAndLaunchBlocking);
        exit(GetEnableDebugChecks());
      },
      testing::ExitedWithCode(1), "");
}

TEST(GetEnableDebugChecks, IsDisabledInDefaultEagerMode) {
  SetEagerMode(EagerMode::kDeferNever);
  EXPECT_FALSE(GetEnableDebugChecks());
}

TEST(GetEnableDebugChecksDeathTest, CanBeEnabledByEnvVar) {
  EXPECT_EXIT(
      {
        SafeSetEnv<kTorchTpuEnableDebugChecksEnvVar>("1");
        exit(GetEnableDebugChecks());
      },
      testing::ExitedWithCode(1), "");
}

TEST(GetEnableDebugChecksDeathTest, CanBeDisabledByEnvVar) {
  EXPECT_EXIT(
      {
        SafeSetEnv<kTorchTpuEnableDebugChecksEnvVar>("0");
        exit(GetEnableDebugChecks());
      },
      testing::ExitedWithCode(0), "");
}

TEST(GetEnableDebugChecksDeathTest, CanBeEnabledByEnvVarInDebugMode) {
  EXPECT_EXIT(
      {
        SetEagerMode(EagerMode::kDeferNeverAndLaunchBlocking);
        SafeSetEnv<kTorchTpuEnableDebugChecksEnvVar>("1");
        exit(GetEnableDebugChecks());
      },
      testing::ExitedWithCode(1), "");
}

TEST(GetEnableDebugChecksDeathTest, CanBeDisabledByEnvVarInDebugMode) {
  EXPECT_EXIT(
      {
        SetEagerMode(EagerMode::kDeferNeverAndLaunchBlocking);
        SafeSetEnv<kTorchTpuEnableDebugChecksEnvVar>("0");
        exit(GetEnableDebugChecks());
      },
      testing::ExitedWithCode(0), "");
}

TEST(GetEnableDebugChecks, DependsOnCurrentEagerMode) {
  SetEagerMode(EagerMode::kDeferNever);
  EXPECT_FALSE(GetEnableDebugChecks());
  SetEagerMode(EagerMode::kDeferNeverAndLaunchBlocking);
  EXPECT_TRUE(GetEnableDebugChecks());
}

// Tests for TT_THROW_IF_ERROR.

TEST(ThrowIfError, ProceedsOnOkStatus) {
  // This should NOT throw.
  TT_THROW_IF_ERROR(absl::OkStatus());
}

TEST(ThrowIfError, ProceedsOnOkStatusOr) {
  // This should NOT throw.
  TT_THROW_IF_ERROR(absl::StatusOr<int>(1));
}

void ThrowIfStatus() {
  TT_THROW_IF_ERROR(absl::Status(error::kInternal, "my error"));
}

TEST(ThrowIfError, ThrowsExceptionOnErrorStatus) {
  EXPECT_THAT(ThrowIfStatus, ThrowsTtError("my error"));
}

int ThrowIfStatusInNonVoidFunction() {
  TT_THROW_IF_ERROR(absl::Status(error::kInternal, "my error"));
  return 0;
}

TEST(ThrowIfError, ThrowsExceptionOnErrorStatusInNonVoidFunction) {
  EXPECT_THAT(ThrowIfStatusInNonVoidFunction, ThrowsTtError("my error"));
}

void ThrowIfStatusOr() {
  const absl::StatusOr<int> x = absl::Status(error::kInternal, "my error");
  // This should throw.
  TT_THROW_IF_ERROR(x);
}

TEST(ThrowIfError, ThrowsExceptionOnErrorStatusOr) {
  EXPECT_THAT(ThrowIfStatusOr, ThrowsTtError("my error"));
}

void ThrowIfStatusLvalueAppend() {
  absl::Status status = absl::Status(error::kInternal, "my error");
  TT_THROW_IF_ERROR(status) << " has more info: " << 42;
}

TEST(ThrowIfError, CanAppendMoreInfoLvalue) {
  EXPECT_THAT(ThrowIfStatusLvalueAppend,
              ThrowsTtError("my error has more info: 42"));
}

void ThrowIfStatusRvalueAppend() {
  TT_THROW_IF_ERROR(absl::Status(error::kInternal, "my error"))
      << " has more info: " << 42;
}

TEST(ThrowIfError, CanAppendMoreInfo) {
  EXPECT_THAT(ThrowIfStatusRvalueAppend,
              ThrowsTtError("my error has more info: 42"));
}

void ThrowIfStatusPrepend() {
  TT_THROW_IF_ERROR(absl::Status(error::kInternal, "my error")).SetPrepend()
      << "Failed " << 42 << " times with: ";
}

TEST(ThrowIfError, CanPrependMoreInfo) {
  EXPECT_THAT(ThrowIfStatusPrepend,
              ThrowsTtError("Failed 42 times with: my error"));
}

void ThrowIfStatusOverride() {
  TT_THROW_IF_ERROR(absl::Status(error::kInternal, "my error")).SetOverride()
      << "Failed " << 42 << " times";
}

TEST(ThrowIfError, CanOverrideMessage) {
  EXPECT_THAT(ThrowIfStatusOverride, ThrowsTtError("Failed 42 times"));
}

void ThrowIfErrorBehavesLikeSingleStatement() {
  if (true)
    // If TT_THROW_IF_ERROR is expanded to multiple C++ statements, the
    // following will fail to compile as the `else` will have no matching
    // `if`:
    TT_THROW_IF_ERROR(absl::Status(error::kInternal, "my error"));
  else  // Do nothing.
    ;   // NOLINT - intended for testing macro syntax.
}

TEST(ThrowIfError, BehavesLikeSingleStatement) {
  EXPECT_THAT(ThrowIfErrorBehavesLikeSingleStatement,
              ThrowsTtError("my error"));
}

void ThrowIfErrorEvaluatesStatusOnceOnOk(int& count) {
  // This should NOT throw.
  TT_THROW_IF_ERROR([&] {
    ++count;
    return absl::OkStatus();
  }()) << "error";
}

TEST(ThrowIfError, EvaluatesStatusOnceOnOk) {
  int count = 0;
  ThrowIfErrorEvaluatesStatusOnceOnOk(count);
  EXPECT_EQ(count, 1);  // Incremented once.
}

void ThrowIfErrorEvaluatesStatusOnceOnError(int& count) {
  // This should throw.
  TT_THROW_IF_ERROR([&] {
    ++count;
    return absl::Status(error::kInternal, "my error");
  }()) << ": unexpected";
}

TEST(ThrowIfError, EvaluatesStatusOnceOnError) {
  int count = 0;
  const auto test = [&]() { ThrowIfErrorEvaluatesStatusOnceOnError(count); };
  EXPECT_THAT(test, ThrowsTtError("my error: unexpected"));
  EXPECT_EQ(count, 1);  // Incremented once.
}

void ThrowIfErrorSkipsEvaluatingMessageOnOk(int& count) {
  // This should NOT throw.
  TT_THROW_IF_ERROR(absl::OkStatus()) << ": unexpected " << ++count;
}

TEST(ThrowIfError, SkipsEvaluatingMessageOnOk) {
  int count = 0;
  ThrowIfErrorSkipsEvaluatingMessageOnOk(count);
  EXPECT_EQ(count, 0);  // Not incremented.
}

void ThrowIfErrorMessageEvaluatesOnceOnError(int& count) {
  // This should throw.
  TT_THROW_IF_ERROR(absl::Status(error::kInternal, "my error"))
      << ": unexpected " << ++count;
}

TEST(ThrowIfError, EvaluatesMessageOnceOnError) {
  int count = 0;
  const auto test = [&]() { ThrowIfErrorMessageEvaluatesOnceOnError(count); };
  EXPECT_THAT(test, ThrowsTtError("my error: unexpected 1"));
  EXPECT_EQ(count, 1);  // Incremented once.
}

// Tests for TT_CHECK_THROW.

TEST(CheckThrow, ProceedsOnTrue) {
  // This should NOT throw.
  try {
    TT_CHECK_THROW(true, error::kInternal) << "my error";
  } catch (...) {
    FAIL() << "TT_CHECK_THROW(true, ...) should not raise an exception.";
  }
}

void CheckThrowFalse() {
  TT_CHECK_THROW(false, error::kInternal) << "my error";
}

TEST(CheckThrow, ThrowsExceptionOnFalse) {
  EXPECT_THAT(CheckThrowFalse, ThrowsTtError("my error"));
}

TEST(CheckThrow, EvaluatesConditionOnceButNotErrorCodeOrMessageOnTrue) {
  int cond_count = 0, code_count = 0, message_count = 0;
  // This should NOT throw.
  TT_CHECK_THROW(++cond_count, (++code_count, error::kInternal))
      << (++message_count, "my error");
  EXPECT_EQ(cond_count, 1);     // Incremented once.
  EXPECT_EQ(code_count, 0);     // Not incremented.
  EXPECT_EQ(message_count, 0);  // Not incremented.
}

void CheckThrowEvaluateCondition(int& cond_count, int& code_count,
                                 int& message_count) {
  TT_CHECK_THROW(++cond_count < 0, (++code_count, error::kInternal))
      << (++message_count, "my error");
}

TEST(CheckThrow, EvaluatesConditionErrorCodeMessageOnceOnFalse) {
  int cond_count = 0, code_count = 0, message_count = 0;
  const auto test = [&]() {
    CheckThrowEvaluateCondition(cond_count, code_count, message_count);
  };
  EXPECT_THAT(test, ThrowsTtError("my error"));
  EXPECT_EQ(cond_count, 1);     // Incremented once.
  EXPECT_EQ(code_count, 1);     // Incremented once.
  EXPECT_EQ(message_count, 1);  // Incremented once.
}

// Tests for SafeWrapDim.
TEST(SafeWrapDim, ReturnsErrorOnInvalidNegativeDim) {
  const auto result = SafeWrapDim(/*dim=*/-2, /*dim_bound=*/1);
  EXPECT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), error::kPythonIndexError);
  EXPECT_EQ(result.status().message(),
            "expected dimension to be in range [-1, 0], got -2");
}

TEST(SafeWrapDim, ReturnsErrorOnInvalidPositiveDim) {
  const auto result = SafeWrapDim(/*dim=*/1, /*dim_bound=*/1);
  EXPECT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), error::kPythonIndexError);
  EXPECT_EQ(result.status().message(),
            "expected dimension to be in range [-1, 0], got 1");
}

TEST(SafeWrapDim, ReturnsErrorOnNegativeDimBound) {
  // Negative dim_bound is not supported by SafeWrapDim.
  const auto result = SafeWrapDim(/*dim=*/0, /*dim_bound=*/-1);
  EXPECT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), error::kPythonIndexError);
  EXPECT_EQ(result.status().message(),
            "expected the dimension upper bound to be >= 0, got -1");
}

TEST(SafeWrapDim, ReturnsErrorOnInvalidDimForZeroDimBound) {
  const auto result = SafeWrapDim(/*dim=*/1, /*dim_bound=*/0);
  EXPECT_FALSE(result.ok());
  EXPECT_EQ(result.status().code(), error::kPythonIndexError);
  EXPECT_EQ(result.status().message(),
            "expected dimension to be either 0 or -1 for a shape with 0 "
            "dimensions, got 1");
}

TEST(SafeWrapDim, WrapsValidNegativeDim) {
  TT_ASSERT_OK_AND_ASSIGN(const auto result,
                          SafeWrapDim(/*dim=*/-1, /*dim_bound=*/3));
  EXPECT_EQ(result, 2);
}

TEST(SafeWrapDim, ReturnsValidPositiveDim) {
  TT_ASSERT_OK_AND_ASSIGN(const auto result,
                          SafeWrapDim(/*dim=*/1, /*dim_bound=*/3));
  EXPECT_EQ(result, 1);
}

TEST(SafeWrapDim, ReturnsZeroOnValidDimForZeroDimBound) {
  // For 0-dimensional tensors, only dims 0 and -1 are valid.
  TT_ASSERT_OK_AND_ASSIGN(const auto result0,
                          SafeWrapDim(/*dim=*/0, /*dim_bound=*/0));
  EXPECT_EQ(result0, 0);

  TT_ASSERT_OK_AND_ASSIGN(const auto result1,
                          SafeWrapDim(/*dim=*/-1, /*dim_bound=*/0));
  EXPECT_EQ(result1, 0);
}

// Tests for AdaptVfioDeviceCollisionError.

TEST(VfioDeviceCollisionTest, AdaptDetectsBothCollisionPatterns) {
  // "iommu group" substring.
  {
    const absl::Status s(
        error::kInternal,
        "Couldn't open iommu group /dev/vfio/0: Device or resource busy "
        "(os error 16)");
    const absl::Status adapted = AdaptVfioDeviceCollisionError(s);
    EXPECT_EQ(adapted.code(), error::kInternal);
    EXPECT_THAT(
        std::string(adapted.message()),
        AllOf(HasSubstr("/dev/vfio/0"), HasSubstr("TPU_VISIBLE_DEVICES")));
  }
  // "vfio container" substring.
  {
    const absl::Status s(
        error::kInternal,
        "Couldn't open vfio container /dev/vfio/vfio: Device or resource busy");
    const absl::Status adapted = AdaptVfioDeviceCollisionError(s);
    EXPECT_EQ(adapted.code(), error::kInternal);
    EXPECT_THAT(std::string(adapted.message()),
                HasSubstr("TPU_VISIBLE_DEVICES"));
  }
}

TEST(VfioDeviceCollisionTest, AdaptPreservesStatusCode) {
  const absl::Status s(
      error::kFailedPrecondition,
      "Couldn't open iommu group /dev/vfio/0: Device or resource busy");
  const absl::Status adapted = AdaptVfioDeviceCollisionError(s);
  EXPECT_EQ(adapted.code(), error::kFailedPrecondition);
  EXPECT_THAT(std::string(adapted.message()), HasSubstr("TPU_VISIBLE_DEVICES"));
}

TEST(VfioDeviceCollisionTest, AdaptPassesThroughNonCollisionAndOk) {
  EXPECT_TRUE(AdaptVfioDeviceCollisionError(absl::OkStatus()).ok());
  {
    const absl::Status s(error::kInternal, "some other failure");
    EXPECT_EQ(AdaptVfioDeviceCollisionError(s), s);
  }
  {
    const absl::Status s(error::kPermissionDenied,
                         "open(/some/other/file): Permission denied");
    EXPECT_EQ(AdaptVfioDeviceCollisionError(s), s);
  }
  // Non-collision errors mentioning a device node must not be adapted.
  {
    const absl::Status s(error::kInternal,
                         "failed to frob /dev/vfio/0 for reasons");
    EXPECT_EQ(AdaptVfioDeviceCollisionError(s), s);
  }
}

// Scoped temporary directory mimicking a /proc tree for testing.
class ScopedFakeProcDir {
 public:
  ScopedFakeProcDir() {
    std::string tmpl = absl::StrCat(testing::TempDir(), "/fake_proc_XXXXXX");
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const char* dir = mkdtemp(buf.data());
    ABSL_CHECK_NE(dir, nullptr);
    root_ = dir;
  }

  ~ScopedFakeProcDir() { RemoveTree(root_); }

  ScopedFakeProcDir(const ScopedFakeProcDir&) = delete;
  ScopedFakeProcDir& operator=(const ScopedFakeProcDir&) = delete;

  const std::string& root() const { return root_; }

  // Adds a process entry holding `device_path` open with `cmdline_argv`.
  void AddHolder(int pid, std::string_view device_path,
                 absl::Span<const std::string> cmdline_argv) {
    const std::string pid_dir = absl::StrCat(root_, "/", pid);
    const std::string fd_dir = absl::StrCat(pid_dir, "/fd");
    ABSL_CHECK_EQ(mkdir(pid_dir.c_str(), 0700), 0);
    ABSL_CHECK_EQ(mkdir(fd_dir.c_str(), 0700), 0);
    ABSL_CHECK_EQ(symlink(std::string(device_path).c_str(),
                          absl::StrCat(fd_dir, "/3").c_str()),
                  0);
    std::string cmdline;
    for (const std::string& arg : cmdline_argv) {
      cmdline.append(arg);
      cmdline.push_back('\0');  // Kernel terminates each argv entry with NUL.
    }
    std::ofstream(absl::StrCat(pid_dir, "/cmdline"), std::ios::binary)
        .write(cmdline.data(), cmdline.size());
  }

 private:
  static int RemoveEntry(const char* path, const struct stat* /*sb*/,
                         int /*typeflag*/, struct FTW* /*ftwbuf*/) {
    return remove(path);
  }

  static void RemoveTree(const std::string& root) {
    // FTW_DEPTH visits children first; FTW_PHYS avoids following symlinks.
    nftw(root.c_str(), &RemoveEntry, /*nopenfd=*/16, FTW_DEPTH | FTW_PHYS);
  }

  std::string root_;
};

TEST(VfioDeviceCollisionTest, AdaptReportsHolderCmdline) {
  ScopedFakeProcDir proc;
  proc.AddHolder(12345, "/dev/vfio/0", {"python", "serve.py"});
  const absl::Status s(
      error::kInternal,
      "Couldn't open iommu group /dev/vfio/0: Device or resource busy");
  const absl::Status adapted =
      internal::AdaptVfioDeviceCollisionError(s, proc.root());
  EXPECT_THAT(std::string(adapted.message()),
              AllOf(HasSubstr("PID 12345"), HasSubstr("python serve.py")));
}

TEST(VfioDeviceCollisionTest, AdaptIgnoresNonHolders) {
  ScopedFakeProcDir proc;
  proc.AddHolder(12345, "/dev/vfio/9", {"other"});
  const absl::Status s(
      error::kInternal,
      "Couldn't open iommu group /dev/vfio/0: Device or resource busy");
  const absl::Status adapted =
      internal::AdaptVfioDeviceCollisionError(s, proc.root());
  EXPECT_THAT(std::string(adapted.message()),
              AllOf(Not(HasSubstr("PID ")), Not(HasSubstr("Colliding"))));
}

TEST(VfioDeviceCollisionTest, AdaptReportsHoldersEndToEnd) {
  ScopedFakeProcDir proc;
  proc.AddHolder(45912, "/dev/vfio/0", {"python", "serve.py"});
  const absl::Status s(
      error::kFailedPrecondition,
      "Couldn't open iommu group /dev/vfio/0: Device or resource busy");
  const absl::Status adapted =
      internal::AdaptVfioDeviceCollisionError(s, proc.root());
  EXPECT_EQ(adapted.code(), error::kFailedPrecondition);
  EXPECT_THAT(
      std::string(adapted.message()),
      AllOf(HasSubstr("/dev/vfio/0"), HasSubstr("PID 45912"),
            HasSubstr("python serve.py"), HasSubstr("TPU_VISIBLE_DEVICES")));
}

TEST(VfioDeviceCollisionTest, AdaptOmitsPidWhenNoHolder) {
  ScopedFakeProcDir proc;
  const absl::Status s(
      error::kInternal,
      "Couldn't open iommu group /dev/vfio/0: Device or resource busy");
  const absl::Status adapted =
      internal::AdaptVfioDeviceCollisionError(s, proc.root());
  EXPECT_THAT(std::string(adapted.message()),
              AllOf(HasSubstr("/dev/vfio/0"), Not(HasSubstr("PID ")),
                    Not(HasSubstr("Colliding"))));
}

TEST(VfioDeviceCollisionTest, AdaptOmitsDevicePathWhenUnparseable) {
  // Collision message without a device path is still adapted.
  const absl::Status s(error::kInternal,
                       "Couldn't open iommu group: Device or resource busy");
  const absl::Status adapted = AdaptVfioDeviceCollisionError(s);
  EXPECT_THAT(std::string(adapted.message()),
              AllOf(HasSubstr("Failed to acquire"),
                    HasSubstr("TPU_VISIBLE_DEVICES"), Not(HasSubstr("/dev/"))));
}

TEST(ShouldCheckErrorFormat, ReturnsTrue) {
  // The check is always enabled in the internal build, and the test target
  // enables it in other builds via TORCH_TPU_INTERNAL_CHECK_ERROR_FORMAT=1.
  EXPECT_TRUE(ShouldCheckErrorFormat());
}

// Fixture for the error message format checks. Skips the tests if the checks
// are disabled (e.g. in the OSS build without
// TORCH_TPU_INTERNAL_CHECK_ERROR_FORMAT=1). The tests are still compiled so
// that they are kept compilable.
class ErrorMessageGuidelinesTest : public testing::Test {
 protected:
  void SetUp() override {
    if (!ShouldCheckErrorFormat()) {
      GTEST_SKIP() << "Error format checks are disabled in this build.";
    }
  }
};
using ErrorMessageGuidelinesDeathTest = ErrorMessageGuidelinesTest;
using ErrorMessageGuidelinesPassTest = ErrorMessageGuidelinesTest;

// Throws a c10::Error with `message` as its error message.
//
// It does so by using the error macros that are supposed to be used by operator
// implementations inside TorchTPU:
//
// TT_KERNEL(..., {
//   TT_THROW_IF_ERROR(TT_ERROR(...)) << message;
// });
void ThrowWithMessage(const std::string_view message) {
  TT_KERNEL(OpName::kAdd, _, (IgnoreInCacheKey(message, "test")),
            { TT_THROW_IF_ERROR(TT_ERROR(error::kInternal) << message); });
}

TEST_F(ErrorMessageGuidelinesDeathTest, LeadingWhitespace) {
  EXPECT_DEATH(ThrowWithMessage("  dimension size negative"),
               HasSubstr("start with whitespace"));
  // After context prefix.
  EXPECT_DEATH(
      ThrowWithMessage("failed to materialize:  dimension size negative"),
      HasSubstr("must not start with whitespace"));
}

TEST_F(ErrorMessageGuidelinesDeathTest, TrailingWhitespace) {
  EXPECT_DEATH(ThrowWithMessage("dimension size negative  "),
               HasSubstr("end with whitespace"));
}

TEST_F(ErrorMessageGuidelinesDeathTest, MessageContainsOnlyWhitespace) {
  EXPECT_DEATH(ThrowWithMessage("   "),
               HasSubstr("must not be whitespace only"));
}

TEST_F(ErrorMessageGuidelinesDeathTest, StartsWithUppercaseLetter) {
  EXPECT_DEATH(ThrowWithMessage("Dimension size negative"),
               HasSubstr("start with a lowercase character"));
  // After context prefix.
  EXPECT_DEATH(
      ThrowWithMessage("failed to materialize: Dimension size negative"),
      HasSubstr("start with a lowercase character"));
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       StartsWithUppercaseLetterDoesNotSuggestReplacement) {
  // Lowercasing the first word may produce a wrong suggestion (e.g. for
  // acronyms), so the check must not suggest a replacement: the message ends
  // right after the sentence.
  EXPECT_DEATH(
      ThrowWithMessage("CPU tensors are not supported"),
      HasSubstr("The error message must start with a lowercase character.\n"));
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       StartsWithAllowedUppercaseWordAsPrefixOfLongerWord) {
  // Allowed uppercase words must only match at a word boundary.
  EXPECT_DEATH(ThrowWithMessage("XLAB is not supported"),
               HasSubstr("start with a lowercase character"));
  EXPECT_DEATH(ThrowWithMessage("PjRtClient must be initialized"),
               HasSubstr("start with a lowercase character"));
  EXPECT_DEATH(ThrowWithMessage("TorchTPUs are not supported"),
               HasSubstr("start with a lowercase character"));
  EXPECT_DEATH(ThrowWithMessage("XLA_FLAGS is not set"),
               HasSubstr("start with a lowercase character"));
  EXPECT_DEATH(ThrowWithMessage("PyTorchTensor is not supported"),
               HasSubstr("start with a lowercase character"));
  EXPECT_DEATH(ThrowWithMessage("JAXB is not supported"),
               HasSubstr("start with a lowercase character"));
  // After context prefix.
  EXPECT_DEATH(ThrowWithMessage("failed to compile: XLAB is not supported"),
               HasSubstr("start with a lowercase character"));
}

TEST_F(ErrorMessageGuidelinesDeathTest, StartsWithOpName) {
  EXPECT_DEATH(ThrowWithMessage("select() cannot be applied to a 0-dim tensor"),
               HasSubstr("not start with an op name"));
  EXPECT_DEATH(
      ThrowWithMessage("select(): cannot be applied to a 0-dim tensor"),
      HasSubstr("not start with an op name"));
  EXPECT_DEATH(
      ThrowWithMessage("select( ): cannot be applied to a 0-dim tensor"),
      HasSubstr("not start with an op name"));
  EXPECT_DEATH(
      ThrowWithMessage("torch.select() cannot be applied to a 0-dim tensor"),
      HasSubstr("not start with an op name"));
  EXPECT_DEATH(
      ThrowWithMessage(
          "torch.ops.aten.select() cannot be applied to a 0-dim tensor"),
      HasSubstr("not start with an op name"));
  EXPECT_DEATH(
      ThrowWithMessage("at::select() cannot be applied to a 0-dim tensor"),
      HasSubstr("not start with an op name"));
  // After context prefix.
  EXPECT_DEATH(
      ThrowWithMessage(
          "failed to materialize: select() cannot be applied to a scalar "
          "tensor"),
      HasSubstr("not start with an op name"));
}

TEST_F(ErrorMessageGuidelinesDeathTest, NoSpaceSurroundingErrorSentinel) {
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    // Extra space before.
    EXPECT_DEATH(
        ThrowWithMessage(absl::StrCat("context ", sentinel.Marker(), "error")),
        HasSubstr(absl::StrCat("spaces before the error sentinel for ",
                               sentinel.GetSourceAndQuotedMarker())));
    // Extra space after.
    EXPECT_DEATH(
        ThrowWithMessage(absl::StrCat("context", sentinel.Marker(), " error")),
        HasSubstr(absl::StrCat("spaces after the error sentinel for ",
                               sentinel.GetSourceAndQuotedMarker())));
    // Trailing spaces-only after the sentinel reports exact count instead of
    // npos.
    EXPECT_DEATH(
        ThrowWithMessage(absl::StrCat("context", sentinel.Marker(), "  ")),
        HasSubstr(
            absl::StrCat("Expected no spaces after the error sentinel for ",
                         sentinel.GetSourceAndQuotedMarker(),
                         " (it already ends with one), got 2.")));
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest, EmptyContextBeforeErrorSentinel) {
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_DEATH(ThrowWithMessage(absl::StrCat("", sentinel.Marker(), "error")),
                 HasSubstr(absl::StrCat("TorchTPU context must not be empty ",
                                        "when using the error sentinel for ",
                                        sentinel.GetSourceAndQuotedMarker())));
    EXPECT_DEATH(
        ThrowWithMessage(absl::StrCat("  ", sentinel.Marker(), "error")),
        HasSubstr(absl::StrCat("TorchTPU context must not be empty ",
                               "when using the error sentinel for ",
                               sentinel.GetSourceAndQuotedMarker())));
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest, EmptyExternalErrorAfterSentinel) {
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_DEATH(
        ThrowWithMessage(absl::StrCat("context", sentinel.Marker())),
        AllOf(HasSubstr(absl::StrCat("The error message after the error "
                                     "sentinel for ",
                                     sentinel.GetSourceAndQuotedMarker())),
              HasSubstr("must not be empty")));
    EXPECT_DEATH(
        ThrowWithMessage(absl::StrCat("context", sentinel.Marker(), "\n")),
        AllOf(HasSubstr(absl::StrCat("The error message after the error "
                                     "sentinel for ",
                                     sentinel.GetSourceAndQuotedMarker())),
              HasSubstr("must not be empty")));
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       ViolationBeforeEarliestOfMultipleSentinels) {
  for (const internal::ErrorSentinel& first : internal::ErrorSentinel::kAll) {
    for (const internal::ErrorSentinel& second :
         internal::ErrorSentinel::kAll) {
      EXPECT_DEATH(ThrowWithMessage(
                       absl::StrCat("Invalid context", first.Marker(), "error",
                                    second.Marker(), "nested error")),
                   HasSubstr(absl::StrCat("After removing the error from ",
                                          first.Source(), ":")));
    }
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest, ContainsStableHloTypeName) {
  EXPECT_DEATH(ThrowWithMessage("unsupported type f32"),
               HasSubstr("StableHLO type names"));
  // On context prefix.
  EXPECT_DEATH(ThrowWithMessage("failed to copy f32[5] tensor: expected input "
                                "tensor of shape [1, 5], got [5]"),
               HasSubstr("StableHLO type names"));
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       StableHloTypeNameIsNotMatchedInsideLongerTypeName) {
  // "f16" is a substring of "bf16", and "f32" is a substring of "complexf32".
  // Only the whole type name should be reported, regardless of the order of
  // entries in the dtype names table.
  EXPECT_DEATH(ThrowWithMessage("unsupported type bf16"),
               AllOf(HasSubstr("show 'bfloat16' instead of 'bf16'"),
                     Not(HasSubstr("instead of 'f16'"))));
  EXPECT_DEATH(ThrowWithMessage("unsupported type complexf32"),
               AllOf(HasSubstr("show 'complex64' instead of 'complexf32'"),
                     Not(HasSubstr("instead of 'f32'"))));
  EXPECT_DEATH(ThrowWithMessage("unsupported type ui8"),
               AllOf(HasSubstr("show 'uint8' instead of 'ui8'"),
                     Not(HasSubstr("instead of 'i8'"))));
}

TEST_F(ErrorMessageGuidelinesDeathTest, ContainsLegacyScalarTypeName) {
  EXPECT_DEATH(ThrowWithMessage("expected index dtype to be Long, got int32"),
               AllOf(HasSubstr("legacy c10::ScalarType names"),
                     HasSubstr("Replace 'Long' with 'int64'")));
  // Quoted.
  EXPECT_DEATH(ThrowWithMessage("not implemented for 'ComplexFloat'"),
               HasSubstr("Replace 'ComplexFloat' with 'complex64'"));
  // All the violations are listed.
  EXPECT_DEATH(
      ThrowWithMessage("expected q and k to share a dtype, got Float and "
                       "BFloat16"),
      HasSubstr("Replace 'Float' with 'float32', 'BFloat16' with 'bfloat16'"));
  // On context prefix.
  EXPECT_DEATH(
      ThrowWithMessage("failed to copy Half tensor: dimension size negative"),
      HasSubstr("Replace 'Half' with 'float16'"));
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       LegacyScalarTypeNameIsReplacedWithTorchDtypeName) {
  using NamePair = std::pair<std::string_view, std::string_view>;
  constexpr NamePair kLegacyToTorchNames[] = {
      // go/keep-sorted start
      {"BFloat16", "bfloat16"},
      {"Bool", "bool"},
      {"Byte", "uint8"},
      {"Char", "int8"},
      {"ComplexDouble", "complex128"},
      {"ComplexFloat", "complex64"},
      {"ComplexHalf", "complex32"},
      {"Double", "float64"},
      {"Float", "float32"},
      {"Float8_e4m3fn", "float8_e4m3fn"},
      {"Half", "float16"},
      {"Int", "int32"},
      {"Int4", "int4"},
      {"Long", "int64"},
      {"Short", "int16"},
      {"UInt16", "uint16"},
      // go/keep-sorted end
  };
  for (const auto& [legacy, torch] : kLegacyToTorchNames) {
    EXPECT_DEATH(
        ThrowWithMessage(absl::StrCat("unsupported dtype ", legacy)),
        HasSubstr(absl::StrCat("Replace '", legacy, "' with '", torch, "'")));
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest, ContainsTorchPrefixedDtypeName) {
  EXPECT_DEATH(
      ThrowWithMessage("expected index dtype to be torch.int64, got int32"),
      AllOf(HasSubstr("must write the PyTorch dtype names plainly"),
            HasSubstr("Replace torch.int64 with int64")));
  EXPECT_DEATH(ThrowWithMessage("expected dtype=torch.float32, got bfloat16"),
               HasSubstr("Replace torch.float32 with float32"));
  // On context prefix.
  EXPECT_DEATH(ThrowWithMessage("failed to copy torch.float16 tensor: "
                                "dimension size negative"),
               HasSubstr("Replace torch.float16 with float16"));
}

TEST_F(ErrorMessageGuidelinesDeathTest, ContainsQuotedDtypeName) {
  EXPECT_DEATH(ThrowWithMessage("unsupported input dtype: 'int32'"),
               AllOf(HasSubstr("must write the PyTorch dtype names plainly"),
                     HasSubstr("Replace 'int32' with int32")));
  EXPECT_DEATH(ThrowWithMessage("unsupported input dtype: \"float32\""),
               HasSubstr("Replace \"float32\" with float32"));
  EXPECT_DEATH(ThrowWithMessage("unsupported input dtype: `bool`"),
               HasSubstr("Replace `bool` with bool"));
  EXPECT_DEATH(ThrowWithMessage("unsupported input dtype: 'torch.int32'"),
               HasSubstr("Replace 'torch.int32' with int32"));
  // All the violations are listed.
  EXPECT_DEATH(
      ThrowWithMessage("expected 'int32' or \"float32\", got torch.bool"),
      HasSubstr("Replace 'int32' with int32, \"float32\" with "
                "float32, torch.bool with bool"));
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       TorchPrefixedOrQuotedDtypeNameIsReplacedWithPlainName) {
  // The dtype names come from c10, so every PyTorch dtype is covered.
  constexpr std::string_view kTorchNames[] = {
      // go/keep-sorted start
      "bfloat16",  "bool",          "complex128",  "complex32",
      "complex64", "float16",       "float32",     "float4_e2m1fn_x2",
      "float64",   "float8_e4m3fn", "float8_e5m2", "int16",
      "int32",     "int4",          "int64",       "int8",
      "qint8",     "uint16",        "uint8",
      // go/keep-sorted end
  };
  for (const std::string_view torch : kTorchNames) {
    EXPECT_DEATH(
        ThrowWithMessage(absl::StrCat("unsupported dtype torch.", torch)),
        HasSubstr(absl::StrCat("Replace torch.", torch, " with ", torch)));
    EXPECT_DEATH(
        ThrowWithMessage(absl::StrCat("unsupported dtype '", torch, "'")),
        HasSubstr(absl::StrCat("Replace '", torch, "' with ", torch)));
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest, NonAlphaNumTrailingChar) {
  EXPECT_DEATH(ThrowWithMessage("dimension size negative."),
               HasSubstr("end with either an alpha-numeric"));
  // Multiple non-alphanumeric characters.
  EXPECT_DEATH(ThrowWithMessage("dimension size negative..."),
               HasSubstr("end with either an alpha-numeric"));
}

TEST_F(ErrorMessageGuidelinesDeathTest, InvalidExpectedGotFormat) {
  // Missing ", got" part.
  EXPECT_DEATH(ThrowWithMessage("expected a 3D tensor"),
               HasSubstr("expected ..., got ..."));
  EXPECT_DEATH(ThrowWithMessage("failed to materialize: expected a 3D tensor"),
               HasSubstr("expected ..., got ..."));

  // Does not start with "expected".
  EXPECT_DEATH(ThrowWithMessage("tensor was expected to be 3D, got 2D"),
               HasSubstr("expected ..., got ..."));
  EXPECT_DEATH(
      ThrowWithMessage(
          "failed to materialize: tensor was expected to be 3D, got 2D"),
      HasSubstr("expected ..., got ..."));

  // Contains "got" or "but got" without starting with "expected".
  EXPECT_DEATH(ThrowWithMessage("must be 1D, got 2D tensor"),
               HasSubstr("expected ..., got ..."));
  EXPECT_DEATH(ThrowWithMessage("input size is 4, but got 2"),
               HasSubstr("expected ..., got ..."));
  EXPECT_DEATH(
      ThrowWithMessage("failed to create tensor: input size is 4, but got 2"),
      HasSubstr("expected ..., got ..."));
}

TEST_F(ErrorMessageGuidelinesDeathTest, ContainsNonNegative) {
  EXPECT_DEATH(ThrowWithMessage("expected dim to be non-negative, got -1"),
               AllOf(HasSubstr("must not contain \"non-negative\""),
                     HasSubstr("expected dim to be >= 0, got -1")));
  // Case-insensitive.
  EXPECT_DEATH(ThrowWithMessage("the dim must be Non-Negative"),
               HasSubstr("must not contain \"non-negative\""));
  // Alternative spellings.
  EXPECT_DEATH(ThrowWithMessage("expected dim to be nonnegative, got -1"),
               HasSubstr("must not contain \"non-negative\""));
  EXPECT_DEATH(ThrowWithMessage("expected dim to be non negative, got -1"),
               HasSubstr("must not contain \"non-negative\""));
  // After context prefix.
  EXPECT_DEATH(
      ThrowWithMessage(
          "failed to materialize: expected dim to be non-negative, got -1"),
      HasSubstr("After removing all context prefixes: The error message must "
                "not contain \"non-negative\""));
}

TEST_F(ErrorMessageGuidelinesDeathTest, NumericDimensionalityNotWrittenAsND) {
  EXPECT_DEATH(ThrowWithMessage("expected a 5-dimensional tensor"),
               HasSubstr("Replace '5-dimensional' with '5D'"));
  EXPECT_DEATH(ThrowWithMessage("expected a 5 dimensional tensor"),
               HasSubstr("Replace '5 dimensional' with '5D'"));
  EXPECT_DEATH(ThrowWithMessage("expected a 5-Dimensional tensor"),
               HasSubstr("Replace '5-Dimensional' with '5D'"));
  EXPECT_DEATH(ThrowWithMessage("expected a 5-dimension tensor"),
               HasSubstr("Replace '5-dimension' with '5D'"));
  EXPECT_DEATH(ThrowWithMessage("expected a 0-dim tensor"),
               HasSubstr("Replace '0-dim' with '0D'"));
  EXPECT_DEATH(ThrowWithMessage("expected a 5-d tensor"),
               HasSubstr("Replace '5-d' with '5D'"));
  EXPECT_DEATH(ThrowWithMessage("expected a 5-D tensor"),
               HasSubstr("Replace '5-D' with '5D'"));
  EXPECT_DEATH(ThrowWithMessage("expected a 5d tensor"),
               HasSubstr("Replace '5d' with '5D'"));
  EXPECT_DEATH(ThrowWithMessage("input must be 12-D"),
               HasSubstr("Replace '12-D' with '12D'"));
  EXPECT_DEATH(ThrowWithMessage("2-D input is not supported"),
               HasSubstr("Replace '2-D' with '2D'"));
  EXPECT_DEATH(ThrowWithMessage("input is not supported (2-D)"),
               HasSubstr("Replace '2-D' with '2D'"));
  // All the violations are listed.
  EXPECT_DEATH(ThrowWithMessage("expected 1-D or 2-d tensor, got 3d"),
               HasSubstr("Replace '1-D' with '1D', '2-d' with '2D', '3d' "
                         "with '3D'"));
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       NumericDimensionalityNotWrittenAsNDOnContextPrefix) {
  EXPECT_DEATH(
      ThrowWithMessage("failed to reshape 2-D tensor: dimension size negative"),
      HasSubstr("Replace '2-D' with '2D'"));
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       SymbolicDimensionalityNotWrittenAsHyphenatedD) {
  EXPECT_DEATH(ThrowWithMessage("expected an n-d tensor"),
               HasSubstr("Replace 'n-d' with 'n-D'"));
  EXPECT_DEATH(ThrowWithMessage("expected an N-dimensional tensor"),
               HasSubstr("Replace 'N-dimensional' with 'N-D'"));
  EXPECT_DEATH(ThrowWithMessage("expected a k-dim tensor"),
               HasSubstr("Replace 'k-dim' with 'k-D'"));
}

TEST_F(ErrorMessageGuidelinesDeathTest, MultipleViolations) {
  EXPECT_DEATH(ThrowWithMessage("Dimension size negative with f32"),
               AllOf(HasSubstr("start with a lowercase"),
                     HasSubstr("StableHLO type names")));
}

void ThrowWithContextForExternalError(
    const std::string_view context, const std::string_view sentinel,
    const std::string_view external_error_message) {
  TT_KERNEL(
      OpName::kAdd, _,
      (IgnoreInCacheKey(context, "test"), IgnoreInCacheKey(sentinel, "test"),
       IgnoreInCacheKey(external_error_message, "test")),
      {
        const absl::StatusOr<int> status = TT_ERROR(error::kInternal)
                                           << external_error_message;
        TT_ASSIGN_OR_THROW(int y, std::move(status),
                           _.SetPrepend() << context << sentinel);
        static_cast<void>(y);
      });
}

TEST_F(ErrorMessageGuidelinesPassTest, StableHloTypeNameOnExternalError) {
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_THROW(ThrowWithContextForExternalError(
                     /* context= */ "the task has failed", sentinel.Marker(),
                     /* external_error_message= */ "the dtype cannot be f32"),
                 c10::Error);
  }
}

TEST_F(ErrorMessageGuidelinesPassTest, LegacyScalarTypeNameOnExternalError) {
  // External errors are not under our control, so they may contain legacy
  // c10::ScalarType names.
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_THROW(ThrowWithContextForExternalError(
                     /* context= */ "the task has failed", sentinel.Marker(),
                     /* external_error_message= */ "the dtype cannot be Float"),
                 c10::Error);
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       LegacyScalarTypeNameBeforeExternalError) {
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_DEATH(
        ThrowWithContextForExternalError(
            /* context= */ "failed to compile Float tensor", sentinel.Marker(),
            /* external_error_message= */ "unknown error"),
        HasSubstr("Replace 'Float' with 'float32'"));
  }
}

TEST_F(ErrorMessageGuidelinesPassTest,
       TorchPrefixedOrQuotedDtypeNameOnExternalError) {
  // External errors are not under our control, so they may contain decorated
  // dtype names.
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_THROW(
        ThrowWithContextForExternalError(
            /* context= */ "the task has failed", sentinel.Marker(),
            /* external_error_message= */ "the dtype cannot be 'torch.int32'"),
        c10::Error);
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       TorchPrefixedOrQuotedDtypeNameBeforeExternalError) {
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_DEATH(ThrowWithContextForExternalError(
                     /* context= */ "failed to compile 'int32' tensor",
                     sentinel.Marker(),
                     /* external_error_message= */ "unknown error"),
                 HasSubstr("Replace 'int32' with int32"));
  }
}

TEST_F(ErrorMessageGuidelinesPassTest, TorchDtypeNames) {
  // The check is case-sensitive: the torch dtype names (e.g. "bool",
  // "bfloat16") are allowed, but not the legacy names (e.g. "Bool",
  // "BFloat16").
  EXPECT_THROW(ThrowWithMessage("expected index dtype to be int64, got bool"),
               c10::Error);
  EXPECT_THROW(
      ThrowWithMessage("expected bfloat16 or float32 inputs, got complex64"),
      c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest,
       LegacyScalarTypeNameLookalikesAreAllowed) {
  // Only whole legacy names are matched, so identifiers and words that merely
  // contain one (e.g. "IntArrayRef", "LongTensor", "kFloat", "Integer") or
  // that are not legacy names (e.g. "Float8", "Int64") are not flagged.
  EXPECT_THROW(ThrowWithMessage("expected an IntArrayRef or a LongTensor, got "
                                "at::kFloat"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("TorchTPU does not support Integer, Float8 or "
                                "Int64 types"),
               c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest,
       TorchPrefixedOrQuotedDtypeNameLookalikesAreAllowed) {
  // Only whole dtype names are matched, so C++ types and other identifiers
  // that merely start with one (e.g. "int32_t", "torch.int32x") are not
  // flagged.
  EXPECT_THROW(ThrowWithMessage("expected 'int32_t' or torch.int32_t, got "
                                "torch.int32x"),
               c10::Error);
  // Quoted strings that aren't exactly a dtype name are not flagged.
  EXPECT_THROW(ThrowWithMessage("expected an 'int32 tensor' or \"bool mask\", "
                                "got `torch.select` and 'tpu'"),
               c10::Error);
  // "torch." must be a whole word.
  EXPECT_THROW(ThrowWithMessage("unsupported dtype my_torch.int32"),
               c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, DimensionalityOnExternalError) {
  // External errors are not under our control, so their dimensionality format
  // is not checked.
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_THROW(
        ThrowWithContextForExternalError(
            /* context= */ "failed to compile 2D convolution",
            sentinel.Marker(),
            /* external_error_message= */ "expected 2-dimensional input"),
        c10::Error);
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       NumericDimensionalityNotWrittenAsNDBeforeExternalError) {
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_DEATH(ThrowWithContextForExternalError(
                     /* context= */ "failed to compile 2-D convolution",
                     sentinel.Marker(),
                     /* external_error_message= */ "error"),
                 HasSubstr(absl::StrCat("After removing the error from ",
                                        sentinel.Source(),
                                        ": The error message must write the "
                                        "dimensionality")));
  }
}

TEST_F(ErrorMessageGuidelinesPassTest, NonAlphaNumTrailingCharOnExternalError) {
  // External errors are not under our control, so their last character is not
  // checked.
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_THROW(ThrowWithContextForExternalError(
                     /* context= */ "the task has failed", sentinel.Marker(),
                     /* external_error_message= */ "the dtype is invalid."),
                 c10::Error);
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       NonAlphaNumTrailingCharBeforeExternalError) {
  // The last character of the TorchTPU part of the message is checked, even if
  // an external error follows.
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_DEATH(ThrowWithContextForExternalError(
                     /* context= */ "the task has failed.", sentinel.Marker(),
                     /* external_error_message= */ "error"),
                 HasSubstr(absl::StrCat(
                     "After removing the error from ", sentinel.Source(),
                     ": The error message must end with either "
                     "an alpha-numeric")));
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       NonAlphaNumTrailingCharAfterContextPrefix) {
  // Violations found after removing the context prefixes are labeled as such.
  EXPECT_DEATH(
      ThrowWithMessage("failed to materialize: dimension size negative."),
      HasSubstr("After removing all context prefixes: The error message must "
                "end with either an alpha-numeric"));
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       NonAlphaNumTrailingCharAfterContextPrefixAndBeforeExternalError) {
  // Violations found after removing both the context prefixes and the external
  // error are labeled as such.
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_DEATH(
        ThrowWithContextForExternalError(
            /* context= */ "failed to compile: the task has failed.",
            sentinel.Marker(),
            /* external_error_message= */ "error"),
        HasSubstr(absl::StrCat("After removing all context prefixes and the "
                               "error from ",
                               sentinel.Source(),
                               ": The error message must end with either "
                               "an alpha-numeric")));
  }
}

TEST_F(ErrorMessageGuidelinesPassTest,
       UppercaseStartAndNewlineOnExternalError) {
  // External errors are passed through verbatim, so they may start with an
  // uppercase letter or end with a newline.
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_THROW(ThrowWithContextForExternalError(
                     /* context= */ "failed to initialize the PjRt client",
                     sentinel.Marker(),
                     /* external_error_message= */
                     "TPU initialization failed\n"),
                 c10::Error);
  }
}

TEST_F(ErrorMessageGuidelinesPassTest, MultipleErrorSentinels) {
  // Nested or repeated sentinels inside external error text are ignored after
  // the earliest sentinel.
  for (const internal::ErrorSentinel& first : internal::ErrorSentinel::kAll) {
    for (const internal::ErrorSentinel& second :
         internal::ErrorSentinel::kAll) {
      EXPECT_THROW(ThrowWithContextForExternalError(
                       /* context= */ "failed to run op", first.Marker(),
                       /* external_error_message= */
                       absl::StrCat("Non-negative Float error", second.Marker(),
                                    "Nested f32 error.")),
                   c10::Error);
    }
  }
}
TEST_F(ErrorMessageGuidelinesPassTest, ExpectedGotFormat) {
  EXPECT_THROW(ThrowWithMessage("expected 3D tensor, got 2D"), c10::Error);
  // Valid format after a single context prefix.
  EXPECT_THROW(
      ThrowWithMessage("failed to materialize: expected 3D tensor, got 2D"),
      c10::Error);

  // Valid format after multiple context prefixes.
  EXPECT_THROW(
      ThrowWithMessage(
          "failed to materialize: failed to run executable: expected 3D "
          "tensor, got 2D"),
      c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, GreaterThanOrEqualToZero) {
  EXPECT_THROW(ThrowWithMessage("expected dim to be >= 0, got -1"), c10::Error);
  // After context prefix.
  EXPECT_THROW(ThrowWithMessage(
                   "failed to materialize: expected dim to be >= 0, got -1"),
               c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, NonNegativeOnExternalError) {
  // External errors are not under our control, so they may contain
  // "non-negative".
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_THROW(
        ThrowWithContextForExternalError(
            /* context= */ "the task has failed", sentinel.Marker(),
            /* external_error_message= */ "the dim must be non-negative"),
        c10::Error);
  }
}

TEST_F(ErrorMessageGuidelinesDeathTest, NonNegativeBeforeExternalError) {
  // The TorchTPU part of the message is checked, even if an external error
  // follows.
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    EXPECT_DEATH(
        ThrowWithContextForExternalError(
            /* context= */ "the dim must be non-negative", sentinel.Marker(),
            /* external_error_message= */ "error"),
        HasSubstr(absl::StrCat("After removing the error from ",
                               sentinel.Source(),
                               ": The error message must not contain "
                               "\"non-negative\"")));
  }
}

TEST_F(ErrorMessageGuidelinesPassTest, NonNegativeInsideIdentifier) {
  // Identifiers (e.g. variable or function names) are not flagged.
  EXPECT_THROW(ThrowWithMessage("is_nonnegative must be true"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("non_negative_slope must be set"), c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, NumericDimensionalityWrittenAsND) {
  EXPECT_THROW(ThrowWithMessage("expected 0D or 1D tensor, got 5D"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("expected a 12D tensor, got 2D"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("failed to reshape 2D tensor: dimension size "
                                "negative"),
               c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, SymbolicDimensionalityWrittenAsND) {
  EXPECT_THROW(ThrowWithMessage("expected an n-D tensor, got 0D"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("expected an N-D tensor, got 0D"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("expected a (k+1)-D tensor, got 0D"),
               c10::Error);
  // `nD` isn't rejected, since it can't be told apart from words such as
  // "ID".
  EXPECT_THROW(ThrowWithMessage("expected an nD tensor, got 0D"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("invalid device ID"), c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, DimensionalityLookalikesAreAllowed) {
  // Op names, identifiers and class names.
  EXPECT_THROW(ThrowWithMessage("conv3d is not supported"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("avg_pool2d is not supported"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("torch.nn.Conv2d is not supported"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("upsample_bilinear2d is not supported"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("aten::max_pool3d_with_indices is not "
                                "supported"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("channels_last_3d is not supported"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("c10d::Store is required"), c10::Error);
  // Counts of dimensions.
  EXPECT_THROW(ThrowWithMessage("expected 5 dims, got 3 dimensions"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("the tensor has 5 dim"), c10::Error);
  // Hex numbers, decimals, durations in paths, and words.
  EXPECT_THROW(ThrowWithMessage("invalid value 0x5d"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("invalid value 1.5d"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("cannot open /tmp/is-d/ttl=1d/cache"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("the 5 days limit was exceeded"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("a dimensional mismatch was found"),
               c10::Error);
}

// Throws an error with `message`, marked as holding the user's text if
// `is_user_message`, the way an op kernel does.
void ThrowWithMessageAndIsUserMessage(const std::string_view message,
                                      const bool is_user_message) {
  TT_KERNEL(OpName::kAdd, _,
            (IgnoreInCacheKey(message, "test"),
             IgnoreInCacheKey(is_user_message, "test")),
            {
              StatusBuilder builder = TT_ERROR(error::kInternal);
              if (is_user_message) builder.SetIsUserMessage();
              TT_THROW_IF_ERROR(builder << message);
            });
}

// Throws an error with the message and "is user message" state of `status`,
// the way an op kernel does.
void ThrowStatus(const absl::Status& status) {
  ThrowWithMessageAndIsUserMessage(status.message(),
                                   internal::IsUserMessage(status));
}

// Returns an error whose message is marked as holding the user's text.
absl::Status UserMessageError(const std::string_view message) {
  return TT_ERROR(error::kInternal).SetIsUserMessage() << message;
}

TEST_F(ErrorMessageGuidelinesPassTest, UserMessage) {
  EXPECT_THROW(ThrowStatus(UserMessageError("Value must be positive.")),
               c10::Error);
  StatusBuilder builder = TT_ERROR(error::kInternal);
  builder.SetIsUserMessage();
  EXPECT_THROW(ThrowStatus(builder << "Value must be positive."), c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, UserMessageWithAddedContext) {
  EXPECT_THROW(
      ThrowStatus(StatusBuilder(UserMessageError("Value must be positive."))
                      .SetPrepend()
                  << "failed to copy: "),
      c10::Error);
  EXPECT_THROW(
      ThrowStatus(StatusBuilder(UserMessageError("Value must be positive."))
                  << " Try again."),
      c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, OverriddenUserMessage) {
  // Overriding the message keeps the "is user message" state, so the
  // replacement isn't checked.
  EXPECT_THROW(
      ThrowStatus(StatusBuilder(UserMessageError("Value must be positive."))
                      .SetOverride()
                  << "Dimension size negative"),
      c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, StartsWithNonLetter) {
  EXPECT_THROW(ThrowWithMessage("1D tensor is not supported"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("-1 is not a valid dimension"), c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, StartsWithAllowedUppercaseWord) {
  EXPECT_THROW(ThrowWithMessage("TorchTPU does not support this"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("TorchTPU's cache is full"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("PjRt client must be initialized"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("XLA compilation is not supported"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("XLA"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("PyTorch produced no error message"),
               c10::Error);
  EXPECT_THROW(ThrowWithMessage("JAX produced no error message"), c10::Error);
  // After context prefix.
  EXPECT_THROW(ThrowWithMessage("failed to compile: XLA is not supported"),
               c10::Error);
  EXPECT_THROW(
      ThrowWithMessage("failed to compile: PyTorch produced no error message"),
      c10::Error);
  EXPECT_THROW(
      ThrowWithMessage("failed to compile: JAX produced no error message"),
      c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, EmptyExternalErrorFallbackMessage) {
  EXPECT_THROW(
      ThrowStatus(WrapXlaError(absl::Status(error::kInternal, " \n "),
                               /* context= */ "failed to compile MLIR module")),
      c10::Error);
  EXPECT_THROW(
      ThrowStatus(WrapJaxError(absl::Status(error::kInternal, " \n "),
                               /* context= */ "failed to preprocess inputs")),
      c10::Error);
  EXPECT_THROW(
      ThrowStatus(WrapPyTorchError(
          c10::Error({"fn", "file.cc", 1}, "  \n\t "), error::kInvalidArgument,
          /* context= */ "failed to infer broadcast shape")),
      c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, ArbitraryAllowedFormats) {
  // Has 'must', but no 'got'.
  EXPECT_THROW(ThrowWithMessage("the dtype must not be float32"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("PjRt client must be initialized"), c10::Error);
  // Starts with 'failed to', but no following ': '.
  EXPECT_THROW(ThrowWithMessage("failed to compile MLIR module"), c10::Error);
  EXPECT_THROW(ThrowWithMessage("failed to match label:Torch"), c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, MultilineErrorMessage) {
  EXPECT_THROW(ThrowWithMessage("multiline error message\nwith a second line"),
               c10::Error);
  // Multiline message after a single context prefix.
  EXPECT_THROW(
      ThrowWithMessage(
          "failed to materialize: multiline error message\nwith a second "
          "line"),
      c10::Error);
  // Multiline message after multiple context prefixes.
  EXPECT_THROW(
      ThrowWithMessage(
          "failed to materialize: failed to run executable: multiline error "
          "message\nwith a second line"),
      c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest, ParenthesesInMessage) {
  EXPECT_THROW(
      ThrowWithMessage("expected tensor with shape (2, 3), got (4, 5)"),
      c10::Error);
  EXPECT_THROW(ThrowWithMessage("dim (0) must be >= 0"), c10::Error);
  // Empty call parentheses after the start of the message.
  EXPECT_THROW(ThrowWithMessage("expected numel() to be positive, got 0"),
               c10::Error);
  // Plain leading op word without parentheses.
  EXPECT_THROW(ThrowWithMessage("select dimension must be >= 0"), c10::Error);
  // Trailing double quote (e.g. Python repr of a string containing `'`).
  EXPECT_THROW(ThrowWithMessage("expected valid name, got \"a'b\""),
               c10::Error);
}

TEST_F(ErrorMessageGuidelinesPassTest,
       MaybeCheckErrorMessageFormatOrDiePassesOnValidMessage) {
  MaybeCheckErrorMessageFormatOrDie("expected a str, got int", "foo.py", 10,
                                    "bar");
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       MaybeCheckErrorMessageFormatOrDieAborts) {
  EXPECT_DEATH(
      MaybeCheckErrorMessageFormatOrDie("Bad message.", "foo.py", 42,
                                        "my_func"),
      AllOf(HasSubstr("foo.py:42: Bad error message format in function "
                      "'my_func'"),
            HasSubstr("lowercase character")));
}

TEST(WrapExternalErrorTest, PyTorchError) {
  c10::Error c10_err({"fn", "file.cc", 1}, "Float dim must be non-negative.");
  c10_err.add_context("while expanding tensors");
  const absl::Status status =
      WrapPyTorchError(c10_err, error::kInvalidArgument,
                       /* context= */ "failed to infer broadcast shape");
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(),
            absl::StrCat("failed to infer broadcast shape",
                         internal::ErrorSentinel::kPyTorch.Marker(),
                         c10_err.what_without_backtrace()));
}

TEST(WrapExternalErrorTest, PyTorchErrorEmptyMessage) {
  for (const std::string_view msg : {"", "  \n\t "}) {
    const c10::Error c10_err({"fn", "file.cc", 1}, std::string(msg));
    const absl::Status status =
        WrapPyTorchError(c10_err, error::kInvalidArgument,
                         /* context= */ "failed to infer broadcast shape");
    EXPECT_EQ(status.code(), error::kInvalidArgument);
    EXPECT_EQ(status.message(),
              "failed to infer broadcast shape: PyTorch produced no error "
              "message");
  }
}

TEST(WrapExternalErrorDeathTest, PyTorchErrorRejectsOkStatusCode) {
  const c10::Error c10_err({"fn", "file.cc", 1}, "invalid tensor");
  EXPECT_DEATH(WrapPyTorchError(c10_err, error::kOk, /* context= */ "failed")
                   .IgnoreError(),
               HasSubstr("error::kOk"));
}

TEST(WrapExternalErrorTest, XlaError) {
  const absl::Status status = WrapXlaError(
      absl::Status(error::kInternal, "TPU initialization failed.\n"),
      /* context= */ "failed to initialize the PjRt client");
  EXPECT_EQ(status.code(), error::kInternal);
  EXPECT_EQ(status.message(),
            absl::StrCat("failed to initialize the PjRt client",
                         internal::ErrorSentinel::kXla.Marker(),
                         "TPU initialization failed."));
  EXPECT_TRUE(WrapXlaError(absl::OkStatus(), /* context= */ "context").ok());
}

TEST(WrapExternalErrorTest, XlaErrorEmptyMessage) {
  const absl::Status status =
      WrapXlaError(absl::Status(error::kInternal, " \n "),
                   /* context= */ "failed to initialize the PjRt client");
  EXPECT_EQ(status.code(), error::kInternal);
  EXPECT_EQ(status.message(),
            "failed to initialize the PjRt client: the XLA compiler produced "
            "no error message");
}

TEST(WrapExternalErrorTest, JaxError) {
  absl::Status raw(error::kInvalidArgument, "  Capitalized JAX message.\n  ");
  raw.SetPayload("test_key", absl::Cord("test_val"));

  const absl::Status status = WrapJaxError(raw, "failed to preprocess inputs");
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(),
            "failed to preprocess inputs -- JAX failed with: Capitalized JAX "
            "message.");
  EXPECT_EQ(status.GetPayload("test_key"), absl::Cord("test_val"));
}

TEST(WrapExternalErrorTest, JaxErrorEmptyMessage) {
  const absl::Status status =
      WrapJaxError(absl::Status(error::kInternal, " \n "),
                   /* context= */ "failed to preprocess inputs");
  EXPECT_EQ(status.code(), error::kInternal);
  EXPECT_EQ(status.message(),
            "failed to preprocess inputs: JAX produced no error message");
}

TEST(WrapExternalErrorTest, JaxReturnsOkStatusAndStatusOrUnchanged) {
  EXPECT_TRUE(WrapJaxError(absl::OkStatus(), "context").ok());

  const absl::StatusOr<int> ok_result =
      WrapJaxError(absl::StatusOr<int>(42), "ctx");
  ASSERT_TRUE(ok_result.ok());
  EXPECT_EQ(*ok_result, 42);

  const absl::StatusOr<int> error_result = WrapJaxError(
      absl::StatusOr<int>(absl::Status(error::kInternal, "Bad JAX.")),
      "failed to run");
  EXPECT_FALSE(error_result.ok());
  EXPECT_EQ(error_result.status().code(), error::kInternal);
  EXPECT_EQ(error_result.status().message(),
            "failed to run -- JAX failed with: Bad JAX.");
}

TEST(ImportExternalErrorTest, SetsRootOpNameWhenMissing) {
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  absl::Status raw(error::kInternal, "external error");
  raw.SetPayload("test_key", absl::Cord("test_val"));

  const absl::Status status = internal::ImportExternalError(raw);
  EXPECT_EQ(status.code(), error::kInternal);
  EXPECT_EQ(status.message(), "external error");
  EXPECT_EQ(internal::GetRootOpNamePayload(status), "add");
  EXPECT_EQ(status.GetPayload("test_key"), absl::Cord("test_val"));
}

TEST(ImportExternalErrorTest, SetsRootOpNameWhenEmpty) {
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const absl::Status empty_root_op = internal::SetRootOpNamePayload(
      absl::Status(error::kInvalidArgument, "error"), "");

  const absl::Status status = internal::ImportExternalError(empty_root_op);
  EXPECT_EQ(status.code(), error::kInvalidArgument);
  EXPECT_EQ(status.message(), "error");
  EXPECT_EQ(internal::GetRootOpNamePayload(status), "add");
}

TEST(ImportExternalErrorTest, PreservesExistingNonEmptyRootOpName) {
  const absl::Status existing = internal::SetRootOpNamePayload(
      absl::Status(error::kInternal, "error"), "add");
  const ScopedPythonContextCapturer capturer(OpName::kSub);

  const absl::Status status = internal::ImportExternalError(existing);
  EXPECT_EQ(internal::GetRootOpNamePayload(status), "add");
}

TEST(WrapExternalErrorTest, XlaAndJaxImportExternalError) {
  const ScopedPythonContextCapturer capturer(OpName::kAdd);

  const absl::Status xla_status =
      WrapXlaError(absl::Status(error::kInternal, "XLA error"), "ctx");
  EXPECT_EQ(internal::GetRootOpNamePayload(xla_status), "add");

  const absl::Status jax_status =
      WrapJaxError(absl::Status(error::kInternal, "JAX error"), "ctx");
  EXPECT_EQ(internal::GetRootOpNamePayload(jax_status), "add");

  const absl::Status existing = internal::SetRootOpNamePayload(
      absl::Status(error::kInternal, "XLA error"), "mul");
  const absl::Status preserved = WrapXlaError(existing, "ctx");
  EXPECT_EQ(internal::GetRootOpNamePayload(preserved), "mul");
}

TEST(WrapExternalErrorTest, PyTorchSetsRootOpNamePayload) {
  const ScopedPythonContextCapturer outer(OpName::kAdd);
  const ScopedPythonContextCapturer inner(OpName::kSub);
  const c10::Error c10_err({"fn", "file.cc", 1}, "PyTorch error");

  const absl::Status status =
      WrapPyTorchError(c10_err, error::kInvalidArgument, "ctx");
  EXPECT_EQ(internal::GetRootOpNamePayload(status), "add");
}

TEST(ErrorSentinelTest, All) {
  static_assert(internal::ErrorSentinel::kAll.size() == 3);
  EXPECT_THAT(internal::ErrorSentinel::kAll,
              ElementsAre(internal::ErrorSentinel::kXla,
                          internal::ErrorSentinel::kPyTorch,
                          internal::ErrorSentinel::kJax));
}

TEST(ErrorUtilsTest, GetRequiredEnvOnceReturnsValueWhenSet) {
  setenv(kTorchTpuTopologyEnvVar, "2x2x1", 1);
  TT_ASSERT_OK_AND_ASSIGN(const auto val,
                          GetRequiredEnvOnce<kTorchTpuTopologyEnvVar>());
  EXPECT_EQ(val, "2x2x1");
}

TEST(ErrorUtilsTest, GetRequiredIntegerEnvOnceReturnsValueWhenSet) {
  setenv(kWorldSizeEnvVar, "8", 1);
  TT_ASSERT_OK_AND_ASSIGN(const auto val,
                          (GetRequiredIntegerEnvOnce<kWorldSizeEnvVar>()));
  EXPECT_EQ(val, 8);
}

TEST(ErrorUtilsTest, GetRequiredIntegerEnvOnceFailsOnInvalidValue) {
  setenv(kNprocEnvVar, "not_an_int", 1);
  const absl::Status status =
      GetRequiredIntegerEnvOnce<kNprocEnvVar>().status();
  EXPECT_EQ(status.code(), error::kFailedPrecondition);
  EXPECT_THAT(status.message(),
              HasSubstr("the NPROC environment variable is not set or is not "
                        "a valid integer"));
  unsetenv(kNprocEnvVar);
}

TEST(TranslateXlaTensorOomError, ReturnsOkStatusUnchanged) {
  EXPECT_EQ(TranslateXlaTensorOomError(absl::OkStatus(), "float32", {2, 3}),
            absl::OkStatus());
}

TEST(TranslateXlaTensorOomError, TranslatesResourceExhaustedError) {
  const absl::Status status = TranslateXlaTensorOomError(
      absl::Status(error::kResourceExhausted, "Out of memory"), "float32",
      {100000, 300000});
  EXPECT_EQ(status.code(), error::kResourceExhausted);
  EXPECT_THAT(status.message(),
              HasSubstr("the TPU ran out of memory while allocating tensor "
                        "float32[100000, 300000]"));
}

TEST(TranslateXlaTensorOomError, TranslatesInternalErrorWithAllocationSize) {
  const absl::Status status = TranslateXlaTensorOomError(
      absl::Status(error::kInternal, "Failed with allocation_size=1234"),
      "bfloat16", {4, 8});
  EXPECT_EQ(status.code(), error::kResourceExhausted);
  EXPECT_THAT(
      status.message(),
      HasSubstr(
          "the TPU ran out of memory while allocating tensor bfloat16[4, 8]"));
}

TEST(TranslateXlaTensorOomError, ReturnsNonOomErrorUnchanged) {
  const absl::Status original(error::kInvalidArgument, "some other error");
  EXPECT_EQ(TranslateXlaTensorOomError(original, "float32", {2, 3}), original);
}

TEST(TranslateTtErrorToC10Error, ForwardsReturnValuesAndMemberPointers) {
  struct Helper {
    std::string stored = "hello";
    int Add(int a, int b) const { return a + b; }
    const std::string& Stored() const { return stored; }
    void Set(std::string value) { stored = std::move(value); }
  };

  EXPECT_EQ(TranslateTtErrorToC10Error([](int x) { return x * 2; }, 21), 42);

  Helper helper;
  EXPECT_EQ(TranslateTtErrorToC10Error(&Helper::Add, helper, 10, 5), 15);

  const std::string& out = TranslateTtErrorToC10Error(&Helper::Stored, helper);
  EXPECT_EQ(&out, &helper.stored);

  TranslateTtErrorToC10Error(&Helper::Set, helper, "updated");
  EXPECT_EQ(helper.stored, "updated");
}

void ThrowTtErrorWithCode(absl::StatusCode code, std::string_view message) {
  TT_THROW_IF_ERROR(TT_ERROR(code) << message);
}

TEST(TranslateTtErrorToC10Error, TranslatesTtErrorByStatusCode) {
  EXPECT_THROW(
      TranslateTtErrorToC10Error(&ThrowTtErrorWithCode,
                                 error::kResourceExhausted, "out of memory"),
      c10::OutOfMemoryError);
  EXPECT_THROW(TranslateTtErrorToC10Error(&ThrowTtErrorWithCode,
                                          error::kPythonIndexError,
                                          "index is out of bounds"),
               c10::IndexError);
  EXPECT_THROW(TranslateTtErrorToC10Error(&ThrowTtErrorWithCode,
                                          error::kPythonNotImplementedError,
                                          "operation is not implemented"),
               c10::NotImplementedError);
  try {
    TranslateTtErrorToC10Error(&ThrowTtErrorWithCode, error::kInvalidArgument,
                               "invalid argument value");
    FAIL() << "Expected c10::Error";
  } catch (const c10::OutOfMemoryError&) {
    FAIL() << "Expected plain c10::Error, got c10::OutOfMemoryError";
  } catch (const c10::IndexError&) {
    FAIL() << "Expected plain c10::Error, got c10::IndexError";
  } catch (const c10::NotImplementedError&) {
    FAIL() << "Expected plain c10::Error, got c10::NotImplementedError";
  } catch (const c10::Error& e) {
    EXPECT_THAT(e.what(), HasSubstr("invalid argument value"));
  }
}

TEST(TranslateTtErrorToC10Error, PropagatesNonTtErrorUnchanged) {
  const auto throw_non_tt = []() {
    throw std::logic_error("other");  // Tests non-TtError passthrough.
  };
  EXPECT_THROW(TranslateTtErrorToC10Error(throw_non_tt), std::logic_error);
}

TEST_F(ErrorMessageGuidelinesDeathTest,
       CrashesWhenWhatCalledWithErrorFormatCheckingEnabled) {
  EXPECT_DEATH(
      {
        TtError err(UserMessageError("some invalid value"),
                    c10::SourceLocation{"file.cc", "Func", 1});
        (void)err.what();
      },
      "TtError escaped without passing through TranslateToC10ErrorAndThrow");
}

}  // namespace
}  // namespace torch_tpu
