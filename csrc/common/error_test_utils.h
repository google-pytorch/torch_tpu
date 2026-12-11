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

#ifndef TORCH_TPU_CSRC_COMMON_ERROR_TEST_UTILS_H_
#define TORCH_TPU_CSRC_COMMON_ERROR_TEST_UTILS_H_

#include <stdexcept>
#include <string>

#include "csrc/common/error_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu {

// Matches a callback that throws a TtError whose underlying std::runtime_error
// message matches the given message string matcher.
//
// Reads the std::runtime_error message directly, as `TtError::what()` aborts
// when error format checking is enabled (TtErrors must be translated to
// c10::Error before reaching PyTorch).
//
// Example usage:
//   EXPECT_THAT([&] { Foo(); }, ThrowsTtError(HasSubstr("expected x")));
MATCHER_P(ThrowsTtError, msg_matcher,
          "throws a TtError with a message that (ignoring backtrace) " +
              testing::DescribeMatcher<const std::string&>(msg_matcher)) {
  const testing::Matcher<const std::string&> msg_matcher_string = msg_matcher;
  return testing::ExplainMatchResult(
      testing::Throws<TtError>(testing::ResultOf(
          "message (ignoring backtrace)",
          [](const TtError& e) { return e.std::runtime_error::what(); },
          msg_matcher_string)),
      arg, result_listener);
}

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_ERROR_TEST_UTILS_H_
