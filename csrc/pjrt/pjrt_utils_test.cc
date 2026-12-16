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

#include "csrc/pjrt/pjrt_utils.h"

#include <string_view>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "csrc/common/error_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/pjrt/c/pjrt_c_api.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

struct FakePjrtError {
  PJRT_Error_Code code = PJRT_Error_Code_UNKNOWN;
  std::string_view message;
  int destroy_count = 0;
};

PJRT_Api MakeFakeErrorPjrtApi() {
  PJRT_Api api{};
  api.struct_size = PJRT_Api_STRUCT_SIZE;
  api.PJRT_Error_Destroy = +[](PJRT_Error_Destroy_Args* args) {
    if (args->error != nullptr) {
      ++reinterpret_cast<FakePjrtError*>(args->error)->destroy_count;
    }
  };
  api.PJRT_Error_Message = +[](PJRT_Error_Message_Args* args) {
    const auto* const err = reinterpret_cast<const FakePjrtError*>(args->error);
    EXPECT_EQ(err->destroy_count, 0)
        << "PJRT_Error read after PJRT_Error_Destroy";
    args->message = err->message.data();
    args->message_size = err->message.size();
  };
  api.PJRT_Error_GetCode = +[](PJRT_Error_GetCode_Args* args) -> PJRT_Error* {
    const auto* const err = reinterpret_cast<const FakePjrtError*>(args->error);
    EXPECT_EQ(err->destroy_count, 0)
        << "PJRT_Error read after PJRT_Error_Destroy";
    args->code = err->code;
    return nullptr;
  };
  api.PJRT_Error_ForEachPayload =
      +[](PJRT_Error_ForEachPayload_Args*) -> PJRT_Error* { return nullptr; };
  return api;
}

TEST(PjrtUtilsTest, PjRtErrorToStatusWithContextReturnsOkForNullError) {
  const PJRT_Api api = MakeFakeErrorPjrtApi();
  EXPECT_THAT(PjRtErrorToStatusWithContext(nullptr, &api, "some context"),
              IsOk());
}

TEST(PjrtUtilsTest, PjRtErrorToStatusWithContextWrapsAndDestroysNonNullError) {
  const PJRT_Api api = MakeFakeErrorPjrtApi();
  FakePjrtError fake_error{
      .code = PJRT_Error_Code_INVALID_ARGUMENT,
      .message = "bad input buffer",
  };
  const absl::Status status =
      PjRtErrorToStatusWithContext(reinterpret_cast<PJRT_Error*>(&fake_error),
                                   &api, "while testing error conversion");
  EXPECT_THAT(status,
              StatusIs(error::kInvalidArgument,
                       AllOf(HasSubstr("while testing error conversion"),
                             HasSubstr("bad input buffer"))));
  EXPECT_EQ(fake_error.destroy_count, 1);
}

}  // namespace
}  // namespace torch_tpu
