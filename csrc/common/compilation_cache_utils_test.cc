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

#include "csrc/common/compilation_cache_utils.h"

#include <memory>
#include <string>
#include <string_view>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/proto/pjrt_abi_version.pb.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::MatchesRegex;
using ::testing::Ne;

// A runtime ABI version that only converts to the proto it was made from.
class FakeRuntimeAbiVersion final : public xla::PjRtRuntimeAbiVersion {
 public:
  explicit FakeRuntimeAbiVersion(xla::PjRtRuntimeAbiVersionProto proto)
      : proto_(std::move(proto)) {}

  absl::Status IsCompatibleWith(
      const xla::PjRtRuntimeAbiVersion&) const override {
    return absl::OkStatus();
  }
  absl::Status IsCompatibleWith(
      const xla::PjRtExecutableAbiVersion&) const override {
    return absl::OkStatus();
  }
  absl::StatusOr<xla::PjRtRuntimeAbiVersionProto> ToProto() const override {
    return proto_;
  }
  xla::PjRtPlatformId platform_id() const override { return proto_.platform(); }

 private:
  xla::PjRtRuntimeAbiVersionProto proto_;
};

// A client whose runtime ABI version query returns the given proto or error.
class FakePjRtClient final : public xla::PjRtClient {
 public:
  explicit FakePjRtClient(xla::PjRtRuntimeAbiVersionProto runtime_abi)
      : runtime_abi_(std::move(runtime_abi)) {}
  explicit FakePjRtClient(absl::Status runtime_abi_error)
      : runtime_abi_(std::move(runtime_abi_error)) {}

  int process_index() const override { return 0; }
  int device_count() const override { return 0; }
  int addressable_device_count() const override { return 0; }
  absl::Span<xla::PjRtDevice* const> devices() const override { return {}; }
  absl::Span<xla::PjRtDevice* const> addressable_devices() const override {
    return {};
  }
  absl::Span<xla::PjRtMemorySpace* const> memory_spaces() const override {
    return {};
  }
  xla::PjRtPlatformId platform_id() const override { return 0; }
  std::string_view platform_name() const override { return "fake"; }
  std::string_view platform_version() const override { return "fake"; }

  absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>>
  RuntimeAbiVersion() const override {
    if (!runtime_abi_.ok()) {
      return runtime_abi_.status();
    }
    return std::make_unique<FakeRuntimeAbiVersion>(*runtime_abi_);
  }

 private:
  absl::StatusOr<xla::PjRtRuntimeAbiVersionProto> runtime_abi_;
};

xla::PjRtRuntimeAbiVersionProto MakeAbiProto(std::string version) {
  xla::PjRtRuntimeAbiVersionProto proto;
  proto.set_version(std::move(version));
  return proto;
}

TEST(GetPjRtVersionTest, DiffersBetweenRuntimeAbiVersions) {
  // The version is binary data: v1 and v2 differ only after a NUL byte.
  const FakePjRtClient client_v1(MakeAbiProto(std::string("abi\0v1", 6)));
  const FakePjRtClient client_v1_again(MakeAbiProto(std::string("abi\0v1", 6)));
  const FakePjRtClient client_v2(MakeAbiProto(std::string("abi\0v2", 6)));

  TT_ASSERT_OK_AND_ASSIGN(const std::string version_v1,
                          GetPjRtVersion(client_v1));
  EXPECT_THAT(GetPjRtVersion(client_v1_again), IsOkAndHolds(version_v1));
  EXPECT_THAT(GetPjRtVersion(client_v2), IsOkAndHolds(Ne(version_v1)));
}

TEST(GetPjRtVersionTest, DiffersBetweenRuntimeAbiAndNone) {
  const FakePjRtClient client_with_abi(MakeAbiProto("abi"));
  // A plugin without the ABI-version extension reports "unimplemented".
  const FakePjRtClient client_without_abi(
      TT_ERROR(error::kPythonNotImplementedError) << "no ABI");

  TT_ASSERT_OK_AND_ASSIGN(const std::string version_with_abi,
                          GetPjRtVersion(client_with_abi));
  EXPECT_THAT(GetPjRtVersion(client_without_abi),
              IsOkAndHolds(Ne(version_with_abi)));
}

TEST(GetPjRtVersionTest, FailsIfRuntimeAbiQueryFails) {
  const FakePjRtClient client(TT_ERROR(error::kInternal) << "broken");

  EXPECT_THAT(GetPjRtVersion(client), StatusIs(error::kInternal));
}

TEST(FormatPjRtVersionTest, HandlesAbiSuccessUnimplementedAndError) {
  xla::PjRtRuntimeAbiVersionProto proto_v1 = MakeAbiProto("v1");
  proto_v1.set_platform(42);
  xla::PjRtRuntimeAbiVersionProto proto_v2 = MakeAbiProto("v2");
  proto_v2.set_platform(42);
  const absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> abi_v1 =
      std::make_unique<FakeRuntimeAbiVersion>(std::move(proto_v1));
  const absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> abi_v2 =
      std::make_unique<FakeRuntimeAbiVersion>(std::move(proto_v2));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::string formatted_v1,
      FormatPjRtVersion("test-platform", /*c_api_major_version=*/0,
                        /*c_api_minor_version=*/90, abi_v1));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string formatted_v2,
      FormatPjRtVersion("test-platform", /*c_api_major_version=*/0,
                        /*c_api_minor_version=*/90, abi_v2));
  EXPECT_THAT(formatted_v1,
              MatchesRegex("^test-platform\nC API version: 0\\.90\n"
                           "Runtime ABI fingerprint: [a-f0-9]{16}$"));
  EXPECT_NE(formatted_v1, formatted_v2);

  const absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>>
      unimplemented_abi =
          TT_ERROR(error::kPythonNotImplementedError) << "no abi";
  EXPECT_THAT(FormatPjRtVersion("test-platform", /*c_api_major_version=*/0,
                                /*c_api_minor_version=*/90, unimplemented_abi),
              IsOkAndHolds("test-platform\nC API version: 0.90\n"
                           "Runtime ABI fingerprint: unavailable"));

  const absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> error_abi =
      TT_ERROR(error::kInternal) << "abi failure";
  EXPECT_THAT(FormatPjRtVersion("test-platform", /*c_api_major_version=*/0,
                                /*c_api_minor_version=*/90, error_abi),
              StatusIs(error::kInternal, HasSubstr("abi failure")));
}

}  // namespace
}  // namespace torch_tpu
