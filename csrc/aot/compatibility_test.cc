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

#include "csrc/aot/compatibility.h"

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_builder.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu::aot {
namespace {

using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::HasSubstr;

RuntimeCompatibilityInfo SampleCompat() {
  return RuntimeCompatibilityInfo{
      .torchtpu_binary_version = 6,
      .pjrt_version = "TPU 1.0\nC API version: 0.90",
      .libtpu_version = "0.1.0",
      .xla_flags = "--xla_foo=1",
      .libtpu_init_args = "--tpu_bar=2",
      .target_device_kind = "TPU v5 lite",
      .num_devices = 1,
  };
}

TEST(CompatibilityTest, ExactMatchSucceeds) {
  const RuntimeCompatibilityInfo expected = SampleCompat();
  EXPECT_EQ(ValidateCompatibility(expected, expected), absl::OkStatus());
}

TEST(CompatibilityTest, IgnoresEmptyLibtpuVersionOnEitherSide) {
  RuntimeCompatibilityInfo expected = SampleCompat();
  RuntimeCompatibilityInfo actual = SampleCompat();
  actual.libtpu_version.clear();
  EXPECT_EQ(ValidateCompatibility(expected, actual), absl::OkStatus());

  expected.libtpu_version.clear();
  actual.libtpu_version = "0.1.0";
  EXPECT_EQ(ValidateCompatibility(expected, actual), absl::OkStatus());
}

TEST(CompatibilityTest, FailsClosedOnEmptyTargetDeviceKindOrZeroDevices) {
  RuntimeCompatibilityInfo expected = SampleCompat();
  expected.target_device_kind.clear();
  expected.num_devices = 0;
  const RuntimeCompatibilityInfo actual = SampleCompat();
  EXPECT_THAT(ValidateCompatibility(expected, actual),
              StatusIs(error::kFailedPrecondition,
                       AllOf(HasSubstr("target_device_kind"),
                             HasSubstr("num_devices"))));
}

TEST(CompatibilityTest, ReportsAllMismatches) {
  const RuntimeCompatibilityInfo expected = SampleCompat();
  RuntimeCompatibilityInfo actual = expected;
  actual.torchtpu_binary_version = 7;
  actual.pjrt_version = "TPU 2.0";
  actual.libtpu_version = "0.2.0";
  actual.xla_flags = "--xla_tpu_bf16=pred";
  actual.libtpu_init_args = "--tpu_f32_bar=3";
  actual.target_device_kind = "TPU v6e";
  actual.num_devices = 4;

  const absl::Status status = ValidateCompatibility(expected, actual);
  EXPECT_TRUE(internal::IsUserMessage(status));
  EXPECT_THAT(
      status,
      StatusIs(
          error::kFailedPrecondition,
          AllOf(HasSubstr("torchtpu_binary_version"), HasSubstr("pjrt_version"),
                HasSubstr("libtpu_version"), HasSubstr("xla_flags"),
                HasSubstr("libtpu_init_args"), HasSubstr("target_device_kind"),
                HasSubstr("num_devices"))));
}

}  // namespace
}  // namespace torch_tpu::aot
