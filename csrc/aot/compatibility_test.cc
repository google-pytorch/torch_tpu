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

#include <optional>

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
      .pjrt_version =
          "TPU 1.0\nC API version: 0.90\nRuntime ABI fingerprint: "
          "0123456789abcdef",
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

TEST(CompatibilityTest, DevicelessPjRtVersionMatchesLiveWhenBaseMatches) {
  RuntimeCompatibilityInfo expected = SampleCompat();
  expected.pjrt_version =
      "TFRT TPU v5 lite\nC API version: 0.90\n"
      "Runtime ABI fingerprint: unavailable";
  RuntimeCompatibilityInfo actual = SampleCompat();
  actual.pjrt_version =
      "TFRT TPU v5 lite\nC API version: 0.90\n"
      "Runtime ABI fingerprint: 0123456789abcdef";

  // Without explicit deviceless opt-in, "unavailable" must fail closed against
  // a live runtime ABI fingerprint.
  EXPECT_THAT(ValidateCompatibility(expected, actual),
              StatusIs(error::kFailedPrecondition, HasSubstr("pjrt_version")));
  EXPECT_EQ(ValidateCompatibility(expected, actual, /*rank=*/std::nullopt,
                                  AbiVersionPolicy::kAllowUnavailableExpected),
            absl::OkStatus());

  // Missing or empty ABI fingerprint lines on either side are always rejected,
  // even with kAllowUnavailableExpected.
  RuntimeCompatibilityInfo invalid_actual = actual;
  invalid_actual.pjrt_version = "TFRT TPU v5 lite\nC API version: 0.90";
  EXPECT_THAT(
      ValidateCompatibility(expected, invalid_actual, /*rank=*/std::nullopt,
                            AbiVersionPolicy::kAllowUnavailableExpected),
      StatusIs(error::kFailedPrecondition, HasSubstr("pjrt_version")));
  invalid_actual.pjrt_version =
      "TFRT TPU v5 lite\nC API version: 0.90\nRuntime ABI fingerprint: ";
  EXPECT_THAT(
      ValidateCompatibility(expected, invalid_actual, /*rank=*/std::nullopt,
                            AbiVersionPolicy::kAllowUnavailableExpected),
      StatusIs(error::kFailedPrecondition, HasSubstr("pjrt_version")));

  expected.pjrt_version = "TFRT TPU v5 lite\nC API version: 0.90";
  EXPECT_THAT(
      ValidateCompatibility(expected, actual, /*rank=*/std::nullopt,
                            AbiVersionPolicy::kAllowUnavailableExpected),
      StatusIs(error::kFailedPrecondition, HasSubstr("pjrt_version")));
  expected.pjrt_version =
      "TFRT TPU v5 lite\nC API version: 0.90\nRuntime ABI fingerprint: ";
  EXPECT_THAT(
      ValidateCompatibility(expected, actual, /*rank=*/std::nullopt,
                            AbiVersionPolicy::kAllowUnavailableExpected),
      StatusIs(error::kFailedPrecondition, HasSubstr("pjrt_version")));
}

TEST(CompatibilityTest, PjRtBaseAndConcreteAbiMismatchesFail) {
  RuntimeCompatibilityInfo expected = SampleCompat();
  expected.pjrt_version =
      "TFRT TPU v5 lite\nC API version: 0.90\n"
      "Runtime ABI fingerprint: unavailable";
  RuntimeCompatibilityInfo actual = SampleCompat();
  actual.pjrt_version =
      "TFRT TPU v6e\nC API version: 0.90\n"
      "Runtime ABI fingerprint: 0123456789abcdef";
  EXPECT_THAT(
      ValidateCompatibility(expected, actual, /*rank=*/std::nullopt,
                            AbiVersionPolicy::kAllowUnavailableExpected),
      StatusIs(error::kFailedPrecondition, HasSubstr("pjrt_version")));

  expected.pjrt_version =
      "TFRT TPU v5 lite\nC API version: 0.90\n"
      "Runtime ABI fingerprint: 0123456789abcdef";
  actual.pjrt_version =
      "TFRT TPU v5 lite\nC API version: 0.90\n"
      "Runtime ABI fingerprint: fedcba9876543210";
  EXPECT_THAT(ValidateCompatibility(expected, actual),
              StatusIs(error::kFailedPrecondition, HasSubstr("pjrt_version")));

  // Live package with concrete ABI fingerprint must fail closed if runtime
  // omits or reports an unavailable ABI fingerprint.
  actual.pjrt_version =
      "TFRT TPU v5 lite\nC API version: 0.90\n"
      "Runtime ABI fingerprint: unavailable";
  EXPECT_THAT(ValidateCompatibility(expected, actual),
              StatusIs(error::kFailedPrecondition, HasSubstr("pjrt_version")));
  actual.pjrt_version = "TFRT TPU v5 lite\nC API version: 0.90";
  EXPECT_THAT(ValidateCompatibility(expected, actual),
              StatusIs(error::kFailedPrecondition, HasSubstr("pjrt_version")));
}

TEST(CompatibilityTest, NormalizesRuntimeInjectedDistributedLibtpuInitArgs) {
  RuntimeCompatibilityInfo expected = SampleCompat();
  expected.libtpu_init_args = "";
  RuntimeCompatibilityInfo actual = SampleCompat();
  actual.libtpu_init_args =
      "--xla_tpu_use_enhanced_launch_barrier=false "
      "--slicebuilder_use_insecure_grpc=true "
      "--undefok=slicebuilder_use_insecure_grpc";
  EXPECT_EQ(ValidateCompatibility(expected, actual), absl::OkStatus());

  expected.libtpu_init_args = "--tpu_bar=2 --undefok=custom_flag";
  actual.libtpu_init_args =
      "--tpu_bar=2 --undefok=custom_flag,slicebuilder_use_insecure_grpc "
      "--xla_tpu_use_enhanced_launch_barrier=false "
      "--slicebuilder_use_insecure_grpc=true";
  EXPECT_EQ(ValidateCompatibility(expected, actual), absl::OkStatus());

  expected.libtpu_init_args = "--tpu_bar=2 -undefok=custom_flag";
  EXPECT_EQ(ValidateCompatibility(expected, actual), absl::OkStatus());

  expected.libtpu_init_args = "--slicebuilder_use_insecure_grpc=false";
  actual.libtpu_init_args =
      "--xla_tpu_use_enhanced_launch_barrier=false "
      "--slicebuilder_use_insecure_grpc=true";
  EXPECT_THAT(
      ValidateCompatibility(expected, actual),
      StatusIs(error::kFailedPrecondition, HasSubstr("libtpu_init_args")));
}

TEST(CompatibilityTest, MatchesExpandedRankPlaceholderInFlagsAndInitArgs) {
  RuntimeCompatibilityInfo expected = SampleCompat();
  expected.xla_flags = "--xla_dump_to=/tmp/aot_${RANK} --xla_foo=1";
  expected.libtpu_init_args = "--tpu_dump=/tmp/tpu_${RANK}";

  RuntimeCompatibilityInfo actual = SampleCompat();
  actual.xla_flags = "--xla_dump_to=/tmp/aot_3 --xla_foo=1";
  actual.libtpu_init_args =
      "--tpu_dump=/tmp/tpu_3 --xla_tpu_use_enhanced_launch_barrier=false "
      "--slicebuilder_use_insecure_grpc=true "
      "--undefok=slicebuilder_use_insecure_grpc";

  EXPECT_EQ(ValidateCompatibility(expected, actual, /*rank=*/3),
            absl::OkStatus());
  // Symmetric case: expanded manifest compared against pre-expansion live
  // runtime template matches on the same rank and rejects a different rank.
  EXPECT_EQ(ValidateCompatibility(actual, expected, /*rank=*/3),
            absl::OkStatus());
  EXPECT_THAT(
      ValidateCompatibility(actual, expected, /*rank=*/2),
      StatusIs(error::kFailedPrecondition,
               AllOf(HasSubstr("xla_flags"), HasSubstr("libtpu_init_args"))));
  // Pre-expansion template against pre-expansion template matches across ranks.
  EXPECT_EQ(ValidateCompatibility(expected, expected, /*rank=*/1),
            absl::OkStatus());
  // Genuine non-rank flag change must fail even when `${RANK}` matches.
  RuntimeCompatibilityInfo changed_flag = actual;
  changed_flag.xla_flags = "--xla_dump_to=/tmp/aot_3 --xla_foo=2";
  EXPECT_THAT(ValidateCompatibility(expected, changed_flag, /*rank=*/3),
              StatusIs(error::kFailedPrecondition, HasSubstr("xla_flags")));
  EXPECT_THAT(
      ValidateCompatibility(expected, actual, /*rank=*/2),
      StatusIs(error::kFailedPrecondition,
               AllOf(HasSubstr("xla_flags"), HasSubstr("libtpu_init_args"))));
}

}  // namespace
}  // namespace torch_tpu::aot
