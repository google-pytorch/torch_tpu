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

#include <unistd.h>

#include <cstdlib>
#include <string>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/tpu_hardware.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using absl_testing::IsOkAndHolds;
using absl_testing::StatusIs;
using testing::ExitedWithCode;
using testing::HasSubstr;

class PjRtInitTest : public testing::Test {
 protected:
  void TearDown() override {
    // Hooks outlive Shutdown(), and Shutdown() is a no-op in a "bad fork";
    // clear them first.
    PjrtBackend::GetInstance().SetPjRtInitializationOptions({});
    PjrtBackend::GetInstance().Shutdown();
  }
};

// Initializes the PJRT TPU backend in single-device mode, verifies that the
// runtime sees 1 addressable and 1 global device, and shuts down the backend.
void VerifySingleDevicePjRtInit() {
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});
  ASSERT_EQ(PjrtBackend::GetInstance().EnsureInitialized(), absl::OkStatus());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtClient * client,
                          PjrtBackend::GetInstance().GetClient());
  ASSERT_NE(client, nullptr);
  EXPECT_EQ(client->addressable_device_count(), 1);
  TT_ASSERT_OK_AND_ASSIGN(int device_count,
                          PjrtBackend::GetInstance().GetGlobalDeviceCount());
  EXPECT_EQ(device_count, 1);
  EXPECT_THAT(PjrtBackend::GetInstance().GetWorldSize(), IsOkAndHolds(1));
  EXPECT_THAT(PjrtBackend::GetInstance().IsVirtualMultiHost(),
              IsOkAndHolds(false));
  PjrtBackend::GetInstance().Shutdown();
}

void SetSingleHostDistributedEnvVars(const char* world_size) {
  setenv(kRankEnvVar, "0", /*overwrite=*/1);
  setenv(kLocalRankEnvVar, "0", /*overwrite=*/1);
  setenv(kWorldSizeEnvVar, world_size, /*overwrite=*/1);
  setenv(kMasterAddrEnvVar, "127.0.0.1", /*overwrite=*/1);
  setenv(kMasterPortEnvVar, "29500", /*overwrite=*/1);
  setenv(kTorchTpuSlicebuilderAddressesEnvVar, "127.0.0.1:54321",
         /*overwrite=*/1);
  const std::string topology = GetSingleDeviceTpuBoundsString();
  setenv(kTorchTpuTopologyEnvVar, topology.c_str(), /*overwrite=*/1);
}

TEST(PjRtInitDeathTest,
     EnsureInitializedSucceedsWhenWorldSizeIsOneWithoutDistEnvVars) {
  EXPECT_EXIT(
      {
        setenv(kWorldSizeEnvVar, "1", /*overwrite=*/1);
        unsetenv(kTorchTpuSlicebuilderAddressesEnvVar);
        unsetenv(kTorchTpuTopologyEnvVar);
        unsetenv(kTorchTpuInternalVirtualMultiHostEnvVar);
        VerifySingleDevicePjRtInit();
        _exit(testing::Test::HasFailure() ? 1 : 0);
      },
      ExitedWithCode(0), "");
}

TEST(PjRtInitDeathTest,
     EnsureInitializedSucceedsWhenWorldSizeIsUnsetWithoutDistEnvVars) {
  EXPECT_EXIT(
      {
        unsetenv(kWorldSizeEnvVar);
        unsetenv(kTorchTpuSlicebuilderAddressesEnvVar);
        unsetenv(kTorchTpuTopologyEnvVar);
        unsetenv(kTorchTpuInternalVirtualMultiHostEnvVar);
        VerifySingleDevicePjRtInit();
        _exit(testing::Test::HasFailure() ? 1 : 0);
      },
      ExitedWithCode(0), "");
}

TEST(PjRtInitDeathTest,
     EnsureInitializedReportsNonVirtualStateWhenVirtualMultiHostDisabled) {
  EXPECT_EXIT(
      {
        setenv(kWorldSizeEnvVar, "1", /*overwrite=*/1);
        setenv(kTorchTpuInternalVirtualMultiHostEnvVar, "0", /*overwrite=*/1);
        unsetenv(kTorchTpuSlicebuilderAddressesEnvVar);
        unsetenv(kTorchTpuTopologyEnvVar);
        VerifySingleDevicePjRtInit();
        _exit(testing::Test::HasFailure() ? 1 : 0);
      },
      ExitedWithCode(0), "");
}

TEST(PjRtInitDeathTest, EnsureInitializedSetsVirtualMultiHostStateWhenEnabled) {
  EXPECT_EXIT(
      {
        SetSingleHostDistributedEnvVars("2");
        setenv(kTorchTpuInternalVirtualMultiHostEnvVar, "1", /*overwrite=*/1);
        PjrtBackend::GetInstance().SetPjRtInitializationOptions(
            {.device_type = "tpu"});
        ASSERT_EQ(PjrtBackend::GetInstance().EnsureInitialized(),
                  absl::OkStatus());
        EXPECT_THAT(PjrtBackend::GetInstance().GetGlobalDeviceCount(),
                    IsOkAndHolds(1));
        EXPECT_THAT(PjrtBackend::GetInstance().GetWorldSize(), IsOkAndHolds(2));
        EXPECT_THAT(PjrtBackend::GetInstance().IsVirtualMultiHost(),
                    IsOkAndHolds(true));
        PjrtBackend::GetInstance().Shutdown();
        _exit(testing::Test::HasFailure() ? 1 : 0);
      },
      ExitedWithCode(0), "");
}

TEST(PjRtInitDeathTest,
     EnsureInitializedRejectsOversizedWorldWhenVirtualMultiHostDisabled) {
  EXPECT_EXIT(
      {
        SetSingleHostDistributedEnvVars("2");
        setenv(kTorchTpuInternalVirtualMultiHostEnvVar, "0", /*overwrite=*/1);
        PjrtBackend::GetInstance().SetPjRtInitializationOptions(
            {.device_type = "tpu"});
        EXPECT_THAT(
            PjrtBackend::GetInstance().EnsureInitialized(),
            StatusIs(error::kInvalidArgument,
                     HasSubstr(kTorchTpuInternalVirtualMultiHostEnvVar)));
        EXPECT_THAT(PjrtBackend::GetInstance().GetWorldSize(),
                    StatusIs(error::kInvalidArgument));
        EXPECT_THAT(PjrtBackend::GetInstance().IsVirtualMultiHost(),
                    StatusIs(error::kInvalidArgument));
        PjrtBackend::GetInstance().Shutdown();
        _exit(testing::Test::HasFailure() ? 1 : 0);
      },
      ExitedWithCode(0), "");
}

TEST_F(PjRtInitTest, InitializePjRtIsLazy) {
  ASSERT_FALSE(PjrtBackend::GetInstance().IsInitialized());

  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});
  EXPECT_FALSE(PjrtBackend::GetInstance().IsInitialized());

  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtClient * client,
                          PjrtBackend::GetInstance().GetClient());
  EXPECT_NE(client, nullptr);
  EXPECT_TRUE(PjrtBackend::GetInstance().IsInitialized());
  EXPECT_NE(std::getenv(kTpuPremappedBufferSizeEnvVar), nullptr);
}

TEST_F(PjRtInitTest, GetClientAndGetDeviceSucceedAfterInit) {
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});

  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtClient * client,
                          PjrtBackend::GetInstance().GetClient());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtDevice * device,
                          PjrtBackend::GetInstance().GetDevice());
  ASSERT_NE(client, nullptr);
  ASSERT_NE(device, nullptr);
  EXPECT_EQ(device->client(), client);
}

TEST_F(PjRtInitTest, GetDefaultLayoutMatchesClient) {
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtClient * client,
                          PjrtBackend::GetInstance().GetClient());
  TT_ASSERT_OK_AND_ASSIGN(const xla::Layout expected,
                          client->GetDefaultLayout(xla::BF16, {16, 128}));
  EXPECT_THAT(PjrtBackend::GetInstance().GetDefaultLayout(xla::BF16, {16, 128}),
              IsOkAndHolds(expected));
}

TEST_F(PjRtInitTest, GetClientAndGetDeviceFailForUnsupportedDeviceType) {
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "unsupported"});

  EXPECT_FALSE(PjrtBackend::GetInstance().GetClient().ok());
  EXPECT_FALSE(PjrtBackend::GetInstance().GetDevice().ok());
  EXPECT_FALSE(PjrtBackend::GetInstance().IsInitialized());
}

TEST_F(PjRtInitTest, InitializePjRtSetsCorrectDeviceCount) {
  ASSERT_FALSE(PjrtBackend::GetInstance().IsInitialized());

  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});

  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtClient * client,
                          PjrtBackend::GetInstance().GetClient());
  EXPECT_NE(client, nullptr);
  EXPECT_TRUE(PjrtBackend::GetInstance().IsInitialized());

  TT_ASSERT_OK_AND_ASSIGN(int device_count,
                          PjrtBackend::GetInstance().GetGlobalDeviceCount());
  EXPECT_EQ(device_count, 1);
}

TEST_F(PjRtInitTest, BadForkCheckerPreventsAccessAfterInit) {
  ASSERT_FALSE(PjrtBackend::GetInstance().IsInitialized());

  static bool in_bad_fork = false;
  in_bad_fork = false;
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu", .bad_fork_checker = []() { return in_bad_fork; }});

  ASSERT_EQ(PjrtBackend::GetInstance().EnsureInitialized(), absl::OkStatus());
  EXPECT_TRUE(PjrtBackend::GetInstance().IsInitialized());

  // Simulate fork in child after parent already initialized.
  in_bad_fork = true;
  EXPECT_TRUE(PjrtBackend::GetInstance().IsInBadFork());
  EXPECT_FALSE(PjrtBackend::GetInstance().IsInitialized());
  EXPECT_FALSE(PjrtBackend::GetInstance().GetClient().ok());
  EXPECT_FALSE(PjrtBackend::GetInstance().GetDevice().ok());
  EXPECT_THAT(
      PjrtBackend::GetInstance().EnsureInitialized(),
      StatusIs(error::kFailedPrecondition, HasSubstr("forked subprocess")));
}

TEST_F(PjRtInitTest, OnInitializedHookIsInvoked) {
  ASSERT_FALSE(PjrtBackend::GetInstance().IsInitialized());

  static bool hook_called = false;
  hook_called = false;
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu",
       .bad_fork_checker = nullptr,
       .on_initialized_hook = []() { hook_called = true; }});

  EXPECT_FALSE(hook_called);
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtClient * client,
                          PjrtBackend::GetInstance().GetClient());
  EXPECT_NE(client, nullptr);
  EXPECT_TRUE(hook_called);
  EXPECT_TRUE(PjrtBackend::GetInstance().IsInitialized());
}

TEST_F(PjRtInitTest, SingleSliceInitDoesNotSetSkipMegascaleEnvVar) {
  unsetenv(kSkipMegascalePjrtClientEnvVar);
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});

  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtClient * client,
                          PjrtBackend::GetInstance().GetClient());
  ASSERT_NE(client, nullptr);
  EXPECT_EQ(std::getenv(kSkipMegascalePjrtClientEnvVar), nullptr);
}

}  // namespace
}  // namespace torch_tpu
