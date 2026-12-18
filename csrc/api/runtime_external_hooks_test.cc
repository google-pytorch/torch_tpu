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

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "c10/core/DeviceType.h"
#include "csrc/api/runtime.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/libtpu_version.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(RuntimeExternalHooksTest, PreservesExistingOptionsAndSkipsTeardown) {
  c10::register_privateuse1_backend("tpu");
  ASSERT_EQ(AddTpuHooks(), absl::OkStatus());
  SetLibtpuVersion("999.0.0");

  auto fake_fork_checker = []() -> bool { return true; };
  PjrtBackend::GetInstance().SetPjRtInitializationOptions({
      .device_type = "tpu",
      .bad_fork_checker = fake_fork_checker,
  });
  CompilationCache::GetInstance().SetOptions({.cache_only = true});

  // Conflicting libtpu_version is rejected before attaching.
  EXPECT_THAT(Init({.libtpu_version = "999.0.1"}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected libtpu_version '999.0.0'")));

  ASSERT_EQ(Init({.libtpu_version = "999.0.0"}), absl::OkStatus());
  // Existing PJRT fork checker must not be overwritten when hooks were
  // already registered externally.
  EXPECT_TRUE(PjrtBackend::GetInstance().IsInBadFork());

  // Shutdown() must detach and leave shared singletons intact when Init() did
  // not own runtime initialization.
  Shutdown();
  EXPECT_TRUE(PjrtBackend::GetInstance().IsInBadFork());

  // Re-attaching while the external owner remains active succeeds and continues
  // to preserve external options and version validation.
  EXPECT_THAT(Init({.libtpu_version = "999.0.1"}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected libtpu_version '999.0.0'")));
  ASSERT_EQ(Init({.libtpu_version = "999.0.0"}), absl::OkStatus());
  EXPECT_TRUE(PjrtBackend::GetInstance().IsInBadFork());
  Shutdown();
  EXPECT_TRUE(PjrtBackend::GetInstance().IsInBadFork());
  CompilationCache::ShutDown();
}

}  // namespace
}  // namespace torch_tpu
