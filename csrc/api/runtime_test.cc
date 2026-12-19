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

#include "csrc/api/runtime.h"

#include <cstdlib>

#include "ATen/core/TensorBody.h"
#include "ATen/ops/allclose.h"
#include "ATen/ops/full.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/match.h"
#include "c10/core/Device.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/error_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "torch/headeronly/core/DeviceType.h"

namespace torch_tpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(RuntimeTest, InitIdempotentShutdownAndReinit) {
  // Invalid libtpu_version fails cleanly and leaves the runtime uninitialized.
  EXPECT_THAT(Init({.libtpu_version = "not_a_version"}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected a valid PEP 440 version string")));

  ASSERT_EQ(Init({.libtpu_version = "999.0.0"}), absl::OkStatus());
  // Repeated Init() with matching or omitted libtpu_version is a no-op.
  ASSERT_EQ(Init(), absl::OkStatus());
  ASSERT_EQ(Init({.libtpu_version = "999.0.0"}), absl::OkStatus());

  // Initializing with a different libtpu_version before Shutdown() fails.
  EXPECT_THAT(Init({.libtpu_version = "999.0.1"}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected libtpu_version '999.0.0'")));

  // Verify c10 resolves "tpu" device strings without Python.
  const c10::Device device("tpu:0");
  EXPECT_EQ(device.type(), c10::DeviceType::PrivateUse1);
  EXPECT_EQ(device.index(), 0);

  // Verify basic ATen tensor allocation and H2D/D2H round-trip via pure C++.
  {
    at::Tensor cpu_in = at::full({2, 3}, 2.5f, at::kFloat);
    at::Tensor tpu_tensor = cpu_in.to(device);
    EXPECT_EQ(tpu_tensor.device().type(), c10::DeviceType::PrivateUse1);
    at::Tensor cpu_out = tpu_tensor.cpu();
    EXPECT_TRUE(at::allclose(cpu_in, cpu_out));
  }

  Shutdown();
  // Calling Shutdown() twice is safe.
  Shutdown();

  // MaterializationWorker and CompilationCache are process-lifetime once shut
  // down, so re-initializing returns FAILED_PRECONDITION.
  EXPECT_THAT(Init(), StatusIs(error::kFailedPrecondition,
                               HasSubstr("cannot initialize runtime after")));
}

TEST(RuntimeDeathTest, InitWithoutLibtpuVersionRejectsSubsequentVersionedInit) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        if (const absl::Status status = Init(); !status.ok()) {
          std::exit(1);
        }
        // Repeated Init() with unset libtpu_version remains idempotent.
        if (const absl::Status status = Init(); !status.ok()) {
          std::exit(2);
        }
        const absl::Status mismatch = Init({.libtpu_version = "999.0.0"});
        if (mismatch.code() != error::kInvalidArgument ||
            !absl::StrContains(
                mismatch.message(),
                "expected unset libtpu_version matching already-initialized "
                "runtime, got '999.0.0'")) {
          std::exit(3);
        }
        Shutdown();
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");
}

}  // namespace
}  // namespace torch_tpu
