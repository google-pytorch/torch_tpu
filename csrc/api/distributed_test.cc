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

#include "csrc/api/distributed.h"

#include <cstdint>
#include <cstdlib>
#include <optional>
#include <string>

#include "ATen/core/ivalue_inl.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/synchronization/notification.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/api/runtime.h"
#include "csrc/api/runtime_internal.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/thread_pool.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "torch/csrc/distributed/c10d/HashStore.hpp"
#include "torch/csrc/distributed/c10d/Store.hpp"

namespace torch_tpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(DistributedApiTest, RejectsInvalidOptions) {
  EXPECT_THAT(InitProcessGroup({.group_name = "", .rank = 0, .group_size = 1}),
              StatusIs(error::kInvalidArgument, HasSubstr("group_name")));

  EXPECT_THAT(InitProcessGroup({.group_name = "0", .rank = 0, .group_size = 0}),
              StatusIs(error::kInvalidArgument, HasSubstr("group_size")));

  // Default-initialized options omit required rank/group_size and must fail.
  EXPECT_THAT(InitProcessGroup({}),
              StatusIs(error::kInvalidArgument, HasSubstr("group_size")));

  EXPECT_THAT(
      InitProcessGroup({.group_name = "0", .rank = -1, .group_size = 2}),
      StatusIs(error::kInvalidArgument, HasSubstr("rank")));

  EXPECT_THAT(InitProcessGroup({.group_name = "0", .rank = 2, .group_size = 2}),
              StatusIs(error::kInvalidArgument, HasSubstr("rank")));

  // Timeout boundary validation: zero, negative, sub-millisecond, infinite,
  // and overflowing durations must all be rejected.
  for (const absl::Duration bad_timeout : {
           absl::ZeroDuration(),
           absl::Seconds(-1),
           absl::Microseconds(500),
           absl::InfiniteDuration(),
           absl::Hours(24 * 365 * 300),
       }) {
    EXPECT_THAT(InitProcessGroup({.group_name = "0",
                                  .rank = 0,
                                  .group_size = 1,
                                  .timeout = bad_timeout}),
                StatusIs(error::kInvalidArgument, HasSubstr("timeout")));
  }
}

TEST(DistributedApiTest, RejectsCallBeforeRuntimeInit) {
  EXPECT_THAT(InitProcessGroup({.group_name = "0", .rank = 0, .group_size = 1}),
              StatusIs(error::kFailedPrecondition, HasSubstr("initialized")));
}

TEST(DistributedApiTest, DestroyProcessGroupAndDestroyAllIdempotent) {
  EXPECT_THAT(DestroyProcessGroup(""),
              StatusIs(error::kInvalidArgument, HasSubstr("group_name")));
  EXPECT_THAT(DestroyProcessGroup("missing_pg"),
              StatusIs(error::kNotFound, HasSubstr("missing_pg")));

  DestroyAllProcessGroups();
  DestroyAllProcessGroups();
}

TEST(DistributedApiDeathTest, ValidatesMasterEnvVarsAndTcpStoreErrors) {
  EXPECT_EXIT(
      {
        SafeSetEnv<kMasterAddrEnvVar>("");
        if (!Init().ok()) {
          std::_Exit(2);
        }
        const auto status =
            InitProcessGroup(
                {.group_name = "empty_addr", .rank = 0, .group_size = 1})
                .status();
        std::_Exit(status.code() == error::kInvalidArgument &&
                           absl::StrContains(status.message(), "MASTER_ADDR")
                       ? 0
                       : 1);
      },
      testing::ExitedWithCode(0), "");

  EXPECT_EXIT(
      {
        SafeSetEnv<kMasterAddrEnvVar>("127.0.0.1");
        SafeSetEnv<kMasterPortEnvVar>("0");
        if (!Init().ok()) {
          std::_Exit(2);
        }
        const auto status =
            InitProcessGroup(
                {.group_name = "zero_port", .rank = 0, .group_size = 1})
                .status();
        std::_Exit(status.code() == error::kInvalidArgument &&
                           absl::StrContains(status.message(), "MASTER_PORT")
                       ? 0
                       : 1);
      },
      testing::ExitedWithCode(0), "");

  EXPECT_EXIT(
      {
        SafeSetEnv<kMasterAddrEnvVar>("127.0.0.1");
        SafeSetEnv<kMasterPortEnvVar>("65536");
        if (!Init().ok()) {
          std::_Exit(2);
        }
        const auto status =
            InitProcessGroup(
                {.group_name = "high_port", .rank = 0, .group_size = 1})
                .status();
        std::_Exit(status.code() == error::kInvalidArgument &&
                           absl::StrContains(status.message(), "MASTER_PORT")
                       ? 0
                       : 1);
      },
      testing::ExitedWithCode(0), "");

  EXPECT_EXIT(
      {
        SafeSetEnv<kMasterAddrEnvVar>("127.0.0.1");
        SafeSetEnv<kMasterPortEnvVar>("1");
        if (!Init().ok()) {
          std::_Exit(2);
        }
        const auto status =
            InitProcessGroup({
                                 .group_name = "bad_tcp",
                                 .rank = 1,
                                 .group_size = 2,
                                 .timeout = absl::Milliseconds(200),
                             })
                .status();
        std::_Exit(status.code() == error::kUnavailable &&
                           absl::StrContains(status.message(), "TCPStore")
                       ? 0
                       : 1);
      },
      testing::ExitedWithCode(0), "");

  EXPECT_EXIT(
      {
        if (internal::ScopedRuntimeOperation::TryAcquire().has_value()) {
          std::_Exit(2);
        }
        if (!Init().ok()) {
          std::_Exit(3);
        }
        std::optional<internal::ScopedRuntimeOperation> guard =
            internal::ScopedRuntimeOperation::TryAcquire();
        if (!guard.has_value()) {
          std::_Exit(4);
        }
        absl::Notification shutdown_started;
        absl::Notification shutdown_finished;
        ThreadPool pool("rt_guard", 1);
        pool.Schedule([&] {
          shutdown_started.Notify();
          Shutdown();
          shutdown_finished.Notify();
        });
        shutdown_started.WaitForNotification();
        while (internal::IsRuntimeInitialized()) {
          absl::SleepFor(absl::Milliseconds(1));
        }
        if (shutdown_finished.HasBeenNotified() ||
            internal::ScopedRuntimeOperation::TryAcquire().has_value()) {
          std::_Exit(5);
        }
        guard.reset();
        shutdown_finished.WaitForNotification();
        if (internal::ScopedRuntimeOperation::TryAcquire().has_value()) {
          std::_Exit(6);
        }
        std::_Exit(0);
      },
      testing::ExitedWithCode(0), "");

  // Concurrent InitProcessGroup() calls are rejected with FAILED_PRECONDITION
  // rather than blocking into an arbitrary local order across ranks.
  const auto test_concurrent_rejection = []() {
    class BlockingAddStore final : public c10d::HashStore {
     public:
      BlockingAddStore(absl::Notification* entered, absl::Notification* release)
          : entered_(entered), release_(release) {}

      int64_t add(const std::string& /*key*/, int64_t /*value*/) override {
        entered_->Notify();
        release_->WaitForNotification();
        TORCH_CHECK(false, "injected store abort");  // Simulates store error.
      }

     private:
      absl::Notification* entered_;
      absl::Notification* release_;
    };

    if (!Init().ok()) {
      std::_Exit(2);
    }
    absl::Notification entered;
    absl::Notification release;
    absl::Notification worker_done;
    auto blocking_store =
        c10::make_intrusive<BlockingAddStore>(&entered, &release);
    auto other_store = c10::make_intrusive<c10d::HashStore>();
    absl::Status worker_status;

    ThreadPool pool("pg_concur", 1);
    pool.Schedule([&] {
      worker_status =
          InitProcessGroup(
              {
                  .group_name = "first_pg",
                  .rank = 0,
                  .group_size = 1,
                  .store = c10::static_intrusive_pointer_cast<c10d::Store>(
                      blocking_store),
              })
              .status();
      worker_done.Notify();
    });
    entered.WaitForNotification();

    const absl::Status concurrent_status =
        InitProcessGroup(
            {
                .group_name = "second_pg",
                .rank = 0,
                .group_size = 1,
                .store = c10::static_intrusive_pointer_cast<c10d::Store>(
                    other_store),
            })
            .status();
    release.Notify();
    worker_done.WaitForNotification();

    if (concurrent_status.code() != error::kFailedPrecondition ||
        !absl::StrContains(concurrent_status.message(),
                           "concurrent InitProcessGroup calls")) {
      std::_Exit(3);
    }
    if (worker_status.code() != error::kUnavailable ||
        !absl::StrContains(worker_status.message(), "injected store abort")) {
      std::_Exit(4);
    }
    std::_Exit(0);
  };
  EXPECT_EXIT(test_concurrent_rejection(), testing::ExitedWithCode(0), "");
}

}  // namespace
}  // namespace torch_tpu
