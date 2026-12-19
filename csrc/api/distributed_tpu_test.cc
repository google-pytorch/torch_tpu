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

#include <array>
#include <string>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "ATen/core/ivalue_inl.h"
#include "ATen/ops/allclose.h"
#include "ATen/ops/full.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/api/distributed.h"
#include "csrc/api/runtime.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/thread_pool.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "torch/csrc/distributed/c10d/Backend.hpp"
#include "torch/csrc/distributed/c10d/FileStore.hpp"
#include "torch/csrc/distributed/c10d/GroupRegistry.hpp"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "torch/headeronly/core/DeviceType.h"
#include "tsl/platform/net.h"
#include "tsl/platform/path.h"

namespace torch_tpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(DistributedTpuApiTest, LifecycleStoreTimeoutDestroyAndShutdownHook) {
  ASSERT_EQ(Init(), absl::OkStatus());

  const std::string store_path =
      tsl::io::JoinPath(testing::TempDir(), "distributed_tpu_test.store");
  auto file_store = c10::make_intrusive<c10d::FileStore>(store_path, 1);
  const auto custom_timeout = absl::ToChronoMilliseconds(absl::Seconds(42));
  file_store->setTimeout(custom_timeout);

  // Register a process group backed by the caller-supplied store and verify
  // InitProcessGroup leaves the caller's store timeout untouched.
  {
    TT_ASSERT_OK_AND_ASSIGN(
        c10::intrusive_ptr<c10d::ProcessGroup> pg,
        InitProcessGroup({
            .group_name = "world",
            .rank = 0,
            .group_size = 1,
            .store =
                c10::static_intrusive_pointer_cast<c10d::Store>(file_store),
            .store_prefix = "world/",
            .timeout = absl::Seconds(10),
        }));
    ASSERT_NE(pg, nullptr);
    EXPECT_EQ(c10d::resolve_process_group("world"), pg);
    EXPECT_EQ(pg->getRank(), 0);
    EXPECT_EQ(pg->getSize(), 1);
    EXPECT_EQ(pg->getGroupName(), "world");
    EXPECT_TRUE(
        pg->getBackend(c10::DeviceType::PrivateUse1)->barrier()->wait());
    EXPECT_EQ(file_store->getTimeout(), custom_timeout);

    // Duplicate registration fails with ALREADY_EXISTS.
    EXPECT_THAT(InitProcessGroup({
                    .group_name = "world",
                    .rank = 0,
                    .group_size = 1,
                    .store = c10::static_intrusive_pointer_cast<c10d::Store>(
                        file_store),
                }),
                StatusIs(error::kAlreadyExists, HasSubstr("world")));
  }

  // DestroyProcessGroup unregisters and shuts down the group; a second call
  // returns NOT_FOUND.
  ASSERT_EQ(DestroyProcessGroup("world"), absl::OkStatus());
  EXPECT_THROW((void)c10d::resolve_process_group("world"), c10::Error);
  EXPECT_THAT(DestroyProcessGroup("world"),
              StatusIs(error::kNotFound, HasSubstr("world")));

  // Verify default TCPStore construction from MASTER_ADDR and MASTER_PORT,
  // group registration, metadata accessors, and single-rank barrier.
  SafeSetEnv<kMasterAddrEnvVar>("127.0.0.1");
  SafeSetEnv<kMasterPortEnvVar>(absl::StrCat(tsl::net::PickUnusedPortOrDie()));
  {
    TT_ASSERT_OK_AND_ASSIGN(c10::intrusive_ptr<c10d::ProcessGroup> tcp_pg,
                            InitProcessGroup({
                                .group_name = "tcp_world",
                                .rank = 0,
                                .group_size = 1,
                            }));
    ASSERT_NE(tcp_pg, nullptr);
    EXPECT_EQ(c10d::resolve_process_group("tcp_world"), tcp_pg);
    EXPECT_EQ(tcp_pg->getRank(), 0);
    EXPECT_EQ(tcp_pg->getSize(), 1);
    EXPECT_EQ(tcp_pg->getGroupName(), "tcp_world");
    EXPECT_TRUE(
        tcp_pg->getBackend(c10::DeviceType::PrivateUse1)->barrier()->wait());
    std::vector<at::Tensor> tpu_tensors{
        at::full({2}, 3.0f, at::TensorOptions().device("tpu:0"))};
    EXPECT_TRUE(tcp_pg->allreduce(tpu_tensors)->wait());
    EXPECT_TRUE(at::allclose(tpu_tensors[0].cpu(), at::full({2}, 3.0f)));
  }
  ASSERT_EQ(DestroyProcessGroup("tcp_world"), absl::OkStatus());
  EXPECT_THROW((void)c10d::resolve_process_group("tcp_world"), c10::Error);

  // Concurrent InitProcessGroup calls serialize ProcessGroupTpu construction
  // safely and both register functional process groups.
  {
    std::array<absl::StatusOr<c10::intrusive_ptr<c10d::ProcessGroup>>, 2> pgs;
    std::array<absl::Notification, 2> done;
    absl::Notification go;
    ThreadPool pool("pg_init", 2);
    for (int i = 0; i < 2; ++i) {
      pool.Schedule([&, i] {
        go.WaitForNotification();
        const std::string name = absl::StrCat("concurrent_pg_", i);
        pgs[i] = InitProcessGroup({
            .group_name = name,
            .rank = 0,
            .group_size = 1,
            .store =
                c10::static_intrusive_pointer_cast<c10d::Store>(file_store),
            .store_prefix = absl::StrCat(name, "/"),
        });
        done[i].Notify();
      });
    }
    go.Notify();
    for (int i = 0; i < 2; ++i) {
      done[i].WaitForNotification();
      TT_ASSERT_OK_AND_ASSIGN(c10::intrusive_ptr<c10d::ProcessGroup> pg,
                              pgs[i]);
      EXPECT_TRUE(
          pg->getBackend(c10::DeviceType::PrivateUse1)->barrier()->wait());
      ASSERT_EQ(DestroyProcessGroup(absl::StrCat("concurrent_pg_", i)),
                absl::OkStatus());
    }
  }

  // Register another group and verify Shutdown() automatically invokes the
  // DestroyAllProcessGroups shutdown hook while groups remain registered.
  {
    TT_ASSERT_OK_AND_ASSIGN(
        c10::intrusive_ptr<c10d::ProcessGroup> shutdown_pg,
        InitProcessGroup({
            .group_name = "shutdown_pg",
            .rank = 0,
            .group_size = 1,
            .store =
                c10::static_intrusive_pointer_cast<c10d::Store>(file_store),
            .store_prefix = "shutdown/",
        }));
    ASSERT_NE(shutdown_pg, nullptr);
    EXPECT_EQ(c10d::resolve_process_group("shutdown_pg"), shutdown_pg);
  }

  Shutdown();
  EXPECT_THROW((void)c10d::resolve_process_group("shutdown_pg"), c10::Error);

  // Calling InitProcessGroup after Shutdown() fails closed.
  EXPECT_THAT(InitProcessGroup(
                  {.group_name = "after_shutdown", .rank = 0, .group_size = 1}),
              StatusIs(error::kFailedPrecondition, HasSubstr("initialized")));
}

}  // namespace
}  // namespace torch_tpu
