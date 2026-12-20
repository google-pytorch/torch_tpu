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

#include <string>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/core/ivalue_inl.h"
#include "ATen/ops/allclose.h"
#include "ATen/ops/full.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "c10/core/Device.h"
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
#include "torch/csrc/distributed/c10d/FileStore.hpp"
#include "torch/csrc/distributed/c10d/GroupRegistry.hpp"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "torch/csrc/distributed/c10d/Types.hpp"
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
    // Both default pg->barrier() and explicit TPU BarrierOptions::device work
    // on the public c10d::ProcessGroup handle without a CPU backend.
    EXPECT_TRUE(pg->barrier()->wait());
    c10d::BarrierOptions tpu_barrier_opts;
    tpu_barrier_opts.device = c10::Device(c10::DeviceType::PrivateUse1, 0);
    EXPECT_TRUE(pg->barrier(tpu_barrier_opts)->wait());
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
    EXPECT_TRUE(tcp_pg->barrier()->wait());
    std::vector<at::Tensor> tpu_tensors{
        at::full({2}, 3.0f, at::TensorOptions().device("tpu:0"))};
    EXPECT_TRUE(tcp_pg->allreduce(tpu_tensors)->wait());
    EXPECT_TRUE(at::allclose(tpu_tensors[0].cpu(), at::full({2}, 3.0f)));
  }
  ASSERT_EQ(DestroyProcessGroup("tcp_world"), absl::OkStatus());
  EXPECT_THROW((void)c10d::resolve_process_group("tcp_world"), c10::Error);

  // Multiple sequential groups sharing one store with empty store_prefix get
  // isolated namespaces and destroy/recreate increments generation cleanly.
  for (int gen = 0; gen < 2; ++gen) {
    TT_ASSERT_OK_AND_ASSIGN(
        c10::intrusive_ptr<c10d::ProcessGroup> pg_a,
        InitProcessGroup({
            .group_name = "shared_a",
            .rank = 0,
            .group_size = 1,
            .store =
                c10::static_intrusive_pointer_cast<c10d::Store>(file_store),
        }));
    TT_ASSERT_OK_AND_ASSIGN(
        c10::intrusive_ptr<c10d::ProcessGroup> pg_b,
        InitProcessGroup({
            .group_name = "shared_b",
            .rank = 0,
            .group_size = 1,
            .store =
                c10::static_intrusive_pointer_cast<c10d::Store>(file_store),
        }));
    EXPECT_TRUE(pg_a->barrier()->wait());
    EXPECT_TRUE(pg_b->barrier()->wait());
    pg_a.reset();
    pg_b.reset();
    ASSERT_EQ(DestroyProcessGroup("shared_a"), absl::OkStatus());
    ASSERT_EQ(DestroyProcessGroup("shared_b"), absl::OkStatus());
  }

  // Register two groups and race DestroyProcessGroup("shutdown_race_pg")
  // against Shutdown() (which invokes DestroyAllProcessGroups before tearing
  // down PjrtBackend) to verify serialized teardown with zero UAF/crashes.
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
    TT_ASSERT_OK_AND_ASSIGN(
        c10::intrusive_ptr<c10d::ProcessGroup> shutdown_race_pg,
        InitProcessGroup({
            .group_name = "shutdown_race_pg",
            .rank = 0,
            .group_size = 1,
            .store =
                c10::static_intrusive_pointer_cast<c10d::Store>(file_store),
            .store_prefix = "shutdown_race/",
        }));
    ASSERT_NE(shutdown_race_pg, nullptr);
    EXPECT_EQ(c10d::resolve_process_group("shutdown_race_pg"),
              shutdown_race_pg);
  }

  absl::Status race_status;
  absl::Notification destroy_started;
  {
    ThreadPool destroy_pool("pg_destroy", 1);
    destroy_pool.Schedule([&] {
      destroy_started.Notify();
      race_status = DestroyProcessGroup("shutdown_race_pg");
    });
    destroy_started.WaitForNotification();
    Shutdown();
  }
  EXPECT_TRUE(race_status.ok() || race_status.code() == error::kNotFound)
      << race_status;
  EXPECT_THROW((void)c10d::resolve_process_group("shutdown_pg"), c10::Error);
  EXPECT_THROW((void)c10d::resolve_process_group("shutdown_race_pg"),
               c10::Error);

  // Calling InitProcessGroup after Shutdown() fails closed.
  EXPECT_THAT(InitProcessGroup(
                  {.group_name = "after_shutdown", .rank = 0, .group_size = 1}),
              StatusIs(error::kFailedPrecondition, HasSubstr("initialized")));
}

}  // namespace
}  // namespace torch_tpu
