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

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/core/ivalue_inl.h"
#include "ATen/ops/allclose.h"
#include "ATen/ops/empty.h"
#include "ATen/ops/full.h"
#include "ATen/ops/tensor.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/ScalarType.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/api/distributed.h"
#include "csrc/api/runtime.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/tpu_hardware.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "torch/csrc/distributed/c10d/TCPStore.hpp"
#include "torch/csrc/distributed/c10d/Types.hpp"
#include "torch/headeronly/core/DeviceType.h"
#include "tsl/platform/net.h"
#include "xla/tsl/platform/subprocess.h"

namespace torch_tpu {
namespace {

using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

constexpr char kWorkerEnv[] = "TORCH_TPU_DIST_SPMD_TEST_WORKER";

std::vector<int> PickDistinctUnusedPortsOrDie(const int count) {
  absl::flat_hash_set<int> seen;
  std::vector<int> ports;
  ports.reserve(count);
  while (static_cast<int>(ports.size()) < count) {
    const int port = tsl::net::PickUnusedPortOrDie();
    if (seen.insert(port).second) {
      ports.push_back(port);
    }
  }
  return ports;
}

absl::StatusOr<std::unique_ptr<tsl::SubProcess>> StartWorkerSubProcess(
    const std::string_view program,
    const std::vector<std::pair<std::string, std::string>>& env_overrides) {
  tsl::SubProcess::EnvMap env;
  for (char** envp = environ; envp != nullptr && *envp != nullptr; ++envp) {
    const std::string_view entry(*envp);
    const size_t eq_pos = entry.find('=');
    if (eq_pos == std::string_view::npos) {
      continue;
    }
    const std::string_view key = entry.substr(0, eq_pos);
    if (key == "GUNIT_OUTPUT" || key == "TEST_INFRASTRUCTURE_FAILURE_FILE" ||
        key == "TEST_LOGSPLITTER_OUTPUT_FILE" ||
        key == "TEST_PREMATURE_EXIT_FILE" ||
        key == "TEST_UNUSED_RUNFILES_LOG_FILE" ||
        key == "TEST_WARNINGS_OUTPUT_FILE" || key == "XML_OUTPUT_FILE") {
      continue;
    }
    env.insert_or_assign(std::string(key),
                         std::string(entry.substr(eq_pos + 1)));
  }
  for (const auto& [key, value] : env_overrides) {
    env.insert_or_assign(key, value);
  }

  auto worker = std::make_unique<tsl::SubProcess>();
  worker->SetChannelAction(tsl::CHAN_STDOUT, tsl::ACTION_DUPPARENT);
  worker->SetChannelAction(tsl::CHAN_STDERR, tsl::ACTION_DUPPARENT);
  worker->SetProgram(std::string(program), {std::string(program)});
  worker->SetEnviron(env);
  if (!worker->Start()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=test utility function
               error::kInternal)
           << "failed to start worker subprocess: " << program;
  }
  return worker;
}

void KillAndReapWorkers(
    absl::Span<const std::unique_ptr<tsl::SubProcess>> workers,
    const std::vector<bool>& done) {
  for (size_t i = 0; i < workers.size(); ++i) {
    if (!done[i] && workers[i] != nullptr) {
      workers[i]->Kill(SIGKILL);
    }
  }
  for (size_t i = 0; i < workers.size(); ++i) {
    if (!done[i] && workers[i] != nullptr) {
      workers[i]->Wait();
    }
  }
}

absl::Status ReapWorkers(
    absl::Span<const std::unique_ptr<tsl::SubProcess>> workers,
    const absl::Duration timeout) {
  std::vector<bool> done(workers.size(), false);
  size_t remaining = workers.size();
  const absl::Time deadline = absl::Now() + timeout;

  while (remaining > 0) {
    for (size_t i = 0; i < workers.size(); ++i) {
      if (done[i] || workers[i] == nullptr || workers[i]->CheckRunning()) {
        continue;
      }
      done[i] = true;
      --remaining;
      if (!workers[i]->exit_normal() || workers[i]->exit_code() != 0) {
        KillAndReapWorkers(workers, done);
        return TT_ERROR(  // ERROR_COV_INFEASIBLE=test utility function
                   error::kInternal)
               << "worker rank " << i << " failed with exit_status "
               << workers[i]->exit_status() << " (exit_code "
               << workers[i]->exit_code() << ")";
      }
    }
    if (remaining == 0) {
      break;
    }
    if (absl::Now() >= deadline) {
      KillAndReapWorkers(workers, done);
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=test utility function
                 error::kDeadlineExceeded)
             << "timed out waiting for " << remaining << " worker(s)";
    }
    absl::SleepFor(absl::Milliseconds(50));
  }
  return absl::OkStatus();
}

// Runs uneven alltoall_base where each rank sends `heavy_count` elements to
// `(rank + step_offset) % world_size` and 1 element to all other peers, so all
// ranks allocate symmetric total buffers of `world_size + heavy_count - 1`.
void VerifyUnevenAllToAll(c10d::ProcessGroup& pg, const int rank,
                          const int world_size, const int heavy_count,
                          const int step_offset, const float value_base) {
  const int heavy_dst = (rank + step_offset + world_size) % world_size;
  const int heavy_src = (rank - step_offset + world_size) % world_size;

  std::vector<int64_t> input_splits(world_size, 1);   // INT_VEC_OK
  std::vector<int64_t> output_splits(world_size, 1);  // INT_VEC_OK
  input_splits[heavy_dst] = heavy_count;
  output_splits[heavy_src] = heavy_count;

  const int64_t total_elems = world_size + heavy_count - 1;
  std::vector<float> send_host;
  send_host.reserve(total_elems);
  for (int peer = 0; peer < world_size; ++peer) {
    const float val = value_base + static_cast<float>(rank * 10 + peer);
    for (int64_t k = 0; k < input_splits[peer]; ++k) {
      send_host.push_back(val);
    }
  }
  std::vector<float> expected_host;
  expected_host.reserve(total_elems);
  for (int peer = 0; peer < world_size; ++peer) {
    const float val = value_base + static_cast<float>(peer * 10 + rank);
    for (int64_t k = 0; k < output_splits[peer]; ++k) {
      expected_host.push_back(val);
    }
  }

  at::Tensor send_tpu =
      at::tensor(send_host, at::kFloat).to(c10::Device("tpu:0"));
  at::Tensor recv_tpu = at::empty(
      {total_elems}, at::TensorOptions().dtype(at::kFloat).device("tpu:0"));
  ASSERT_TRUE(pg.alltoall_base(recv_tpu, send_tpu, output_splits, input_splits)
                  ->wait());
  EXPECT_TRUE(
      at::allclose(recv_tpu.cpu(), at::tensor(expected_host, at::kFloat)));
}

TEST(DistributedSpmdWorkerTest, RunWorker) {
  if (std::getenv(kWorkerEnv) == nullptr) {
    GTEST_SKIP();
  }

  int rank = -1;
  int world_size = 0;
  int master_port = 0;
  ASSERT_TRUE(absl::SimpleAtoi(std::getenv("RANK"), &rank));
  ASSERT_TRUE(absl::SimpleAtoi(std::getenv("WORLD_SIZE"), &world_size));
  ASSERT_TRUE(absl::SimpleAtoi(std::getenv("MASTER_PORT"), &master_port));
  ASSERT_GE(world_size, 2);

  ASSERT_EQ(Init(), absl::OkStatus());
  const absl::Cleanup shutdown_runtime = []() { Shutdown(); };

  c10d::TCPStoreOptions tcp_opts;
  tcp_opts.port = static_cast<uint16_t>(master_port);
  tcp_opts.isServer = (rank == 0);
  tcp_opts.numWorkers = static_cast<size_t>(world_size);
  tcp_opts.waitWorkers = true;
  tcp_opts.timeout = absl::ToChronoMilliseconds(absl::Seconds(60));
  auto shared_store = c10::static_intrusive_pointer_cast<c10d::Store>(
      c10::make_intrusive<c10d::TCPStore>("localhost", tcp_opts));

  // 1. Initialize world group on shared store with empty store_prefix and
  // exercise public pg->barrier() (both default TPU and explicit TPU device).
  TT_ASSERT_OK_AND_ASSIGN(c10::intrusive_ptr<c10d::ProcessGroup> world_pg,
                          InitProcessGroup({
                              .group_name = "0",
                              .rank = rank,
                              .group_size = world_size,
                              .store = shared_store,
                          }));
  EXPECT_TRUE(world_pg->barrier()->wait());
  c10d::BarrierOptions explicit_tpu_opts;
  explicit_tpu_opts.device = c10::Device(c10::DeviceType::PrivateUse1, 0);
  EXPECT_TRUE(world_pg->barrier(explicit_tpu_opts)->wait());

  // 2. Create two ordered groups sharing the exact same store with empty
  // store_prefix, post simultaneous same-tag P2P recvs/sends on both, and
  // verify distinguishable payloads do not collide.
  TT_ASSERT_OK_AND_ASSIGN(c10::intrusive_ptr<c10d::ProcessGroup> pg_a,
                          InitProcessGroup({
                              .group_name = "shared_p2p_a",
                              .rank = rank,
                              .group_size = world_size,
                              .store = shared_store,
                          }));
  TT_ASSERT_OK_AND_ASSIGN(c10::intrusive_ptr<c10d::ProcessGroup> pg_b,
                          InitProcessGroup({
                              .group_name = "shared_p2p_b",
                              .rank = rank,
                              .group_size = world_size,
                              .store = shared_store,
                          }));

  const int src_rank = (rank + world_size - 1) % world_size;
  const int dst_rank = (rank + 1) % world_size;
  const auto tpu_f32 = at::TensorOptions().dtype(at::kFloat).device("tpu:0");
  constexpr int kSharedTag = 7;

  {
    std::vector<at::Tensor> recv_a{at::empty({4}, tpu_f32)};
    std::vector<at::Tensor> recv_b{at::empty({4}, tpu_f32)};
    std::vector<at::Tensor> send_a{
        at::full({4}, 100.0f + static_cast<float>(rank), tpu_f32)};
    std::vector<at::Tensor> send_b{
        at::full({4}, 200.0f + static_cast<float>(rank), tpu_f32)};

    // Post both receives before sends using the exact same tag.
    auto work_recv_a = pg_a->recv(recv_a, src_rank, kSharedTag);
    auto work_recv_b = pg_b->recv(recv_b, src_rank, kSharedTag);
    auto work_send_a = pg_a->send(send_a, dst_rank, kSharedTag);
    auto work_send_b = pg_b->send(send_b, dst_rank, kSharedTag);

    EXPECT_TRUE(work_recv_a->wait());
    EXPECT_TRUE(work_recv_b->wait());
    EXPECT_TRUE(work_send_a->wait());
    EXPECT_TRUE(work_send_b->wait());

    EXPECT_TRUE(at::allclose(
        recv_a[0].cpu(), at::full({4}, 100.0f + static_cast<float>(src_rank))));
    EXPECT_TRUE(at::allclose(
        recv_b[0].cpu(), at::full({4}, 200.0f + static_cast<float>(src_rank))));
  }

  // 3. Exercise uneven alltoall_base on both groups sharing the same store
  // with different total buffer sizes and split patterns.
  VerifyUnevenAllToAll(*pg_a, rank, world_size, /*heavy_count=*/2,
                       /*step_offset=*/1, /*value_base=*/100.0f);
  VerifyUnevenAllToAll(*pg_b, rank, world_size, /*heavy_count=*/3,
                       /*step_offset=*/-1, /*value_base=*/500.0f);

  // 4. Destroy and recreate `shared_p2p_a` on the same store (empty prefix)
  // and verify generation isolation prevents colliding with prior P2P or
  // uneven alltoall metadata.
  pg_a.reset();
  ASSERT_EQ(DestroyProcessGroup("shared_p2p_a"), absl::OkStatus());
  TT_ASSERT_OK_AND_ASSIGN(pg_a, InitProcessGroup({
                                    .group_name = "shared_p2p_a",
                                    .rank = rank,
                                    .group_size = world_size,
                                    .store = shared_store,
                                }));
  {
    std::vector<at::Tensor> recv_a{at::empty({4}, tpu_f32)};
    std::vector<at::Tensor> send_a{
        at::full({4}, 300.0f + static_cast<float>(rank), tpu_f32)};
    auto work_recv_a = pg_a->recv(recv_a, src_rank, kSharedTag);
    auto work_send_a = pg_a->send(send_a, dst_rank, kSharedTag);
    EXPECT_TRUE(work_recv_a->wait());
    EXPECT_TRUE(work_send_a->wait());
    EXPECT_TRUE(at::allclose(
        recv_a[0].cpu(), at::full({4}, 300.0f + static_cast<float>(src_rank))));
  }
  VerifyUnevenAllToAll(*pg_a, rank, world_size, /*heavy_count=*/4,
                       /*step_offset=*/1, /*value_base=*/900.0f);

  // 5. Reversed/mismatched group creation order across ranks fails boundedly
  // during subgroup rendezvous instead of silently mis-pairing or hanging.
  EXPECT_TRUE(world_pg->barrier()->wait());
  const std::string mismatched_name =
      (rank == 0) ? "reversed_order_a" : "reversed_order_b";
  EXPECT_THAT(InitProcessGroup({
                  .group_name = mismatched_name,
                  .rank = rank,
                  .group_size = world_size,
                  .store = shared_store,
                  .timeout = absl::Seconds(10),
              }),
              StatusIs(error::kInternal,
                       HasSubstr("incomplete or mismatched subgroups")));

  pg_a.reset();
  pg_b.reset();
  world_pg.reset();
  DestroyAllProcessGroups();
}

TEST(DistributedSpmdTpuTest, SharedStoreIsolationBarrierAndReversedOrder) {
  if (std::getenv(kWorkerEnv) != nullptr) {
    GTEST_SKIP();
  }

  const int world_size = static_cast<int>(GetTpuDeviceCount());
  ASSERT_GE(world_size, 2);

  TT_ASSERT_OK_AND_ASSIGN(const std::optional<std::string> topology_opt,
                          GetTpuTopology(world_size));
  ASSERT_TRUE(topology_opt.has_value());
  const std::string& topology = *topology_opt;

  const std::vector<int> ports = PickDistinctUnusedPortsOrDie(world_size + 1);
  std::vector<std::string> sb_addrs;
  sb_addrs.reserve(world_size);
  for (int r = 0; r < world_size; ++r) {
    sb_addrs.push_back(absl::StrCat("localhost:", ports[r]));
  }
  const std::string sb_addrs_str = absl::StrJoin(sb_addrs, ",");
  const std::string master_port = absl::StrCat(ports[world_size]);

  std::vector<std::unique_ptr<tsl::SubProcess>> workers;
  workers.reserve(world_size);
  bool reaped = false;
  const absl::Cleanup cleanup_workers = [&]() {
    if (!reaped) {
      KillAndReapWorkers(workers, std::vector<bool>(workers.size(), false));
    }
  };

  for (int rank = 0; rank < world_size; ++rank) {
    const std::string rank_str = absl::StrCat(rank);
    const std::string world_size_str = absl::StrCat(world_size);
    const std::vector<std::pair<std::string, std::string>> env_overrides = {
        {kWorkerEnv, "1"},
        {"RANK", rank_str},
        {"LOCAL_RANK", rank_str},
        {"WORLD_SIZE", world_size_str},
        {"LOCAL_WORLD_SIZE", world_size_str},
        {"MASTER_ADDR", "localhost"},
        {"MASTER_PORT", master_port},
        {"TORCH_TPU_TOPOLOGY", topology},
        {"TORCH_TPU_SLICEBUILDER_ADDRESSES", sb_addrs_str},
        {"TESTBRIDGE_TEST_ONLY", "DistributedSpmdWorkerTest.RunWorker"},
    };
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<tsl::SubProcess> worker,
        StartWorkerSubProcess("/proc/self/exe", env_overrides));
    workers.push_back(std::move(worker));
  }

  reaped = true;
  ASSERT_THAT(ReapWorkers(workers, absl::Minutes(3)), absl_testing::IsOk());
}

}  // namespace
}  // namespace torch_tpu
