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

// Pure-C++ multi-process end-to-end tests for SPMD AOT models behind PyTorch's
// unmodified `torch::inductor::AOTIModelPackageLoader` with zero Python
// runtime. Adapts automatically to 4-chip OSS and 8-chip internal TPU hosts.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "ATen/core/ivalue_inl.h"
#include "ATen/ops/allclose.h"
#include "ATen/ops/full.h"
#include "ATen/ops/tensor.h"
#include "absl/algorithm/container.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/time/time.h"
#include "c10/core/Device.h"
#include "c10/core/ScalarType.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/aot/aot_test_utils.h"
#include "csrc/aot/compatibility.h"
#include "csrc/aot/runner.h"  // IWYU pragma: keep
#include "csrc/api/distributed.h"
#include "csrc/api/runtime.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/tpu_hardware.h"
#include "csrc/distributed/process_group_tpu.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "torch/csrc/inductor/aoti_package/model_package_loader.h"
#include "torch/csrc/inductor/aoti_runner/model_container_runner.h"
#include "torch/headeronly/core/DeviceType.h"
#include "tsl/platform/path.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/subprocess.h"

namespace torch_tpu::aot {
namespace {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

#if TT_TORCH_VERSION_GE(2, 12)

constexpr const char* kWorkerEnv = "TORCH_TPU_AOT_SPMD_WORKER";
constexpr const char* kSharedDirEnv = "TORCH_TPU_AOT_SHARED_DIR";

std::string MakeFullSliceAllReduceMlir(int world_size) {
  std::vector<int> ranks(world_size);
  std::iota(ranks.begin(), ranks.end(), 0);
  return absl::StrCat(
      R"mlir(
    module @spmd_full_allreduce {
      func.func @main(%x: tensor<4xf32>, %w: tensor<4xf32>) -> tensor<4xf32> {
        %0 = stablehlo.multiply %x, %w : tensor<4xf32>
        %1 = "stablehlo.all_reduce"(%0) ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %sum = stablehlo.add %a, %b : tensor<f32>
          stablehlo.return %sum : tensor<f32>
        }) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[)mlir",
      absl::StrJoin(ranks, ", "), "]]> : tensor<1x", world_size, R"mlir(xi64>,
          use_global_device_ids
        } : (tensor<4xf32>) -> tensor<4xf32>
        return %1 : tensor<4xf32>
      }
    }
  )mlir");
}

std::string MakeSubsliceAllReduceMlir(int group_size) {
  std::vector<int> ranks(group_size);
  std::iota(ranks.begin(), ranks.end(), 0);
  return absl::StrCat(
      R"mlir(
    module @spmd_subslice_allreduce {
      func.func @main(%x: tensor<4xf32>) -> tensor<4xf32> {
        %1 = "stablehlo.all_reduce"(%x) ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %sum = stablehlo.add %a, %b : tensor<f32>
          stablehlo.return %sum : tensor<f32>
        }) {
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[)mlir",
      absl::StrJoin(ranks, ", "), "]]> : tensor<1x", group_size, R"mlir(xi64>,
          use_global_device_ids
        } : (tensor<4xf32>) -> tensor<4xf32>
        return %1 : tensor<4xf32>
      }
    }
  )mlir");
}

std::string MakeOrderedAllGatherWithWeightMlir(int group_size) {
  std::vector<int> ranks(group_size);
  std::iota(ranks.begin(), ranks.end(), 0);
  const int gathered_len = group_size * 4;
  return absl::StrCat(
      R"mlir(
    module @spmd_ordered_all_gather {
      func.func @main(%x: tensor<4xf32>, %w: tensor<4xf32>) -> tensor<)mlir",
      gathered_len, R"mlir(xf32> {
        %0 = stablehlo.add %x, %w : tensor<4xf32>
        %1 = "stablehlo.all_gather"(%0) {
          all_gather_dim = 0 : i64,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[)mlir",
      absl::StrJoin(ranks, ", "), "]]> : tensor<1x", group_size, R"mlir(xi64>,
          use_global_device_ids
        } : (tensor<4xf32>) -> tensor<)mlir",
      gathered_len, R"mlir(xf32>
        return %1 : tensor<)mlir",
      gathered_len, R"mlir(xf32>
      }
    }
  )mlir");
}

std::string MakeOrderedAllGather2dWithWeightMlir(int group_size, int rows) {
  std::vector<int> ranks(group_size);
  std::iota(ranks.begin(), ranks.end(), 0);
  const int gathered_len = group_size * 4;
  return absl::StrCat(
      R"mlir(
    module @spmd_ordered_all_gather_2d {
      func.func @main(%x: tensor<)mlir",
      rows, R"mlir(x4xf32>, %w: tensor<4xf32>) -> tensor<)mlir", rows, "x",
      gathered_len, R"mlir(xf32> {
        %wb = stablehlo.broadcast_in_dim %w, dims = [1] : (tensor<4xf32>) -> tensor<)mlir",
      rows, R"mlir(x4xf32>
        %0 = stablehlo.add %x, %wb : tensor<)mlir",
      rows, R"mlir(x4xf32>
        %1 = "stablehlo.all_gather"(%0) {
          all_gather_dim = 1 : i64,
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
          replica_groups = dense<[[)mlir",
      absl::StrJoin(ranks, ", "), "]]> : tensor<1x", group_size, R"mlir(xi64>,
          use_global_device_ids
        } : (tensor<)mlir",
      rows, R"mlir(x4xf32>) -> tensor<)mlir", rows, "x", gathered_len,
      R"mlir(xf32>
        return %1 : tensor<)mlir",
      rows, "x", gathered_len, R"mlir(xf32>
      }
    }
  )mlir");
}

void RunWorkerSubProcesses(int world_size, std::string_view test_filter,
                           std::string_view dir_suffix) {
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

  TT_ASSERT_OK_AND_ASSIGN(
      const std::string shared_dir,
      CreateUniqueTempDir(testing::TempDir(), "aot_spmd_shared", dir_suffix));

  std::vector<std::unique_ptr<tsl::SubProcess>> workers;
  workers.reserve(world_size);
  bool reaped = false;
  // Kill and reap already-started workers if launching a later worker fails.
  absl::Cleanup kill_unreaped = [&workers, &reaped]() {
    if (!reaped) {
      for (std::unique_ptr<tsl::SubProcess>& worker : workers) {
        if (worker != nullptr) {
          worker->Kill(SIGKILL);
          worker->Wait();
        }
      }
    }
  };
  for (int rank = 0; rank < world_size; ++rank) {
    const std::string rank_str = absl::StrCat(rank);
    const std::string world_size_str = absl::StrCat(world_size);
    const std::vector<EnvVarOverride> env_overrides = {
        {kWorkerEnv, "1"},
        {kSharedDirEnv, shared_dir},
        {"RANK", rank_str},
        {"LOCAL_RANK", rank_str},
        {"WORLD_SIZE", world_size_str},
        {"LOCAL_WORLD_SIZE", world_size_str},
        {"MASTER_ADDR", "localhost"},
        {"MASTER_PORT", master_port},
        {"TORCH_TPU_TOPOLOGY", topology},
        {"TORCH_TPU_SLICEBUILDER_ADDRESSES", sb_addrs_str},
        {"TESTBRIDGE_TEST_ONLY", std::string(test_filter)},
    };
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<tsl::SubProcess> worker,
        StartWorkerSubProcess("/proc/self/exe", env_overrides));
    workers.push_back(std::move(worker));
  }

  reaped = true;
  ASSERT_THAT(ReapWorkerProcesses(workers, absl::Minutes(5)),
              absl_testing::IsOk());
  for (int rank = 0; rank < world_size; ++rank) {
    EXPECT_TRUE(tsl::Env::Default()
                    ->FileExists(tsl::io::JoinPath(shared_dir,
                                                   absl::StrCat("done_", rank)))
                    .ok())
        << "worker rank " << rank << " did not write completion marker";
  }
}

absl::Status WriteWrapperFiles(std::string_view model_dir) {
  TT_RETURN_IF_ERROR(
      WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper.so"), ""));
  return WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper_metadata.json"),
                   R"({"AOTI_DEVICE_KEY": "tpu", "AOTI_MODEL_NAME": "model"})");
}

testing::AssertionResult VerifyPermutationInvariantFullSliceChecks(
    std::string_view shared_dir, int rank, int world_size, c10d::Store& store,
    std::string_view compat_json, std::string_view world_ranks_json,
    const CompiledTestModule& full_compiled, float sum_weights) {
  const std::string perm_reject_pkg =
      tsl::io::JoinPath(shared_dir, "pkg_perm_reject");
  const std::string perm_accept_pkg =
      tsl::io::JoinPath(shared_dir, "pkg_perm_accept");
  if (rank == 0) {
    std::vector<int64_t> reversed_da =  // INT_VEC_OK
        GetGlobalRankToDeviceId();
    std::reverse(reversed_da.begin(), reversed_da.end());
    const std::string rev_da_json =
        absl::StrCat("[", absl::StrJoin(reversed_da, ","), "]");
    auto write_perm_pkg = [&](std::string_view pkg_dir,
                              bool perm_invariant) -> absl::Status {
      const std::string model_dir =
          tsl::io::JoinPath(pkg_dir, "data/aotinductor/model");
      const std::string manifest_json = absl::StrCat(
          R"json({
            "schema_version": 1, "model_name": "model",
            "executable_file": "model.pjrt", "compat_policy": "fail_closed",
            "weights_blob_file": "", "weights_blob_size": 64,
            "compatibility": )json",
          compat_json, R"json(,
            "in_spec": "", "out_spec": "",
            "updates_default_generator_state": false, "mlir_output_count": 1,
            "constants": [{
              "name": "p_w", "original_fqn": "w", "kind": "parameter",
              "dtype": "float32", "shape": [4], "blob_offset": 0,
              "blob_nbytes": 16
            }],
            "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
            "pjrt_inputs": [{"kind": "user_input", "index": 0}, {"kind": "constant", "index": 0}],
            "buffer_mutations": [], "user_input_mutations": [],
            "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [4], "stride": [1], "storage_offset": 0}],
            "spmd": {
              "world_size": )json",
          world_size, R"json(,
              "num_partitions": )json",
          world_size, R"json(,
              "is_subslice": false,
              "device_assignment": )json",
          rev_da_json, R"json(,
              "device_assignment_permutation_invariant": )json",
          perm_invariant ? "true" : "false", R"json(,
              "partition_world_ranks": )json",
          world_ranks_json, R"json(,
              "rank_weights_file_template": "model_weights_rank_{rank}.bin",
              "process_groups": [{"group_name": "0", "group_size": )json",
          world_size, R"json(, "subgroups": [)json", world_ranks_json,
          R"json(]}]
            }
          })json");
      if (const absl::Status s = WriteWrapperFiles(model_dir); !s.ok()) {
        return s;
      }
      if (const absl::Status s =
              WriteFile(tsl::io::JoinPath(model_dir, "model.pjrt"),
                        full_compiled.pjrt_bytes);
          !s.ok()) {
        return s;
      }
      if (const absl::Status s = WriteFile(
              tsl::io::JoinPath(model_dir, "tpu_manifest.json"), manifest_json);
          !s.ok()) {
        return s;
      }
      return absl::OkStatus();
    };
    if (const absl::Status s =
            write_perm_pkg(perm_reject_pkg, /*perm_invariant=*/false);
        !s.ok()) {
      return testing::AssertionFailure() << s;
    }
    if (const absl::Status s =
            write_perm_pkg(perm_accept_pkg, /*perm_invariant=*/true);
        !s.ok()) {
      return testing::AssertionFailure() << s;
    }
  }
  if (const absl::Status s = WriteFile(
          tsl::io::JoinPath(
              perm_accept_pkg,
              absl::StrCat("data/aotinductor/model/model_weights_rank_", rank,
                           ".bin")),
          FloatVectorBlob(std::vector<float>(4, static_cast<float>(rank + 1))));
      !s.ok()) {
    return testing::AssertionFailure() << s;
  }
  StoreBarrier(store, rank, world_size, "perm_pkg_ready");

  if (rank == 0) {
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader bad_perm(perm_reject_pkg,
                                                           "model");
        },
        ThrowsMessage<std::exception>(HasSubstr("device_assignment mismatch")));
  }
  {
    torch::inductor::AOTIModelPackageLoader perm_loader(perm_accept_pkg,
                                                        "model");
    const c10::Device tpu(c10::DeviceType::PrivateUse1, 0);
    const at::Tensor x = at::full({4}, 2.0f, at::kFloat).to(tpu);
    std::vector<at::Tensor> out = perm_loader.run({x});
    if (out.size() != 1) {
      return testing::AssertionFailure()
             << "expected 1 output, got " << out.size();
    }
    EXPECT_TRUE(at::allclose(out[0].cpu(),
                             at::full({4}, 2.0f * sum_weights, at::kFloat)));
  }
  return testing::AssertionSuccess();
}

TEST(AotSpmdWorkerTest, RunWorker) {
  if (std::getenv(kWorkerEnv) == nullptr) {
    GTEST_SKIP() << "Worker test runs only under EndToEndMultiChipSpmd.";
  }

  const char* rank_str = std::getenv("RANK");
  const char* world_size_str = std::getenv("WORLD_SIZE");
  const char* shared_dir_str = std::getenv(kSharedDirEnv);
  ASSERT_NE(rank_str, nullptr);
  ASSERT_NE(world_size_str, nullptr);
  ASSERT_NE(shared_dir_str, nullptr);
  int rank = 0;
  int world_size = 0;
  ASSERT_TRUE(absl::SimpleAtoi(rank_str, &rank));
  ASSERT_TRUE(absl::SimpleAtoi(world_size_str, &world_size));
  ASSERT_GE(world_size, 4);
  ASSERT_EQ(world_size % 2, 0);
  const int half_world = world_size / 2;
  const std::string shared_dir(shared_dir_str);

  ASSERT_EQ(torch_tpu::Init(), absl::OkStatus());
  {
    TT_ASSERT_OK_AND_ASSIGN(
        auto world_pg,
        InitProcessGroup(
            {.group_name = "0", .rank = rank, .group_size = world_size}));
    c10d::Store& store = *world_pg->getStore();

    TT_ASSERT_OK_AND_ASSIGN(RuntimeCompatibilityInfo compat,
                            CollectRuntimeCompatibilityInfo());
    EXPECT_EQ(compat.num_devices, world_size);
    const std::string compat_json = BuildCompatJson(compat);

    std::vector<int> all_world_ranks(world_size);
    std::iota(all_world_ranks.begin(), all_world_ranks.end(), 0);
    const std::string world_ranks_json =
        absl::StrCat("[", absl::StrJoin(all_world_ranks, ","), "]");

    // 1. Full-slice SPMD with sharded per-rank weights + 1 shared .pjrt.
    TT_ASSERT_OK_AND_ASSIGN(
        const CompiledTestModule full_compiled,
        CompileMlirForTest(MakeFullSliceAllReduceMlir(world_size),
                           GetGlobalRankToDeviceId()));
    store.set(absl::StrCat("full_uid:", rank),
              std::vector<uint8_t>(full_compiled.unique_identifier.begin(),
                                   full_compiled.unique_identifier.end()));
    if (rank == 0) {
      for (int r = 1; r < world_size; ++r) {
        const std::vector<uint8_t> peer_bytes =
            store.get(absl::StrCat("full_uid:", r));
        const std::string peer_uid(peer_bytes.begin(), peer_bytes.end());
        EXPECT_EQ(peer_uid, full_compiled.unique_identifier);
      }
    }

    const std::string full_pkg = tsl::io::JoinPath(shared_dir, "pkg_full");
    const std::string full_model_dir =
        tsl::io::JoinPath(full_pkg, "data/aotinductor/model");
    const std::string da_json =
        absl::StrCat("[", absl::StrJoin(GetGlobalRankToDeviceId(), ","), "]");
    const std::string full_manifest = absl::StrCat(
        R"json({
          "schema_version": 1,
          "model_name": "model",
          "executable_file": "model.pjrt",
          "stablehlo_file": "model.stablehlo.mlirbc",
          "compat_policy": "recompile_from_stablehlo",
          "weights_blob_file": "",
          "weights_blob_size": 64,
          "compatibility": )json",
        compat_json, R"json(,
          "in_spec": "",
          "out_spec": "",
          "updates_default_generator_state": false,
          "mlir_output_count": 1,
          "constants": [{
            "name": "p_w",
            "original_fqn": "w",
            "kind": "parameter",
            "dtype": "float32",
            "shape": [4],
            "blob_offset": 0,
            "blob_nbytes": 16
          }],
          "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
          "pjrt_inputs": [{"kind": "user_input", "index": 0}, {"kind": "constant", "index": 0}],
          "buffer_mutations": [],
          "user_input_mutations": [],
          "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [4], "stride": [1], "storage_offset": 0}],
          "spmd": {
            "world_size": )json",
        world_size, R"json(,
            "num_partitions": )json",
        world_size, R"json(,
            "is_subslice": false,
            "device_assignment": )json",
        da_json, R"json(,
            "partition_world_ranks": )json",
        world_ranks_json, R"json(,
            "rank_weights_file_template": "model_weights_rank_{rank}.bin",
            "process_groups": [{"group_name": "0", "group_size": )json",
        world_size, R"json(, "subgroups": [)json", world_ranks_json, R"json(]}]
          }
        })json");

    if (rank == 0) {
      ASSERT_THAT(WriteWrapperFiles(full_model_dir), absl_testing::IsOk());
      ASSERT_THAT(WriteFile(tsl::io::JoinPath(full_model_dir, "model.pjrt"),
                            full_compiled.pjrt_bytes),
                  absl_testing::IsOk());
      ASSERT_THAT(
          WriteFile(tsl::io::JoinPath(full_model_dir, "model.stablehlo.mlirbc"),
                    full_compiled.stablehlo_bytecode),
          absl_testing::IsOk());
      ASSERT_THAT(
          WriteFile(tsl::io::JoinPath(full_model_dir, "tpu_manifest.json"),
                    full_manifest),
          absl_testing::IsOk());
    }
    // Each rank writes distinct shard weights w_r = (r + 1.0).
    ASSERT_THAT(WriteFile(tsl::io::JoinPath(full_model_dir,
                                            absl::StrCat("model_weights_rank_",
                                                         rank, ".bin")),
                          FloatVectorBlob(std::vector<float>(
                              4, static_cast<float>(rank + 1)))),
                absl_testing::IsOk());
    StoreBarrier(store, rank, world_size, "full_pkg_ready");

    const float sum_weights =
        static_cast<float>(world_size * (world_size + 1)) / 2.0f;
    {
      torch::inductor::AOTIModelPackageLoader loader(full_pkg, "model");
      const c10::Device tpu(c10::DeviceType::PrivateUse1, 0);
      for (const float scale : {2.0f, 3.0f}) {
        const at::Tensor x = at::full({4}, scale, at::kFloat).to(tpu);
        std::vector<at::Tensor> out = loader.run({x});
        ASSERT_EQ(out.size(), 1);
        EXPECT_TRUE(at::allclose(
            out[0].cpu(), at::full({4}, scale * sum_weights, at::kFloat)));
      }
    }
    StoreBarrier(store, rank, world_size, "full_pkg_done");

    // 2. External decoupled weights + StableHLO recompilation fallback.
    const std::string ext_pkg = tsl::io::JoinPath(shared_dir, "pkg_ext");
    const std::string ext_model_dir =
        tsl::io::JoinPath(ext_pkg, "data/aotinductor/model");
    if (rank == 0) {
      RuntimeCompatibilityInfo tampered = compat;
      tampered.pjrt_version = "STALE_PJRT_FOR_FALLBACK";
      const std::string ext_manifest = absl::StrCat(
          R"json({
            "schema_version": 1,
            "model_name": "model",
            "executable_file": "model.pjrt",
            "stablehlo_file": "model.stablehlo.mlirbc",
            "compat_policy": "recompile_from_stablehlo",
            "weights_blob_file": "",
            "weights_blob_size": 64,
            "compatibility": )json",
          BuildCompatJson(tampered), R"json(,
            "in_spec": "",
            "out_spec": "",
            "updates_default_generator_state": false,
            "mlir_output_count": 1,
            "constants": [{
              "name": "p_w",
              "original_fqn": "w",
              "kind": "parameter",
              "dtype": "float32",
              "shape": [4],
              "blob_offset": 0,
              "blob_nbytes": 16
            }],
            "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
            "pjrt_inputs": [{"kind": "user_input", "index": 0}, {"kind": "constant", "index": 0}],
            "buffer_mutations": [],
            "user_input_mutations": [],
            "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [4], "stride": [1], "storage_offset": 0}],
            "spmd": {
              "world_size": )json",
          world_size, R"json(,
              "num_partitions": )json",
          world_size, R"json(,
              "is_subslice": false,
              "partition_world_ranks": )json",
          world_ranks_json, R"json(,
              "process_groups": [{"group_name": "0", "group_size": )json",
          world_size, R"json(, "subgroups": [)json", world_ranks_json,
          R"json(]}]
            }
          })json");
      ASSERT_THAT(WriteWrapperFiles(ext_model_dir), absl_testing::IsOk());
      ASSERT_THAT(WriteFile(tsl::io::JoinPath(ext_model_dir, "model.pjrt"),
                            "INVALID_NOT_USED_ON_FALLBACK"),
                  absl_testing::IsOk());
      ASSERT_THAT(
          WriteFile(tsl::io::JoinPath(ext_model_dir, "model.stablehlo.mlirbc"),
                    full_compiled.stablehlo_bytecode),
          absl_testing::IsOk());
      ASSERT_THAT(
          WriteFile(tsl::io::JoinPath(ext_model_dir, "tpu_manifest.json"),
                    ext_manifest),
          absl_testing::IsOk());
    }
    const std::string ext_blob = tsl::io::JoinPath(
        shared_dir, absl::StrCat("ext_weights_", rank, ".bin"));
    ASSERT_THAT(
        WriteFile(ext_blob, FloatVectorBlob(std::vector<float>(
                                4, static_cast<float>(2 * (rank + 1))))),
        absl_testing::IsOk());
    StoreBarrier(store, rank, world_size, "ext_pkg_ready");

    {
      torch::inductor::AOTIModelPackageLoader ext_loader(ext_pkg, "model");
      const c10::Device tpu(c10::DeviceType::PrivateUse1, 0);
      const at::Tensor x = at::full({4}, 1.0f, at::kFloat).to(tpu);
#if TT_TORCH_VERSION_GE(2, 13)
      EXPECT_THAT([&]() { (void)ext_loader.run({x}); },
                  ThrowsMessage<std::exception>(HasSubstr("is not loaded")));
#else   // !TT_TORCH_VERSION_GE(2, 13)
      EXPECT_THROW((void)ext_loader.run({x}), std::exception);
#endif  // TT_TORCH_VERSION_GE(2, 13)
      ext_loader.get_runner()->update_constant_buffer_from_blob(ext_blob);
      std::vector<at::Tensor> out = ext_loader.run({x});
      ASSERT_EQ(out.size(), 1);
      EXPECT_TRUE(at::allclose(out[0].cpu(),
                               at::full({4}, 2.0f * sum_weights, at::kFloat)));
    }
    StoreBarrier(store, rank, world_size, "ext_pkg_done");

    // 2b. Cross-slice sub-mesh -> full-slice recompile_from_stablehlo: a
    // package compiled as a `world_size`-partition sub-mesh on `2 * world_size`
    // devices recompiles cleanly onto a live `world_size`-chip full slice.
    const std::string cross_slice_pkg =
        tsl::io::JoinPath(shared_dir, "pkg_cross_slice_submesh_to_full");
    const std::string cross_slice_dir =
        tsl::io::JoinPath(cross_slice_pkg, "data/aotinductor/model");
    if (rank == 0) {
      std::vector<int> second_half_ranks;
      second_half_ranks.reserve(world_size);
      for (int r = world_size; r < 2 * world_size; ++r) {
        second_half_ranks.push_back(r);
      }
      RuntimeCompatibilityInfo larger_compat = compat;
      larger_compat.num_devices = 2 * world_size;
      const std::string cross_manifest = absl::StrCat(
          R"json({
            "schema_version": 1,
            "model_name": "model",
            "executable_file": "model.pjrt",
            "stablehlo_file": "model.stablehlo.mlirbc",
            "compat_policy": "recompile_from_stablehlo",
            "weights_blob_file": "",
            "weights_blob_size": 16,
            "compatibility": )json",
          BuildCompatJson(larger_compat), R"json(,
            "in_spec": "",
            "out_spec": "",
            "updates_default_generator_state": false,
            "mlir_output_count": 1,
            "constants": [{
              "name": "p_weight", "original_fqn": "weight",
              "kind": "parameter", "dtype": "float32", "shape": [4],
              "blob_offset": 0, "blob_nbytes": 16
            }],
            "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
            "pjrt_inputs": [
              {"kind": "constant", "index": 0},
              {"kind": "user_input", "index": 0}
            ],
            "buffer_mutations": [],
            "user_input_mutations": [],
            "user_outputs": [{
              "mlir_output_idx": 0, "dtype": "float32",
              "shape": [4], "stride": [1], "storage_offset": 0
            }],
            "spmd": {
              "world_size": )json",
          2 * world_size, R"json(,
              "num_partitions": )json",
          world_size, R"json(,
              "is_subslice": true,
              "subslice_bounds": [)json",
          world_size, R"json(, 1, 1],
              "component_partition_world_ranks": [)json",
          world_ranks_json, ",[", absl::StrJoin(second_half_ranks, ","),
          R"json(]],
              "process_groups": [{
                "group_name": "0",
                "group_size": )json",
          world_size, R"json(,
                "subgroups": [)json",
          world_ranks_json, ",[", absl::StrJoin(second_half_ranks, ","),
          R"json(]],
                "partition_replica_groups": [)json",
          world_ranks_json, R"json(]
              }]
            }
          })json");
      ASSERT_THAT(WriteWrapperFiles(cross_slice_dir), absl_testing::IsOk());
      ASSERT_THAT(WriteFile(tsl::io::JoinPath(cross_slice_dir, "model.pjrt"),
                            "INVALID_NOT_USED_ON_CROSS_SLICE_RECOMPILE"),
                  absl_testing::IsOk());
      ASSERT_THAT(WriteFile(tsl::io::JoinPath(cross_slice_dir,
                                              "model.stablehlo.mlirbc"),
                            full_compiled.stablehlo_bytecode),
                  absl_testing::IsOk());
      ASSERT_THAT(
          WriteFile(tsl::io::JoinPath(cross_slice_dir, "tpu_manifest.json"),
                    cross_manifest),
          absl_testing::IsOk());
    }
    StoreBarrier(store, rank, world_size, "cross_slice_pkg_ready");
    {
      torch::inductor::AOTIModelPackageLoader cross_loader(cross_slice_pkg,
                                                           "model");
      const c10::Device tpu(c10::DeviceType::PrivateUse1, 0);
      const at::Tensor x = at::full({4}, 1.0f, at::kFloat).to(tpu);
      cross_loader.get_runner()->update_constant_buffer_from_blob(ext_blob);
      std::vector<at::Tensor> out = cross_loader.run({x});
      ASSERT_EQ(out.size(), 1);
      EXPECT_TRUE(at::allclose(out[0].cpu(),
                               at::full({4}, 2.0f * sum_weights, at::kFloat)));
    }
    StoreBarrier(store, rank, world_size, "cross_slice_pkg_done");

    // 3. Sub-mesh SPMD (two contiguous half-slice boxes sharing 1 .pjrt via
    // LoadSerializedExecutableAtOrigin).
    const std::vector<PjRtDeviceAttributes>& attrs =
        GetGlobalDeviceAttributes();
    ASSERT_EQ(static_cast<int>(attrs.size()), world_size);
    std::array<int64_t, 3> max_coords{0, 0, 0};
    for (const auto& a : attrs) {
      ASSERT_TRUE(a.coords.has_value());
      for (int d = 0; d < std::min<int>(3, a.coords->size()); ++d) {
        max_coords[d] = std::max(max_coords[d], (*a.coords)[d]);
      }
    }
    int split_axis = 0;
    for (int d = 1; d < 3; ++d) {
      if (max_coords[d] > max_coords[split_axis]) {
        split_axis = d;
      }
    }
    const int64_t half = (max_coords[split_axis] + 1) / 2;

    std::vector<int> group0_ranks;
    std::vector<int> group1_ranks;
    for (int r = 0; r < world_size; ++r) {
      if ((*attrs[r].coords)[split_axis] < half) {
        group0_ranks.push_back(r);
      } else {
        group1_ranks.push_back(r);
      }
    }
    auto by_coords = [&attrs](int a, int b) {
      return *attrs[a].coords < *attrs[b].coords;
    };
    absl::c_sort(group0_ranks, by_coords);
    absl::c_sort(group1_ranks, by_coords);
    ASSERT_EQ(static_cast<int>(group0_ranks.size()), half_world);
    ASSERT_EQ(static_cast<int>(group1_ranks.size()), half_world);
    const bool in_group0 = absl::c_linear_search(group0_ranks, rank);
    const std::vector<int>& my_group_ranks =
        in_group0 ? group0_ranks : group1_ranks;
    const int sub_rank = static_cast<int>(absl::c_find(my_group_ranks, rank) -
                                          my_group_ranks.begin());
    const std::string sub_group_name = in_group0 ? "1" : "2";

    TT_ASSERT_OK_AND_ASSIGN(
        auto sub_pg, InitProcessGroup({.group_name = sub_group_name,
                                       .rank = sub_rank,
                                       .group_size = half_world,
                                       .store = world_pg->getStore(),
                                       .store_prefix = sub_group_name + "/"}));
    auto sub_pg_tpu = c10::dynamic_intrusive_pointer_cast<ProcessGroupTpu>(
        sub_pg->getBackend(c10::DeviceType::PrivateUse1));
    ASSERT_NE(sub_pg_tpu, nullptr);

    TT_ASSERT_OK_AND_ASSIGN(
        const CompiledTestModule sub_compiled,
        CompileMlirForTest(MakeSubsliceAllReduceMlir(half_world),
                           sub_pg_tpu->device_assignment().local));
    ASSERT_TRUE(sub_compiled.subslice_origin.has_value());
    ASSERT_TRUE(sub_compiled.subslice_bounds.has_value());
    ASSERT_EQ(static_cast<int>(sub_compiled.compiled_device_assignment.size()),
              half_world);

    const std::string subgroups_json =
        absl::StrCat("[[", absl::StrJoin(group0_ranks, ","), "],[",
                     absl::StrJoin(group1_ranks, ","), "]]");
    const auto& bounds = *sub_compiled.subslice_bounds;
    const std::string bounds_json =
        absl::StrCat("[", bounds[0], ",", bounds[1], ",", bounds[2], "]");
    const std::string sub_da_json = absl::StrCat(
        "[", absl::StrJoin(sub_compiled.compiled_device_assignment, ","), "]");

    const std::string sub_pkg = tsl::io::JoinPath(shared_dir, "pkg_sub");
    const std::string sub_model_dir =
        tsl::io::JoinPath(sub_pkg, "data/aotinductor/model");
    if (rank == 0) {
      const std::string sub_manifest = absl::StrCat(
          R"json({
            "schema_version": 1,
            "model_name": "model",
            "executable_file": "model.pjrt",
            "compat_policy": "fail_closed",
            "weights_blob_file": "",
            "weights_blob_size": 0,
            "compatibility": )json",
          compat_json, R"json(,
            "in_spec": "",
            "out_spec": "",
            "updates_default_generator_state": false,
            "mlir_output_count": 1,
            "constants": [],
            "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
            "pjrt_inputs": [{"kind": "user_input", "index": 0}],
            "buffer_mutations": [],
            "user_input_mutations": [],
            "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [4], "stride": [1], "storage_offset": 0}],
            "spmd": {
              "world_size": )json",
          world_size, R"json(,
              "num_partitions": )json",
          half_world, R"json(,
              "is_subslice": true,
              "subslice_bounds": )json",
          bounds_json, R"json(,
              "device_assignment": )json",
          sub_da_json, R"json(,
              "process_groups": [{"group_name": ")json",
          sub_group_name, R"json(", "group_size": )json", half_world,
          R"json(, "subgroups": )json", subgroups_json, R"json(}]
            }
          })json");
      ASSERT_THAT(WriteWrapperFiles(sub_model_dir), absl_testing::IsOk());
      ASSERT_THAT(WriteFile(tsl::io::JoinPath(sub_model_dir, "model.pjrt"),
                            sub_compiled.pjrt_bytes),
                  absl_testing::IsOk());
      ASSERT_THAT(
          WriteFile(tsl::io::JoinPath(sub_model_dir, "tpu_manifest.json"),
                    sub_manifest),
          absl_testing::IsOk());
    }
    StoreBarrier(store, rank, world_size, "sub_pkg_ready");

    {
      torch::inductor::AOTIModelPackageLoader sub_loader(sub_pkg, "model");
      const c10::Device tpu(c10::DeviceType::PrivateUse1, 0);
      const float val = in_group0 ? 1.0f : 10.0f;
      const float expected_sum = static_cast<float>(half_world) * val;
      const at::Tensor x = at::full({4}, val, at::kFloat).to(tpu);
      std::vector<at::Tensor> out = sub_loader.run({x});
      ASSERT_EQ(out.size(), 1);
      EXPECT_TRUE(
          at::allclose(out[0].cpu(), at::full({4}, expected_sum, at::kFloat)));
    }

    // 4. Fail-closed validation checks on rank 0 (missing group, subslice
    // bounds mismatch, permuted subslice DA mismatch, subgroup partition
    // mismatch).
    if (rank == 0) {
      auto write_bad_pkg = [&](std::string_view dir_name,
                               std::string_view pjrt_bytes,
                               std::string_view spmd_json) -> absl::Status {
        const std::string pkg_dir = tsl::io::JoinPath(shared_dir, dir_name);
        const std::string model_dir =
            tsl::io::JoinPath(pkg_dir, "data/aotinductor/model");
        const std::string manifest = absl::StrCat(
            R"json({
              "schema_version": 1, "model_name": "model",
              "executable_file": "model.pjrt", "compat_policy": "fail_closed",
              "weights_blob_file": "", "weights_blob_size": 0,
              "compatibility": )json",
            compat_json, R"json(,
              "in_spec": "", "out_spec": "",
              "updates_default_generator_state": false, "mlir_output_count": 1,
              "constants": [],
              "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
              "pjrt_inputs": [{"kind": "user_input", "index": 0}],
              "buffer_mutations": [], "user_input_mutations": [],
              "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [4], "stride": [1], "storage_offset": 0}],
              "spmd": )json",
            spmd_json, "}");
        if (const absl::Status status = WriteWrapperFiles(model_dir);
            !status.ok()) {
          return status;
        }
        if (const absl::Status status = WriteFile(
                tsl::io::JoinPath(model_dir, "model.pjrt"), pjrt_bytes);
            !status.ok()) {
          return status;
        }
        return WriteFile(tsl::io::JoinPath(model_dir, "tpu_manifest.json"),
                         manifest);
      };
      auto expect_load_fails = [&](std::string_view dir_name,
                                   std::string_view expected_err) {
        const std::string pkg_dir = tsl::io::JoinPath(shared_dir, dir_name);
        EXPECT_THAT(
            [&]() {
              torch::inductor::AOTIModelPackageLoader bad_loader(pkg_dir,
                                                                 "model");
            },
            ThrowsMessage<std::exception>(HasSubstr(expected_err)));
      };

      // Missing c10d group (when subgroups omitted).
      ASSERT_THAT(
          write_bad_pkg(
              "pkg_bad_group", full_compiled.pjrt_bytes,
              absl::StrCat(
                  R"json({"world_size": )json", world_size,
                  R"json(, "num_partitions": )json", world_size,
                  R"json(, "process_groups": [{"group_name": "missing_pg", "group_size": )json",
                  world_size, R"json(}]})json")),
          absl_testing::IsOk());
      expect_load_fails("pkg_bad_group", "not registered in c10d");

      // Subslice bounds mismatch with valid product dividing `half_world`.
      std::array<int32_t, 3> bad_bounds = bounds;
      if (bad_bounds[0] != bad_bounds[1]) {
        std::swap(bad_bounds[0], bad_bounds[1]);
      } else {
        std::swap(bad_bounds[0], bad_bounds[2]);
      }
      const std::string bad_bounds_json = absl::StrCat(
          "[", bad_bounds[0], ",", bad_bounds[1], ",", bad_bounds[2], "]");
      ASSERT_THAT(
          write_bad_pkg(
              "pkg_bad_bounds", sub_compiled.pjrt_bytes,
              absl::StrCat(
                  R"json({"world_size": )json", world_size,
                  R"json(, "num_partitions": )json", half_world,
                  R"json(, "is_subslice": true, "subslice_bounds": )json",
                  bad_bounds_json, R"json(, "device_assignment": )json",
                  sub_da_json,
                  R"json(, "process_groups": [{"group_name": "1", "group_size": )json",
                  half_world, R"json(, "subgroups": )json", subgroups_json,
                  R"json(}]})json")),
          absl_testing::IsOk());
      expect_load_fails("pkg_bad_bounds", "subslice_bounds mismatch");

      // Permuted subslice-local device_assignment mismatch.
      std::vector<int64_t> reversed_sub_da =  // INT_VEC_OK
          sub_compiled.compiled_device_assignment;
      std::reverse(reversed_sub_da.begin(), reversed_sub_da.end());
      ASSERT_THAT(
          write_bad_pkg(
              "pkg_bad_sub_da", sub_compiled.pjrt_bytes,
              absl::StrCat(
                  R"json({"world_size": )json", world_size,
                  R"json(, "num_partitions": )json", half_world,
                  R"json(, "is_subslice": true, "subslice_bounds": )json",
                  bounds_json, R"json(, "device_assignment": [)json",
                  absl::StrJoin(reversed_sub_da, ","),
                  R"json(], "process_groups": [{"group_name": "1", "group_size": )json",
                  half_world, R"json(, "subgroups": )json", subgroups_json,
                  R"json(}]})json")),
          absl_testing::IsOk());
      expect_load_fails("pkg_bad_sub_da", "device_assignment mismatch");

      // Subgroup partition mismatch (live non-deviceless never falls back to
      // size-only matching).
      std::vector<int> swapped0 = group0_ranks;
      std::vector<int> swapped1 = group1_ranks;
      std::swap(swapped0.back(), swapped1.front());
      const std::string swapped_subgroups_json =
          absl::StrCat("[[", absl::StrJoin(swapped0, ","), "],[",
                       absl::StrJoin(swapped1, ","), "]]");
      ASSERT_THAT(
          write_bad_pkg(
              "pkg_bad_subgroups", sub_compiled.pjrt_bytes,
              absl::StrCat(
                  R"json({"world_size": )json", world_size,
                  R"json(, "num_partitions": )json", half_world,
                  R"json(, "is_subslice": true, "subslice_bounds": )json",
                  bounds_json, R"json(, "device_assignment": )json",
                  sub_da_json,
                  R"json(, "process_groups": [{"group_name": "1", "group_size": )json",
                  half_world, R"json(, "subgroups": )json",
                  swapped_subgroups_json, R"json(}]})json")),
          absl_testing::IsOk());
      expect_load_fails("pkg_bad_subgroups",
                        "matches compiled subgroup partition");

      // Registered c10d group spanning devices outside selected subslice.
      ASSERT_THAT(
          write_bad_pkg(
              "pkg_outside_subslice", sub_compiled.pjrt_bytes,
              absl::StrCat(
                  R"json({"world_size": )json", world_size,
                  R"json(, "num_partitions": )json", half_world,
                  R"json(, "is_subslice": true, "subslice_bounds": )json",
                  bounds_json, R"json(, "device_assignment": )json",
                  sub_da_json,
                  R"json(, "component_partition_world_ranks": [[)json",
                  absl::StrJoin(group0_ranks, ","), "],[",
                  absl::StrJoin(group1_ranks, ","),
                  R"json(]], "process_groups": [{"group_name": "0", "group_size": )json",
                  world_size, R"json(}]})json")),
          absl_testing::IsOk());
      expect_load_fails("pkg_outside_subslice",
                        "outside resolved SPMD device assignment");

      // Deviceless full-slice multi-group package must NOT fall back to
      // size-only matching when a subgroup partition mismatches.
      ASSERT_THAT(
          write_bad_pkg(
              "pkg_deviceless_multigroup_mismatch", full_compiled.pjrt_bytes,
              absl::StrCat(
                  R"json({"deviceless": true, "world_size": )json", world_size,
                  R"json(, "num_partitions": )json", world_size,
                  R"json(, "is_subslice": false, "device_assignment": [)json",
                  absl::StrJoin(GetGlobalRankToDeviceId(), ","),
                  R"json(], "partition_world_ranks": )json", world_ranks_json,
                  R"json(, "process_groups": [{"group_name": "0", "group_size": )json",
                  world_size, R"json(, "subgroups": [)json", world_ranks_json,
                  R"json(]}, {"group_name": "1", "group_size": )json",
                  half_world, R"json(, "subgroups": )json",
                  swapped_subgroups_json, R"json(}]})json")),
          absl_testing::IsOk());
      expect_load_fails("pkg_deviceless_multigroup_mismatch",
                        "matches compiled subgroup partition");
    }

    // 5. Permutation-invariant full-slice load checks.
    ASSERT_TRUE(VerifyPermutationInvariantFullSliceChecks(
        shared_dir, rank, world_size, store, compat_json, world_ranks_json,
        full_compiled, sum_weights));

    // 6. Single-group deviceless subslice resolution: unique size fallback on
    // virtual rank mismatch, bounds-mismatch recompile recovery, and ambiguity
    // rejection once a second live half-world PG exists.
    std::vector<int> alt_group0 = group0_ranks;
    std::vector<int> alt_group1 = group1_ranks;
    std::swap(alt_group0.back(), alt_group1.front());
    const std::string alt_subgroups_json =
        absl::StrCat("[[", absl::StrJoin(alt_group0, ","), "],[",
                     absl::StrJoin(alt_group1, ","), "]]");
    const std::string deviceless_sub_fb_pkg =
        tsl::io::JoinPath(shared_dir, "pkg_deviceless_sub_fb");
    const std::string deviceless_sub_proof_ok_pkg =
        tsl::io::JoinPath(shared_dir, "pkg_deviceless_sub_proof_ok");
    const std::string deviceless_sub_proof_mismatch_pkg =
        tsl::io::JoinPath(shared_dir, "pkg_deviceless_sub_proof_mismatch");
    const std::string deviceless_bounds_recomp_pkg =
        tsl::io::JoinPath(shared_dir, "pkg_deviceless_bounds_recomp");
    if (rank == 0) {
      std::vector<int> part_ranks(half_world);
      std::iota(part_ranks.begin(), part_ranks.end(), 0);
      std::vector<int> reversed_part_ranks = part_ranks;
      std::reverse(reversed_part_ranks.begin(), reversed_part_ranks.end());
      const std::string part_ranks_json =
          absl::StrCat("[[", absl::StrJoin(part_ranks, ","), "]]");
      const std::string reversed_part_ranks_json =
          absl::StrCat("[[", absl::StrJoin(reversed_part_ranks, ","), "]]");
      std::array<int32_t, 3> bad_bounds = bounds;
      if (bad_bounds[0] != bad_bounds[1]) {
        std::swap(bad_bounds[0], bad_bounds[1]);
      } else {
        std::swap(bad_bounds[0], bad_bounds[2]);
      }
      const std::string bad_bounds_json = absl::StrCat(
          "[", bad_bounds[0], ",", bad_bounds[1], ",", bad_bounds[2], "]");
      auto write_deviceless_sub =
          [&](std::string_view pkg_dir, std::string_view override_bounds_json,
              std::string_view compat_policy,
              std::string_view pg_subgroups_json, bool perm_invariant = true,
              std::string_view partition_replica_groups_json =
                  "") -> absl::Status {
        const std::string model_dir =
            tsl::io::JoinPath(pkg_dir, "data/aotinductor/model");
        const std::string stablehlo_json =
            compat_policy == "recompile_from_stablehlo"
                ? R"("model.stablehlo.mlirbc")"
                : R"("")";
        const std::string prg_field =
            partition_replica_groups_json.empty()
                ? ""
                : absl::StrCat(R"json(, "partition_replica_groups": )json",
                               partition_replica_groups_json);
        const std::string manifest_json = absl::StrCat(
            R"json({
              "schema_version": 1, "model_name": "model",
              "executable_file": "model.pjrt", "stablehlo_file": )json",
            stablehlo_json, R"json(, "compat_policy": ")json", compat_policy,
            R"json(", "weights_blob_file": "", "weights_blob_size": 0,
              "compatibility": )json",
            compat_json, R"json(,
              "in_spec": "", "out_spec": "",
              "updates_default_generator_state": false, "mlir_output_count": 1,
              "constants": [],
              "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
              "pjrt_inputs": [{"kind": "user_input", "index": 0}],
              "buffer_mutations": [], "user_input_mutations": [],
              "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [4], "stride": [1], "storage_offset": 0}],
              "spmd": {
                "deviceless": true,
                "device_assignment_permutation_invariant": )json",
            perm_invariant ? "true" : "false",
            R"json(,
                "world_size": )json",
            world_size, R"json(, "num_partitions": )json", half_world,
            R"json(, "is_subslice": true, "subslice_bounds": )json",
            override_bounds_json, R"json(, "device_assignment": )json",
            sub_da_json, R"json(, "component_partition_world_ranks": )json",
            pg_subgroups_json,
            R"json(, "process_groups": [{"group_name": "deviceless_sub", "group_size": )json",
            half_world, R"json(, "subgroups": )json", pg_subgroups_json,
            prg_field,
            R"json(}]
              }
            })json");
        if (const absl::Status status = WriteWrapperFiles(model_dir);
            !status.ok()) {
          return status;
        }
        if (const absl::Status status =
                WriteFile(tsl::io::JoinPath(model_dir, "model.pjrt"),
                          sub_compiled.pjrt_bytes);
            !status.ok()) {
          return status;
        }
        if (compat_policy == "recompile_from_stablehlo") {
          if (const absl::Status status = WriteFile(
                  tsl::io::JoinPath(model_dir, "model.stablehlo.mlirbc"),
                  sub_compiled.stablehlo_bytecode);
              !status.ok()) {
            return status;
          }
        }
        return WriteFile(tsl::io::JoinPath(model_dir, "tpu_manifest.json"),
                         manifest_json);
      };
      ASSERT_THAT(write_deviceless_sub(deviceless_sub_fb_pkg, bounds_json,
                                       "fail_closed", alt_subgroups_json),
                  absl_testing::IsOk());
      ASSERT_THAT(
          write_deviceless_sub(deviceless_bounds_recomp_pkg, bad_bounds_json,
                               "recompile_from_stablehlo", subgroups_json),
          absl_testing::IsOk());
      // Without permutation invariance or explicit `partition_replica_groups`,
      // deviceless size-only fallback must fail closed.
      const std::string deviceless_unproved_pkg =
          tsl::io::JoinPath(shared_dir, "pkg_deviceless_sub_unproved");
      ASSERT_THAT(write_deviceless_sub(deviceless_unproved_pkg, bounds_json,
                                       "fail_closed", alt_subgroups_json,
                                       /*perm_invariant=*/false),
                  absl_testing::IsOk());
      EXPECT_THAT(
          [&]() {
            torch::inductor::AOTIModelPackageLoader unproved(
                deviceless_unproved_pkg, "model");
          },
          ThrowsMessage<std::exception>(
              HasSubstr("no live TPU process group matches compiled subgroup "
                        "partition")));
      // Without permutation invariance, deviceless size-only fallback uses
      // `partition_replica_groups` proof: matching proof succeeds while
      // mismatched order fails closed in
      // `ValidateMatchedPartitionReplicaGroups`.
      ASSERT_THAT(
          write_deviceless_sub(deviceless_sub_proof_ok_pkg, bounds_json,
                               "fail_closed", alt_subgroups_json,
                               /*perm_invariant=*/false, part_ranks_json),
          absl_testing::IsOk());
      ASSERT_THAT(write_deviceless_sub(
                      deviceless_sub_proof_mismatch_pkg, bounds_json,
                      "fail_closed", alt_subgroups_json,
                      /*perm_invariant=*/false, reversed_part_ranks_json),
                  absl_testing::IsOk());
    }
    StoreBarrier(store, rank, world_size, "deviceless_sub_ready");

    // Unique size-only fallback works for single-group deviceless subslice.
    {
      torch::inductor::AOTIModelPackageLoader fb_loader(deviceless_sub_fb_pkg,
                                                        "model");
      const c10::Device tpu(c10::DeviceType::PrivateUse1, 0);
      const float val = in_group0 ? 4.0f : 40.0f;
      std::vector<at::Tensor> out =
          fb_loader.run({at::full({4}, val, at::kFloat).to(tpu)});
      ASSERT_EQ(out.size(), 1);
      EXPECT_TRUE(at::allclose(
          out[0].cpu(),
          at::full({4}, static_cast<float>(half_world) * val, at::kFloat)));
    }
    // Without permutation invariance, explicit matching
    // `partition_replica_groups` allows deviceless size fallback, while
    // mismatched order rejects in `ValidateMatchedPartitionReplicaGroups`.
    {
      torch::inductor::AOTIModelPackageLoader proof_loader(
          deviceless_sub_proof_ok_pkg, "model");
      const c10::Device tpu(c10::DeviceType::PrivateUse1, 0);
      const float val = in_group0 ? 6.0f : 60.0f;
      std::vector<at::Tensor> out =
          proof_loader.run({at::full({4}, val, at::kFloat).to(tpu)});
      ASSERT_EQ(out.size(), 1);
      EXPECT_TRUE(at::allclose(
          out[0].cpu(),
          at::full({4}, static_cast<float>(half_world) * val, at::kFloat)));
    }
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader mismatch_loader(
              deviceless_sub_proof_mismatch_pkg, "model");
        },
        ThrowsMessage<std::exception>(HasSubstr(
            "compiled partition replica groups for SPMD group "
            "'deviceless_sub' do not match live process group topology")));
    // Bounds mismatch recovers via StableHLO recompilation.
    {
      torch::inductor::AOTIModelPackageLoader recomp_loader(
          deviceless_bounds_recomp_pkg, "model");
      const c10::Device tpu(c10::DeviceType::PrivateUse1, 0);
      const float val = in_group0 ? 5.0f : 50.0f;
      std::vector<at::Tensor> out =
          recomp_loader.run({at::full({4}, val, at::kFloat).to(tpu)});
      ASSERT_EQ(out.size(), 1);
      EXPECT_TRUE(at::allclose(
          out[0].cpu(),
          at::full({4}, static_cast<float>(half_world) * val, at::kFloat)));
    }
    StoreBarrier(store, rank, world_size, "before_alt_sub_pg");

    // Adding a second live half-world PG makes deviceless size fallback
    // ambiguous while exact `subgroups` still disambiguates.
    const bool in_alt0 = absl::c_linear_search(alt_group0, rank);
    const std::vector<int>& my_alt_ranks = in_alt0 ? alt_group0 : alt_group1;
    const int alt_sub_rank = static_cast<int>(absl::c_find(my_alt_ranks, rank) -
                                              my_alt_ranks.begin());
    const std::string alt_group_name = in_alt0 ? "alt_1" : "alt_2";
    TT_ASSERT_OK_AND_ASSIGN(
        auto alt_sub_pg,
        InitProcessGroup({.group_name = alt_group_name,
                          .rank = alt_sub_rank,
                          .group_size = half_world,
                          .store = world_pg->getStore(),
                          .store_prefix = alt_group_name + "/"}));
    ASSERT_NE(alt_sub_pg, nullptr);
    if (rank == 0) {
      // Deviceless virtual subgroups that match neither PG fail as ambiguous.
      std::vector<int> unmatched0 = group0_ranks;
      std::vector<int> unmatched1 = group1_ranks;
      std::swap(unmatched0.front(), unmatched1.back());
      const std::string ambig_pkg =
          tsl::io::JoinPath(shared_dir, "pkg_deviceless_ambig");
      const std::string ambig_model_dir =
          tsl::io::JoinPath(ambig_pkg, "data/aotinductor/model");
      const std::string ambig_manifest = absl::StrCat(
          R"json({
            "schema_version": 1, "model_name": "model",
            "executable_file": "model.pjrt", "compat_policy": "fail_closed",
            "weights_blob_file": "", "weights_blob_size": 0,
            "compatibility": )json",
          compat_json, R"json(,
            "in_spec": "", "out_spec": "",
            "updates_default_generator_state": false, "mlir_output_count": 1,
            "constants": [],
            "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
            "pjrt_inputs": [{"kind": "user_input", "index": 0}],
            "buffer_mutations": [], "user_input_mutations": [],
            "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [4], "stride": [1], "storage_offset": 0}],
            "spmd": {
              "deviceless": true,
              "device_assignment_permutation_invariant": true,
              "world_size": )json",
          world_size, R"json(, "num_partitions": )json", half_world,
          R"json(, "is_subslice": true, "subslice_bounds": )json", bounds_json,
          R"json(, "device_assignment": )json", sub_da_json,
          R"json(, "process_groups": [{"group_name": "deviceless_sub", "group_size": )json",
          half_world, R"json(, "subgroups": [[)json",
          absl::StrJoin(unmatched0, ","), "],[", absl::StrJoin(unmatched1, ","),
          R"json(]]}]
            }
          })json");
      ASSERT_THAT(WriteWrapperFiles(ambig_model_dir), absl_testing::IsOk());
      ASSERT_THAT(WriteFile(tsl::io::JoinPath(ambig_model_dir, "model.pjrt"),
                            sub_compiled.pjrt_bytes),
                  absl_testing::IsOk());
      ASSERT_THAT(
          WriteFile(tsl::io::JoinPath(ambig_model_dir, "tpu_manifest.json"),
                    ambig_manifest),
          absl_testing::IsOk());
      EXPECT_THAT(
          [&]() {
            torch::inductor::AOTIModelPackageLoader ambig_loader(ambig_pkg,
                                                                 "model");
          },
          ThrowsMessage<std::exception>(
              HasSubstr("ambiguous live TPU process group")));
      // Exact `subgroups` still disambiguates cleanly.
      EXPECT_NO_THROW({
        torch::inductor::AOTIModelPackageLoader disambiguated(sub_pkg, "model");
      });
    }

    StoreBarrier(store, rank, world_size, "before_shutdown");
    ASSERT_THAT(
        WriteFile(tsl::io::JoinPath(shared_dir, absl::StrCat("done_", rank)),
                  "ok"),
        absl_testing::IsOk());
  }
  DestroyAllProcessGroups();
  Shutdown();
}

TEST(AotSpmdWorkerTest, RunCrossSliceRemapAndOrderedProofWorker) {
  if (std::getenv(kWorkerEnv) == nullptr) {
    GTEST_SKIP() << "Worker test runs only under "
                    "CrossSliceInterleavedShardRemapAndOrderedCollectiveProof.";
  }

  const char* rank_str = std::getenv("RANK");
  const char* world_size_str = std::getenv("WORLD_SIZE");
  const char* shared_dir_str = std::getenv(kSharedDirEnv);
  ASSERT_NE(rank_str, nullptr);
  ASSERT_NE(world_size_str, nullptr);
  ASSERT_NE(shared_dir_str, nullptr);
  int rank = 0;
  int world_size = 0;
  ASSERT_TRUE(absl::SimpleAtoi(rank_str, &rank));
  ASSERT_TRUE(absl::SimpleAtoi(world_size_str, &world_size));
  ASSERT_GE(world_size, 2);
  const int compiled_world_size = world_size * 2;
  const int gathered_len = world_size * 4;
  const std::string shared_dir(shared_dir_str);

  ASSERT_EQ(torch_tpu::Init(), absl::OkStatus());
  {
    TT_ASSERT_OK_AND_ASSIGN(
        auto world_pg,
        InitProcessGroup(
            {.group_name = "0", .rank = rank, .group_size = world_size}));
    c10d::Store& store = *world_pg->getStore();
    TT_ASSERT_OK_AND_ASSIGN(RuntimeCompatibilityInfo compat,
                            CollectRuntimeCompatibilityInfo());
    ASSERT_EQ(compat.num_devices, world_size);
    const std::string live_compat_json = BuildCompatJson(compat);

    RuntimeCompatibilityInfo compiled_compat = compat;
    compiled_compat.num_devices = compiled_world_size;
    const std::string compiled_compat_json = BuildCompatJson(compiled_compat);

    TT_ASSERT_OK_AND_ASSIGN(
        const CompiledTestModule gathered,
        CompileMlirForTest(MakeOrderedAllGatherWithWeightMlir(world_size)));
    TT_ASSERT_OK_AND_ASSIGN(
        const CompiledTestModule gathered_2d_b0,
        CompileMlirForTest(
            MakeOrderedAllGather2dWithWeightMlir(world_size, /*rows=*/1)));
    TT_ASSERT_OK_AND_ASSIGN(
        const CompiledTestModule gathered_2d_b1,
        CompileMlirForTest(
            MakeOrderedAllGather2dWithWeightMlir(world_size, /*rows=*/2)));

    std::vector<int> live_ranks(world_size);
    std::iota(live_ranks.begin(), live_ranks.end(), 0);
    std::vector<int> reversed_live_ranks = live_ranks;
    std::reverse(reversed_live_ranks.begin(), reversed_live_ranks.end());
    std::vector<int> even_ranks;
    std::vector<int> odd_ranks;
    even_ranks.reserve(world_size);
    odd_ranks.reserve(world_size);
    for (int i = 0; i < world_size; ++i) {
      even_ranks.push_back(2 * i);
      odd_ranks.push_back(2 * i + 1);
    }
    const std::string live_ranks_json =
        absl::StrCat("[[", absl::StrJoin(live_ranks, ","), "]]");
    const std::string reversed_ranks_json =
        absl::StrCat("[[", absl::StrJoin(reversed_live_ranks, ","), "]]");
    const std::string interleaved_comps_json =
        absl::StrCat("[[", absl::StrJoin(even_ranks, ","), "],[",
                     absl::StrJoin(odd_ranks, ","), "]]");
    std::vector<int> low_half_ranks(world_size);
    std::iota(low_half_ranks.begin(), low_half_ranks.end(), 0);
    std::vector<int> high_half_ranks(world_size);
    std::iota(high_half_ranks.begin(), high_half_ranks.end(), world_size);
    const std::string contiguous_comps_json =
        absl::StrCat("[[", absl::StrJoin(low_half_ranks, ","), "],[",
                     absl::StrJoin(high_half_ranks, ","), "]]");

    auto write_pkg = [&](std::string_view name, std::string_view compat_json,
                         std::string_view policy, bool sharded,
                         std::string_view spmd_json) -> absl::Status {
      const std::string model_dir =
          tsl::io::JoinPath(shared_dir, name, "data", "aotinductor", "model");
      TT_RETURN_IF_ERROR(WriteWrapperFiles(model_dir));
      TT_RETURN_IF_ERROR(WriteFile(tsl::io::JoinPath(model_dir, "model.pjrt"),
                                   gathered.pjrt_bytes));
      TT_RETURN_IF_ERROR(
          WriteFile(tsl::io::JoinPath(model_dir, "model.stablehlo.mlirbc"),
                    gathered.stablehlo_bytecode));
      if (sharded) {
        for (int r = 0; r < compiled_world_size; ++r) {
          const float val = static_cast<float>((r + 1) * 10);
          TT_RETURN_IF_ERROR(WriteFile(
              tsl::io::JoinPath(model_dir,
                                absl::StrCat("model_weights_rank_", r, ".bin")),
              FloatVectorBlob({val, val, val, val})));
        }
      } else {
        TT_RETURN_IF_ERROR(
            WriteFile(tsl::io::JoinPath(model_dir, "model_weights.blob"),
                      FloatVectorBlob({10.0f, 10.0f, 10.0f, 10.0f})));
      }
      const std::string manifest = absl::StrCat(
          R"json({
            "schema_version": 1, "model_name": "model",
            "executable_file": "model.pjrt",
            "stablehlo_file": "model.stablehlo.mlirbc",
            "compat_policy": ")json",
          policy,
          R"json(",
            "weights_blob_file": ")json",
          sharded ? "" : "model_weights.blob",
          R"json(", "weights_blob_size": 64,
            "compatibility": )json",
          compat_json,
          R"json(,
            "in_spec": "", "out_spec": "",
            "updates_default_generator_state": false, "mlir_output_count": 1,
            "constants": [{
              "name": "p_w", "original_fqn": "w", "kind": "parameter",
              "dtype": "float32", "shape": [4],
              "blob_offset": 0, "blob_nbytes": 16
            }],
            "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
            "pjrt_inputs": [{"kind": "user_input", "index": 0}, {"kind": "constant", "index": 0}],
            "buffer_mutations": [], "user_input_mutations": [],
            "user_outputs": [{"mlir_output_idx": 0, "dtype": "float32", "shape": [)json",
          gathered_len, R"json(], "stride": [1], "storage_offset": 0}],
            "spmd": )json",
          spmd_json, "}");
      return WriteFile(tsl::io::JoinPath(model_dir, "tpu_manifest.json"),
                       manifest);
    };

    if (rank == 0) {
      // 1. Interleaved 2*W-rank sub-mesh sharded package: components
      // [[0,2,...],[1,3,...]]. On W live ranks, live rank r -> shard 2*r.
      ASSERT_THAT(
          write_pkg(
              "pkg_interleaved_sharded", compiled_compat_json,
              "recompile_from_stablehlo", /*sharded=*/true,
              absl::StrCat(
                  R"json({"world_size": )json", compiled_world_size,
                  R"json(, "num_partitions": )json", world_size,
                  R"json(, "is_subslice": true, "subslice_bounds": [)json",
                  world_size,
                  R"json(, 1, 1], "component_partition_world_ranks": )json",
                  interleaved_comps_json,
                  R"json(, "rank_weights_file_template": "model_weights_rank_{rank}.bin", "process_groups": [{"group_name": "1", "group_size": )json",
                  world_size, R"json(, "subgroups": )json",
                  interleaved_comps_json,
                  R"json(, "partition_replica_groups": )json", live_ranks_json,
                  R"json(}]})json")),
          absl_testing::IsOk());

      // 2. Sharded 2*W-rank package WITHOUT component_partition_world_ranks:
      // must fail closed on W live ranks because shard remap is unavailable.
      ASSERT_THAT(
          write_pkg(
              "pkg_sharded_no_remap", compiled_compat_json,
              "recompile_from_stablehlo", /*sharded=*/true,
              absl::StrCat(
                  R"json({"world_size": )json", compiled_world_size,
                  R"json(, "num_partitions": )json", world_size,
                  R"json(, "is_subslice": true, "subslice_bounds": [)json",
                  world_size,
                  R"json(, 1, 1], "rank_weights_file_template": "model_weights_rank_{rank}.bin", "process_groups": [{"group_name": "1", "group_size": )json",
                  world_size, R"json(, "subgroups": )json",
                  interleaved_comps_json,
                  R"json(, "partition_replica_groups": )json", live_ranks_json,
                  R"json(}]})json")),
          absl_testing::IsOk());

      // 3. Missing logical equivalence proof (neither component map nor
      // partition_replica_groups) under recompile_from_stablehlo.
      ASSERT_THAT(
          write_pkg(
              "pkg_missing_proof_recompile", compiled_compat_json,
              "recompile_from_stablehlo", /*sharded=*/false,
              absl::StrCat(
                  R"json({"world_size": )json", compiled_world_size,
                  R"json(, "num_partitions": )json", world_size,
                  R"json(, "is_subslice": true, "subslice_bounds": [)json",
                  world_size,
                  R"json(, 1, 1], "process_groups": [{"group_name": "1", "group_size": )json",
                  world_size, R"json(, "subgroups": )json",
                  interleaved_comps_json, R"json(}]})json")),
          absl_testing::IsOk());

      // 3b. Cross-slice group omitting subgroups still requires
      // partition_replica_groups even when component_partition_world_ranks
      // is present.
      ASSERT_THAT(
          write_pkg(
              "pkg_cross_slice_no_subgroups_missing_proof",
              compiled_compat_json, "recompile_from_stablehlo",
              /*sharded=*/false,
              absl::StrCat(
                  R"json({"world_size": )json", compiled_world_size,
                  R"json(, "num_partitions": )json", world_size,
                  R"json(, "is_subslice": true, "subslice_bounds": [)json",
                  world_size,
                  R"json(, 1, 1], "component_partition_world_ranks": )json",
                  interleaved_comps_json,
                  R"json(, "process_groups": [{"group_name": "0", "group_size": )json",
                  world_size, R"json(}]})json")),
          absl_testing::IsOk());

      // 4a/4b. Reversed partition_replica_groups rejected under BOTH
      // fail_closed (same-world W-rank) and recompile_from_stablehlo (2*W->W).
      ASSERT_THAT(
          write_pkg(
              "pkg_reversed_fail_closed", live_compat_json, "fail_closed",
              /*sharded=*/false,
              absl::StrCat(
                  R"json({"world_size": )json", world_size,
                  R"json(, "num_partitions": )json", world_size,
                  R"json(, "is_subslice": false, "process_groups": [{"group_name": "0", "group_size": )json",
                  world_size, R"json(, "subgroups": )json", live_ranks_json,
                  R"json(, "partition_replica_groups": )json",
                  reversed_ranks_json, R"json(}]})json")),
          absl_testing::IsOk());
      ASSERT_THAT(
          write_pkg(
              "pkg_reversed_recompile", compiled_compat_json,
              "recompile_from_stablehlo", /*sharded=*/false,
              absl::StrCat(
                  R"json({"world_size": )json", compiled_world_size,
                  R"json(, "num_partitions": )json", world_size,
                  R"json(, "is_subslice": true, "subslice_bounds": [)json",
                  world_size,
                  R"json(, 1, 1], "process_groups": [{"group_name": "1", "group_size": )json",
                  world_size, R"json(, "subgroups": )json",
                  interleaved_comps_json,
                  R"json(, "partition_replica_groups": )json",
                  reversed_ranks_json, R"json(}]})json")),
          absl_testing::IsOk());

      // 5. Explicit matching partition_replica_groups (non-sharded) succeeds
      // under recompile_from_stablehlo.
      ASSERT_THAT(
          write_pkg(
              "pkg_explicit_proof_recompile", compiled_compat_json,
              "recompile_from_stablehlo", /*sharded=*/false,
              absl::StrCat(
                  R"json({"world_size": )json", compiled_world_size,
                  R"json(, "num_partitions": )json", world_size,
                  R"json(, "is_subslice": true, "subslice_bounds": [)json",
                  world_size,
                  R"json(, 1, 1], "process_groups": [{"group_name": "1", "group_size": )json",
                  world_size, R"json(, "subgroups": )json",
                  interleaved_comps_json,
                  R"json(, "partition_replica_groups": )json", live_ranks_json,
                  R"json(}]})json")),
          absl_testing::IsOk());
      // 6. Non-subslice package with empty process_groups and
      // num_partitions > live devices must fail closed even under
      // recompile_from_stablehlo.
      ASSERT_THAT(
          write_pkg(
              "pkg_too_many_partitions", compiled_compat_json,
              "recompile_from_stablehlo", /*sharded=*/false,
              absl::StrCat(
                  R"json({"world_size": )json", compiled_world_size,
                  R"json(, "num_partitions": )json", compiled_world_size,
                  R"json(, "is_subslice": false, "process_groups": []})json")),
          absl_testing::IsOk());

      // 7a & 7b. Multi-bucket sharded interleaved remap: agreeing buckets
      // succeed and load shard 2*rank across both buckets, while disagreeing
      // buckets fail closed.
      auto write_multi_bucket_sharded =
          [&](std::string_view name, std::string_view spmd_b0,
              std::string_view spmd_b1) -> absl::Status {
        const std::string model_dir =
            tsl::io::JoinPath(shared_dir, name, "data", "aotinductor", "model");
        TT_RETURN_IF_ERROR(WriteWrapperFiles(model_dir));
        TT_RETURN_IF_ERROR(
            WriteFile(tsl::io::JoinPath(model_dir, "model_b0.pjrt"),
                      gathered_2d_b0.pjrt_bytes));
        TT_RETURN_IF_ERROR(
            WriteFile(tsl::io::JoinPath(model_dir, "model_b1.pjrt"),
                      gathered_2d_b1.pjrt_bytes));
        TT_RETURN_IF_ERROR(
            WriteFile(tsl::io::JoinPath(model_dir, "model_b0.stablehlo.mlirbc"),
                      gathered_2d_b0.stablehlo_bytecode));
        TT_RETURN_IF_ERROR(
            WriteFile(tsl::io::JoinPath(model_dir, "model_b1.stablehlo.mlirbc"),
                      gathered_2d_b1.stablehlo_bytecode));
        for (int r = 0; r < compiled_world_size; ++r) {
          const float val = static_cast<float>((r + 1) * 10);
          TT_RETURN_IF_ERROR(WriteFile(
              tsl::io::JoinPath(model_dir,
                                absl::StrCat("model_weights_rank_", r, ".bin")),
              FloatVectorBlob({val, val, val, val})));
        }
        auto make_b = [&](int idx, int rows, std::string_view spmd_json) {
          return absl::StrCat(
              R"json({"executable_file":"model_b)json", idx,
              R"json(.pjrt","stablehlo_file":"model_b)json", idx,
              R"json(.stablehlo.mlirbc","updates_default_generator_state":false,"mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[)json",
              rows,
              R"json(,4]}],"pjrt_inputs":[{"kind":"user_input","index":0},{"kind":"constant","index":0}],"buffer_mutations":[],"user_input_mutations":[],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[)json",
              rows, ",", gathered_len, R"json(],"stride":[)json", gathered_len,
              R"json(,1],"storage_offset":0}],"spmd":)json", spmd_json, "}");
        };
        const std::string manifest = absl::StrCat(
            R"json({"schema_version":1,"model_name":"model","compat_policy":"recompile_from_stablehlo","weights_blob_file":"","weights_blob_size":64,"compatibility":)json",
            compiled_compat_json,
            R"json(,"in_spec":"","out_spec":"","constants":[{"name":"p_w","original_fqn":"w","kind":"parameter","dtype":"float32","shape":[4],"blob_offset":0,"blob_nbytes":16}],"buckets":[)json",
            make_b(0, 1, spmd_b0), ",", make_b(1, 2, spmd_b1), "]}");
        return WriteFile(tsl::io::JoinPath(model_dir, "tpu_manifest.json"),
                         manifest);
      };
      const std::string spmd_interleaved = absl::StrCat(
          R"json({"world_size":)json", compiled_world_size,
          R"json(,"num_partitions":)json", world_size,
          R"json(,"is_subslice":true,"subslice_bounds":[)json", world_size,
          R"json(,1,1],"component_partition_world_ranks":)json",
          interleaved_comps_json,
          R"json(,"rank_weights_file_template":"model_weights_rank_{rank}.bin","process_groups":[{"group_name":"1","group_size":)json",
          world_size, R"json(,"subgroups":)json", interleaved_comps_json,
          R"json(,"partition_replica_groups":)json", live_ranks_json,
          R"json(}]})json");
      const std::string spmd_contiguous = absl::StrCat(
          R"json({"world_size":)json", compiled_world_size,
          R"json(,"num_partitions":)json", world_size,
          R"json(,"is_subslice":true,"subslice_bounds":[)json", world_size,
          R"json(,1,1],"component_partition_world_ranks":)json",
          contiguous_comps_json,
          R"json(,"rank_weights_file_template":"model_weights_rank_{rank}.bin","process_groups":[{"group_name":"1","group_size":)json",
          world_size, R"json(,"subgroups":)json", contiguous_comps_json,
          R"json(,"partition_replica_groups":)json", live_ranks_json,
          R"json(}]})json");
      ASSERT_THAT(
          write_multi_bucket_sharded("pkg_multi_bucket_interleaved_sharded",
                                     spmd_interleaved, spmd_interleaved),
          absl_testing::IsOk());
      ASSERT_THAT(
          write_multi_bucket_sharded("pkg_multi_bucket_disagree_sharded",
                                     spmd_interleaved, spmd_contiguous),
          absl_testing::IsOk());
    }
    StoreBarrier(store, rank, world_size, "cross_slice_pkgs_ready");

    const c10::Device tpu("tpu:0");
    at::Tensor x =
        at::full({4}, static_cast<float>(rank + 1), at::kFloat).to(tpu);

    // 1. Interleaved shard remap: live rank r has x=(r+1) and opens compiled
    // shard 2*r with w=(2*r+1)*10, NOT shard r with w=(r+1)*10.
    {
      torch::inductor::AOTIModelPackageLoader loader(
          tsl::io::JoinPath(shared_dir, "pkg_interleaved_sharded"), "model");
      std::vector<at::Tensor> out = loader.run({x});
      ASSERT_EQ(out.size(), 1);
      std::vector<float> expected_vals;
      expected_vals.reserve(gathered_len);
      for (int p = 0; p < world_size; ++p) {
        const float v =
            static_cast<float>(p + 1) + static_cast<float>((2 * p + 1) * 10);
        for (int k = 0; k < 4; ++k) {
          expected_vals.push_back(v);
        }
      }
      at::Tensor expected = at::tensor(expected_vals, at::kFloat);
      EXPECT_TRUE(at::allclose(out[0].cpu(), expected))
          << "rank " << rank << " got " << out[0].cpu();
    }

    // 2. Sharded package without unique compiled->live remap fails closed.
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader bad_loader(
              tsl::io::JoinPath(shared_dir, "pkg_sharded_no_remap"), "model");
        },
        ThrowsMessage<std::exception>(
            HasSubstr("cannot load sharded weights when live world size")));

    // 3. Missing logical equivalence proof fails before fallback.
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader bad_loader(
              tsl::io::JoinPath(shared_dir, "pkg_missing_proof_recompile"),
              "model");
        },
        ThrowsMessage<std::exception>(
            HasSubstr("without explicit component_partition_world_ranks or "
                      "partition_replica_groups")));

    // 3b. Cross-slice group omitting subgroups still requires explicit proof.
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader bad_loader(
              tsl::io::JoinPath(shared_dir,
                                "pkg_cross_slice_no_subgroups_missing_proof"),
              "model");
        },
        ThrowsMessage<std::exception>(HasSubstr(
            "missing partition_replica_groups proof for SPMD group")));

    // 4a & 4b. Reversed ordered partition_replica_groups rejected under both
    // fail_closed and recompile_from_stablehlo.
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader bad_loader(
              tsl::io::JoinPath(shared_dir, "pkg_reversed_fail_closed"),
              "model");
        },
        ThrowsMessage<std::exception>(
            HasSubstr("compiled partition replica groups for SPMD group")));
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader bad_loader(
              tsl::io::JoinPath(shared_dir, "pkg_reversed_recompile"), "model");
        },
        ThrowsMessage<std::exception>(
            HasSubstr("compiled partition replica groups for SPMD group")));

    // 5. Explicit matching partition_replica_groups (non-sharded) succeeds.
    {
      torch::inductor::AOTIModelPackageLoader loader(
          tsl::io::JoinPath(shared_dir, "pkg_explicit_proof_recompile"),
          "model");
      std::vector<at::Tensor> out = loader.run({x});
      ASSERT_EQ(out.size(), 1);
      std::vector<float> expected_vals;
      expected_vals.reserve(gathered_len);
      for (int p = 0; p < world_size; ++p) {
        const float v = static_cast<float>(p + 1) + 10.0f;
        for (int k = 0; k < 4; ++k) {
          expected_vals.push_back(v);
        }
      }
      at::Tensor expected = at::tensor(expected_vals, at::kFloat);
      EXPECT_TRUE(at::allclose(out[0].cpu(), expected));
    }

    // 6. Non-subslice package exceeding live device count fails closed.
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader bad_loader(
              tsl::io::JoinPath(shared_dir, "pkg_too_many_partitions"),
              "model");
        },
        ThrowsMessage<std::exception>(HasSubstr("runtime only has")));

    // 7a. Multi-bucket sharded package where all buckets agree on the
    // interleaved remap loads shard 2*rank and executes both buckets
    // accurately.
    {
      torch::inductor::AOTIModelPackageLoader loader(
          tsl::io::JoinPath(shared_dir, "pkg_multi_bucket_interleaved_sharded"),
          "model");
      std::vector<float> expected_row;
      expected_row.reserve(gathered_len);
      for (int p = 0; p < world_size; ++p) {
        const float v =
            static_cast<float>(p + 1) + static_cast<float>((2 * p + 1) * 10);
        for (int k = 0; k < 4; ++k) {
          expected_row.push_back(v);
        }
      }
      for (const int rows : {1, 2}) {
        at::Tensor x2d =
            at::full({rows, 4}, static_cast<float>(rank + 1), at::kFloat)
                .to(tpu);
        std::vector<at::Tensor> out = loader.run({x2d});
        ASSERT_EQ(out.size(), 1);
        at::Tensor expected =
            at::tensor(expected_row, at::kFloat).unsqueeze(0).repeat({rows, 1});
        EXPECT_TRUE(at::allclose(out[0].cpu(), expected))
            << "rows=" << rows << " rank=" << rank << " got " << out[0].cpu();
      }
    }

    // 7b. Multi-bucket sharded package whose buckets disagree on the
    // compiled-to-live rank remap must fail closed.
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader bad_loader(
              tsl::io::JoinPath(shared_dir,
                                "pkg_multi_bucket_disagree_sharded"),
              "model");
        },
        ThrowsMessage<std::exception>(HasSubstr(
            "disagrees with bucket 0 on compiled-to-live rank mapping")));
    StoreBarrier(store, rank, world_size, "cross_slice_done");
    ASSERT_THAT(
        WriteFile(tsl::io::JoinPath(shared_dir, absl::StrCat("done_", rank)),
                  "ok"),
        absl_testing::IsOk());
  }
  DestroyAllProcessGroups();
  Shutdown();
}

TEST(AotSpmdRunnerTpuTest, EndToEndMultiChipSpmd) {
  if (std::getenv(kWorkerEnv) != nullptr) {
    GTEST_SKIP();
  }

  const int world_size = static_cast<int>(GetTpuDeviceCount());
  ASSERT_GE(world_size, 4);
  ASSERT_EQ(world_size % 2, 0);
  RunWorkerSubProcesses(world_size, "AotSpmdWorkerTest.RunWorker", "run");
}

TEST(AotSpmdRunnerTpuTest,
     CrossSliceInterleavedShardRemapAndOrderedCollectiveProof) {
  if (std::getenv(kWorkerEnv) != nullptr) {
    GTEST_SKIP();
  }

  const int world_size = static_cast<int>(GetTpuDeviceCount());
  ASSERT_GE(world_size, 2);
  RunWorkerSubProcesses(
      world_size, "AotSpmdWorkerTest.RunCrossSliceRemapAndOrderedProofWorker",
      "cross_slice");
}

#else  // !TT_TORCH_VERSION_GE(2, 12)

TEST(RunnerSpmdTpuTest, RequiresTorch212OrNewer) {
  GTEST_SKIP() << "AOTIModelContainerRunnerTpu requires PyTorch 2.12 or later.";
}

#endif  // TT_TORCH_VERSION_GE(2, 12)

}  // namespace
}  // namespace torch_tpu::aot
