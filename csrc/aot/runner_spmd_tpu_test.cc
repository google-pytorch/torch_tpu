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
#include "absl/algorithm/container.h"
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

absl::Status WriteWrapperFiles(std::string_view model_dir) {
  TT_RETURN_IF_ERROR(
      WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper.so"), ""));
  return WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper_metadata.json"),
                   R"({"AOTI_DEVICE_KEY": "tpu", "AOTI_MODEL_NAME": "model"})");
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
      EXPECT_THAT([&]() { (void)ext_loader.run({x}); },
                  ThrowsMessage<std::exception>(HasSubstr("is not loaded")));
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

      // Subslice bounds mismatch.
      ASSERT_THAT(
          write_bad_pkg(
              "pkg_bad_bounds", sub_compiled.pjrt_bytes,
              absl::StrCat(
                  R"json({"world_size": )json", world_size,
                  R"json(, "num_partitions": )json", half_world,
                  R"json(, "is_subslice": true, "subslice_bounds": [99, 1, 1], "device_assignment": )json",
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

      // Subgroup partition mismatch.
      std::vector<int> swapped0 = group0_ranks;
      std::vector<int> swapped1 = group1_ranks;
      std::swap(swapped0.back(), swapped1.front());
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
                  half_world, R"json(, "subgroups": [[)json",
                  absl::StrJoin(swapped0, ","), "],[",
                  absl::StrJoin(swapped1, ","), R"json(]]}]})json")),
          absl_testing::IsOk());
      expect_load_fails("pkg_bad_subgroups",
                        "matches compiled subgroup partition");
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

TEST(AotSpmdRunnerTpuTest, EndToEndMultiChipSpmd) {
  if (std::getenv(kWorkerEnv) != nullptr) {
    GTEST_SKIP();
  }

  const int world_size = static_cast<int>(GetTpuDeviceCount());
  ASSERT_GE(world_size, 4);
  ASSERT_EQ(world_size % 2, 0);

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
      CreateUniqueTempDir(testing::TempDir(), "aot_spmd_shared", "run"));

  std::vector<std::unique_ptr<tsl::SubProcess>> workers;
  workers.reserve(world_size);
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
        {"TESTBRIDGE_TEST_ONLY", "AotSpmdWorkerTest.RunWorker"},
    };
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<tsl::SubProcess> worker,
        StartWorkerSubProcess("/proc/self/exe", env_overrides));
    workers.push_back(std::move(worker));
  }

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

}  // namespace
}  // namespace torch_tpu::aot
