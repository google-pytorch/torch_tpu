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

// Pure-C++ end-to-end tests for AOTIModelContainerRunnerTpu behind PyTorch's
// unmodified `torch::inductor::AOTIModelPackageLoader` with zero Python
// runtime.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>  // NOLINT(build/c++11)
#include <unordered_map>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Generator.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/_neg_view.h"
#include "ATen/ops/allclose.h"
#include "ATen/ops/arange.h"
#include "ATen/ops/empty.h"
#include "ATen/ops/full.h"
#include "ATen/ops/tensor.h"
#include "ATen/ops/zeros.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/ScalarType.h"
#include "c10/core/TensorOptions.h"
#include "csrc/aot/aot_test_utils.h"
#include "csrc/aot/compatibility.h"
#include "csrc/aot/manifest.h"
#include "csrc/aot/output_reconstructor.h"
#include "csrc/aot/runner.h"  // IWYU pragma: keep
#include "csrc/api/runtime.h"
#include "csrc/common/compilation_cache_utils.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/device_gen_impl.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "torch/csrc/inductor/aoti_package/model_package_loader.h"
#include "torch/csrc/inductor/aoti_runner/model_container_runner.h"
#include "torch/headeronly/core/ScalarType.h"
#include "tsl/platform/path.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/proto/pjrt_abi_version.pb.h"

namespace torch_tpu::aot {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;
using ::testing::UnorderedElementsAre;

#if TT_TORCH_VERSION_GE(2, 12)

constexpr const char* kWeightAndBufMlir = R"mlir(
  module @weight_and_buf {
    func.func @main(%x: tensor<4xf32>, %w: tensor<4xf32>, %buf: tensor<4xf32>)
        -> (tensor<4xf32>, tensor<4xf32>) {
      %0 = stablehlo.add %x, %w : tensor<4xf32>
      %one = stablehlo.constant dense<1.0> : tensor<4xf32>
      %1 = stablehlo.add %buf, %one : tensor<4xf32>
      return %0, %1 : tensor<4xf32>, tensor<4xf32>
    }
  }
)mlir";

constexpr const char* kWrapperMeta =
    R"json({"AOTI_DEVICE_KEY": "tpu", "AOTI_MODEL_NAME": "model"})json";

struct WeightAndBufPackageArtifacts {
  CompiledTestModule compiled;
  std::string blob;
  std::string manifest;
};

absl::StatusOr<WeightAndBufPackageArtifacts> BuildWeightAndBufArtifacts() {
  WeightAndBufPackageArtifacts out;
  TT_ASSIGN_OR_RETURN(out.compiled, CompileMlirForTest(kWeightAndBufMlir));
  TT_ASSIGN_OR_RETURN(const RuntimeCompatibilityInfo compat,
                      CollectRuntimeCompatibilityInfo());
  out.blob =
      FloatVectorBlob({1.0f, 2.0f, 3.0f, 4.0f, 10.0f, 20.0f, 30.0f, 40.0f});

  out.manifest = absl::StrCat(
      R"json({
  "schema_version": 1,
  "model_name": "model",
  "executable_file": "model.pjrt",
  "stablehlo_file": "model.stablehlo.mlirbc",
  "compat_policy": "fail_closed",
  "weights_blob_file": "model_weights.blob",
  "weights_blob_size": 64,
  "compatibility": )json",
      BuildCompatJson(compat),
      R"json(,
  "in_spec": "IN_SPEC",
  "out_spec": "OUT_SPEC",
  "updates_default_generator_state": false,
  "mlir_output_count": 2,
  "constants": [
    {
      "name": "p_weight",
      "original_fqn": "weight",
      "kind": "parameter",
      "dtype": "float32",
      "shape": [4],
      "blob_offset": 0,
      "blob_nbytes": 16
    },
    {
      "name": "b_counter",
      "original_fqn": "counter",
      "kind": "buffer",
      "dtype": "float32",
      "shape": [4],
      "blob_offset": 16,
      "blob_nbytes": 16
    }
  ],
  "user_inputs": [
    {"name": "x", "dtype": "float32", "shape": [4]}
  ],
  "pjrt_inputs": [
    {"kind": "user_input", "index": 0},
    {"kind": "constant", "index": 0},
    {"kind": "constant", "index": 1}
  ],
  "buffer_mutations": [
    {"mlir_output_idx": 1, "constant_idx": 1}
  ],
  "user_input_mutations": [],
  "user_outputs": [
    {
      "mlir_output_idx": 0,
      "dtype": "float32",
      "shape": [4],
      "stride": [1],
      "storage_offset": 0
    },
    {
      "mlir_output_idx": 1,
      "dtype": "float32",
      "shape": [4],
      "stride": [1],
      "storage_offset": 0
    }
  ]
})json");
  return out;
}

class RunnerTpuTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    ASSERT_EQ(torch_tpu::Init(), absl::OkStatus());
  }

  static void TearDownTestSuite() { torch_tpu::Shutdown(); }

  absl::StatusOr<std::string> UniqueTempDir(std::string_view suffix) {
    return CreateUniqueTempDir(testing::TempDir(), "aot_runner_test", suffix);
  }

  absl::StatusOr<std::string> WriteWeightAndBufZip(
      const WeightAndBufPackageArtifacts& art, std::string_view suffix) {
    TT_ASSIGN_OR_RETURN(const std::string dir, UniqueTempDir(suffix));
    const std::string zip_path = tsl::io::JoinPath(dir, "package.pt2");
    const std::vector<ZipEntry> entries = {
        {"tmp/archive_format", "pt2"},
        {"tmp/version", "0"},
        {"tmp/data/aotinductor/model/model.wrapper.so", ""},
        {"tmp/data/aotinductor/model/model.wrapper_metadata.json",
         kWrapperMeta},
        {"tmp/data/aotinductor/model/model.pjrt", art.compiled.pjrt_bytes},
        {"tmp/data/aotinductor/model/model.stablehlo.mlirbc",
         art.compiled.stablehlo_bytecode},
        {"tmp/data/aotinductor/model/model_weights.blob", art.blob},
        {"tmp/data/aotinductor/model/tpu_manifest.json", art.manifest},
    };
    TT_RETURN_IF_ERROR(WriteUncompressedZip(zip_path, entries));
    return zip_path;
  }
};

TEST_F(RunnerTpuTest, LoadPt2ZipRunBufferMutationCpuUpdateAndExtractRoundTrip) {
  TT_ASSERT_OK_AND_ASSIGN(const WeightAndBufPackageArtifacts art,
                          BuildWeightAndBufArtifacts());
  TT_ASSERT_OK_AND_ASSIGN(const std::string zip_path,
                          WriteWeightAndBufZip(art, "zip_basic"));

  torch::inductor::AOTIModelPackageLoader zip_loader(zip_path);
  EXPECT_EQ(zip_loader.get_metadata()["AOTI_DEVICE_KEY"], "tpu");
  EXPECT_THAT(zip_loader.get_call_spec(), ElementsAre("IN_SPEC", "OUT_SPEC"));
  EXPECT_THAT(zip_loader.get_constant_fqns(),
              UnorderedElementsAre("weight", "counter"));

  const c10::Device tpu("tpu:0");
  at::Tensor x = at::tensor({0.5f, 1.5f, 2.5f, 3.5f}, at::kFloat).to(tpu);
  std::vector<at::Tensor> out1 = zip_loader.run({x});
  ASSERT_EQ(out1.size(), 2);
  EXPECT_TRUE(at::allclose(out1[0].cpu(),
                           at::tensor({1.5f, 3.5f, 5.5f, 7.5f}, at::kFloat)));
  EXPECT_TRUE(at::allclose(
      out1[1].cpu(), at::tensor({11.0f, 21.0f, 31.0f, 41.0f}, at::kFloat)));

  // Second run observes persisted buffer mutation.
  std::vector<at::Tensor> boxed_inputs = {x};
  std::vector<at::Tensor> out2 = zip_loader.boxed_run(std::move(boxed_inputs));
  EXPECT_TRUE(at::allclose(
      out2[1].cpu(), at::tensor({12.0f, 22.0f, 32.0f, 42.0f}, at::kFloat)));

  // Extract constants map must be keyed by original_fqn and round-trip into
  // `load_constants`.
  auto* runner = zip_loader.get_runner();
  ASSERT_NE(runner, nullptr);
  std::unordered_map<std::string, at::Tensor> extracted =
      runner->extract_constants_map(/*use_inactive=*/false);
  ASSERT_EQ(extracted.size(), 2);
  ASSERT_EQ(extracted.count("weight"), 1);
  ASSERT_EQ(extracted.count("counter"), 1);
  EXPECT_TRUE(at::allclose(extracted.at("weight").cpu(),
                           at::tensor({1.0f, 2.0f, 3.0f, 4.0f}, at::kFloat)));
  EXPECT_TRUE(
      at::allclose(extracted.at("counter").cpu(),
                   at::tensor({12.0f, 22.0f, 32.0f, 42.0f}, at::kFloat)));
  // Reload extracted constants directly back through `load_constants`.
  zip_loader.load_constants(extracted, /*use_inactive=*/false,
                            /*check_full_update=*/true);

#if TT_TORCH_VERSION_GE(2, 13)
  // In-place update from CPU (`allow_h2d_copy=true`).
  std::unordered_map<std::string, at::Tensor> cpu_update = {
      {"weight", at::full({4}, 10.0f, at::kFloat)},
      {"counter", at::full({4}, 0.0f, at::kFloat)},
  };
  zip_loader.load_constants(cpu_update, /*use_inactive=*/false,
                            /*check_full_update=*/true,
                            /*user_managed=*/false, /*allow_h2d_copy=*/true);
  std::vector<at::Tensor> out3 = zip_loader.run({x});
  EXPECT_TRUE(at::allclose(
      out3[0].cpu(), at::tensor({10.5f, 11.5f, 12.5f, 13.5f}, at::kFloat)));
  EXPECT_TRUE(at::allclose(out3[1].cpu(),
                           at::tensor({1.0f, 1.0f, 1.0f, 1.0f}, at::kFloat)));
#endif  // TT_TORCH_VERSION_GE(2, 13)
}

TEST_F(RunnerTpuTest, InactiveDoubleBufferingSwapErrorsAndPartialParamUpdate) {
  TT_ASSERT_OK_AND_ASSIGN(const WeightAndBufPackageArtifacts art,
                          BuildWeightAndBufArtifacts());
  TT_ASSERT_OK_AND_ASSIGN(const std::string zip_path,
                          WriteWeightAndBufZip(art, "zip_inactive"));

  torch::inductor::AOTIModelPackageLoader loader(zip_path);
  auto* runner = loader.get_runner();
  ASSERT_NE(runner, nullptr);
  const c10::Device tpu("tpu:0");
  at::Tensor x = at::tensor({0.5f, 1.5f, 2.5f, 3.5f}, at::kFloat).to(tpu);

  // Swapping before populating inactive constants fails closed.
#if TT_TORCH_VERSION_GE(2, 13)
  EXPECT_THAT(
      [&]() { runner->swap_constant_buffer(); },
      ThrowsMessage<std::exception>(HasSubstr("is not populated before swap")));
#else   // !TT_TORCH_VERSION_GE(2, 13)
  EXPECT_THROW(runner->swap_constant_buffer(), std::exception);
#endif  // TT_TORCH_VERSION_GE(2, 13)

  // Updating only the buffer (leaving parameter unpopulated) makes swap fail.
  std::unordered_map<std::string, at::Tensor> only_buffer = {
      {"counter", at::full({4}, 50.0f, at::kFloat).to(tpu)},
  };
  loader.load_constants(only_buffer, /*use_inactive=*/true,
                        /*check_full_update=*/false);
#if TT_TORCH_VERSION_GE(2, 13)
  EXPECT_THAT([&]() { runner->swap_constant_buffer(); },
              ThrowsMessage<std::exception>(
                  HasSubstr("inactive constant 'weight' is not populated")));
#else   // !TT_TORCH_VERSION_GE(2, 13)
  EXPECT_THROW(runner->swap_constant_buffer(), std::exception);
#endif  // TT_TORCH_VERSION_GE(2, 13)

  // A follow-up parameter-only inactive update must preserve the already-staged
  // inactive buffer instead of clobbering it with the active buffer.
  std::unordered_map<std::string, at::Tensor> staged_param = {
      {"weight", at::full({4}, 200.0f, at::kFloat).to(tpu)},
  };
  loader.load_constants(staged_param, /*use_inactive=*/true,
                        /*check_full_update=*/true);
  runner->swap_constant_buffer();
  std::vector<at::Tensor> staged_out = loader.run({x});
  EXPECT_TRUE(
      at::allclose(staged_out[0].cpu(),
                   at::tensor({200.5f, 201.5f, 202.5f, 203.5f}, at::kFloat)));
  EXPECT_TRUE(
      at::allclose(staged_out[1].cpu(), at::full({4}, 51.0f, at::kFloat)));

  // Carrying over a runner-owned active mutable buffer during a
  // user_managed=true inactive update must clone the buffer and preserve
  // runner ownership so post-swap mutations do not alias the inactive buffer.
  runner->free_inactive_constant_buffer();
  EXPECT_TRUE(runner->extract_constants_map(/*use_inactive=*/true).empty());
  at::Tensor um_weight = at::full({4}, 300.0f, at::kFloat).to(tpu);
  std::unordered_map<std::string, at::Tensor> um_param_only = {
      {"weight", um_weight},
  };
  loader.load_constants(um_param_only, /*use_inactive=*/true,
                        /*check_full_update=*/true,
                        /*user_managed=*/true);
  runner->swap_constant_buffer();
  std::vector<at::Tensor> um_carry_out = loader.run({x});
  EXPECT_TRUE(
      at::allclose(um_carry_out[0].cpu(),
                   at::tensor({300.5f, 301.5f, 302.5f, 303.5f}, at::kFloat)));
  EXPECT_TRUE(
      at::allclose(um_carry_out[1].cpu(), at::full({4}, 52.0f, at::kFloat)));
  auto inactive_after_mut =
      runner->extract_constants_map(/*use_inactive=*/true);
  ASSERT_TRUE(inactive_after_mut.contains("counter"));
  EXPECT_TRUE(at::allclose(inactive_after_mut.at("counter").cpu(),
                           at::full({4}, 51.0f, at::kFloat)));
  runner->free_inactive_constant_buffer();
  EXPECT_TRUE(runner->extract_constants_map(/*use_inactive=*/true).empty());

  // Upstream AOTI parity: parameter-only full inactive update carries over the
  // omitted buffer from active_constants_ so swap_constant_buffer() succeeds.
  std::unordered_map<std::string, at::Tensor> param_only = {
      {"weight", at::full({4}, 100.0f, at::kFloat).to(tpu)},
  };
  loader.load_constants(param_only, /*use_inactive=*/true,
                        /*check_full_update=*/true);
  runner->swap_constant_buffer();
#if TT_TORCH_VERSION_GE(2, 14)
  EXPECT_TRUE(runner->did_call_load_constants());
#endif
  std::vector<at::Tensor> out = loader.run({x});
  EXPECT_TRUE(at::allclose(
      out[0].cpu(), at::tensor({100.5f, 101.5f, 102.5f, 103.5f}, at::kFloat)));
  EXPECT_TRUE(at::allclose(out[1].cpu(), at::full({4}, 53.0f, at::kFloat)));

  // Back-to-back parameter-only inactive reload + swap WITHOUT calling
  // free_inactive_constant_buffer() in between must refresh omitted buffer
  // slots from the latest active_constants_ (53.0f -> 54.0f) instead of
  // rolling back to the stale pre-swap tensor left in inactive_constants_.
  std::unordered_map<std::string, at::Tensor> param_only_second = {
      {"weight", at::full({4}, 200.0f, at::kFloat).to(tpu)},
  };
  loader.load_constants(param_only_second, /*use_inactive=*/true,
                        /*check_full_update=*/true);
  runner->swap_constant_buffer();
  std::vector<at::Tensor> out_second = loader.run({x});
  EXPECT_TRUE(
      at::allclose(out_second[0].cpu(),
                   at::tensor({200.5f, 201.5f, 202.5f, 203.5f}, at::kFloat)));
  EXPECT_TRUE(
      at::allclose(out_second[1].cpu(), at::full({4}, 54.0f, at::kFloat)));

  // Also verify active ownership change (runner-owned -> user-managed) is
  // preserved across a subsequent parameter-only inactive reload + swap without
  // freeing inactive buffers first.
  at::Tensor live_um_counter = at::full({4}, 70.0f, at::kFloat).to(tpu);
  std::unordered_map<std::string, at::Tensor> active_um_buf = {
      {"counter", live_um_counter},
  };
  loader.load_constants(active_um_buf, /*use_inactive=*/false,
                        /*check_full_update=*/false,
                        /*user_managed=*/true);
  std::unordered_map<std::string, at::Tensor> param_only_third = {
      {"weight", at::full({4}, 400.0f, at::kFloat).to(tpu)},
  };
  loader.load_constants(param_only_third, /*use_inactive=*/true,
                        /*check_full_update=*/true);
  runner->swap_constant_buffer();
  std::vector<at::Tensor> out_third = loader.run({x});
  EXPECT_TRUE(
      at::allclose(out_third[0].cpu(),
                   at::tensor({400.5f, 401.5f, 402.5f, 403.5f}, at::kFloat)));
  EXPECT_TRUE(
      at::allclose(out_third[1].cpu(), at::full({4}, 71.0f, at::kFloat)));
  EXPECT_TRUE(
      at::allclose(live_um_counter.cpu(), at::full({4}, 71.0f, at::kFloat)));

  runner->free_inactive_constant_buffer();
  EXPECT_TRUE(runner->extract_constants_map(/*use_inactive=*/true).empty());
}

TEST_F(RunnerTpuTest, UserManagedBufferMutationAndConcurrentSwapSafety) {
  TT_ASSERT_OK_AND_ASSIGN(const WeightAndBufPackageArtifacts art,
                          BuildWeightAndBufArtifacts());
  TT_ASSERT_OK_AND_ASSIGN(const std::string zip_path,
                          WriteWeightAndBufZip(art, "zip_um_conc"));

  torch::inductor::AOTIModelPackageLoader loader(zip_path);
  auto* runner = loader.get_runner();
  ASSERT_NE(runner, nullptr);
  const c10::Device tpu("tpu:0");
  at::Tensor x = at::tensor({0.5f, 1.5f, 2.5f, 3.5f}, at::kFloat).to(tpu);

  at::Tensor um_weight = at::full({4}, 5.0f, at::kFloat).to(tpu);
  at::Tensor um_counter = at::full({4}, 1.0f, at::kFloat).to(tpu);
  std::unordered_map<std::string, at::Tensor> um_update = {
      {"weight", um_weight},
      {"counter", um_counter},
  };
  loader.load_constants(um_update, /*use_inactive=*/false,
                        /*check_full_update=*/true,
                        /*user_managed=*/true);
  std::vector<at::Tensor> um_out = loader.run({x});
  ASSERT_EQ(um_out.size(), 2);
  EXPECT_TRUE(at::allclose(um_counter.cpu(), at::full({4}, 2.0f, at::kFloat)));

  // Concurrent synchronized swap + inactive parameter-only carry-over +
  // independent extractor must only ever observe whole serializable
  // generations (never a torn pair combining a new weight with a stale
  // counter).
  {
    std::atomic<bool> stop_threads{false};
    std::atomic<bool> torn_generation_observed{false};
    std::atomic<int> extracted_count{0};
    // Initial distinguishable pair: weight=10, counter=100.
    {
      std::unordered_map<std::string, at::Tensor> init_pair = {
          {"weight", at::full({4}, 10.0f, at::kFloat).to(tpu)},
          {"counter", at::full({4}, 100.0f, at::kFloat).to(tpu)},
      };
      loader.load_constants(init_pair, /*use_inactive=*/false,
                            /*check_full_update=*/true,
                            /*user_managed=*/false);
    }

    std::thread swap_writer([&]() {
      for (int gen = 2; gen <= 6; ++gen) {
        const float w_val = static_cast<float>(gen * 10);
        const float c_val = static_cast<float>(gen * 100);
        std::unordered_map<std::string, at::Tensor> pair_update = {
            {"weight", at::full({4}, w_val, at::kFloat).to(tpu)},
            {"counter", at::full({4}, c_val, at::kFloat).to(tpu)},
        };
        loader.load_constants(pair_update, /*use_inactive=*/true,
                              /*check_full_update=*/true,
                              /*user_managed=*/false);
        runner->swap_constant_buffer();
      }
      stop_threads.store(true, std::memory_order_release);
    });
    std::thread independent_extractor([&]() {
      while (!stop_threads.load(std::memory_order_acquire) ||
             extracted_count.load(std::memory_order_relaxed) == 0) {
        auto extracted = runner->extract_constants_map(/*use_inactive=*/false);
        if (extracted.size() != 2) {
          torn_generation_observed.store(true, std::memory_order_relaxed);
          break;
        }
        const float w = extracted.at("weight").cpu().data_ptr<float>()[0];
        const float c = extracted.at("counter").cpu().data_ptr<float>()[0];
        // Each generation sets counter = weight * 10 (and RunImpl increments
        // counter by +1 per step), so c must fall in [w * 10, w * 10 + 20].
        if (c < w * 10.0f || c > w * 10.0f + 20.0f) {
          torn_generation_observed.store(true, std::memory_order_relaxed);
          break;
        }
        extracted_count.fetch_add(1, std::memory_order_relaxed);
      }
    });
    const absl::Cleanup join_all = [&]() {
      stop_threads.store(true, std::memory_order_release);
      if (swap_writer.joinable()) swap_writer.join();
      if (independent_extractor.joinable()) independent_extractor.join();
    };
    for (int iter = 0; iter < 6; ++iter) {
      std::vector<at::Tensor> conc_out = loader.run({x});
      ASSERT_EQ(conc_out.size(), 2);
      const float y0 = conc_out[0].cpu().data_ptr<float>()[0];
      const float c_after = conc_out[1].cpu().data_ptr<float>()[0];
      const float w = y0 - 0.5f;
      EXPECT_GE(c_after, w * 10.0f + 1.0f);
      EXPECT_LE(c_after, w * 10.0f + 20.0f);
    }
    swap_writer.join();
    independent_extractor.join();
    EXPECT_FALSE(torn_generation_observed.load(std::memory_order_relaxed));
    EXPECT_GT(extracted_count.load(std::memory_order_relaxed), 0);
  }

  // Documented F-27 retention bound: a long-lived worker thread retains its
  // last extracted snapshot across swaps and free_inactive_constant_buffer()
  // until it re-extracts, exits, or the runner is destroyed.
  {
    at::Tensor held_weight = at::full({4}, 9.0f, at::kFloat).to(tpu);
    at::Tensor held_counter = at::full({4}, 1.0f, at::kFloat).to(tpu);
    {
      std::unordered_map<std::string, at::Tensor> held_map = {
          {"weight", held_weight},
          {"counter", held_counter},
      };
      loader.load_constants(held_map, /*use_inactive=*/false,
                            /*check_full_update=*/true,
                            /*user_managed=*/true);
    }
    EXPECT_EQ(held_weight.use_count(), 2);

    absl::Notification first_extract_done;
    absl::Notification trigger_reextract;
    absl::Notification second_extract_done;
    absl::Notification allow_exit;
    std::thread persistent_worker([&]() {
      {
        auto extracted = runner->extract_constants_map(/*use_inactive=*/false);
        EXPECT_EQ(extracted.size(), 2);
      }
      first_extract_done.Notify();
      trigger_reextract.WaitForNotification();
      {
        auto extracted = runner->extract_constants_map(/*use_inactive=*/false);
        EXPECT_EQ(extracted.size(), 2);
      }
      second_extract_done.Notify();
      allow_exit.WaitForNotification();
    });
    const absl::Cleanup cleanup_worker = [&]() {
      if (!trigger_reextract.HasBeenNotified()) trigger_reextract.Notify();
      if (!allow_exit.HasBeenNotified()) allow_exit.Notify();
      if (persistent_worker.joinable()) persistent_worker.join();
    };

    first_extract_done.WaitForNotification();
    // Swap to a new generation and free inactive while persistent_worker is
    // still alive: held_weight remains pinned only by persistent_worker's
    // per-thread snapshot slot (use_count == 2: local + snapshot slot).
    {
      std::unordered_map<std::string, at::Tensor> next_map = {
          {"weight", at::full({4}, 10.0f, at::kFloat).to(tpu)},
          {"counter", at::full({4}, 2.0f, at::kFloat).to(tpu)},
      };
      loader.load_constants(next_map, /*use_inactive=*/true,
                            /*check_full_update=*/true,
                            /*user_managed=*/false);
    }
    runner->swap_constant_buffer();
    runner->free_inactive_constant_buffer();
    EXPECT_EQ(held_weight.use_count(), 2);

    // Re-extracting on the same worker replaces its slot and releases
    // held_weight immediately.
    trigger_reextract.Notify();
    second_extract_done.WaitForNotification();
    EXPECT_EQ(held_weight.use_count(), 1);
    allow_exit.Notify();
    persistent_worker.join();
  }

  // Ephemeral worker exit also releases its snapshot slot cleanly.
  at::Tensor ephemeral_weight = at::full({4}, 11.0f, at::kFloat).to(tpu);
  at::Tensor ephemeral_counter = at::full({4}, 3.0f, at::kFloat).to(tpu);
  {
    std::unordered_map<std::string, at::Tensor> held_map = {
        {"weight", ephemeral_weight},
        {"counter", ephemeral_counter},
    };
    loader.load_constants(held_map, /*use_inactive=*/false,
                          /*check_full_update=*/true,
                          /*user_managed=*/true);
  }
  std::thread ephemeral_extract([&]() {
    auto extracted = runner->extract_constants_map(/*use_inactive=*/false);
    EXPECT_EQ(extracted.size(), 2);
  });
  ephemeral_extract.join();
  EXPECT_EQ(ephemeral_weight.use_count(), 2);
  {
    std::unordered_map<std::string, at::Tensor> next_map = {
        {"weight", at::full({4}, 12.0f, at::kFloat).to(tpu)},
        {"counter", at::full({4}, 4.0f, at::kFloat).to(tpu)},
    };
    loader.load_constants(next_map, /*use_inactive=*/true,
                          /*check_full_update=*/true,
                          /*user_managed=*/false);
  }
  runner->swap_constant_buffer();
  runner->free_inactive_constant_buffer();
  EXPECT_EQ(ephemeral_weight.use_count(), 1);
}

TEST_F(RunnerTpuTest, LoadFromUnpackedDirectoryAndExternalWeightsSwap) {
  TT_ASSERT_OK_AND_ASSIGN(const WeightAndBufPackageArtifacts art,
                          BuildWeightAndBufArtifacts());
  const c10::Device tpu("tpu:0");
  at::Tensor x = at::tensor({0.5f, 1.5f, 2.5f, 3.5f}, at::kFloat).to(tpu);

  // 1. Load from unpacked directory mode.
  TT_ASSERT_OK_AND_ASSIGN(const std::string dir_pkg, UniqueTempDir("dir"));
  const std::string model_dir =
      tsl::io::JoinPath(dir_pkg, "data", "aotinductor", "model");
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper.so"), ""),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper_metadata.json"),
                kWrapperMeta),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(model_dir, "model.pjrt"),
                        art.compiled.pjrt_bytes),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(model_dir, "model_weights.blob"), art.blob),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(model_dir, "tpu_manifest.json"),
                        art.manifest),
              IsOk());

  torch::inductor::AOTIModelPackageLoader dir_loader(dir_pkg);
  std::vector<at::Tensor> dir_out = dir_loader.run({x});
  EXPECT_TRUE(at::allclose(dir_out[0].cpu(),
                           at::tensor({1.5f, 3.5f, 5.5f, 7.5f}, at::kFloat)));

  // 2. External-weights did_call_load_constants() transition via swap.
  TT_ASSERT_OK_AND_ASSIGN(const std::string ext_pkg, UniqueTempDir("ext_swap"));
  const std::string ext_model_dir =
      tsl::io::JoinPath(ext_pkg, "data", "aotinductor", "model");
  std::string ext_manifest = art.manifest;
  const size_t blob_key_pos = ext_manifest.find("\"model_weights.blob\"");
  ASSERT_NE(blob_key_pos, std::string::npos);
  ext_manifest.replace(blob_key_pos, sizeof("\"model_weights.blob\"") - 1,
                       "\"\"");
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(ext_model_dir, "model.wrapper.so"), ""),
      IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(ext_model_dir, "model.wrapper_metadata.json"),
                kWrapperMeta),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(ext_model_dir, "model.pjrt"),
                        art.compiled.pjrt_bytes),
              IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(ext_model_dir, "tpu_manifest.json"),
                        ext_manifest),
              IsOk());
  torch::inductor::AOTIModelPackageLoader ext_loader(ext_pkg);
  auto* ext_runner = ext_loader.get_runner();
  ASSERT_NE(ext_runner, nullptr);
#if TT_TORCH_VERSION_GE(2, 14)
  EXPECT_FALSE(ext_runner->did_call_load_constants());
#endif
  std::unordered_map<std::string, at::Tensor> full_update = {
      {"weight", at::full({4}, 100.0f, at::kFloat).to(tpu)},
      {"counter", at::full({4}, 50.0f, at::kFloat).to(tpu)},
  };
  ext_loader.load_constants(full_update, /*use_inactive=*/true,
                            /*check_full_update=*/true);
  EXPECT_FALSE(
      ext_runner->extract_constants_map(/*use_inactive=*/true).empty());
#if TT_TORCH_VERSION_GE(2, 14)
  EXPECT_FALSE(ext_runner->did_call_load_constants());
#endif
  ext_runner->swap_constant_buffer();
#if TT_TORCH_VERSION_GE(2, 14)
  EXPECT_TRUE(ext_runner->did_call_load_constants());
#endif
  EXPECT_TRUE(
      at::allclose(ext_loader.run({x})[0].cpu(),
                   at::tensor({100.5f, 101.5f, 102.5f, 103.5f}, at::kFloat)));
}

TEST_F(RunnerTpuTest, ZeroConstantModelInputMutationAliasesAndRng) {
  // Computes: mut_in = x + 1, transposed = transpose(x), plus RNG += 1.
  constexpr const char* kMlir = R"mlir(
    module @no_const_mut_rng {
      func.func @main(%x: tensor<2x3xf32>, %rng: tensor<2xui64>)
          -> (tensor<2x3xf32>, tensor<3x2xf32>, tensor<2xui64>) {
        %one = stablehlo.constant dense<1.0> : tensor<2x3xf32>
        %mut = stablehlo.add %x, %one : tensor<2x3xf32>
        %t = stablehlo.transpose %x, dims = [1, 0] : (tensor<2x3xf32>) -> tensor<3x2xf32>
        %c1 = stablehlo.constant dense<1> : tensor<2xui64>
        %next_rng = stablehlo.add %rng, %c1 : tensor<2xui64>
        return %mut, %t, %next_rng : tensor<2x3xf32>, tensor<3x2xf32>, tensor<2xui64>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule compiled,
                          CompileMlirForTest(kMlir));
  TT_ASSERT_OK_AND_ASSIGN(const RuntimeCompatibilityInfo compat,
                          CollectRuntimeCompatibilityInfo());

  const std::string manifest = absl::StrCat(
      R"json({
  "schema_version": 1,
  "model_name": "model",
  "executable_file": "model.pjrt",
  "compat_policy": "fail_closed",
  "weights_blob_size": 0,
  "compatibility": )json",
      BuildCompatJson(compat),
      R"json(,
  "in_spec": "IN",
  "out_spec": "OUT",
  "updates_default_generator_state": true,
  "mlir_output_count": 2,
  "constants": [],
  "user_inputs": [
    {"name": "x", "dtype": "float32", "shape": [2, 3]}
  ],
  "pjrt_inputs": [
    {"kind": "user_input", "index": 0}
  ],
  "buffer_mutations": [],
  "user_input_mutations": [
    {"mlir_output_idx": 0, "user_input_idx": 0}
  ],
  "user_outputs": [
    {
      "mlir_output_idx": 1,
      "dtype": "float32",
      "shape": [3, 2],
      "stride": [1, 3],
      "storage_offset": 0
    },
    {
      "mlir_output_idx": 1,
      "dtype": "float32",
      "shape": [3, 2],
      "stride": [1, 3],
      "storage_offset": 0
    }
  ]
})json");

  TT_ASSERT_OK_AND_ASSIGN(const std::string dir_pkg,
                          UniqueTempDir("zero_const"));
  const std::string model_dir =
      tsl::io::JoinPath(dir_pkg, "data", "aotinductor", "model");
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper.so"), ""),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper_metadata.json"),
                R"json({"AOTI_DEVICE_KEY": "tpu"})json"),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(model_dir, "model.pjrt"),
                        compiled.pjrt_bytes),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(model_dir, "tpu_manifest.json"), manifest),
      IsOk());

  TT_ASSERT_OK_AND_ASSIGN(at::Generator * gen, GetDefaultDeviceGenerator(0));
  auto* device_gen = at::check_generator<DeviceGeneratorImplBase>(*gen);
  at::Tensor initial_rng = device_gen->DeviceStateTensor().cpu();

  torch::inductor::AOTIModelPackageLoader loader(dir_pkg);
  // Passing a leaf tensor with requires_grad=true verifies RunImpl runs under
  // c10::NoGradGuard (matching upstream AOTI).
  at::Tensor x = at::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, at::kFloat)
                     .reshape({2, 3})
                     .to(c10::Device("tpu:0"))
                     .set_requires_grad(true);
  std::vector<at::Tensor> outputs = loader.run({x});
  ASSERT_EQ(outputs.size(), 2);
  // Input x was mutated in place (+1).
  EXPECT_TRUE(at::allclose(
      x.cpu(), at::tensor({2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f}, at::kFloat)
                   .reshape({2, 3})));
  // Duplicate non-mutated outputs share storage (matching upstream AOTI) while
  // preserving transposed stride [1, 3].
  EXPECT_THAT(outputs[0].sizes(), ElementsAre(3, 2));
  EXPECT_THAT(outputs[0].strides(), ElementsAre(1, 3));
  EXPECT_THAT(outputs[1].strides(), ElementsAre(1, 3));
  EXPECT_EQ(outputs[0].storage().data_ptr().get(),
            outputs[1].storage().data_ptr().get());
  at::Tensor expected_after_add = outputs[1].cpu().add(100.0f);
  outputs[0].add_(100.0f);
  EXPECT_TRUE(at::allclose(outputs[1].cpu(), expected_after_add));

  at::Tensor updated_rng = device_gen->DeviceStateTensor().cpu();
  EXPECT_TRUE(at::allclose(initial_rng.to(at::kLong).add(1),
                           updated_rng.to(at::kLong)));
}

TEST_F(RunnerTpuTest, CompatibilityFailClosedRecompileAndCorruptStableHlo) {
  constexpr const char* kMlir = R"mlir(
    module @compat_probe {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %c = stablehlo.constant dense<2.0> : tensor<2xf32>
        %0 = stablehlo.multiply %x, %c : tensor<2xf32>
        return %0 : tensor<2xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule compiled,
                          CompileMlirForTest(kMlir));
  TT_ASSERT_OK_AND_ASSIGN(RuntimeCompatibilityInfo tampered,
                          CollectRuntimeCompatibilityInfo());
  tampered.pjrt_version = "MISMATCHED_PJRT_VERSION";

  auto make_manifest = [&](std::string_view policy) {
    return absl::StrCat(
        R"json({
  "schema_version": 1,
  "model_name": "model",
  "executable_file": "corrupt_unused.pjrt",
  "stablehlo_file": "model.stablehlo.mlirbc",
  "compat_policy": ")json",
        policy,
        R"json(",
  "weights_blob_size": 0,
  "compatibility": )json",
        BuildCompatJson(tampered),
        R"json(,
  "in_spec": "IN",
  "out_spec": "OUT",
  "updates_default_generator_state": false,
  "mlir_output_count": 1,
  "constants": [],
  "user_inputs": [{"name": "x", "dtype": "float32", "shape": [2]}],
  "pjrt_inputs": [{"kind": "user_input", "index": 0}],
  "buffer_mutations": [],
  "user_input_mutations": [],
  "user_outputs": [
    {"mlir_output_idx": 0, "dtype": "float32", "shape": [2], "stride": [1], "storage_offset": 0}
  ]
})json");
  };

  // 1. fail_closed rejects BEFORE attempting to load corrupt_unused.pjrt.
  TT_ASSERT_OK_AND_ASSIGN(const std::string fail_dir,
                          UniqueTempDir("fail_closed"));
  const std::string fail_model_dir =
      tsl::io::JoinPath(fail_dir, "data", "aotinductor", "model");
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(fail_model_dir, "model.wrapper.so"), ""),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(fail_model_dir,
                                          "model.wrapper_metadata.json"),
                        R"json({"AOTI_DEVICE_KEY": "tpu"})json"),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(fail_model_dir, "corrupt_unused.pjrt"),
                "NOT_A_PJRT_EXECUTABLE"),
      IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(fail_model_dir, "model.stablehlo.mlirbc"),
                compiled.stablehlo_bytecode),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(fail_model_dir, "tpu_manifest.json"),
                        make_manifest("fail_closed")),
              IsOk());

  EXPECT_THAT(
      [&]() { torch::inductor::AOTIModelPackageLoader loader(fail_dir); },
      ThrowsMessage<std::exception>(HasSubstr("pjrt_version")));

  // 2. recompile_from_stablehlo recovers cleanly without touching the bogus
  // .pjrt file.
  TT_ASSERT_OK_AND_ASSIGN(const std::string recompile_dir,
                          UniqueTempDir("recompile"));
  const std::string recompile_model_dir =
      tsl::io::JoinPath(recompile_dir, "data", "aotinductor", "model");
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(recompile_model_dir, "model.wrapper.so"), ""),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(recompile_model_dir,
                                          "model.wrapper_metadata.json"),
                        R"json({"AOTI_DEVICE_KEY": "tpu"})json"),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(recompile_model_dir, "corrupt_unused.pjrt"),
                "NOT_A_PJRT_EXECUTABLE"),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(recompile_model_dir,
                                          "model.stablehlo.mlirbc"),
                        compiled.stablehlo_bytecode),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(recompile_model_dir, "tpu_manifest.json"),
                make_manifest("recompile_from_stablehlo")),
      IsOk());

  torch::inductor::AOTIModelPackageLoader recompile_loader(recompile_dir);
  at::Tensor x = at::tensor({3.0f, 4.0f}, at::kFloat).to(c10::Device("tpu:0"));
  std::vector<at::Tensor> out = recompile_loader.run({x});
  EXPECT_TRUE(at::allclose(out[0].cpu(), at::tensor({6.0f, 8.0f}, at::kFloat)));

  // 3. Corrupt .stablehlo.mlirbc returns a clean error rather than crashing.
  TT_ASSERT_OK_AND_ASSIGN(const std::string corrupt_dir,
                          UniqueTempDir("corrupt_stablehlo"));
  const std::string corrupt_model_dir =
      tsl::io::JoinPath(corrupt_dir, "data", "aotinductor", "model");
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(corrupt_model_dir, "model.wrapper.so"), ""),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(corrupt_model_dir,
                                          "model.wrapper_metadata.json"),
                        R"json({"AOTI_DEVICE_KEY": "tpu"})json"),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(corrupt_model_dir, "model.stablehlo.mlirbc"),
                "NOT_VALID_MLIR_BYTECODE"),
      IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(corrupt_model_dir, "tpu_manifest.json"),
                make_manifest("recompile_from_stablehlo")),
      IsOk());

  EXPECT_THAT(
      [&]() { torch::inductor::AOTIModelPackageLoader loader(corrupt_dir); },
      ThrowsMessage<std::exception>(
          HasSubstr("failed to deserialize StableHLO module")));
}

absl::StatusOr<std::string> WriteDevicelessPackageDir(
    std::string_view name, std::string_view policy, const bool deviceless,
    const RuntimeCompatibilityInfo& compat, std::string_view pjrt_bytes,
    std::string_view stablehlo_bytecode) {
  TT_ASSIGN_OR_RETURN(
      const std::string dir,
      CreateUniqueTempDir(testing::TempDir(), "aot_runner_test", name));
  const std::string model_dir =
      tsl::io::JoinPath(dir, "data", "aotinductor", "model");
  TT_RETURN_IF_ERROR(
      WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper.so"), ""));
  TT_RETURN_IF_ERROR(
      WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper_metadata.json"),
                R"json({"AOTI_DEVICE_KEY": "tpu"})json"));
  TT_RETURN_IF_ERROR(
      WriteFile(tsl::io::JoinPath(model_dir, "model.pjrt"), pjrt_bytes));
  TT_RETURN_IF_ERROR(
      WriteFile(tsl::io::JoinPath(model_dir, "model.stablehlo.mlirbc"),
                stablehlo_bytecode));
  const std::string manifest_json = absl::StrCat(
      R"json({
  "schema_version": 1, "model_name": "model",
  "executable_file": "model.pjrt", "stablehlo_file": "model.stablehlo.mlirbc",
  "compat_policy": ")json",
      policy, R"json(", "deviceless": )json", deviceless ? "true" : "false",
      R"json(, "weights_blob_size": 0, "compatibility": )json",
      BuildCompatJson(compat), R"json(, "in_spec": "IN", "out_spec": "OUT",
  "updates_default_generator_state": false, "mlir_output_count": 1,
  "constants": [],
  "user_inputs": [{"name": "x", "dtype": "float32", "shape": [2]}],
  "pjrt_inputs": [{"kind": "user_input", "index": 0}],
  "buffer_mutations": [], "user_input_mutations": [],
  "user_outputs": [
    {"mlir_output_idx": 0, "dtype": "float32", "shape": [2], "stride": [1], "storage_offset": 0}
  ]
})json");
  TT_RETURN_IF_ERROR(WriteFile(
      tsl::io::JoinPath(model_dir, "tpu_manifest.json"), manifest_json));
  return dir;
}

TEST_F(RunnerTpuTest, DevicelessCompatibleLoadFailClosedAndRecompileFallback) {
  static constexpr std::string_view kMlir = R"mlir(
    module @deviceless_compat_probe {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %c = stablehlo.constant dense<2.0> : tensor<2xf32>
        %0 = stablehlo.multiply %x, %c : tensor<2xf32>
        return %0 : tensor<2xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule compiled,
                          CompileMlirForTest(kMlir));
  TT_ASSERT_OK_AND_ASSIGN(RuntimeCompatibilityInfo deviceless_compat,
                          CollectRuntimeCompatibilityInfo());
  const size_t abi_pos =
      deviceless_compat.pjrt_version.find(kPjRtAbiFingerprintPrefix);
  ASSERT_NE(abi_pos, std::string::npos);
  deviceless_compat.pjrt_version =
      absl::StrCat(deviceless_compat.pjrt_version.substr(
                       0, abi_pos + kPjRtAbiFingerprintPrefix.size()),
                   kPjRtAbiFingerprintUnavailable);

  auto write_pkg = [&](std::string_view name, std::string_view policy,
                       std::string_view pjrt_bytes) {
    return WriteDevicelessPackageDir(name, policy, /*deviceless=*/true,
                                     deviceless_compat, pjrt_bytes,
                                     compiled.stablehlo_bytecode);
  };

  at::Tensor x = at::tensor({3.0f, 4.0f}, at::kFloat).to(c10::Device("tpu:0"));
  const at::Tensor expected = at::tensor({6.0f, 8.0f}, at::kFloat);

  // 1. Valid deviceless serialized .pjrt loads and runs under fail_closed.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string ok_dir,
      write_pkg("deviceless_ok", "fail_closed", compiled.pjrt_bytes));
  torch::inductor::AOTIModelPackageLoader ok_loader(ok_dir);
  std::vector<at::Tensor> ok_out = ok_loader.run({x});
  EXPECT_TRUE(at::allclose(ok_out[0].cpu(), expected));

  // 2. Unloadable/incompatible .pjrt with unavailable compile-time ABI
  // rejects under fail_closed.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string fail_dir,
      write_pkg("deviceless_fail", "fail_closed", "CORRUPT_PJRT"));
  EXPECT_THAT(
      [&]() { torch::inductor::AOTIModelPackageLoader loader(fail_dir); },
      ThrowsMessage<std::exception>(
          HasSubstr("failed to load serialized PJRT executable")));

  // 3. Same package with recompile_from_stablehlo recovers cleanly via the
  // embedded StableHLO artifact.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string recompile_dir,
      write_pkg("deviceless_recompile", "recompile_from_stablehlo",
                "CORRUPT_PJRT"));
  torch::inductor::AOTIModelPackageLoader recompile_loader(recompile_dir);
  std::vector<at::Tensor> recompile_out = recompile_loader.run({x});
  EXPECT_TRUE(at::allclose(recompile_out[0].cpu(), expected));
}

class FakeExecutableAbiVersion final : public xla::PjRtExecutableAbiVersion {
 public:
  absl::StatusOr<xla::PjRtExecutableAbiVersionProto> ToProto() const override {
    return xla::PjRtExecutableAbiVersionProto{};
  }
  xla::PjRtPlatformId platform_id() const override { return xla::TpuId(); }
};

class FakeRuntimeAbiVersion final : public xla::PjRtRuntimeAbiVersion {
 public:
  explicit FakeRuntimeAbiVersion(absl::Status compat_status)
      : compat_status_(std::move(compat_status)) {}

  absl::Status IsCompatibleWith(
      const xla::PjRtRuntimeAbiVersion&) const override {
    return compat_status_;
  }
  absl::Status IsCompatibleWith(
      const xla::PjRtExecutableAbiVersion&) const override {
    return compat_status_;
  }
  absl::StatusOr<xla::PjRtRuntimeAbiVersionProto> ToProto() const override {
    return xla::PjRtRuntimeAbiVersionProto{};
  }
  xla::PjRtPlatformId platform_id() const override { return xla::TpuId(); }

 private:
  absl::Status compat_status_;
};

TEST_F(RunnerTpuTest, VerifyLoadedExecutableAbiAfterDeserialization) {
  // Two distinguishable programs: serialized `.pjrt` computes `x * 2`, while
  // embedded StableHLO computes `x * 5`. Because `.pjrt` is genuinely
  // deserializable on this runtime, removing `VerifyLoadedExecutableAbi` would
  // cause every negative case below to load and return `x * 2` instead of
  // failing closed or falling back to `x * 5`.
  static constexpr std::string_view kPjrtMlir = R"mlir(
    module @abi_probe_pjrt {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %c = stablehlo.constant dense<2.0> : tensor<2xf32>
        %0 = stablehlo.multiply %x, %c : tensor<2xf32>
        return %0 : tensor<2xf32>
      }
    }
  )mlir";
  static constexpr std::string_view kFallbackMlir = R"mlir(
    module @abi_probe_fallback {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %c = stablehlo.constant dense<5.0> : tensor<2xf32>
        %0 = stablehlo.multiply %x, %c : tensor<2xf32>
        return %0 : tensor<2xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule compiled_pjrt,
                          CompileMlirForTest(kPjrtMlir));
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule compiled_fallback,
                          CompileMlirForTest(kFallbackMlir));
  TT_ASSERT_OK_AND_ASSIGN(const RuntimeCompatibilityInfo live_compat,
                          CollectRuntimeCompatibilityInfo());
  RuntimeCompatibilityInfo deviceless_compat = live_compat;
  const size_t abi_pos =
      deviceless_compat.pjrt_version.find(kPjRtAbiFingerprintPrefix);
  ASSERT_NE(abi_pos, std::string::npos);
  deviceless_compat.pjrt_version =
      absl::StrCat(deviceless_compat.pjrt_version.substr(
                       0, abi_pos + kPjRtAbiFingerprintPrefix.size()),
                   kPjRtAbiFingerprintUnavailable);

  auto write_abi_pkg = [&](std::string_view name, const bool deviceless,
                           std::string_view policy) {
    return WriteDevicelessPackageDir(
        name, policy, deviceless, deviceless ? deviceless_compat : live_compat,
        compiled_pjrt.pjrt_bytes, compiled_fallback.stablehlo_bytecode);
  };

  TT_ASSERT_OK_AND_ASSIGN(
      const std::string deviceless_fc,
      write_abi_pkg("abi_dl_fc", /*deviceless=*/true, "fail_closed"));
  TT_ASSERT_OK_AND_ASSIGN(const std::string deviceless_recomp,
                          write_abi_pkg("abi_dl_recomp", /*deviceless=*/true,
                                        "recompile_from_stablehlo"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string live_fc,
      write_abi_pkg("abi_live_fc", /*deviceless=*/false, "fail_closed"));

  const at::Tensor x =
      at::tensor({3.0f, 4.0f}, at::kFloat).to(c10::Device("tpu:0"));
  const at::Tensor expected_pjrt = at::tensor({6.0f, 8.0f}, at::kFloat);
  const at::Tensor expected_fallback = at::tensor({15.0f, 20.0f}, at::kFloat);

  // 1. Unavailable runtime ABI (`Unimplemented`): deviceless rejects under
  // fail_closed, falls back to distinguishable StableHLO under recompile,
  // while live package permits unimplemented runtime ABI.
  {
    const ScopedPjRtAbiBoundaryOverrideForTesting override_abi(
        [](const xla::PjRtClient&)
            -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
          return absl::UnimplementedError(  // Simulates PJRT ABI error.
              "runtime ABI unavailable");
        },
        nullptr);
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader loader(deviceless_fc);
        },
        ThrowsMessage<std::exception>(
            HasSubstr("failed to query TPU runtime ABI version")));
    torch::inductor::AOTIModelPackageLoader recomp(deviceless_recomp);
    EXPECT_TRUE(at::allclose(recomp.run({x})[0].cpu(), expected_fallback));
    torch::inductor::AOTIModelPackageLoader live_ok(live_fc);
    EXPECT_TRUE(at::allclose(live_ok.run({x})[0].cpu(), expected_pjrt));
  }

  // 2. Unavailable executable ABI (`Unimplemented`): deviceless rejects under
  // fail_closed, falls back to distinguishable StableHLO under recompile,
  // while live package permits unimplemented executable ABI.
  {
    const ScopedPjRtAbiBoundaryOverrideForTesting override_abi(
        [](const xla::PjRtClient&)
            -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
          return std::make_unique<FakeRuntimeAbiVersion>(absl::OkStatus());
        },
        [](const xla::PjRtLoadedExecutable&)
            -> absl::StatusOr<std::unique_ptr<xla::PjRtExecutableAbiVersion>> {
          return absl::UnimplementedError(  // Simulates PJRT ABI error.
              "executable ABI unavailable");
        });
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader loader(deviceless_fc);
        },
        ThrowsMessage<std::exception>(
            HasSubstr("failed to query serialized executable ABI version")));
    torch::inductor::AOTIModelPackageLoader recomp(deviceless_recomp);
    EXPECT_TRUE(at::allclose(recomp.run({x})[0].cpu(), expected_fallback));
    torch::inductor::AOTIModelPackageLoader live_ok(live_fc);
    EXPECT_TRUE(at::allclose(live_ok.run({x})[0].cpu(), expected_pjrt));
  }

  // 3. Failed `IsCompatibleWith`: both deviceless and live fail closed under
  // `fail_closed`, while `recompile_from_stablehlo` falls back to `x * 5`.
  {
    const ScopedPjRtAbiBoundaryOverrideForTesting override_abi(
        [](const xla::PjRtClient&)
            -> absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>> {
          return std::make_unique<FakeRuntimeAbiVersion>(
              absl::InvalidArgumentError(  // Simulates incompatible ABI.
                  "incompatible ABI"));
        },
        [](const xla::PjRtLoadedExecutable&)
            -> absl::StatusOr<std::unique_ptr<xla::PjRtExecutableAbiVersion>> {
          return std::make_unique<FakeExecutableAbiVersion>();
        });
    EXPECT_THAT(
        [&]() {
          torch::inductor::AOTIModelPackageLoader loader(deviceless_fc);
        },
        ThrowsMessage<std::exception>(
            HasSubstr("serialized PJRT executable is ABI-incompatible with TPU "
                      "runtime")));
    EXPECT_THAT(
        [&]() { torch::inductor::AOTIModelPackageLoader loader(live_fc); },
        ThrowsMessage<std::exception>(
            HasSubstr("serialized PJRT executable is ABI-incompatible with TPU "
                      "runtime")));
    torch::inductor::AOTIModelPackageLoader recomp(deviceless_recomp);
    EXPECT_TRUE(at::allclose(recomp.run({x})[0].cpu(), expected_fallback));
  }
}

TEST_F(RunnerTpuTest,
       CollectRuntimeCompatibilityInfoUsesFrozenConfigNotAmbientEnv) {
  TT_ASSERT_OK_AND_ASSIGN(const RuntimeCompatibilityInfo before_compat,
                          CollectRuntimeCompatibilityInfo());
  const char* const raw_prev = std::getenv(kXlaFlagsEnvVar);
  const std::optional<std::string> prev_xla =
      raw_prev == nullptr ? std::nullopt : std::make_optional(raw_prev);
  const absl::Cleanup restore_env = [&]() {
    if (prev_xla.has_value()) {
      setenv(kXlaFlagsEnvVar, prev_xla->c_str(), 1);
    } else {
      unsetenv(kXlaFlagsEnvVar);
    }
  };

  ASSERT_EQ(setenv(kXlaFlagsEnvVar, "--xla_ambient_only_flag=true", 1), 0);
  TT_ASSERT_OK_AND_ASSIGN(const RuntimeCompatibilityInfo after_compat,
                          CollectRuntimeCompatibilityInfo());
  EXPECT_EQ(after_compat.xla_flags, before_compat.xla_flags);
  EXPECT_EQ(after_compat.libtpu_init_args, before_compat.libtpu_init_args);
}

TEST_F(RunnerTpuTest, OutputReconstructorLayoutsCloningAndValidation) {
  const c10::Device tpu("tpu:0");

  // 1. Physically contiguous fast path (differs only in stride of size-1 dim).
  UserOutputSpec phys_spec;
  phys_spec.mlir_output_idx = 0;
  phys_spec.dtype = at::kFloat;
  phys_spec.shape = {1, 2, 3};
  phys_spec.stride = {12, 3, 1};
  phys_spec.storage_offset = 0;

  // 2. storage_offset > 0 path via ForceStrides -> ContiguousToView.
  UserOutputSpec offset_spec;
  offset_spec.mlir_output_idx = 1;
  offset_spec.dtype = at::kFloat;
  offset_spec.shape = {2, 2};
  offset_spec.stride = {2, 1};
  offset_spec.storage_offset = 1;

  AotOutputReconstructor reconstructor({phys_spec, offset_spec},
                                       /*buffer_mutations=*/{});
  std::vector<at::Tensor> inputs = {
      at::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, at::kFloat)
          .reshape({1, 2, 3})
          .to(tpu),
      at::tensor({10.0f, 20.0f, 30.0f, 40.0f}, at::kFloat)
          .reshape({2, 2})
          .to(tpu),
  };
  TT_ASSERT_OK_AND_ASSIGN(std::vector<at::Tensor> outputs,
                          reconstructor.Reconstruct(absl::MakeSpan(inputs)));
  ASSERT_EQ(outputs.size(), 2);
  EXPECT_THAT(outputs[0].sizes(), ElementsAre(1, 2, 3));
  EXPECT_THAT(outputs[0].strides(), ElementsAre(12, 3, 1));
  EXPECT_EQ(outputs[0].storage_offset(), 0);
  EXPECT_THAT(outputs[1].sizes(), ElementsAre(2, 2));
  EXPECT_THAT(outputs[1].strides(), ElementsAre(2, 1));
  EXPECT_EQ(outputs[1].storage_offset(), 1);
  EXPECT_TRUE(at::allclose(
      outputs[1].cpu(),
      at::tensor({10.0f, 20.0f, 30.0f, 40.0f}, at::kFloat).reshape({2, 2})));

  // Aliased physically-contiguous outputs must not mutate shared TensorImpl.
  at::Tensor aliased_owner =
      at::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, at::kFloat)
          .reshape({1, 2, 3})
          .to(tpu);
  at::Tensor aliased_offset =
      at::tensor({10.0f, 20.0f, 30.0f, 40.0f}, at::kFloat)
          .reshape({2, 2})
          .to(tpu);
  std::vector<at::Tensor> aliased_inputs = {aliased_owner, aliased_offset};
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<at::Tensor> aliased_outputs,
      reconstructor.Reconstruct(absl::MakeSpan(aliased_inputs)));
  EXPECT_THAT(aliased_outputs[0].strides(), ElementsAre(12, 3, 1));
  EXPECT_THAT(aliased_owner.strides(), ElementsAre(6, 3, 1));

  // Physically contiguous float4_e2m1fn_x2 output (differs only along size-1
  // dim) succeeds via the fast path, while non-contiguous/offset layouts fail
  // cleanly with kUnimplemented instead of corrupting packed shapes.
  UserOutputSpec fp4_phys_spec;
  fp4_phys_spec.mlir_output_idx = 0;
  fp4_phys_spec.dtype = at::ScalarType::Float4_e2m1fn_x2;
  fp4_phys_spec.shape = {1, 2};
  fp4_phys_spec.stride = {4, 1};
  fp4_phys_spec.storage_offset = 0;
  AotOutputReconstructor fp4_phys_reconstructor({fp4_phys_spec},
                                                /*buffer_mutations=*/{});
  std::vector<at::Tensor> fp4_inputs = {
      at::empty({1, 2}, at::TensorOptions()
                            .dtype(at::ScalarType::Float4_e2m1fn_x2)
                            .device(tpu)),
  };
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<at::Tensor> fp4_outputs,
      fp4_phys_reconstructor.Reconstruct(absl::MakeSpan(fp4_inputs)));
  ASSERT_EQ(fp4_outputs.size(), 1);
  EXPECT_THAT(fp4_outputs[0].sizes(), ElementsAre(1, 2));
  EXPECT_THAT(fp4_outputs[0].strides(), ElementsAre(4, 1));
  EXPECT_EQ(fp4_outputs[0].storage_offset(), 0);

  struct Fp4LayoutCase {
    Dimensions shape;
    Dimensions stride;
    int64_t offset;
  };
  for (const Fp4LayoutCase& layout : {
           Fp4LayoutCase{.shape = {3, 2}, .stride = {2, 1}, .offset = 2},
           Fp4LayoutCase{.shape = {0, 2}, .stride = {2, 1}, .offset = 1},
       }) {
    UserOutputSpec fp4_offset_spec;
    fp4_offset_spec.mlir_output_idx = 0;
    fp4_offset_spec.dtype = at::ScalarType::Float4_e2m1fn_x2;
    fp4_offset_spec.shape = layout.shape;
    fp4_offset_spec.stride = layout.stride;
    fp4_offset_spec.storage_offset = layout.offset;
    AotOutputReconstructor fp4_offset_reconstructor({fp4_offset_spec},
                                                    /*buffer_mutations=*/{});
    std::vector<at::Tensor> offset_inputs = {
        at::empty({layout.shape.data(), layout.shape.size()},
                  at::TensorOptions()
                      .dtype(at::ScalarType::Float4_e2m1fn_x2)
                      .device(tpu)),
    };
    EXPECT_THAT(
        fp4_offset_reconstructor.Reconstruct(absl::MakeSpan(offset_inputs)),
        StatusIs(error::kPythonNotImplementedError,
                 HasSubstr("not supported for float4_e2m1fn_x2")));
  }

  // Buffer-mutated outputs are cloned so caller mutations never corrupt state.
  BufferMutationSpec buf_mut{.mlir_output_idx = 0, .constant_idx = 0};
  AotOutputReconstructor mutated_reconstructor({phys_spec}, {buf_mut});
  at::Tensor state_tensor =
      at::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, at::kFloat)
          .reshape({1, 2, 3})
          .to(tpu);
  std::vector<at::Tensor> mut_inputs = {state_tensor};
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<at::Tensor> mut_outputs,
      mutated_reconstructor.Reconstruct(absl::MakeSpan(mut_inputs)));
  mut_outputs[0].add_(50.0f);
  EXPECT_TRUE(
      at::allclose(state_tensor.cpu(),
                   at::tensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}, at::kFloat)
                       .reshape({1, 2, 3})));

  // 3. Rejects too-few outputs, dtype, or shape mismatches against spec.
  AotOutputReconstructor dtype_mismatch({phys_spec}, /*buffer_mutations=*/{});
  std::vector<at::Tensor> empty_outputs;
  EXPECT_THAT(
      dtype_mismatch.Reconstruct(absl::MakeSpan(empty_outputs)),
      StatusIs(error::kInvalidArgument, HasSubstr("expected at least")));

  std::vector<at::Tensor> wrong_dtype = {
      at::zeros({1, 2, 3}, at::kInt).to(tpu),
  };
  EXPECT_THAT(
      dtype_mismatch.Reconstruct(absl::MakeSpan(wrong_dtype)),
      StatusIs(error::kInvalidArgument, HasSubstr("expected output dtype")));

  std::vector<at::Tensor> wrong_shape = {
      at::zeros({2, 3}, at::kFloat).to(tpu),
  };
  EXPECT_THAT(
      dtype_mismatch.Reconstruct(absl::MakeSpan(wrong_shape)),
      StatusIs(error::kInvalidArgument, HasSubstr("expected output shape")));

  // 4. Rejects negative strides on size-1 and size-0 shapes rather than taking
  // the zero-copy fast path or silently overwriting TensorImpl strides.
  for (const Dimensions& shape : {Dimensions{1, 2}, Dimensions{0, 2}}) {
    UserOutputSpec neg_stride_spec;
    neg_stride_spec.mlir_output_idx = 0;
    neg_stride_spec.dtype = at::kFloat;
    neg_stride_spec.shape = shape;
    neg_stride_spec.stride = {-2, 1};
    neg_stride_spec.storage_offset = 0;
    AotOutputReconstructor neg_reconstructor({neg_stride_spec},
                                             /*buffer_mutations=*/{});
    std::vector<at::Tensor> neg_inputs = {
        at::zeros(at::IntArrayRef(shape.data(), shape.size()), at::kFloat)
            .to(tpu),
    };
    EXPECT_THAT(neg_reconstructor.Reconstruct(absl::MakeSpan(neg_inputs)),
                StatusIs(error::kInvalidArgument,
                         HasSubstr("expected target_strides to be >= 0")));
  }
}

TEST_F(RunnerTpuTest, ValidatesArtifactPathsBlobFilesAndDeviceIndex) {
  constexpr const char* kMlir = R"mlir(
    module @blob_and_path_probe {
      func.func @main(%x: tensor<4xf32>, %w: tensor<4xf32>) -> tensor<4xf32> {
        %0 = stablehlo.add %x, %w : tensor<4xf32>
        return %0 : tensor<4xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule compiled,
                          CompileMlirForTest(kMlir));
  TT_ASSERT_OK_AND_ASSIGN(const RuntimeCompatibilityInfo compat,
                          CollectRuntimeCompatibilityInfo());

  auto build_manifest = [&](std::string_view exe_file,
                            std::string_view blob_file, uint64_t blob_size) {
    return absl::StrCat(
        R"json({
  "schema_version": 1,
  "model_name": "model",
  "executable_file": ")json",
        exe_file,
        R"json(",
  "compat_policy": "fail_closed",
  "weights_blob_file": ")json",
        blob_file,
        R"json(",
  "weights_blob_size": )json",
        blob_size,
        R"json(,
  "compatibility": )json",
        BuildCompatJson(compat),
        R"json(,
  "in_spec": "IN",
  "out_spec": "OUT",
  "updates_default_generator_state": false,
  "mlir_output_count": 1,
  "constants": [{
    "name": "w",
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
  "user_outputs": [
    {"mlir_output_idx": 0, "dtype": "float32", "shape": [4], "stride": [1], "storage_offset": 0}
  ]
})json");
  };

  auto write_base_pkg = [&](std::string_view suffix, std::string_view exe_file,
                            std::string_view blob_file,
                            uint64_t blob_size) -> absl::StatusOr<std::string> {
    TT_ASSIGN_OR_RETURN(const std::string dir, UniqueTempDir(suffix));
    const std::string model_dir =
        tsl::io::JoinPath(dir, "data", "aotinductor", "model");
    TT_RETURN_IF_ERROR(
        WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper.so"), ""));
    TT_RETURN_IF_ERROR(
        WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper_metadata.json"),
                  R"json({"AOTI_DEVICE_KEY": "tpu"})json"));
    TT_RETURN_IF_ERROR(WriteFile(tsl::io::JoinPath(model_dir, "model.pjrt"),
                                 compiled.pjrt_bytes));
    TT_RETURN_IF_ERROR(
        WriteFile(tsl::io::JoinPath(model_dir, "tpu_manifest.json"),
                  build_manifest(exe_file, blob_file, blob_size)));
    return dir;
  };

  // Trailing slash in package path works cleanly.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string slash_dir,
      write_base_pkg("trailing_slash", "model.pjrt", "model_weights.blob", 16));
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(slash_dir, "data", "aotinductor",
                                          "model", "model_weights.blob"),
                        std::string(16, '\0')),
              IsOk());
  {
    torch::inductor::AOTIModelPackageLoader slash_loader(slash_dir + "/");
    at::Tensor x = at::full({4}, 1.0f, at::kFloat).to(c10::Device("tpu:0"));
    EXPECT_EQ(slash_loader.run({x}).size(), 1);
  }

  // Rejects non-zero device_index (TorchTPU binds single active device tpu:0).
  EXPECT_THAT(
      [&]() {
        torch::inductor::AOTIModelPackageLoader loader(
            slash_dir, "model", /*run_single_threaded=*/false,
            /*num_runners=*/1, /*device_index=*/1);
      },
      ThrowsMessage<std::exception>(
          HasSubstr("expected TPU device index 0, got 1")));

  // Rejects escaping relative artifact path without UB.
  TT_ASSERT_OK_AND_ASSIGN(const std::string esc_dir,
                          write_base_pkg("escape_path", "../../../escape.pjrt",
                                         "model_weights.blob", 16));
  EXPECT_THAT(
      [&]() { torch::inductor::AOTIModelPackageLoader loader(esc_dir); },
      ThrowsMessage<std::exception>(HasSubstr("escapes package directory")));

  // Rejects missing .blob file cleanly (no uppercase strerror abort).
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string missing_blob_dir,
      write_base_pkg("missing_blob", "model.pjrt", "model_weights.blob", 16));
  EXPECT_THAT(
      [&]() {
        torch::inductor::AOTIModelPackageLoader loader(missing_blob_dir);
      },
      ThrowsMessage<std::exception>(HasSubstr("not found or unreadable")));

  // Rejects truncated .blob file before mmap.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string trunc_dir,
      write_base_pkg("trunc_blob", "model.pjrt", "model_weights.blob", 16));
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(trunc_dir, "data", "aotinductor",
                                          "model", "model_weights.blob"),
                        std::string(4, '\0')),
              IsOk());
  EXPECT_THAT(
      [&]() { torch::inductor::AOTIModelPackageLoader loader(trunc_dir); },
      ThrowsMessage<std::exception>(HasSubstr("to have at least")));

  // Rejects second shadowing .blob file before mmap.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string shadow_dir,
      write_base_pkg("shadow_blob", "model.pjrt", "model_weights.blob", 16));
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(shadow_dir, "data", "aotinductor",
                                          "model", "model_weights.blob"),
                        std::string(16, '\0')),
              IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(shadow_dir, "data", "constants",
                                          "zzz_tiny.blob"),
                        std::string(2, '\0')),
              IsOk());
  EXPECT_THAT(
      [&]() { torch::inductor::AOTIModelPackageLoader loader(shadow_dir); },
      ThrowsMessage<std::exception>(
          HasSubstr("expected at most 1 weights blob file")));

  // Rejects stray .blob file when manifest weights_blob_file is empty.
  TT_ASSERT_OK_AND_ASSIGN(const std::string stray_blob_dir,
                          write_base_pkg("stray_blob", "model.pjrt", "", 16));
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(stray_blob_dir, "data", "aotinductor",
                                          "model", "stray.blob"),
                        std::string(2, '\0')),
              IsOk());
  EXPECT_THAT(
      [&]() { torch::inductor::AOTIModelPackageLoader loader(stray_blob_dir); },
      ThrowsMessage<std::exception>(
          HasSubstr("unexpected weights blob file in package")));

  // Rejects escaping weights_blob_file path.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string esc_blob_dir,
      write_base_pkg("escape_blob", "model.pjrt", "../escape.blob", 16));
  EXPECT_THAT(
      [&]() { torch::inductor::AOTIModelPackageLoader loader(esc_blob_dir); },
      ThrowsMessage<std::exception>(HasSubstr("escapes package directory")));

  // Rejects a 0-input PJRT executable paired with a manifest expecting inputs
  // rather than silently accepting it when parameter metadata is present.
  constexpr const char* kZeroInputMlir = R"mlir(
    module @zero_input_probe {
      func.func @main() -> tensor<4xf32> {
        %0 = stablehlo.constant dense<1.0> : tensor<4xf32>
        return %0 : tensor<4xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule zero_compiled,
                          CompileMlirForTest(kZeroInputMlir));
  TT_ASSERT_OK_AND_ASSIGN(const std::string zero_mismatch_dir,
                          UniqueTempDir("zero_input_mismatch"));
  const std::string zero_mismatch_model_dir =
      tsl::io::JoinPath(zero_mismatch_dir, "data", "aotinductor", "model");
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(zero_mismatch_model_dir, "model.wrapper.so"),
                ""),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(zero_mismatch_model_dir,
                                          "model.wrapper_metadata.json"),
                        R"json({"AOTI_DEVICE_KEY": "tpu"})json"),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(zero_mismatch_model_dir, "model.pjrt"),
                zero_compiled.pjrt_bytes),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(zero_mismatch_model_dir,
                                          "model_weights.blob"),
                        std::string(16, '\0')),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(zero_mismatch_model_dir, "tpu_manifest.json"),
                build_manifest("model.pjrt", "model_weights.blob", 16)),
      IsOk());
  EXPECT_THAT(
      [&]() {
        torch::inductor::AOTIModelPackageLoader loader(zero_mismatch_dir);
      },
      ThrowsMessage<std::exception>(
          HasSubstr("expected 2 executable inputs, got 0")));
}

TEST_F(RunnerTpuTest, LazyNegativeViewInputsAndWeightsResolveCorrectly) {
  TT_ASSERT_OK_AND_ASSIGN(const WeightAndBufPackageArtifacts art,
                          BuildWeightAndBufArtifacts());
  TT_ASSERT_OK_AND_ASSIGN(const std::string zip_path,
                          WriteWeightAndBufZip(art, "zip_neg_view"));

  torch::inductor::AOTIModelPackageLoader loader(zip_path);
  const c10::Device tpu("tpu:0");

  // 1. Lazy negative view passed as execution input (`is_neg() == true` and
  // contiguous with offset 0) must produce the same result as materialized
  // `-x`.
  at::Tensor pos_x = at::tensor({1.0f, 2.0f, 3.0f, 4.0f}, at::kFloat).to(tpu);
  at::Tensor neg_view_x = at::_neg_view(pos_x);
  ASSERT_TRUE(neg_view_x.is_neg());
  ASSERT_TRUE(neg_view_x.is_contiguous());
  ASSERT_EQ(neg_view_x.storage_offset(), 0);
  at::Tensor materialized_neg_x = (-pos_x).contiguous();
  ASSERT_FALSE(materialized_neg_x.is_neg());

  std::vector<at::Tensor> out_neg_view = loader.run({neg_view_x});
  EXPECT_TRUE(neg_view_x.is_neg());
  std::vector<at::Tensor> out_mat_neg = loader.run({materialized_neg_x});
  EXPECT_TRUE(at::allclose(out_neg_view[0].cpu(), out_mat_neg[0].cpu()));
  EXPECT_TRUE(at::allclose(out_neg_view[0].cpu(),
                           at::tensor({0.0f, 0.0f, 0.0f, 0.0f}, at::kFloat)));

  // 2. Lazy negative view passed as runner-owned weight resolves on upload.
  at::Tensor pos_w = at::tensor({2.0f, 4.0f, 6.0f, 8.0f}, at::kFloat).to(tpu);
  at::Tensor neg_view_w = at::_neg_view(pos_w);
  ASSERT_TRUE(neg_view_w.is_neg());
  std::unordered_map<std::string, at::Tensor> neg_w_map = {
      {"weight", neg_view_w},
  };
  loader.load_constants(neg_w_map, /*use_inactive=*/false,
                        /*check_full_update=*/false, /*user_managed=*/false);
  EXPECT_TRUE(neg_view_w.is_neg());
  std::vector<at::Tensor> out_owned_w = loader.run({pos_x});
  EXPECT_TRUE(
      at::allclose(out_owned_w[0].cpu(),
                   at::tensor({-1.0f, -2.0f, -3.0f, -4.0f}, at::kFloat)));

  // 3. Lazy negative view passed as user-managed weight resolves per run while
  // keeping caller ownership so in-place edits to the underlying storage are
  // reflected with negation on subsequent runs.
  loader.load_constants(neg_w_map, /*use_inactive=*/false,
                        /*check_full_update=*/false, /*user_managed=*/true);
  std::vector<at::Tensor> out_um_w1 = loader.run({pos_x});
  EXPECT_TRUE(neg_view_w.is_neg());
  EXPECT_TRUE(
      at::allclose(out_um_w1[0].cpu(),
                   at::tensor({-1.0f, -2.0f, -3.0f, -4.0f}, at::kFloat)));
  pos_w.fill_(10.0f);
  std::vector<at::Tensor> out_um_w2 = loader.run({pos_x});
  EXPECT_TRUE(neg_view_w.is_neg());
  EXPECT_TRUE(
      at::allclose(out_um_w2[0].cpu(),
                   at::tensor({-9.0f, -8.0f, -7.0f, -6.0f}, at::kFloat)));
}

TEST_F(RunnerTpuTest, MixedEmptyAndNonEmptyExternalFullUpdateAndReadiness) {
  constexpr const char* kMixedEmptyMlir = R"mlir(
    module @mixed_empty {
      func.func @main(%x: tensor<4xf32>, %w: tensor<4xf32>, %empty: tensor<0x4xf32>,
                      %buf: tensor<4xf32>) -> (tensor<4xf32>, tensor<0x4xf32>) {
        %0 = stablehlo.add %x, %w : tensor<4xf32>
        %1 = stablehlo.add %0, %buf : tensor<4xf32>
        return %1, %empty : tensor<4xf32>, tensor<0x4xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule compiled,
                          CompileMlirForTest(kMixedEmptyMlir));
  TT_ASSERT_OK_AND_ASSIGN(const RuntimeCompatibilityInfo compat,
                          CollectRuntimeCompatibilityInfo());
  const std::string manifest = absl::StrCat(
      R"json({
  "schema_version": 1,
  "model_name": "model",
  "executable_file": "model.pjrt",
  "weights_blob_file": "",
  "weights_blob_size": 32,
  "compatibility": )json",
      BuildCompatJson(compat),
      R"json(,
  "in_spec": "IN",
  "out_spec": "OUT",
  "mlir_output_count": 2,
  "constants": [
    {"name": "p_w", "original_fqn": "w", "kind": "parameter", "dtype": "float32", "shape": [4], "blob_offset": 0, "blob_nbytes": 16},
    {"name": "p_empty", "original_fqn": "empty", "kind": "parameter", "dtype": "float32", "shape": [0, 4], "blob_offset": 16, "blob_nbytes": 0},
    {"name": "b_buf", "original_fqn": "buf", "kind": "buffer", "dtype": "float32", "shape": [4], "blob_offset": 16, "blob_nbytes": 16}
  ],
  "user_inputs": [{"name": "x", "dtype": "float32", "shape": [4]}],
  "pjrt_inputs": [
    {"kind": "user_input", "index": 0},
    {"kind": "constant", "index": 0},
    {"kind": "constant", "index": 1},
    {"kind": "constant", "index": 2}
  ],
  "user_outputs": [
    {"mlir_output_idx": 0, "dtype": "float32", "shape": [4], "stride": [1], "storage_offset": 0},
    {"mlir_output_idx": 1, "dtype": "float32", "shape": [0, 4], "stride": [4, 1], "storage_offset": 0}
  ]
})json");

  auto write_ext_pkg =
      [&](std::string_view tag) -> absl::StatusOr<std::string> {
    TT_ASSIGN_OR_RETURN(const std::string dir, UniqueTempDir(tag));
    const std::string mdir =
        tsl::io::JoinPath(dir, "data", "aotinductor", "model");
    TT_RETURN_IF_ERROR(
        WriteFile(tsl::io::JoinPath(mdir, "model.wrapper.so"), ""));
    TT_RETURN_IF_ERROR(WriteFile(
        tsl::io::JoinPath(mdir, "model.wrapper_metadata.json"), kWrapperMeta));
    TT_RETURN_IF_ERROR(
        WriteFile(tsl::io::JoinPath(mdir, "model.pjrt"), compiled.pjrt_bytes));
    TT_RETURN_IF_ERROR(
        WriteFile(tsl::io::JoinPath(mdir, "tpu_manifest.json"), manifest));
    return dir;
  };

  const c10::Device tpu("tpu:0");
  at::Tensor x = at::full({4}, 1.0f, at::kFloat).to(tpu);
  at::Tensor w1 = at::full({4}, 2.0f, at::kFloat).to(tpu);
  at::Tensor buf1 = at::full({4}, 3.0f, at::kFloat).to(tpu);

  // 1. First active full load omitting zero-byte `empty` succeeds and is
  // runnable; omitting non-empty `buf` fails cleanly without setting readiness.
  TT_ASSERT_OK_AND_ASSIGN(const std::string pkg_active,
                          write_ext_pkg("mixed_empty_active"));
  {
    torch::inductor::AOTIModelPackageLoader loader(pkg_active);
    std::unordered_map<std::string, at::Tensor> w_only = {{"w", w1}};
    std::unordered_map<std::string, at::Tensor> w_and_buf = {
        {"w", w1},
        {"buf", buf1},
    };
    EXPECT_THAT(
        [&]() {
          loader.load_constants(w_only, /*use_inactive=*/false,
                                /*check_full_update=*/true,
                                /*user_managed=*/false);
        },
        ThrowsMessage<std::exception>(
            HasSubstr("missing required constant in full update: 'buf'")));

    // Partial update of only `w` must not falsely mark all constants loaded.
    loader.load_constants(w_only, /*use_inactive=*/false,
                          /*check_full_update=*/false, /*user_managed=*/false);
#if TT_TORCH_VERSION_GE(2, 14)
    EXPECT_FALSE(loader.get_runner()->did_call_load_constants());
#endif

    // Full active load supplying `w` + `buf` (omitting 0-byte `empty`)
    // succeeds.
    loader.load_constants(w_and_buf, /*use_inactive=*/false,
                          /*check_full_update=*/true, /*user_managed=*/false);
#if TT_TORCH_VERSION_GE(2, 14)
    EXPECT_TRUE(loader.get_runner()->did_call_load_constants());
#endif
    std::vector<at::Tensor> out = loader.run({x});
    ASSERT_EQ(out.size(), 2);
    EXPECT_TRUE(at::allclose(out[0].cpu(), at::full({4}, 6.0f, at::kFloat)));
    EXPECT_EQ(out[1].sizes(), at::IntArrayRef({0, 4}));

    // Failed full update preserves the prior active bank intact.
    std::unordered_map<std::string, at::Tensor> buf_only = {
        {"buf", at::full({4}, 99.0f, at::kFloat).to(tpu)},
    };
    EXPECT_THAT(
        [&]() {
          loader.load_constants(buf_only, /*use_inactive=*/false,
                                /*check_full_update=*/true,
                                /*user_managed=*/false);
        },
        ThrowsMessage<std::exception>(
            HasSubstr("missing required constant in full update: 'w'")));
    std::vector<at::Tensor> preserved = loader.run({x});
    EXPECT_TRUE(
        at::allclose(preserved[0].cpu(), at::full({4}, 6.0f, at::kFloat)));
  }

  // 2. First inactive full load omitting zero-byte `empty` + swap succeeds.
  TT_ASSERT_OK_AND_ASSIGN(const std::string pkg_inactive,
                          write_ext_pkg("mixed_empty_inactive"));
  {
    torch::inductor::AOTIModelPackageLoader loader(pkg_inactive);
    std::unordered_map<std::string, at::Tensor> w_and_buf = {
        {"w", w1},
        {"buf", buf1},
    };
    loader.load_constants(w_and_buf, /*use_inactive=*/true,
                          /*check_full_update=*/true, /*user_managed=*/false);
    loader.get_runner()->swap_constant_buffer();
    std::vector<at::Tensor> out = loader.run({x});
    ASSERT_EQ(out.size(), 2);
    EXPECT_TRUE(at::allclose(out[0].cpu(), at::full({4}, 6.0f, at::kFloat)));
    EXPECT_EQ(out[1].sizes(), at::IntArrayRef({0, 4}));
  }
}

TEST_F(RunnerTpuTest, OutputReconstructorViewAliasingAndBufferIsolation) {
  const c10::Device tpu("tpu:0");
  // 1. User-input views: transpose and slice share storage with each other and
  // the caller's input tensor.
  at::Tensor x = at::arange(6, at::kFloat).reshape({2, 3}).to(tpu);
  const std::vector<UserOutputSpec> input_view_specs = {
      UserOutputSpec{
          .source = UserOutputSource::kUserInputView,
          .user_input_idx = 0,
          .dtype = at::ScalarType::Float,
          .shape = Dimensions{3, 2},
          .stride = Dimensions{1, 3},
          .storage_offset = 0,
      },
      UserOutputSpec{
          .source = UserOutputSource::kUserInputView,
          .user_input_idx = 0,
          .dtype = at::ScalarType::Float,
          .shape = Dimensions{3},
          .stride = Dimensions{1},
          .storage_offset = 0,
      },
  };
  AotOutputReconstructor input_view_rec(input_view_specs, {});
  std::vector<at::Tensor> no_mlir;
  std::vector<at::Tensor> inputs{x};
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<at::Tensor> views,
      input_view_rec.Reconstruct(absl::MakeSpan(no_mlir), inputs));
  ASSERT_EQ(views.size(), 2);
  EXPECT_TRUE(at::allclose(views[0].cpu(), x.cpu().t()));
  EXPECT_TRUE(at::allclose(views[1].cpu(), x.cpu()[0]));
  // Mutating the transpose updates both the input and overlapping slice.
  views[0].add_(10.0f);
  EXPECT_TRUE(at::allclose(
      x.cpu(),
      at::tensor({10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f}, at::kFloat)
          .reshape({2, 3})));
  EXPECT_TRUE(at::allclose(views[1].cpu(),
                           at::tensor({10.0f, 11.0f, 12.0f}, at::kFloat)));

  // 2. MLIR output views (`y, y.t()`): sibling views share storage, while a
  // buffer-mutated MLIR output clones once so model-owned buffer stays
  // isolated.
  at::Tensor y = at::arange(6, at::kFloat).reshape({2, 3}).to(tpu);
  const std::vector<UserOutputSpec> mlir_view_specs = {
      UserOutputSpec{
          .source = UserOutputSource::kMlirOutputView,
          .mlir_output_idx = 0,
          .dtype = at::ScalarType::Float,
          .shape = Dimensions{2, 3},
          .stride = Dimensions{3, 1},
          .storage_offset = 0,
      },
      UserOutputSpec{
          .source = UserOutputSource::kMlirOutputView,
          .mlir_output_idx = 0,
          .dtype = at::ScalarType::Float,
          .shape = Dimensions{3, 2},
          .stride = Dimensions{1, 3},
          .storage_offset = 0,
      },
  };
  const std::vector<BufferMutationSpec> buf_muts = {
      BufferMutationSpec{.mlir_output_idx = 0, .constant_idx = 0},
  };
  AotOutputReconstructor mlir_view_rec(mlir_view_specs, buf_muts);
  std::vector<at::Tensor> mlir_outs{y};
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<at::Tensor> y_views,
      mlir_view_rec.Reconstruct(absl::MakeSpan(mlir_outs), {}));
  ASSERT_EQ(y_views.size(), 2);
  y_views[0].add_(100.0f);
  // Sibling view sees the update, while original buffer-mutated `y` stays
  // isolated.
  EXPECT_TRUE(at::allclose(y_views[1].cpu(), y_views[0].cpu().t()));
  EXPECT_TRUE(at::allclose(y.cpu(), at::arange(6, at::kFloat).reshape({2, 3})));
}

TEST_F(RunnerTpuTest,
       MultiBucketShapeRoutingSharedWeightsAndStableHloFallback) {
  auto make_mlir = [](int rows) {
    return absl::StrCat(
        "module @bucket_", rows, " {\nfunc.func @main(%x: tensor<", rows,
        "x4xf32>, %w: tensor<4xf32>) -> tensor<", rows,
        "x4xf32> {\n"
        "%wb = stablehlo.broadcast_in_dim %w, dims = [1] : "
        "(tensor<4xf32>) -> tensor<",
        rows,
        "x4xf32>\n"
        "%sum = stablehlo.add %x, %wb : tensor<",
        rows, "x4xf32>\nreturn %sum : tensor<", rows, "x4xf32>\n}\n}");
  };
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule compiled_b0,
                          CompileMlirForTest(make_mlir(1)));
  TT_ASSERT_OK_AND_ASSIGN(const CompiledTestModule compiled_b1,
                          CompileMlirForTest(make_mlir(2)));

  TT_ASSERT_OK_AND_ASSIGN(RuntimeCompatibilityInfo compat,
                          CollectRuntimeCompatibilityInfo());
  // Force StableHLO recompilation fallback on both buckets by tampering PJRT
  // compatibility and supplying invalid `.pjrt` blobs alongside valid MLIR.
  compat.pjrt_version = "TAMPERED_BUCKET_PJRT";

  const std::string blob = FloatVectorBlob({1.0f, 2.0f, 3.0f, 4.0f});

  auto make_bucket = [](int idx, int rows) {
    return absl::StrCat(
        R"json({"executable_file":"model_b)json", idx,
        R"json(.pjrt","stablehlo_file":"model_b)json", idx,
        R"json(.stablehlo.mlirbc","mlir_output_count":1,"user_inputs":[{"name":"x","dtype":"float32","shape":[)json",
        rows,
        R"json(,4]}],"pjrt_inputs":[{"kind":"user_input","index":0},{"kind":"constant","index":0}],"user_outputs":[{"mlir_output_idx":0,"dtype":"float32","shape":[)json",
        rows, R"json(,4],"stride":[4,1],"storage_offset":0}]})json");
  };
  const std::string manifest = absl::StrCat(
      R"json({
  "schema_version": 1,
  "model_name": "model",
  "compat_policy": "recompile_from_stablehlo",
  "weights_blob_file": "model_weights.blob",
  "weights_blob_size": 64,
  "compatibility": )json",
      BuildCompatJson(compat),
      R"json(,
  "in_spec": "IN_SPEC",
  "out_spec": "OUT_SPEC",
  "constants": [{
    "name": "p_w",
    "original_fqn": "weight",
    "kind": "parameter",
    "dtype": "float32",
    "shape": [4],
    "blob_offset": 0,
    "blob_nbytes": 16
  }],
  "buckets": [)json",
      make_bucket(0, 1), ",", make_bucket(1, 2), "]}\n");

  TT_ASSERT_OK_AND_ASSIGN(
      const std::string pkg_dir,
      CreateUniqueTempDir(testing::TempDir(), "multi_bucket_", ""));
  const std::string model_dir =
      tsl::io::JoinPath(pkg_dir, "data", "aotinductor", "model");
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper.so"), ""),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(model_dir, "model.wrapper_metadata.json"),
                R"json({"AOTI_DEVICE_KEY": "tpu"})json"),
      IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(model_dir, "model_b0.pjrt"),
                        "UNUSED_STALE_PJRT_0"),
              IsOk());
  ASSERT_THAT(WriteFile(tsl::io::JoinPath(model_dir, "model_b1.pjrt"),
                        "UNUSED_STALE_PJRT_1"),
              IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(model_dir, "model_b0.stablehlo.mlirbc"),
                compiled_b0.stablehlo_bytecode),
      IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(model_dir, "model_b1.stablehlo.mlirbc"),
                compiled_b1.stablehlo_bytecode),
      IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(model_dir, "model_weights.blob"), blob),
      IsOk());
  ASSERT_THAT(
      WriteFile(tsl::io::JoinPath(model_dir, "tpu_manifest.json"), manifest),
      IsOk());

  torch::inductor::AOTIModelPackageLoader loader(pkg_dir);
  EXPECT_THAT(loader.get_constant_fqns(), ElementsAre("weight"));

  const c10::Device tpu("tpu:0");
  at::Tensor x0 = at::full({1, 4}, 10.0f, at::kFloat).to(tpu);
  at::Tensor x1 = at::full({2, 4}, 20.0f, at::kFloat).to(tpu);

  std::vector<at::Tensor> out0 = loader.run({x0});
  ASSERT_EQ(out0.size(), 1);
  EXPECT_TRUE(at::allclose(
      out0[0].cpu(),
      at::tensor({11.0f, 12.0f, 13.0f, 14.0f}, at::kFloat).reshape({1, 4})));

  std::vector<at::Tensor> out1 = loader.run({x1});
  ASSERT_EQ(out1.size(), 1);
  EXPECT_TRUE(at::allclose(
      out1[0].cpu(),
      at::tensor({21.0f, 22.0f, 23.0f, 24.0f, 21.0f, 22.0f, 23.0f, 24.0f},
                 at::kFloat)
          .reshape({2, 4})));

  // Single hot-swap updates the shared HBM constant across all buckets.
  std::unordered_map<std::string, at::Tensor> swap_update = {
      {"weight",
       at::tensor({100.0f, 200.0f, 300.0f, 400.0f}, at::kFloat).to(tpu)},
  };
  loader.load_constants(swap_update, /*use_inactive=*/true,
                        /*check_full_update=*/true);
  loader.get_runner()->swap_constant_buffer();

  EXPECT_TRUE(
      at::allclose(loader.run({x0})[0].cpu(),
                   at::tensor({110.0f, 210.0f, 310.0f, 410.0f}, at::kFloat)
                       .reshape({1, 4})));
  EXPECT_TRUE(at::allclose(loader.run({x1})[0].cpu(),
                           at::tensor({120.0f, 220.0f, 320.0f, 420.0f, 120.0f,
                                       220.0f, 320.0f, 420.0f},
                                      at::kFloat)
                               .reshape({2, 4})));

  // Unknown bucket shape fails closed.
  at::Tensor x_bad = at::full({3, 4}, 1.0f, at::kFloat).to(tpu);
  EXPECT_THAT([&]() { loader.run({x_bad}); },
              ThrowsMessage<std::exception>(HasSubstr(
                  "no compiled shape bucket matches input shapes [[3, 4]]")));
}

#else  // !TT_TORCH_VERSION_GE(2, 12)

TEST(RunnerTpuTest, RequiresTorch212OrNewer) {
  GTEST_SKIP() << "AOTIModelContainerRunnerTpu requires PyTorch 2.12 or later.";
}

#endif  // TT_TORCH_VERSION_GE(2, 12)

}  // namespace
}  // namespace torch_tpu::aot
