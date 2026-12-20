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

// Standalone, Python-free C++ TPU serving demo built against PyTorch's
// standard `AOTIModelPackageLoader` and TorchTPU's public C++ APIs.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <ios>
#include <iostream>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/time/time.h"
#if TT_IS_INTERNAL_TORCH_TPU
#include "third_party/gloop/base/init_google.h"
#endif
#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/ops/allclose.h"
#include "ATen/ops/empty.h"
#include "c10/core/Device.h"
#include "c10/core/ScalarType.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/api/distributed.h"
#include "csrc/api/runtime.h"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "torch/csrc/inductor/aoti_package/model_package_loader.h"

namespace torch_tpu {
namespace {

absl::StatusOr<at::Tensor> LoadFloat32Tensor(const std::string& path,
                                             at::IntArrayRef shape) {
  for (const int64_t dim : shape) {
    if (dim < 0) {
      return absl::InvalidArgumentError(  // Public demo avoids internal
                                          // error_utils.
          absl::StrCat("tensor shape dimensions must be >= 0: ", path));
    }
  }
  int64_t numel = 1;
  for (const int64_t dim : shape) {
    if (dim == 0) {
      numel = 0;
      break;
    }
    if (numel > std::numeric_limits<int64_t>::max() / dim) {
      return absl::InvalidArgumentError(  // Public demo avoids internal
                                          // error_utils.
          absl::StrCat("tensor shape overflows int64: ", path));
    }
    numel *= dim;
  }
  constexpr int64_t kFloatSize = static_cast<int64_t>(sizeof(float));
  if (numel > std::numeric_limits<int64_t>::max() / kFloatSize ||
      numel * kFloatSize > std::numeric_limits<std::streamsize>::max()) {
    return absl::InvalidArgumentError(  // Public demo avoids internal
                                        // error_utils.
        absl::StrCat("tensor byte size overflows streamsize: ", path));
  }
  const std::streamsize expected_bytes =
      static_cast<std::streamsize>(numel * kFloatSize);

  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in) {
    return absl::NotFoundError(  // Public demo avoids internal error_utils.
        absl::StrCat("failed to open tensor file: ", path));
  }
  const std::streamsize file_bytes = in.tellg();
  if (file_bytes < 0) {
    return absl::InternalError(  // Public demo avoids internal error_utils.
        absl::StrCat("failed to determine tensor file size: ", path));
  }
  in.seekg(0, std::ios::beg);

  if (file_bytes != expected_bytes) {
    return absl::InvalidArgumentError(  // Public demo avoids internal
                                        // error_utils.
        absl::StrCat("tensor size mismatch for ", path, ": expected ",
                     expected_bytes, " bytes, got ", file_bytes));
  }

  at::Tensor cpu_tensor =
      at::empty(shape, at::TensorOptions().dtype(at::kFloat));
  if (file_bytes > 0 &&
      !in.read(reinterpret_cast<char*>(cpu_tensor.data_ptr<float>()),
               file_bytes)) {
    return absl::InternalError(  // Public demo avoids internal error_utils.
        absl::StrCat("failed to read tensor bytes from: ", path));
  }
  return cpu_tensor;
}

bool CheckAllClose(const at::Tensor& actual_cpu, const at::Tensor& expected_cpu,
                   double rtol, double atol, std::string_view label) {
  if (actual_cpu.sizes() != expected_cpu.sizes() ||
      actual_cpu.scalar_type() != expected_cpu.scalar_type()) {
    std::cerr << label
              << " (shape/dtype mismatch: actual=" << actual_cpu.sizes() << " "
              << actual_cpu.scalar_type()
              << ", expected=" << expected_cpu.sizes() << " "
              << expected_cpu.scalar_type() << ").\n";
    return false;
  }
  if (at::allclose(actual_cpu, expected_cpu, rtol, atol)) {
    return true;
  }
  const at::Tensor actual_contig = actual_cpu.contiguous();
  const at::Tensor expected_contig = expected_cpu.contiguous();
  float max_abs_diff = 0.0f;
  if (actual_contig.sizes() == expected_contig.sizes() &&
      actual_contig.scalar_type() == at::kFloat &&
      expected_contig.scalar_type() == at::kFloat) {
    const float* actual_ptr = actual_contig.const_data_ptr<float>();
    const float* expected_ptr = expected_contig.const_data_ptr<float>();
    for (int64_t i = 0; i < actual_contig.numel(); ++i) {
      max_abs_diff =
          std::max(max_abs_diff, std::abs(actual_ptr[i] - expected_ptr[i]));
    }
  }
  std::cerr << label << " (max_abs_diff=" << max_abs_diff << ").\n";
  return false;
}

absl::StatusOr<int> ParseIntEnv(const char* name) {
  const char* raw = std::getenv(name);  // GETENV_OK=public-API demo.
  if (raw == nullptr || *raw == '\0') {
    return absl::InvalidArgumentError(  // Public demo avoids internal
                                        // error_utils.
        absl::StrCat("missing required environment variable: ", name));
  }
  int value = 0;
  if (!absl::SimpleAtoi(raw, &value)) {
    return absl::InvalidArgumentError(  // Public demo avoids internal
                                        // error_utils.
        absl::StrCat("invalid integer for environment variable ", name, ": ",
                     raw));
  }
  return value;
}

absl::StatusOr<int64_t> ParseInt64Arg(std::string_view label,
                                      std::string_view raw) {
  int64_t value = 0;
  if (!absl::SimpleAtoi(raw, &value)) {
    return absl::InvalidArgumentError(  // Public demo avoids internal
                                        // error_utils.
        absl::StrCat("invalid integer for ", label, ": ", raw));
  }
  return value;
}

absl::StatusOr<std::array<int64_t, 2>> ParseShape2D(std::string_view rows_label,
                                                    std::string_view rows_raw,
                                                    std::string_view cols_label,
                                                    std::string_view cols_raw) {
  const absl::StatusOr<int64_t> rows = ParseInt64Arg(rows_label, rows_raw);
  if (!rows.ok()) {
    return rows.status();
  }
  const absl::StatusOr<int64_t> cols = ParseInt64Arg(cols_label, cols_raw);
  if (!cols.ok()) {
    return cols.status();
  }
  return std::array<int64_t, 2>{*rows, *cols};
}

struct InputAndExpected {
  at::Tensor input;     // UNINITIALIZED_TENSOR_OK=populated via struct literal.
  at::Tensor expected;  // UNINITIALIZED_TENSOR_OK=populated via struct literal.
};

absl::StatusOr<InputAndExpected> LoadInputAndExpected(
    const std::string& input_bin, const std::string& expected_bin,
    const std::array<int64_t, 2>& shape) {
  absl::StatusOr<at::Tensor> cpu_input = LoadFloat32Tensor(input_bin, shape);
  if (!cpu_input.ok()) {
    return cpu_input.status();
  }
  absl::StatusOr<at::Tensor> expected = LoadFloat32Tensor(expected_bin, shape);
  if (!expected.ok()) {
    return expected.status();
  }
  return InputAndExpected{.input = std::move(*cpu_input),
                          .expected = std::move(*expected)};
}

int RunWeightUpdateCheck(torch::inductor::AOTIModelPackageLoader& loader,
                         const at::Tensor& tpu_input,
                         const c10::Device& tpu_device,
                         const std::array<int64_t, 2>& input_shape,
                         char** argv) {
  const std::string weight_fqn = argv[7];
  const absl::StatusOr<std::array<int64_t, 2>> weight_shape =
      ParseShape2D("w_rows", argv[8], "w_cols", argv[9]);
  if (!weight_shape.ok()) {
    std::cerr << weight_shape.status().message() << "\n";
    return 2;
  }
  const absl::StatusOr<at::Tensor> new_weight_cpu =
      LoadFloat32Tensor(argv[10], *weight_shape);
  if (!new_weight_cpu.ok()) {
    std::cerr << new_weight_cpu.status().message() << "\n";
    return 1;
  }
  const absl::StatusOr<at::Tensor> expected_updated =
      LoadFloat32Tensor(argv[11], input_shape);
  if (!expected_updated.ok()) {
    std::cerr << expected_updated.status().message() << "\n";
    return 1;
  }
  std::unordered_map<std::string, at::Tensor> constants_map;
  constants_map.emplace(weight_fqn, new_weight_cpu->to(tpu_device));
  loader.load_constants(constants_map, /*use_inactive=*/false,
                        /*check_full_update=*/false);
  const std::vector<at::Tensor> updated_outputs = loader.run({tpu_input});
  if (updated_outputs.size() != 1 ||
      !CheckAllClose(updated_outputs[0].cpu(), *expected_updated, 1e-2, 1e-2,
                     "Hot-swapped weight inference output mismatch")) {
    return 1;
  }
  return 0;
}

int RunSingle(int argc, char** argv) {
  if (argc != 7 && argc != 12) {
    std::cerr << "Usage: single <pkg_path> <batch> <features> <input_bin>"
                 " <expected_bin> [<weight_fqn> <w_rows> <w_cols>"
                 " <new_weight_bin> <expected_after_update_bin>]\n";
    return 2;
  }

  const std::string pkg_path = argv[2];
  const absl::StatusOr<std::array<int64_t, 2>> input_shape =
      ParseShape2D("batch", argv[3], "features", argv[4]);
  if (!input_shape.ok()) {
    std::cerr << input_shape.status().message() << "\n";
    return 2;
  }
  const absl::StatusOr<InputAndExpected> tensors =
      LoadInputAndExpected(argv[5], argv[6], *input_shape);
  if (!tensors.ok()) {
    std::cerr << tensors.status().message() << "\n";
    return 1;
  }

  const absl::Status init_status = Init();
  if (!init_status.ok()) {
    std::cerr << "torch_tpu::Init() failed: " << init_status << "\n";
    return 1;
  }

  int exit_code = 0;
  try {
    torch::inductor::AOTIModelPackageLoader loader(pkg_path);
    const c10::Device tpu_device("tpu:0");
    const at::Tensor tpu_input = tensors->input.to(tpu_device);

    const std::vector<at::Tensor> outputs = loader.run({tpu_input});
    if (outputs.size() != 1 ||
        !CheckAllClose(outputs[0].cpu(), tensors->expected, 1e-2, 1e-2,
                       "Single-chip inference output mismatch")) {
      exit_code = 1;
    } else if (argc == 12) {
      exit_code = RunWeightUpdateCheck(loader, tpu_input, tpu_device,
                                       *input_shape, argv);
    }
  } catch (const std::exception& ex) {
    std::cerr << "Unhandled exception in single mode: " << ex.what() << "\n";
    exit_code = 1;
  }

  Shutdown();
  return exit_code;
}

int SyncSpmdTeardown(c10d::ProcessGroup& pg, int rank, int world_size,
                     int exit_code) {
  const c10::intrusive_ptr<c10d::Store> store = pg.getStore();
  if (store == nullptr) {
    return exit_code;
  }
  try {
    const auto sync_timeout = absl::ToChronoMilliseconds(absl::Seconds(60));
    store->set(absl::StrCat("aot_serve_demo_done:", rank),
               exit_code == 0 ? "ok" : "err");
    std::vector<std::string> done_keys;
    done_keys.reserve(world_size);
    for (int r = 0; r < world_size; ++r) {
      done_keys.push_back(absl::StrCat("aot_serve_demo_done:", r));
    }
    store->wait(done_keys, sync_timeout);

    // Two-phase acknowledgment so rank 0 does not tear down the TCPStore
    // server while sibling ranks are still waiting on `done_keys`.
    if (world_size > 1) {
      if (rank == 0) {
        std::vector<std::string> ack_keys;
        ack_keys.reserve(world_size - 1);
        for (int r = 1; r < world_size; ++r) {
          ack_keys.push_back(absl::StrCat("aot_serve_demo_ack:", r));
        }
        store->wait(ack_keys, sync_timeout);
      } else {
        store->set(absl::StrCat("aot_serve_demo_ack:", rank), "ok");
      }
    }
  } catch (const std::exception& ex) {
    std::cerr << "SPMD teardown sync failed on rank " << rank << ": "
              << ex.what() << "\n";
    return 1;
  }
  return exit_code;
}

absl::StatusOr<std::unordered_map<std::string, at::Tensor>> LoadCpuWeightArgs(
    int argc, char** argv) {
  std::unordered_map<std::string, at::Tensor> cpu_weights;
  cpu_weights.reserve(static_cast<size_t>((argc - 7) / 4));
  for (int i = 7; i < argc; i += 4) {
    const absl::StatusOr<std::array<int64_t, 2>> weight_shape =
        ParseShape2D("w_rows", argv[i + 1], "w_cols", argv[i + 2]);
    if (!weight_shape.ok()) {
      return weight_shape.status();
    }
    const absl::StatusOr<at::Tensor> weight_cpu =
        LoadFloat32Tensor(argv[i + 3], *weight_shape);
    if (!weight_cpu.ok()) {
      return weight_cpu.status();
    }
    cpu_weights.emplace(argv[i], *weight_cpu);
  }
  return cpu_weights;
}

void LoadSpmdConstants(
    torch::inductor::AOTIModelPackageLoader& loader,
    const std::unordered_map<std::string, at::Tensor>& cpu_weights,
    const c10::Device& tpu_device) {
  if (cpu_weights.empty()) {
    return;
  }
  std::unordered_map<std::string, at::Tensor> constants_map;
  constants_map.reserve(cpu_weights.size());
  for (const auto& [fqn, weight_cpu] : cpu_weights) {
    constants_map.emplace(fqn, weight_cpu.to(tpu_device));
  }
  loader.load_constants(constants_map, /*use_inactive=*/false,
                        /*check_full_update=*/true);
}

int ExecuteSpmdInference(
    const std::string& pkg_path, const at::Tensor& input,
    const at::Tensor& expected,
    const std::unordered_map<std::string, at::Tensor>& cpu_weights,
    const int rank) {
  try {
    torch::inductor::AOTIModelPackageLoader loader(pkg_path);
    const c10::Device tpu_device("tpu:0");
    LoadSpmdConstants(loader, cpu_weights, tpu_device);
    const std::vector<at::Tensor> outputs = loader.run({input.to(tpu_device)});
    if (outputs.size() != 1 ||
        !CheckAllClose(
            outputs[0].cpu(), expected, 1e-2, 1e-2,
            absl::StrCat("SPMD inference output mismatch on rank ", rank))) {
      return 1;
    }
    return 0;
  } catch (const std::exception& ex) {
    std::cerr << "Unhandled exception on rank " << rank << ": " << ex.what()
              << "\n";
    return 1;
  }
}

int RunSpmd(int argc, char** argv) {
  if (argc < 7 || (argc - 7) % 4 != 0) {
    std::cerr << "Usage: spmd <pkg_path> <batch> <features> <input_bin>"
                 " <expected_bin> [<weight_fqn> <w_rows> <w_cols>"
                 " <weight_bin>]...\n";
    return 2;
  }

  const std::string pkg_path = argv[2];
  const absl::StatusOr<std::array<int64_t, 2>> input_shape =
      ParseShape2D("batch", argv[3], "features", argv[4]);
  if (!input_shape.ok()) {
    std::cerr << input_shape.status().message() << "\n";
    return 2;
  }

  const absl::StatusOr<int> rank = ParseIntEnv("RANK");
  const absl::StatusOr<int> world_size = ParseIntEnv("WORLD_SIZE");
  if (!rank.ok() || !world_size.ok()) {
    std::cerr << (!rank.ok() ? rank.status() : world_size.status()).message()
              << "\n";
    return 2;
  }

  const absl::StatusOr<InputAndExpected> tensors =
      LoadInputAndExpected(argv[5], argv[6], *input_shape);
  if (!tensors.ok()) {
    std::cerr << tensors.status().message() << "\n";
    return 1;
  }
  const absl::StatusOr<std::unordered_map<std::string, at::Tensor>>
      cpu_weights = LoadCpuWeightArgs(argc, argv);
  if (!cpu_weights.ok()) {
    std::cerr << cpu_weights.status().message() << "\n";
    return absl::IsInvalidArgument(cpu_weights.status()) ? 2 : 1;
  }

  const absl::Status init_status = Init();
  if (!init_status.ok()) {
    std::cerr << "torch_tpu::Init() failed: " << init_status << "\n";
    return 1;
  }

  int exit_code = 0;
  {
    const absl::StatusOr<c10::intrusive_ptr<c10d::ProcessGroup>> pg =
        InitProcessGroup(
            {.group_name = "0", .rank = *rank, .group_size = *world_size});
    if (!pg.ok()) {
      std::cerr << "torch_tpu::InitProcessGroup() failed on rank " << *rank
                << ": " << pg.status() << "\n";
      Shutdown();
      return 1;
    }

    exit_code = ExecuteSpmdInference(pkg_path, tensors->input,
                                     tensors->expected, *cpu_weights, *rank);
    exit_code = SyncSpmdTeardown(**pg, *rank, *world_size, exit_code);
  }

  Shutdown();
  return exit_code;
}

}  // namespace

int RunDemo(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "Expected mode argument: single or spmd.\n";
    return 2;
  }
  const std::string mode = argv[1];
  if (mode == "single") {
    return RunSingle(argc, argv);
  }
  if (mode == "spmd") {
    return RunSpmd(argc, argv);
  }
  std::cerr << "Unknown mode: " << mode << "\n";
  return 2;
}

}  // namespace torch_tpu

int main(int argc, char** argv) {
#if TT_IS_INTERNAL_TORCH_TPU
  InitGoogle(argv[0], &argc, &argv, /*remove_flags=*/true);
#endif
  return torch_tpu::RunDemo(argc, argv);
}
