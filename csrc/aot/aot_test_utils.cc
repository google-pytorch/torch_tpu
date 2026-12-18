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

#include "csrc/aot/aot_test_utils.h"

#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "csrc/aot/compatibility.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/ops/op_builder_utils.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "stablehlo/dialect/Register.h"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "tsl/platform/net.h"
#include "tsl/platform/path.h"
#include "xla/client/executable_build_options.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/tsl/platform/env.h"
#include "xla/tsl/platform/subprocess.h"

namespace torch_tpu::aot {
namespace {

uint32_t Crc32(std::string_view data) {
  uint32_t crc = 0xFFFFFFFFu;
  for (unsigned char byte : data) {
    crc ^= byte;
    for (int bit = 0; bit < 8; ++bit) {
      crc = (crc >> 1) ^ (0xEDB88320u & -(crc & 1u));
    }
  }
  return ~crc;
}

void AppendUint16(std::string* out, uint16_t val) {
  out->push_back(static_cast<char>(val & 0xFF));
  out->push_back(static_cast<char>((val >> 8) & 0xFF));
}

void AppendUint32(std::string* out, uint32_t val) {
  out->push_back(static_cast<char>(val & 0xFF));
  out->push_back(static_cast<char>((val >> 8) & 0xFF));
  out->push_back(static_cast<char>((val >> 16) & 0xFF));
  out->push_back(static_cast<char>((val >> 24) & 0xFF));
}

}  // namespace

absl::Status WriteFile(std::string_view path, std::string_view contents) {
  const std::string_view parent = tsl::io::Dirname(path);
  if (!parent.empty()) {
    TT_RETURN_IF_ERROR(
        tsl::Env::Default()->RecursivelyCreateDir(std::string(parent)));
  }
  return tsl::WriteStringToFile(tsl::Env::Default(), std::string(path),
                                contents);
}

absl::Status WriteUncompressedZip(std::string_view zip_path,
                                  absl::Span<const ZipEntry> entries) {
  std::string zip;
  std::string central_dir;
  for (const ZipEntry& entry : entries) {
    const uint32_t local_offset = static_cast<uint32_t>(zip.size());
    const uint32_t crc = Crc32(entry.content);
    const uint32_t size = static_cast<uint32_t>(entry.content.size());
    const uint16_t name_len = static_cast<uint16_t>(entry.name.size());

    // Local file header.
    AppendUint32(&zip, 0x04034B50u);
    AppendUint16(&zip, 20);
    AppendUint16(&zip, 0);
    AppendUint16(&zip, 0);
    AppendUint16(&zip, 0);
    AppendUint16(&zip, 0);
    AppendUint32(&zip, crc);
    AppendUint32(&zip, size);
    AppendUint32(&zip, size);
    AppendUint16(&zip, name_len);
    AppendUint16(&zip, 0);
    zip.append(entry.name);
    zip.append(entry.content);

    // Central directory header.
    AppendUint32(&central_dir, 0x02014B50u);
    AppendUint16(&central_dir, 20);
    AppendUint16(&central_dir, 20);
    AppendUint16(&central_dir, 0);
    AppendUint16(&central_dir, 0);
    AppendUint16(&central_dir, 0);
    AppendUint16(&central_dir, 0);
    AppendUint32(&central_dir, crc);
    AppendUint32(&central_dir, size);
    AppendUint32(&central_dir, size);
    AppendUint16(&central_dir, name_len);
    AppendUint16(&central_dir, 0);
    AppendUint16(&central_dir, 0);
    AppendUint16(&central_dir, 0);
    AppendUint16(&central_dir, 0);
    AppendUint32(&central_dir, 0);
    AppendUint32(&central_dir, local_offset);
    central_dir.append(entry.name);
  }

  const uint32_t cd_offset = static_cast<uint32_t>(zip.size());
  const uint32_t cd_size = static_cast<uint32_t>(central_dir.size());
  zip.append(central_dir);

  // End of central directory record.
  AppendUint32(&zip, 0x06054B50u);
  AppendUint16(&zip, 0);
  AppendUint16(&zip, 0);
  AppendUint16(&zip, static_cast<uint16_t>(entries.size()));
  AppendUint16(&zip, static_cast<uint16_t>(entries.size()));
  AppendUint32(&zip, cd_size);
  AppendUint32(&zip, cd_offset);
  AppendUint16(&zip, 0);

  return WriteFile(zip_path, zip);
}

std::string BuildCompatJson(const RuntimeCompatibilityInfo& info) {
  llvm::json::Object obj;
  obj["torchtpu_binary_version"] =
      static_cast<int64_t>(info.torchtpu_binary_version);
  obj["pjrt_version"] = info.pjrt_version;
  obj["libtpu_version"] = info.libtpu_version;
  obj["xla_flags"] = info.xla_flags;
  obj["libtpu_init_args"] = info.libtpu_init_args;
  obj["target_device_kind"] = info.target_device_kind;
  obj["num_devices"] = info.num_devices;
  std::string out;
  llvm::raw_string_ostream os(out);
  os << llvm::json::Value(std::move(obj));
  return out;
}

std::string FloatVectorBlob(absl::Span<const float> values) {
  const size_t raw_bytes = values.size() * sizeof(float);
  const size_t padded_bytes = ((raw_bytes + 63) / 64) * 64;
  std::string blob(padded_bytes, '\0');
  if (raw_bytes > 0) {
    std::copy_n(reinterpret_cast<const char*>(values.data()), raw_bytes,
                blob.data());
  }
  return blob;
}

absl::StatusOr<CompiledTestModule> CompileMlirForTest(
    std::string_view mlir_text,
    absl::Span<const int64_t> custom_device_assignment) {
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::MLIRContext ctx(registry);
  ctx.loadAllAvailableDialects();
  mlir::OwningOpRef<mlir::ModuleOp> module =
      mlir::parseSourceString<mlir::ModuleOp>(mlir_text, &ctx);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=test utility function
      module, error::kInvalidArgument)
      << "failed to parse test MLIR module";

  CompiledTestModule out;
  TT_ASSIGN_OR_RETURN(out.stablehlo_bytecode,
                      SerializePortableArtifact(module.get()));
  CompilationSpec spec = GetCompilationSpec(CompilationMode::kFastRuntime);
  if (!custom_device_assignment.empty()) {
    TT_RETURN_IF_ERROR(SetDeviceAssignmentOnCompileOptions(
        custom_device_assignment, *spec.xla_compile_options));
  }
  TT_ASSIGN_OR_RETURN(
      SharedLoadedExecutableWithMetadata exe,
      CompileMlirExecutable(out.stablehlo_bytecode,
                            std::move(spec.xla_compile_options)));
  TT_ASSIGN_OR_RETURN(out.pjrt_bytes,
                      exe->GetExecutable()->SerializeExecutable());
  TT_ASSIGN_OR_RETURN(out.unique_identifier, exe->unique_identifier());
  if (exe->subslice_origin().has_value()) {
    const auto& o = *exe->subslice_origin();
    out.subslice_origin = std::array<int32_t, 3>{o[0], o[1], o[2]};
  }
  if (exe->subslice_bounds().has_value()) {
    const auto& b = *exe->subslice_bounds();
    out.subslice_bounds = std::array<int32_t, 3>{b[0], b[1], b[2]};
  }
  TT_ASSIGN_OR_RETURN(const xla::CompileOptions compiled_opts,
                      exe->GetExecutable()->GetCompileOptions());
  if (compiled_opts.executable_build_options.has_device_assignment()) {
    out.compiled_device_assignment = FlattenDeviceAssignment(
        compiled_opts.executable_build_options.device_assignment());
  }
  return out;
}

absl::StatusOr<std::string> CreateUniqueTempDir(std::string_view base_dir,
                                                std::string_view prefix,
                                                std::string_view suffix) {
  static std::atomic<int> counter{0};
  const int id = counter.fetch_add(1, std::memory_order_relaxed) + 1;
  const std::string dir =
      tsl::io::JoinPath(base_dir, absl::StrCat(prefix, "_", id, "_", suffix));
  TT_RETURN_IF_ERROR(tsl::Env::Default()->RecursivelyCreateDir(dir));
  return dir;
}

std::vector<int> PickDistinctUnusedPortsOrDie(int count) {
  ABSL_CHECK_GE(count, 0);  // CRASH_OK=test helper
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

void StoreBarrier(c10d::Store& store, int rank, int world_size,
                  std::string_view phase) {
  const std::string key_prefix = absl::StrCat("aot_test_barrier:", phase, ":");
  store.set(absl::StrCat(key_prefix, rank), std::vector<uint8_t>{'1'});
  std::vector<std::string> keys;
  keys.reserve(world_size);
  for (int r = 0; r < world_size; ++r) {
    keys.push_back(absl::StrCat(key_prefix, r));
  }
  store.wait(keys);
}

absl::StatusOr<std::unique_ptr<tsl::SubProcess>> StartWorkerSubProcess(
    std::string_view program, absl::Span<const EnvVarOverride> env_overrides) {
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

namespace {

void KillAndReapRemainingProcesses(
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

absl::Status PollWorkerProcessesOnce(
    absl::Span<const std::unique_ptr<tsl::SubProcess>> workers,
    std::vector<bool>& done, size_t& remaining) {
  for (size_t i = 0; i < workers.size(); ++i) {
    if (done[i]) {
      continue;
    }
    if (workers[i] == nullptr || workers[i]->CheckRunning()) {
      continue;
    }
    done[i] = true;
    --remaining;
    if (!workers[i]->exit_normal() || workers[i]->exit_code() != 0) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=test utility function
                 error::kInternal)
             << "worker rank " << i << " failed with exit_status "
             << workers[i]->exit_status() << " (exit_code "
             << workers[i]->exit_code() << ")";
    }
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status ReapWorkerProcesses(
    absl::Span<const std::unique_ptr<tsl::SubProcess>> workers,
    absl::Duration timeout) {
  std::vector<bool> done(workers.size(), false);
  size_t remaining = workers.size();
  const absl::Time deadline = absl::Now() + timeout;

  while (remaining > 0) {
    const absl::Status poll_status =
        PollWorkerProcessesOnce(workers, done, remaining);
    if (!poll_status.ok()) {
      KillAndReapRemainingProcesses(workers, done);
      return poll_status;
    }
    if (remaining == 0) {
      break;
    }
    if (absl::Now() >= deadline) {
      KillAndReapRemainingProcesses(workers, done);
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=test utility function
                 error::kDeadlineExceeded)
             << "timed out waiting for " << remaining << " worker process(es)";
    }
    absl::SleepFor(absl::Milliseconds(50));
  }
  return absl::OkStatus();
}

}  // namespace torch_tpu::aot
