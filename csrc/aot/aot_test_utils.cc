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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "csrc/aot/compatibility.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/error_utils.h"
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
#include "tsl/platform/path.h"
#include "xla/tsl/platform/env.h"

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
  std::string archive;
  std::string central_dir;
  for (const ZipEntry& entry : entries) {
    const uint32_t local_offset = static_cast<uint32_t>(archive.size());
    const uint32_t crc = Crc32(entry.content);
    const uint32_t size = static_cast<uint32_t>(entry.content.size());
    const uint16_t name_len = static_cast<uint16_t>(entry.name.size());

    // Local file header.
    AppendUint32(&archive, 0x04034B50u);
    AppendUint16(&archive, 20);  // version needed
    AppendUint16(&archive, 0);   // flags
    AppendUint16(&archive, 0);   // compression method 0 (STORE)
    AppendUint16(&archive, 0);   // mod time
    AppendUint16(&archive, 0);   // mod date
    AppendUint32(&archive, crc);
    AppendUint32(&archive, size);
    AppendUint32(&archive, size);
    AppendUint16(&archive, name_len);
    AppendUint16(&archive, 0);  // extra len
    archive.append(entry.name);
    archive.append(entry.content);

    // Central directory header.
    AppendUint32(&central_dir, 0x02014B50u);
    AppendUint16(&central_dir, 20);  // version made by
    AppendUint16(&central_dir, 20);  // version needed
    AppendUint16(&central_dir, 0);   // flags
    AppendUint16(&central_dir, 0);   // compression method 0 (STORE)
    AppendUint16(&central_dir, 0);   // mod time
    AppendUint16(&central_dir, 0);   // mod date
    AppendUint32(&central_dir, crc);
    AppendUint32(&central_dir, size);
    AppendUint32(&central_dir, size);
    AppendUint16(&central_dir, name_len);
    AppendUint16(&central_dir, 0);  // extra len
    AppendUint16(&central_dir, 0);  // comment len
    AppendUint16(&central_dir, 0);  // disk number
    AppendUint16(&central_dir, 0);  // internal attrs
    AppendUint32(&central_dir, 0);  // external attrs
    AppendUint32(&central_dir, local_offset);
    central_dir.append(entry.name);
  }

  const uint32_t cd_offset = static_cast<uint32_t>(archive.size());
  const uint32_t cd_size = static_cast<uint32_t>(central_dir.size());
  archive.append(central_dir);

  // End of central directory record.
  AppendUint32(&archive, 0x06054B50u);
  AppendUint16(&archive, 0);  // disk num
  AppendUint16(&archive, 0);  // cd start disk
  AppendUint16(&archive, static_cast<uint16_t>(entries.size()));
  AppendUint16(&archive, static_cast<uint16_t>(entries.size()));
  AppendUint32(&archive, cd_size);
  AppendUint32(&archive, cd_offset);
  AppendUint16(&archive, 0);  // comment len

  return WriteFile(zip_path, archive);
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
    std::string_view mlir_text) {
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
  TT_ASSIGN_OR_RETURN(
      SharedLoadedExecutableWithMetadata exe,
      CompileMlirExecutable(out.stablehlo_bytecode,
                            std::move(spec.xla_compile_options)));
  TT_ASSIGN_OR_RETURN(out.pjrt_bytes,
                      exe->GetExecutable()->SerializeExecutable());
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

}  // namespace torch_tpu::aot
