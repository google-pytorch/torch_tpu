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

#ifndef TORCH_TPU_CSRC_COMMON_COMPILE_REQUEST_H_
#define TORCH_TPU_CSRC_COMMON_COMPILE_REQUEST_H_

#include <cstdint>
#include <string>
#include <string_view>

#include "absl/status/statusor.h"
#include "mlir/IR/BuiltinOps.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/proto/compile_options.pb.h"

namespace torch_tpu {

// Schema version folded into CompileRequest::key() to invalidate keys on
// canonicalization or encoding changes.
inline constexpr int32_t kCompileRequestSchemaVersion = 1;

// Serializes `module` to portable StableHLO bytecode after cloning, clearing
// the top-level module sym_name, and stripping all MLIR debug locations while
// preserving bounded dynamic `TypeExtensionsAttr` and layout/sharding
// attributes. (Opaque Mosaic custom-call `backend_config` payloads are left
// unchanged.)
absl::StatusOr<std::string> SerializeLocationStrippedStablehlo(
    mlir::ModuleOp module);

// Returns a canonical identity string for `topology` with build-time
// `platform_version` cleared so client and remote compile server agree.
absl::StatusOr<std::string> GetCanonicalTopologyIdentity(
    const xla::PjRtTopologyDescription& topology);

// Returns a canonical identity string for `client`'s topology (or platform and
// device-count fallback when topology serialization is unimplemented).
absl::StatusOr<std::string> GetCanonicalTopologyIdentity(
    const xla::PjRtClient& client);

// Returns the compiler identity stamp for `client`, combining the PJRT plugin
// `pjrt_build_stamp` attribute with `RuntimeAbiVersion` when present and
// falling back to GetPjRtVersion otherwise.
absl::StatusOr<std::string> GetCompilerIdentityStamp(
    const xla::PjRtClient& client);

// Canonical, self-contained compilation request used as the single source of
// truth for out-of-process compilation and persistent cache keying.
struct CompileRequest {
  int32_t schema_version = kCompileRequestSchemaVersion;
  std::string stablehlo_bytecode;
  xla::CompileOptionsProto compile_options;
  std::string canonical_xla_flags;
  std::string canonical_libtpu_init_args;
  std::string topology_identity;
  std::string compiler_stamp;

  // Builds a canonical CompileRequest from explicit inputs, applying
  // >2000-argument TPU tupling and clearing diagnostic dump fields in
  // `compile_options` before freezing `CompileOptionsProto`.
  static absl::StatusOr<CompileRequest> Create(
      mlir::ModuleOp module, xla::CompileOptions options, bool is_tpu,
      std::string_view xla_flags, std::string_view libtpu_init_args,
      std::string topology_identity, std::string compiler_stamp);

  // Builds a canonical CompileRequest using `client` for platform/topology and
  // compiler identity and process environment variables for flags.
  // Callers must pass `options` captured after layout/placement updates
  // (e.g. MaybeUpdateSpecWithLayout). For subslice compilation, use the
  // explicit topology overload below.
  static absl::StatusOr<CompileRequest> Create(const xla::PjRtClient& client,
                                               mlir::ModuleOp module,
                                               xla::CompileOptions options);

  // Builds a canonical CompileRequest for an explicit target `topology` (e.g. a
  // subslice topology) using `client` for platform and compiler identity.
  static absl::StatusOr<CompileRequest> Create(
      const xla::PjRtClient& client,
      const xla::PjRtTopologyDescription& topology, mlir::ModuleOp module,
      xla::CompileOptions options);

  // Computes the deterministic 128-bit lowercase hex (32-char) key over all
  // canonical fields.
  [[nodiscard]] std::string key() const;
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_COMPILE_REQUEST_H_
