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

#include "csrc/common/compile_request.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache_utils.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "llvm/Support/Casting.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/platform/protobuf.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/proto/compile_options.pb.h"
#include "xla/pjrt/proto/pjrt_abi_version.pb.h"
#include "xla/pjrt/proto/topology_description.pb.h"
#include "xla/tsl/lib/strings/proto_serialization.h"
#include "xla/xla.pb.h"

namespace torch_tpu {
namespace {

constexpr std::string_view kPjRtBuildStampAttribute = "pjrt_build_stamp";

void ClearDiagnosticOptions(xla::CompileOptionsProto& proto) {
  std::vector<std::string> diagnostic_override_keys;
  for (const auto& [key, unused_value] : proto.env_option_overrides()) {
    if (IsDiagnosticCompileFlag(key)) {
      diagnostic_override_keys.push_back(key);
    }
  }
  for (const std::string& key : diagnostic_override_keys) {
    proto.mutable_env_option_overrides()->erase(key);
  }

  if (!proto.has_executable_build_options() ||
      !proto.executable_build_options().has_debug_options()) {
    return;
  }
  xla::DebugOptions* const debug_options =
      proto.mutable_executable_build_options()->mutable_debug_options();
  const tsl::protobuf::Descriptor* const desc = debug_options->GetDescriptor();
  const tsl::protobuf::Reflection* const refl = debug_options->GetReflection();
  for (int i = 0; i < desc->field_count(); ++i) {
    const tsl::protobuf::FieldDescriptor* const field = desc->field(i);
    if (IsDiagnosticCompileFlag(field->name())) {
      refl->ClearField(debug_options, field);
    }
  }
  if (debug_options->ByteSizeLong() == 0) {
    proto.mutable_executable_build_options()->clear_debug_options();
  }
}

void AppendTaggedField(std::string& buffer, const char tag,
                       const std::string_view value) {
  buffer.push_back(tag);
  absl::StrAppend(&buffer, ":", value.size(), ":", value, "\n");
}

}  // namespace

absl::StatusOr<std::string> SerializeLocationStrippedStablehlo(
    mlir::ModuleOp module) {
  mlir::OwningOpRef<mlir::ModuleOp> cloned(
      llvm::cast<mlir::ModuleOp>(module->clone()));
  // Module sym_names embed Python source file/line metadata from
  // Traversal::BuildMlirModule and torch.compile.
  cloned->removeSymNameAttr();
  const mlir::Location unknown_loc =
      mlir::UnknownLoc::get(cloned->getContext());
  cloned->walk([&unknown_loc](mlir::Operation* const op) {
    op->setLoc(unknown_loc);
    for (mlir::Region& region : op->getRegions()) {
      for (mlir::Block& block : region.getBlocks()) {
        for (mlir::BlockArgument arg : block.getArguments()) {
          arg.setLoc(unknown_loc);
        }
      }
    }
  });
  return SerializePortableArtifactInPlace(*cloned);
}

absl::StatusOr<std::string> GetCanonicalTopologyIdentity(
    const xla::PjRtTopologyDescription& topology) {
  const absl::StatusOr<xla::PjRtTopologyDescriptionProto> proto =
      topology.ToProto();
  if (proto.ok()) {
    xla::PjRtTopologyDescriptionProto canonical_proto = *proto;
    // platform_version embeds libtpu build time and differs between client and
    // remote compile server; compiler identity lives in compiler_stamp.
    canonical_proto.clear_platform_version();
    std::string serialized;
    if (!tsl::SerializeToStringDeterministic(canonical_proto, &serialized)) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=in-memory deterministic
                        // serialization of valid proto cannot fail.
                 error::kInternal)
             << "failed to deterministically serialize "
                "PjRtTopologyDescriptionProto";
    }
    return absl::StrCat("proto:", serialized);
  }
  if (!absl::IsUnimplemented(proto.status())) {
    TT_RETURN_IF_ERROR(proto.status());
  }
  return absl::StrCat("platform=", topology.platform_name(),
                      ";devices=", topology.DeviceDescriptions().size());
}

absl::StatusOr<std::string> GetCanonicalTopologyIdentity(
    const xla::PjRtClient& client) {
  const absl::StatusOr<const xla::PjRtTopologyDescription*> topology =
      client.GetTopologyDescription();
  if (topology.ok() && *topology != nullptr) {
    return GetCanonicalTopologyIdentity(**topology);
  }
  if (!topology.ok() && !absl::IsUnimplemented(topology.status())) {
    TT_RETURN_IF_ERROR(topology.status());
  }
  return absl::StrCat("platform=", client.platform_name(),
                      ";devices=", client.device_count(),
                      ";addressable=", client.addressable_device_count());
}

absl::StatusOr<std::string> GetCompilerIdentityStamp(
    const xla::PjRtClient& client) {
  if (const auto attrib_opt = client.plugin_attributes();
      attrib_opt.has_value()) {
    if (const auto it = attrib_opt->attributes.find(kPjRtBuildStampAttribute);
        it != attrib_opt->attributes.end()) {
      if (const auto* const stamp = std::get_if<std::string>(&it->second);
          stamp != nullptr && !stamp->empty()) {
        std::string abi_suffix;
        const absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>>
            abi_version = client.RuntimeAbiVersion();
        if (abi_version.ok()) {
          TT_ASSIGN_OR_RETURN(const xla::PjRtRuntimeAbiVersionProto abi_proto,
                              (*abi_version)->ToProto());
          abi_suffix = absl::StrCat(
              ";runtime_abi=", absl::Hex(FingerprintCat(abi_proto.platform(),
                                                        abi_proto.version()),
                                         absl::kZeroPad16));
        } else if (!absl::IsUnimplemented(abi_version.status())) {
          TT_RETURN_IF_ERROR(abi_version.status());
        }
        return absl::StrCat("pjrt_build_stamp:", *stamp, abi_suffix);
      }
    }
  }
  return GetPjRtVersion(client);
}

absl::StatusOr<CompileRequest> CompileRequest::Create(
    mlir::ModuleOp module, xla::CompileOptions options, const bool is_tpu,
    const std::string_view xla_flags, const std::string_view libtpu_init_args,
    std::string topology_identity, std::string compiler_stamp) {
  MaybeTupleCompileOptions(module, options, is_tpu);
  TT_ASSIGN_OR_RETURN(std::string bytecode,
                      SerializeLocationStrippedStablehlo(module));
  TT_ASSIGN_OR_RETURN(xla::CompileOptionsProto options_proto,
                      options.ToProto());
  ClearDiagnosticOptions(options_proto);

  CompileRequest request;
  request.schema_version = kCompileRequestSchemaVersion;
  request.stablehlo_bytecode = std::move(bytecode);
  request.compile_options = std::move(options_proto);
  request.canonical_xla_flags = NormalizeCompileFlags(xla_flags);
  request.canonical_libtpu_init_args = NormalizeCompileFlags(libtpu_init_args);
  request.topology_identity = std::move(topology_identity);
  request.compiler_stamp = std::move(compiler_stamp);
  return request;
}

absl::StatusOr<CompileRequest> CompileRequest::Create(
    const xla::PjRtClient& client, mlir::ModuleOp module,
    xla::CompileOptions options) {
  TT_ASSIGN_OR_RETURN(std::string topology_identity,
                      GetCanonicalTopologyIdentity(client));
  TT_ASSIGN_OR_RETURN(std::string compiler_stamp,
                      GetCompilerIdentityStamp(client));
  return Create(module, std::move(options),
                client.platform_id() == xla::TpuId(),
                ExpandAndGetXlaFlagsEnvVarOnce().value_or(""),
                ExpandAndGetLibtpuInitArgsEnvVarOnce().value_or(""),
                std::move(topology_identity), std::move(compiler_stamp));
}

absl::StatusOr<CompileRequest> CompileRequest::Create(
    const xla::PjRtClient& client, const xla::PjRtTopologyDescription& topology,
    mlir::ModuleOp module, xla::CompileOptions options) {
  TT_ASSIGN_OR_RETURN(std::string topology_identity,
                      GetCanonicalTopologyIdentity(topology));
  TT_ASSIGN_OR_RETURN(std::string compiler_stamp,
                      GetCompilerIdentityStamp(client));
  return Create(module, std::move(options),
                client.platform_id() == xla::TpuId(),
                ExpandAndGetXlaFlagsEnvVarOnce().value_or(""),
                ExpandAndGetLibtpuInitArgsEnvVarOnce().value_or(""),
                std::move(topology_identity), std::move(compiler_stamp));
}

std::string CompileRequest::key() const {
  std::string serialized_options;
  ABSL_CHECK(  // CRASH_OK=in-memory deterministic serialization of valid proto
               // cannot fail.
      tsl::SerializeToStringDeterministic(compile_options, &serialized_options))
      << "Failed to deterministically serialize CompileOptionsProto. This is a "
         "TorchTPU bug.";

  std::string encoded;
  encoded.reserve(stablehlo_bytecode.size() + serialized_options.size() +
                  canonical_xla_flags.size() +
                  canonical_libtpu_init_args.size() + topology_identity.size() +
                  compiler_stamp.size() + 80);
  AppendTaggedField(encoded, 'V', absl::StrCat(schema_version));
  AppendTaggedField(encoded, 'M', stablehlo_bytecode);
  AppendTaggedField(encoded, 'O', serialized_options);
  AppendTaggedField(encoded, 'X', canonical_xla_flags);
  AppendTaggedField(encoded, 'L', canonical_libtpu_init_args);
  AppendTaggedField(encoded, 'T', topology_identity);
  AppendTaggedField(encoded, 'C', compiler_stamp);

  const tsl::Fprint128 fp = tsl::Fingerprint128(encoded);
  return absl::StrCat(absl::Hex(fp.high64, absl::kZeroPad16),
                      absl::Hex(fp.low64, absl::kZeroPad16));
}

}  // namespace torch_tpu
