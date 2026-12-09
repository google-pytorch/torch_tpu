/*
 * Copyright 2025 Google LLC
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

#include "csrc/common/compilation.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/container/btree_map.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_split.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/context_states.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/excess_precision.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/mlir/pipeline.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/pjrt/pjrt_state.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/client/executable_build_options.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/hlo/translate/register.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/pjrt/pjrt_layout.h"
#include "xla/service/computation_layout.h"
#include "xla/service/device_assignment.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla.pb.h"

namespace torch_tpu {
namespace internal {

// Fingerprint specialization for `xla::ExecutionOptions::EffortLevel`.
template <>
struct Fingerprint64Impl<xla::ExecutionOptions::EffortLevel,
                         /*kIsSmallIntegral=*/false> {
  [[nodiscard]] static FingerprintType Compute(
      const xla::ExecutionOptions::EffortLevel effort_level) {
    // The proto enum string names for EffortLevel are unique and stable as
    // they are used for parameter cache keys.
    return Fingerprint(xla::ExecutionOptions::EffortLevel_Name(effort_level));
  }
};

}  // namespace internal

namespace {

// The number of arguments above which `CompileAndLoadMlirModule` passes a TPU
// program's arguments as a single tuple, like JAX.
constexpr int kTupleArgumentsThreshold = 2000;

// Names of special XLA compiler options.
constexpr std::string_view kOptimizationLevelOption = "xla_optimization_level";
constexpr std::string_view kMemoryFittingLevelOption =
    "xla_memory_fitting_level";

// Combines flattened HLO entry-computation shapes with PJRT per-leaf layouts.
// Clears the layout on any leaf whose PJRT layout is null; returns `nullopt` on
// count mismatch.
std::optional<std::vector<xla::Shape>> MakeDeviceShapesWithLayouts(
    const absl::Span<const xla::Shape* absl_nonnull const> flat_hlo_shapes,
    const absl::Span<const std::shared_ptr<const xla::PjRtLayout>> layouts) {
  if (flat_hlo_shapes.size() != layouts.size()) {
    return std::nullopt;
  }
  std::vector<xla::Shape> shapes;
  shapes.reserve(flat_hlo_shapes.size());
  for (size_t i = 0; i < flat_hlo_shapes.size(); ++i) {
    xla::Shape shape = *flat_hlo_shapes[i];
    if (shape.IsArray() && layouts[i] != nullptr) {
      *shape.mutable_layout() = layouts[i]->xla_layout();
    } else {
      xla::LayoutUtil::ClearLayout(&shape);
    }
    shapes.push_back(std::move(shape));
  }
  return shapes;
}

struct CompiledDeviceShapes {
  std::vector<xla::Shape> parameters;
  std::optional<std::vector<xla::Shape>> outputs;
};

// Extracts the on-device parameter and output shapes of `executable` from its
// HLO entry computation and PJRT layouts.
//
// Both parameter and output shapes come from HLO rather than
// `GetOutputShapes()`, because `PjRtCApiExecutable::GetOutputShapes()` rebuilds
// shapes from dimension bounds and loses bounded-dynamic dimension flags.
CompiledDeviceShapes GetCompiledDeviceShapes(
    const xla::PjRtLoadedExecutable& executable) {
  const absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>> modules =
      executable.GetHloModules();
  if (!modules.ok() || modules->size() != 1) {
    return {};
  }
  const xla::ComputationLayout& entry =
      (*modules)[0]->entry_computation_layout();

  // Make one shape per leaf buffer to match PJRT's flat per-buffer layouts.
  // For example, a program compiled with `parameter_is_tupled_arguments` has a
  // single tuple parameter `(a, b, c)`, while PJRT takes 3 separate buffers and
  // reports 3 layouts (see xla::FlattenedParameterLayouts).
  std::vector<const xla::Shape*> flat_parameter_shapes;
  for (int i = 0; i < entry.parameter_count(); ++i) {
    xla::ShapeUtil::FlattenTupleShape(entry.parameter_shape(i),
                                      flat_parameter_shapes);
  }
  std::vector<const xla::Shape*> flat_output_shapes;
  xla::ShapeUtil::FlattenTupleShape(entry.result_shape(), flat_output_shapes);

  CompiledDeviceShapes result;
  if (const absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
          parameter_layouts = executable.GetParameterLayouts();
      parameter_layouts.ok()) {
    if (std::optional<std::vector<xla::Shape>> parameters =
            MakeDeviceShapesWithLayouts(flat_parameter_shapes,
                                        *parameter_layouts);
        parameters.has_value()) {
      result.parameters = std::move(*parameters);
    }
  }
  if (const absl::StatusOr<std::vector<std::shared_ptr<const xla::PjRtLayout>>>
          output_layouts = executable.GetOutputLayouts();
      output_layouts.ok()) {
    result.outputs =
        MakeDeviceShapesWithLayouts(flat_output_shapes, *output_layouts);
  }
  return result;
}

// Ranks that run an executable together have the same identifier if, and only
// if, they compiled the same program for the same devices in the same order.
// The identifier is valid only between these ranks, in one run.
// Executables of different process groups can have the same identifier.
absl::StatusOr<std::string> ComputeUniqueIdentifier(
    const xla::PjRtExecutable& executable) {
  TT_ASSIGN_OR_RETURN(const std::string fingerprint,
                      executable.FingerprintExecutable());
  TT_ASSIGN_OR_RETURN(const xla::CompileOptions compile_options,
                      executable.GetCompileOptions());
  const xla::ExecutableBuildOptions& build_options =
      compile_options.executable_build_options;
  // Fingerprinted: a device assignment can have thousands of devices.
  const std::string device_assignment =
      build_options.has_device_assignment()
          ? absl::StrCat(absl::Hex(
                Fingerprint(build_options.device_assignment().ToString()),
                absl::kZeroPad16))
          : "none";
  return absl::StrCat(absl::BytesToHexString(fingerprint),
                      ";device_assignment=", device_assignment);
}

std::string NormalizeFlagName(std::string_view raw_name) {
  while (!raw_name.empty() && raw_name.front() == '-') {
    raw_name.remove_prefix(1);
  }
  std::string normalized(raw_name);
  for (char& c : normalized) {
    if (c == '-') {
      c = '_';
    }
  }
  return normalized;
}

bool IsDiagnosticFlagNameExact(const std::string_view name) {
  return absl::StartsWith(name, "xla_dump_") ||
         absl::StartsWith(name, "xla_tpu_dump_") ||
         absl::StartsWith(name, "xla_jf_dump_") ||
         absl::StartsWith(name, "xla_gpu_dump_") ||
         name == "xla_enable_dumping" || name == "xla_detailed_logging" ||
         name == "xla_jf_llvm_use_bitcode_dump" ||
         name == "bf16_coalescing_dump_killed_candidate_pairs" || name == "v" ||
         name == "vmodule" || name == "minloglevel" ||
         name == "alsologtostderr" || name == "stderrthreshold" ||
         name == "logtostderr" || name == "log_dir" || name == "log_prefix";
}

bool IsAccumulatingXlaFlag(const std::string_view name) {
  return name == "xla_disable_hlo_passes" ||
         name == "xla_enable_hlo_passes_only" ||
         name == "xla_backend_extra_options" ||
         name == "xla_gpu_hlo_custom_call_allowlist" ||
         name == "xla_gpu_ptx_file" || name == "xla_gpu_llvm_ir_file" ||
         name == "xla_enable_nccl_symmetric_buffers_for_collectives" ||
         name == "xla_gpu_analytical_latency_estimator_options";
}

bool LooksLikeNegativeNumber(const std::string_view token) {
  return token.size() >= 2 && token[0] == '-' &&
         (absl::ascii_isdigit(static_cast<unsigned char>(token[1])) ||
          token[1] == '.');
}

std::string EscapeFlagValueIfNeeded(const std::string_view value) {
  bool needs_escaping = false;
  for (const char c : value) {
    if (absl::ascii_isspace(static_cast<unsigned char>(c)) || c == '"' ||
        c == '\'' || c == '\\') {
      needs_escaping = true;
      break;
    }
  }
  if (!needs_escaping) {
    return std::string(value);
  }
  return absl::StrCat("\"", absl::CEscape(value), "\"");
}

std::vector<std::string> TokenizeCompileFlags(const std::string_view input) {
  std::vector<std::string> tokens;
  std::string current;
  bool in_token = false;
  char quote = '\0';
  for (size_t i = 0; i < input.size(); ++i) {
    const char c = input[i];
    if (quote != '\0') {
      if (c == '\\' && quote == '"' && i + 1 < input.size()) {
        current.push_back(input[++i]);
      } else if (c == quote) {
        quote = '\0';
      } else {
        current.push_back(c);
      }
      continue;
    }
    if (absl::ascii_isspace(static_cast<unsigned char>(c))) {
      if (in_token) {
        tokens.push_back(std::move(current));
        current.clear();
        in_token = false;
      }
      continue;
    }
    if (c == '\'' || c == '"') {
      quote = c;
      in_token = true;
      continue;
    }
    if (c == '\\' && i + 1 < input.size()) {
      current.push_back(input[++i]);
      in_token = true;
      continue;
    }
    current.push_back(c);
    in_token = true;
  }
  if (in_token) {
    tokens.push_back(std::move(current));
  }
  return tokens;
}

std::string NormalizeBoolTokenIfApplicable(const std::string_view raw_value) {
  const std::string lower = absl::AsciiStrToLower(raw_value);
  if (lower == "true") {
    return "true";
  }
  if (lower == "false") {
    return "false";
  }
  return std::string(raw_value);
}

}  // namespace

absl_nonnull std::unique_ptr<mlir::MLIRContext> MakeMlirContext() {
  auto context = std::make_unique<mlir::MLIRContext>();
  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  context->appendDialectRegistry(registry);
  context->loadAllAvailableDialects();
  return context;
}

ContextedModule::ContextedModule(std::unique_ptr<mlir::MLIRContext> context,
                                 mlir::OwningOpRef<mlir::ModuleOp> module)
    : context_(std::move(context)), module_(std::move(module)) {}

absl::StatusOr<ContextedModule> ContextedModule::Make(
    const MlirComputationBuilder& computation_builder) {
  auto context = MakeMlirContext();
  TT_ASSIGN_OR_RETURN(auto module, computation_builder(*context));
  TT_RETURN_IF_ERROR(RunTorchTpuOptimizationPasses(*module, context.get()));
  return ContextedModule(std::move(context), std::move(module));
}

absl::StatusOr<SharedLoadedExecutableWithMetadata>
LoadedExecutableWithMetadata::MakeShared(
    absl_nonnull std::unique_ptr<xla::PjRtLoadedExecutable> executable,
    Indices argument_indices,
    std::optional<UnboundedDynamicExecutionMetadata> dynamic_execution_metadata,
    std::optional<xla::PjRtDeviceDimensions> subslice_origin) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=executable is absl_nonnull and never
                 // null on OK XLA status.
      executable, error::kInternal)
      << "cannot create SharedLoadedExecutableWithMetadata from null "
         "executable.";

  CompiledDeviceShapes device_shapes = GetCompiledDeviceShapes(*executable);
  OutputShapesKind output_shapes_kind = OutputShapesKind::kOnDevice;
  std::vector<xla::Shape> output_shapes;
  if (device_shapes.outputs.has_value()) {
    output_shapes = std::move(*device_shapes.outputs);
  } else {
    output_shapes_kind = OutputShapesKind::kLogicalOnly;
    TT_ASSIGN_OR_RETURN(const std::vector<xla::Shape> output_shapes_vec,
                        executable->GetOutputShapes());
    std::vector<const xla::Shape*> output_shapes_flat_vec;
    for (const xla::Shape& output_shape : output_shapes_vec) {
      xla::ShapeUtil::FlattenTupleShape(output_shape, output_shapes_flat_vec);
    }
    output_shapes.reserve(output_shapes_flat_vec.size());
    for (const xla::Shape* const xla_shape : output_shapes_flat_vec) {
      output_shapes.push_back(*xla_shape);
    }
  }

  absl::StatusOr<std::string> unique_identifier =
      ComputeUniqueIdentifier(*executable->GetExecutable());
  return std::shared_ptr<const LoadedExecutableWithMetadata>(
      new LoadedExecutableWithMetadata(
          std::move(executable), std::move(device_shapes.parameters),
          std::make_shared<const std::vector<xla::Shape>>(
              std::move(output_shapes)),
          output_shapes_kind, std::move(unique_identifier),
          std::move(argument_indices), std::move(dynamic_execution_metadata),
          std::move(subslice_origin)));
}

absl::StatusOr<SharedLoadedExecutableWithMetadata> Compile(
    xla::PjRtClient& client, LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options) {
  // Compute the subslice origin before `compile_options` is consumed.
  TT_ASSIGN_OR_RETURN(std::optional<xla::PjRtDeviceDimensions> subslice_origin,
                      GetSubsliceOrigin(client, *compile_options));
  TT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      std::move(executable_builder)(client, std::move(compile_options)));
  return LoadedExecutableWithMetadata::MakeShared(
      std::move(executable), /*argument_indices=*/{},
      /*unbounded_dynamic_execution_metadata=*/std::nullopt,
      std::move(subslice_origin));
}

absl::StatusOr<LoadedExecutableBuilder>
MlirComputationBuilderToExecutableBuilder(
    const MlirComputationBuilder& computation_builder) {
  TT_ASSIGN_OR_RETURN(ContextedModule contexted_module,
                      ContextedModule::Make(computation_builder));
  return [contexted_module = std::move(contexted_module)](
             xla::PjRtClient& client, UniqueCompileOptions options) mutable {
    return CompileAndLoadMlirModule(
        client, std::move(contexted_module).ToMaybeOwningMlirModule(),
        std::move(*options));
  };
}

void MaybeTupleCompileOptions(mlir::ModuleOp module,
                              xla::CompileOptions& options, const bool is_tpu) {
  // XLA:TPU limits the number of parameters of a program (about 16K on v7),
  // which a training step over thousands of parameters can exceed. Like JAX,
  // pass the arguments of a TPU program with many of them as a single tuple.
  // Other platforms have no such small limit.
  //
  // Don't tuple the arguments of every program, as tupling adds a roughly fixed
  // cost to each launch: instead of passing the argument addresses directly,
  // the TPU runtime builds a table of them in device memory, which the program
  // reads them through. This matters most for the many small programs of eager
  // mode.
  //
  // PJRT tuples the argument buffers at launch, and donated arguments still
  // alias the outputs. If the caller already tupled the arguments, keep its
  // options as they are.
  if (!options.parameter_is_tupled_arguments && is_tpu) {
    mlir::func::FuncOp main = module.lookupSymbol<mlir::func::FuncOp>("main");
    if (main && static_cast<int64_t>(main.getNumArguments()) >
                    kTupleArgumentsThreshold) {
      ABSL_VLOG(1) << "Passing the " << main.getNumArguments()
                   << " arguments of the program as a tuple";
      options.parameter_is_tupled_arguments = true;
      // `argument_layouts` must have one shape per program parameter, and the
      // program now has a single tuple parameter. So wrap the per-argument
      // shapes into one tuple shape, e.g. [A, B, C] becomes [(A, B, C)].
      if (options.argument_layouts.has_value()) {
        options.argument_layouts = std::vector<xla::Shape>{
            xla::ShapeUtil::MakeTupleShape(*options.argument_layouts)};
      }
    }
  }
}

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CompileAndLoadMlirModule(xla::PjRtClient& client,
                         xla::MaybeOwningMlirModule module,
                         xla::CompileOptions options) {
  MaybeTupleCompileOptions(module.mlir_module(), options,
                           client.platform_id() == xla::TpuId());
  return WrapXlaError(CompileAndLoadMaybeSubslice(client, std::move(module),
                                                  std::move(options)),
                      /* context= */ "failed to compile MLIR module");
}

// Updates `map` with the contents of `updates`. If a key appears in both `map`
// and `updates`, the value from `updates` is used.
template <typename Map>
static void UpdateMap(Map& map, Map updates) {
  for (auto& [key, value] : updates) {
    map[std::move(key)] = std::move(value);
  }
}

static absl::StatusOr<xla::ExecutionOptions::EffortLevel> ParseEffortLevel(
    std::string_view level) {
  if (level == "O0") {
    return xla::ExecutionOptions::EFFORT_O0;
  }
  if (level == "O1") {
    return xla::ExecutionOptions::EFFORT_O1;
  }
  if (level == "O2") {
    return xla::ExecutionOptions::EFFORT_O2;
  }
  if (level == "O3") {
    return xla::ExecutionOptions::EFFORT_O3;
  }
  return TT_ERROR(error::kInvalidArgument)
         << "unknown XLA compiler effort level: " << level;
}

// Returns the compile option overrides from the environment variable
// TORCH_TPU_INTERNAL_XLA_OPTIONS, in the format of "key1=value1 key2=value2
// ...".
//
// This function is memoized, so the environment variable is only read once.
static const CompilerOptionOverrides& GetCompilerOptionOverridesFromEnvVar() {
  static const absl::NoDestructor<CompilerOptionOverrides> overrides([] {
    CompilerOptionOverrides overrides;
    const auto& xla_flags = GetEnvOnce<kTorchTpuInternalXlaOptionsEnvVar>();
    if (xla_flags.has_value()) {
      for (std::string_view flag : absl::StrSplit(*xla_flags, ' ')) {
        if (flag.empty()) {
          continue;
        }
        std::pair<std::string, std::string>  // STD_PAIR_OK=dictated by absl.
            p = absl::StrSplit(flag, absl::MaxSplits('=', 1));
        overrides[p.first] = p.second;
      }
    }
    return overrides;
  }());
  return *overrides;
}

// Updates the `executable_build_options.debug_options` field of the given
// `options` with the settings derived from the XLA_FLAGS environment variable.
static void UpdateFromXlaFlags(xla::CompileOptions& options) {
  // Use the cached `ExecutableBuildOptions` to avoid parsing the XLA_FLAGS
  // environment variable multiple times when calling `mutable_debug_options`.
  // LINT.IfChange
  options.executable_build_options = GetDefaultExecutableBuildOptions();
  // LINT.ThenChange(:xla_flags_fingerprint)

  xla::DebugOptions* debug_options =
      options.executable_build_options.mutable_debug_options();
  // LINT.IfChange
  debug_options->set_xla_allow_excess_precision(GetAllowExcessPrecision());
  // LINT.ThenChange(:xla_flags_overrides_fingerprint)
}

static absl::Status SetDefaultDeviceAssignment(
    xla::ExecutableBuildOptions& options) {
  TT_ASSIGN_OR_RETURN(const int num_devices,
                      PjrtBackend::GetInstance().GetGlobalDeviceCount());
  // These options are sensible for 1 partition and 1 replica per device,
  // which aligns with typical single-host parallelism in native PyTorch.
  // Every device runs identical HLO and collectives are included explicitly.
  // We will revisit this as we explore multiple hosts, shardy, etc.

  // Use of multiple partitions aligns with JAX collective behavior and is
  // required by Pallas/Mosaic.
  // LINT.IfChange
  options.set_num_replicas(1);
  options.set_num_partitions(num_devices);
  xla::DeviceAssignment da(1, num_devices);
  if (num_devices == 1) {
    TT_ASSIGN_OR_RETURN(const int global_device_id,
                        PjrtBackend::GetInstance().GetGlobalDeviceId());
    da(0, 0) = global_device_id;
  } else {
    TT_ASSIGN_OR_RETURN(const xla::PjRtClient* const pjrt_client,
                        PjrtBackend::GetInstance().GetClient());
    for (int idx = 0; idx < num_devices; ++idx) {
      da(0, idx) = pjrt_client->devices()[idx]->global_device_id().value();
    }
  }
  options.set_device_assignment(da);

  // Enable SPMD partitioning in order to compile Pallas / Mosaic
  // kernels with RDMAs. Enable Shardy as it is needed for ragged_dot. Since
  // TorchTPU generates StableHLO without sharding annotations, the partitioning
  // will be a no-op.
  options.set_use_spmd_partitioning(true);
  options.set_use_shardy_partitioner(true);
  // LINT.ThenChange(:xla_executable_build_options_fingerprint)

  return absl::OkStatus();
}

// Returns fingerprint of `xla::ExecutableBuildOptions` fields that are used
// in `UpdateFromXlaFlags`, `SetDefaultDeviceAssignment` and
// `ApplyCompilerOptionOverrides`.
//
// LINT.IfChange(xla_executable_build_options_fingerprint)
[[nodiscard]] static FingerprintType Fingerprint(
    const xla::ExecutableBuildOptions& options) {
  return FingerprintCat(
      // Debug options overridden by APIs other than XLA_FLAGS.
      // LINT.IfChange(xla_flags_overrides_fingerprint)
      options.debug_options().xla_allow_excess_precision(),
      // LINT.ThenChange()
      // Device assignment related fields (including world-rank-to-device
      // mapping and Pallas mesh assignments).
      options.num_replicas(), options.num_partitions(),
      options.use_spmd_partitioning(), options.use_shardy_partitioner(),
      options.has_device_assignment()
          ? Fingerprint(options.device_assignment().ToString())
          : 0,
      // XLA execution effort levels.
      options.optimization_level(), options.memory_fitting_level());
}
// LINT.ThenChange()

// Sets `options.env_option_overrides` to TPU-specific options, sorted by key
// in ascending order.
//
// Returns whether the current device is a TPU.
static absl::StatusOr<bool> SetTpuOptions(xla::CompileOptions& options) {
  TT_ASSIGN_OR_RETURN(const xla::PjRtClient* const client,
                      PjrtBackend::GetInstance().GetClient());
  const bool is_tpu = client->platform_id() == xla::TpuId();
  if (is_tpu) {
    // WARNING: When assigning string values below, make sure to explicitly
    // pass std::string objects as opposed to using string literals, since the
    // C++ compiler used for the OSS version incorrectly casts const char* to
    // bool as opposed to building an std::string object.
    static const absl::NoDestructor<
        xla::CompileOptions::EnvironmentOptionOverrides>
        tpu_env_option_overrides({
            // Important: keep the keys sorted alphabetically - the override
            // merging logic relies on this.
            // go/keep-sorted start
            // XLA assigns each HBM tuple index table (such as async
            // copy-start/done state for VMEM prefetching) its own non-reusable
            // BufferAllocation. Aligning program HBM allocations to 1 KiB
            // instead of 16 KiB avoids 16x alignment fragmentation across
            // hundreds or thousands of async copies while remaining a multiple
            // of TPU HBM word sizes across generations.
            {"xla_jf_program_hbm_alignment_in_kib", int64_t{1}},
            // Avoid overheads associated with fingerprinting XLA inputs to
            // attempt looking up feedback-directed optimization profile data
            // that is unlikely to be available.
            {"xla_tpu_autofdo", false},
            // TorchTPU routes long-sequence SDPA to its own Kiln FlashAttention
            // kernel; disable XLA's HLO FlashAttention/online-softmax pattern
            // rewrite so StableHLO SDPA stays on XLA's native TPU fusion path.
            {"xla_tpu_enable_flash_attention", false},
            {"xla_tpu_vmem_scavenging_mode",
             std::string("SAFE_IFF_KERNEL_REQUIRED")},
            // go/keep-sorted end
        });
    options.env_option_overrides = *tpu_env_option_overrides;
  }
  return is_tpu;
}

// Returns compiler option overrides (a string-string map) for the given
// compilation mode with Python context overrides.
static CompilerOptionOverrides MakeCompilerOptionOverrides(
    const bool is_tpu, const CompilationMode mode,
    const CompilerOptionOverrides& context_overrides) {
  CompilerOptionOverrides overrides;
  if (is_tpu && mode == CompilationMode::kFastCompile) {
    // Use O1 for the eager mode and the default optimization level (O2) for
    // the torch.compile mode.
    overrides[std::string(kOptimizationLevelOption)] = "O1";
  }
  UpdateMap(overrides, GetCompilerOptionOverridesFromEnvVar());
  // When merging the overrides, the active Python context overrides takes the
  // highest precedence.
  UpdateMap(overrides, context_overrides);
  return overrides;
}

// Updates `compile_options.env_option_overrides` with the given overrides.
//
// If a key in `overrides` is already present in the former, the corresponding
// value in the former is updated. Otherwise, the (key, value) pair is appended
// to the former.
//
// The special keys "xla_optimization_level" and "xla_memory_fitting_level"
// are translated separately.
absl::Status ApplyCompilerOptionOverrides(
    // Pass `overrides` by value as we need to move the values from the map
    // and the caller passes a temporary object.
    CompilerOptionOverrides overrides, xla::CompileOptions& compile_options) {
  ABSL_VLOG(1) << "Setting XLA compiler option override: start";
  const int original_size = compile_options.env_option_overrides.size();
  int cur_override_idx = 0;
  static_assert(
      std::is_same_v<decltype(overrides), std::map<std::string, std::string>>,
      "The override merge logic relies on the elements in `overrides` being "
      "sorted by key in ascending order. If the type of `overrides` changes, "
      "we must revisit the logic.");
  for (auto& [key, value] : overrides) {
    // `key` is a const std::string&. `value` is a std::string&.
    ABSL_VLOG(1) << "Setting XLA compiler option override: "
                 << absl::CEscape(key) << " = " << absl::CEscape(value);
    TT_RET_CHECK(!key.empty(), error::kInvalidArgument)
        << "XLA compiler option name must not be empty";
    // LINT.IfChange
    if (key == kOptimizationLevelOption) {
      TT_ASSIGN_OR_RETURN(const auto level, ParseEffortLevel(value));
      compile_options.executable_build_options.set_optimization_level(level);
    } else if (key == kMemoryFittingLevelOption) {
      TT_ASSIGN_OR_RETURN(const auto level, ParseEffortLevel(value));
      compile_options.executable_build_options.set_memory_fitting_level(level);
      // LINT.ThenChange(:xla_executable_build_options_fingerprint)
    } else {
      // Apply a new override by replacing the entry with the same key, if
      // present, or by appending the new (key, value) pair at the end fo the
      // options.
      bool replaced = false;
      // Since the keys in `overrides` and
      // `compile_options.env_option_overrides` are both sorted alphabetically,
      // to search for `key` in the latter, we can just continue from where we
      // left off in the previous iteration.
      //
      // We search up to the original size, as there's no need to check the
      // newly appended elements.
      for (; cur_override_idx < original_size; ++cur_override_idx) {
        auto& [existing_key, existing_value] =
            compile_options.env_option_overrides[cur_override_idx];
        if (existing_key == key) {
          replaced = true;
          existing_value = std::move(value);
          ++cur_override_idx;
          break;
        }
      }
      if (!replaced) {
        // This invalidates iterators on compile_options.env_option_overrides.
        // This is why we use an index instead of an iterator.
        compile_options.env_option_overrides.push_back(
            // This move is safe despite the move in the for-loop above, as it's
            // done when when replaced is false.
            std::make_pair(key, std::move(value)));
      }
    }
  }
  ABSL_VLOG(1) << "Setting XLA compiler option override: end";
  return absl::OkStatus();
}

// Returns fingerprint of `xla::CompileOptions` to be used as part of
// compilation cache key.
//
// For efficiency, only fingerprint the fields that are set in
// `MakeCompilerOptions` instead of the entire complex struct.
// LINT.IfChange(compile_options_key)
[[nodiscard]] static FingerprintType Fingerprint(
    const xla::CompileOptions& options) {
  FingerprintType fp = FingerprintCat(
      // Fingerprint of XLA executable build options, mainly device-related
      // information.
      Fingerprint(options.executable_build_options),
      // Fingerprint of resolved eventual compiler option overrides, including
      // TorchTPU defaults, TorchTPU-internal and explicit user overrides.
      Fingerprint(options.env_option_overrides));

  if (options.argument_layouts.has_value()) {
    for (const auto& shape : *options.argument_layouts) {
      fp = FingerprintCat(fp,
                          Fingerprint(shape.ToString(/*print_layout=*/true)));
    }
  }
  // Only fingerprint non-default values to keep existing keys stable.
  if (options.parameter_is_tupled_arguments) {
    fp = FingerprintCat(fp, options.parameter_is_tupled_arguments);
  }
  return fp;
}

bool IsDiagnosticCompileFlag(const std::string_view flag_name) {
  const std::string normalized = NormalizeFlagName(flag_name);
  if (IsDiagnosticFlagNameExact(normalized)) {
    return true;
  }
  std::string_view stripped = normalized;
  if (absl::ConsumePrefix(&stripped, "no") && !stripped.empty()) {
    return IsDiagnosticFlagNameExact(stripped);
  }
  return false;
}

std::string NormalizeCompileFlags(const std::string_view flags_str) {
  const std::string_view trimmed = absl::StripAsciiWhitespace(flags_str);
  if (trimmed.empty()) {
    return "";
  }
  // XLA supports `XLA_FLAGS=/path/to/flags_file` when the first non-whitespace
  // character is not '-'. Preserve such values verbatim so they never collapse
  // to an empty string and collide with unset flags.
  if (trimmed.front() != '-') {
    return std::string(trimmed);
  }

  absl::btree_map<std::string, std::vector<std::string>> normalized_flags;
  std::vector<std::string> positional_tokens;
  const std::vector<std::string> tokens = TokenizeCompileFlags(trimmed);
  for (size_t i = 0; i < tokens.size(); ++i) {
    const std::string_view token = tokens[i];
    if (token.empty() || token == "-" || token == "--") {
      continue;
    }
    if (token.front() != '-') {
      positional_tokens.push_back(EscapeFlagValueIfNeeded(token));
      continue;
    }
    const size_t eq_pos = token.find('=');
    const bool has_eq = eq_pos != std::string_view::npos;
    const std::string_view raw_name = has_eq ? token.substr(0, eq_pos) : token;
    std::string name = NormalizeFlagName(raw_name);
    if (name.empty()) {
      continue;
    }
    std::string value;
    std::string_view unnegated = name;
    if (has_eq) {
      value = NormalizeBoolTokenIfApplicable(token.substr(eq_pos + 1));
    } else if (absl::ConsumePrefix(&unnegated, "no") && !unnegated.empty() &&
               (absl::StartsWith(unnegated, "xla_") ||
                IsDiagnosticFlagNameExact(unnegated))) {
      name = std::string(unnegated);
      value = "false";
    } else if (i + 1 < tokens.size() && !tokens[i + 1].empty() &&
               (tokens[i + 1].front() != '-' ||
                LooksLikeNegativeNumber(tokens[i + 1]))) {
      value = NormalizeBoolTokenIfApplicable(tokens[++i]);
    } else {
      value = "true";
    }
    if (IsDiagnosticCompileFlag(name)) {
      continue;
    }
    std::vector<std::string>& values = normalized_flags[name];
    if (IsAccumulatingXlaFlag(name)) {
      values.push_back(std::move(value));
    } else {
      values.clear();
      values.push_back(std::move(value));
    }
  }
  if (normalized_flags.empty() && positional_tokens.empty()) {
    return "";
  }
  std::vector<std::string> entries;
  entries.reserve(normalized_flags.size() + positional_tokens.size());
  for (const auto& [key, values] : normalized_flags) {
    for (const std::string& val : values) {
      entries.push_back(
          absl::StrCat("--", key, "=", EscapeFlagValueIfNeeded(val)));
    }
  }
  for (const std::string& pos : positional_tokens) {
    entries.push_back(pos);
  }
  return absl::StrJoin(entries, " ");
}

[[nodiscard]] CompileOptionsKey MakeCompileOptionsKey(
    const xla::CompileOptions& options) {
  return CompileOptionsKey(FingerprintCat(
      // Normalize XLA_FLAGS and LIBTPU_INIT_ARGS so flag ordering, duplicates,
      // and diagnostic dump/logging flags do not invalidate cache keys.
      // LINT.IfChange(xla_flags_fingerprint)
      Fingerprint(
          NormalizeCompileFlags(ExpandAndGetXlaFlagsEnvVarOnce().value_or(""))),
      // LINT.ThenChange()
      Fingerprint(NormalizeCompileFlags(
          ExpandAndGetLibtpuInitArgsEnvVarOnce().value_or(""))),
      Fingerprint(options)));
}
// LINT.ThenChange()

// On success, returns compilation specs for all compilation modes. Each
// compilation spec includes compiler options and its fingerprint for a given
// compilation mode.
//
// The compiler options (in the form of `xla::CompileOptions`) are constructed
// from the following sources, in order of precedence:
//  - explicitly-specified compiler options set via
//    PushCompilerOptionOverrides() (or via the custom_compiler_options context
//    manager in Python); with nested custom_compiler_options contexts, the
//    innermost context takes precedence,
//  - compiler options set via environment variable
//    TORCH_TPU_INTERNAL_XLA_OPTIONS, which is an internal API and shouldn't be
//    used by users directly,
//  - hard-coded default compiler options,
//  - the global device count,
//  - debug options set via environment variable XLA_FLAGS.
//
// Returns an error if any of the above sources cannot be resolved properly.
//
// The format of TORCH_TPU_INTERNAL_XLA_OPTIONS is a space-separated list of
// key=value pairs, e.g. "xla_optimization_level=O1
// xla_tpu_enable_deduplicated_calls=AUTO".
// Valid options for TORCH_TPU_INTERNAL_XLA_OPTIONS are documented on
// https://openxla.org/xla/flags_guidance
// LINT.IfChange
absl::StatusOr<CompilationSpecsByMode> MakeCompilationSpecs(
    const CompilerOptionOverrides& overrides) {
  CompilationSpecsByMode specs;

  for (const CompilationMode mode : kCompilationModeValues) {
    auto compile_options = std::make_unique<xla::CompileOptions>();

    // Set options derived from XLA_FLAGS environment variable in the
    // `executable_build_options.debug_options` field.
    UpdateFromXlaFlags(*compile_options);

    // Set device-related options, primarily global device count, in the
    // `executable_build_options` field.
    TT_RETURN_IF_ERROR(
        SetDefaultDeviceAssignment(compile_options->executable_build_options));

    // Finally, override the default flags if needed. The overrides are
    // eventually reflected in the `env_option_overrides` field.
    TT_ASSIGN_OR_RETURN(const bool is_tpu, SetTpuOptions(*compile_options));
    TT_RETURN_IF_ERROR(ApplyCompilerOptionOverrides(
        MakeCompilerOptionOverrides(is_tpu, mode, overrides),
        *compile_options));

    const auto compile_options_key = MakeCompileOptionsKey(*compile_options);
    specs.try_emplace(mode, std::move(compile_options), compile_options_key);
  }

  return specs;
}
// LINT.ThenChange(:compile_options_key)

static absl::StatusOr<CustomCompilerOptionsContextState> MakeCompilationContext(
    CompilerOptionOverrides overrides) {
  TT_ASSIGN_OR_RETURN(CompilationSpecsByMode compilation_specs,
                      MakeCompilationSpecs(overrides));
  return std::make_shared<const CompilationContext>(
      std::move(compilation_specs), std::move(overrides));
}

// Returns the default `CompilationContext` when no overrides are applied. This
// function is memoized, so the default instance is is initialized exactly
// once.
static const CustomCompilerOptionsContextState& GetDefaultCompilationContext() {
  static const absl::NoDestructor<CustomCompilerOptionsContextState> ctx(
      []() -> CustomCompilerOptionsContextState {
        // The default options depend on the TPU. Raise a failed TPU
        // initialization (e.g. the TPU devices being held by another process)
        // as an error rather than crashing below.
        TT_THROW_IF_ERROR(PjrtBackend::GetInstance().EnsureInitialized());
        auto context = MakeCompilationContext(/*overrides=*/{});
        ABSL_CHECK(  // CRASH_OK=obvious compiler option misconfiguration
            context.ok())
            << "Failed to create default compilation context: "
            << context.status();
        // Lock the excess precision setting now that the default options are
        // memoized. Future changes have no effect on XLA compilations.
        LockAllowExcessPrecision();
        return std::move(*context);
      }());
  return *ctx;
}

absl::Status PushCompilerOptionOverrides(CompilerOptionOverrides overrides) {
  auto current_state = GetContextState<CustomCompilerOptionsContextState>(
      GetDefaultCompilationContext);

  CompilerOptionOverrides merged_overrides =
      current_state->compiler_option_overrides();
  UpdateMap(merged_overrides, std::move(overrides));

  TT_ASSIGN_OR_RETURN(const auto compilation_context,
                      MakeCompilationContext(std::move(merged_overrides)));
  PushContextState<CustomCompilerOptionsContextState>(
      std::move(compilation_context));

  return absl::OkStatus();
}

void PopCompilerOptionOverrides() {
  PopContextState<CustomCompilerOptionsContextState>();
}

absl_nonnull std::shared_ptr<const CompilationContext> GetCompilationContext() {
  return GetContextState<CustomCompilerOptionsContextState>(
      GetDefaultCompilationContext);
}

CompilationSpec GetCompilationSpec(const CompilationMode mode) {
  auto current_state = GetCompilationContext();
  const CompilationSpec& spec = current_state->compilation_specs().at(mode);
  // Intentionally make a copy as the input `xla::CompileOptions` object is
  // moved into `PjRtClient::CompileAndLoad` for compilation.
  return spec.Copy();
}

}  // namespace torch_tpu
