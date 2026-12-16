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

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/synchronization/mutex.h"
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
#include "mlir/Parser/Parser.h"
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
#include "xla/pjrt/utils.h"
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
  std::vector<int> donated_parameters;
};

// Extracts the on-device parameter and output shapes of `executable` from its
// HLO entry computation and PJRT layouts, and the parameters it donates.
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
  // Like PJRT (see xla::GetParameterShapes), a single tuple parameter holds
  // tupled arguments.
  const bool tuple_inputs =
      entry.parameter_count() == 1 && entry.parameter_shape(0).IsTuple();
  result.donated_parameters = xla::ComputeParametersThatMayBeDonated(
                                  (*modules)[0]->input_output_alias_config(),
                                  flat_parameter_shapes.size(), tuple_inputs)
                                  .value_or(std::vector<int>{});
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

}  // namespace

// Ranks that run an executable together have the same identifier if, and only
// if, they compiled the same program for the same devices in the same order.
// The identifier is valid only between these ranks, in one run.
// Executables of different process groups can have the same identifier.
absl::StatusOr<std::string> ComputeExecutableUniqueIdentifier(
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

absl_nonnull std::unique_ptr<mlir::MLIRContext> MakeMlirContext() {
  auto context = std::make_unique<mlir::MLIRContext>();
  mlir::DialectRegistry registry;
  xla::RegisterMlirToHloDependentDialects(registry);
  context->appendDialectRegistry(registry);
  context->loadAllAvailableDialects();
  return context;
}

struct ContextedModule::CachedArtifacts {
  absl::Mutex mu;
  std::optional<FingerprintType> cache_key_fingerprint ABSL_GUARDED_BY(mu);
  std::shared_ptr<const std::string> serialized_bytecode ABSL_GUARDED_BY(mu);
};

ContextedModule::ContextedModule(std::unique_ptr<mlir::MLIRContext> context,
                                 mlir::OwningOpRef<mlir::ModuleOp> module)
    : context_(std::move(context)),
      module_(std::move(module)),
      cached_artifacts_(std::make_unique<CachedArtifacts>()) {}

ContextedModule::~ContextedModule() = default;

ContextedModule::ContextedModule(ContextedModule&&) noexcept = default;

ContextedModule& ContextedModule::operator=(ContextedModule&& other) noexcept {
  if (this == &other) {
    return *this;
  }
  // Destroy the existing module before replacing its owning MLIRContext.
  cached_artifacts_.reset();
  module_ = nullptr;
  context_ = std::move(other.context_);
  module_ = std::move(other.module_);
  device_assignment_ = std::move(other.device_assignment_);
  cached_artifacts_ = std::move(other.cached_artifacts_);
  return *this;
}

xla::MaybeOwningMlirModule ContextedModule::ToMaybeOwningMlirModule() && {
  cached_artifacts_.reset();
  return xla::MaybeOwningMlirModule(std::move(context_), std::move(module_));
}

FingerprintType ContextedModule::GetCacheKeyFingerprint() const {
  ABSL_CHECK(cached_artifacts_ != nullptr &&  // CRASH_OK=Use after move.
             module_.get() != nullptr)
      << "ContextedModule::GetCacheKeyFingerprint() called on moved-from "
         "module. This is a TorchTPU bug.";
  absl::MutexLock lock(cached_artifacts_->mu);
  if (!cached_artifacts_->cache_key_fingerprint.has_value()) {
    cached_artifacts_->cache_key_fingerprint =
        FingerprintModuleForCacheKey(*module_);
  }
  return *cached_artifacts_->cache_key_fingerprint;
}

absl::StatusOr<absl_nonnull std::shared_ptr<const std::string>>
ContextedModule::GetSerializedBytecode() const {
  ABSL_CHECK(cached_artifacts_ != nullptr &&  // CRASH_OK=Use after move.
             module_.get() != nullptr)
      << "ContextedModule::GetSerializedBytecode() called on moved-from "
         "module. This is a TorchTPU bug.";
  absl::MutexLock lock(cached_artifacts_->mu);
  if (cached_artifacts_->serialized_bytecode == nullptr) {
    TT_ASSIGN_OR_RETURN(std::string bytecode, SerializeBytecode(*module_));
    cached_artifacts_->serialized_bytecode =
        std::make_shared<const std::string>(std::move(bytecode));
  }
  return cached_artifacts_->serialized_bytecode;
}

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
    std::optional<xla::PjRtDeviceDimensions> subslice_origin,
    std::optional<xla::PjRtDeviceDimensions> subslice_bounds,
    std::optional<std::vector<int64_t>>  // INT_VEC_OK
        resolved_device_assignment) {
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
      ComputeExecutableUniqueIdentifier(*executable->GetExecutable());
  return std::shared_ptr<const LoadedExecutableWithMetadata>(
      new LoadedExecutableWithMetadata(
          std::move(executable), std::move(device_shapes.parameters),
          std::move(device_shapes.donated_parameters),
          std::make_shared<const std::vector<xla::Shape>>(
              std::move(output_shapes)),
          output_shapes_kind, std::move(unique_identifier),
          std::move(argument_indices), std::move(dynamic_execution_metadata),
          std::move(subslice_origin), std::move(subslice_bounds),
          std::move(resolved_device_assignment)));
}

absl::StatusOr<SharedLoadedExecutableWithMetadata> Compile(
    xla::PjRtClient& client, LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options) {
  // Compute subslice placement before `compile_options` is consumed.
  TT_ASSIGN_OR_RETURN(std::optional<SubslicePlacement> placement,
                      GetSubslicePlacement(client, *compile_options));
  std::optional<xla::PjRtDeviceDimensions> subslice_origin =
      placement.has_value() ? std::optional(placement->origin) : std::nullopt;
  std::optional<xla::PjRtDeviceDimensions> subslice_bounds =
      placement.has_value() ? std::optional(placement->bounds) : std::nullopt;
  std::optional<std::vector<int64_t>> resolved_device_assignment;  // INT_VEC_OK
  if (compile_options->executable_build_options.has_device_assignment()) {
    resolved_device_assignment = FlattenDeviceAssignment(
        compile_options->executable_build_options.device_assignment());
  }
  TT_ASSIGN_OR_RETURN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      std::move(executable_builder)(client, std::move(compile_options)));
  return LoadedExecutableWithMetadata::MakeShared(
      std::move(executable), /*argument_indices=*/{},
      /*unbounded_dynamic_execution_metadata=*/std::nullopt,
      std::move(subslice_origin), std::move(subslice_bounds),
      std::move(resolved_device_assignment));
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

void ApplyTupleArgumentsIfNeeded(mlir::ModuleOp module_op,
                                 xla::CompileOptions& options) {
  if (options.parameter_is_tupled_arguments) {
    return;
  }
  mlir::func::FuncOp main = module_op.lookupSymbol<mlir::func::FuncOp>("main");
  if (main &&
      static_cast<int64_t>(main.getNumArguments()) > kTupleArgumentsThreshold) {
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

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CompileAndLoadMlirModule(xla::PjRtClient& client,
                         xla::MaybeOwningMlirModule module,
                         xla::CompileOptions options) {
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
  if (client.platform_id() == xla::TpuId()) {
    ApplyTupleArgumentsIfNeeded(module.mlir_module(), options);
  }
  return WrapXlaError(CompileAndLoadMaybeSubslice(client, std::move(module),
                                                  std::move(options)),
                      /* context= */ "failed to compile MLIR module");
}

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CompileAndLoadMlirModule(xla::PjRtClient& client, const ContextedModule& module,
                         xla::CompileOptions options) {
  // Deserialize cached bytecode into a fresh MLIRContext so PJRT lowering runs
  // in isolation without mutating `module`'s context, diagnostic engine, or
  // dialect state across concurrent callers, and let PJRT lower the fresh
  // module in place without cloning it again.
  TT_ASSIGN_OR_RETURN(const std::shared_ptr<const std::string> bytecode,
                      module.GetSerializedBytecode());
  std::unique_ptr<mlir::MLIRContext> fresh_ctx = MakeMlirContext();
  mlir::OwningOpRef<mlir::ModuleOp> parsed =
      mlir::parseSourceString<mlir::ModuleOp>(
          *bytecode,
          mlir::ParserConfig{fresh_ctx.get(), /*verifyAfterParse=*/false});
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=bytecode was serialized from a valid
                 // ContextedModule.
      parsed.get() != nullptr, error::kInternal)
      << "failed to parse cached MLIR bytecode for compilation";
  options.allow_in_place_mlir_modification = true;
  return CompileAndLoadMlirModule(
      client,
      xla::MaybeOwningMlirModule(std::move(fresh_ctx), std::move(parsed)),
      std::move(options));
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

static absl::Status SetSpmdDeviceAssignmentOptions(
    const absl::Span<const int64_t> device_assignment,
    xla::CompileOptions& compile_options) {
  // Use of multiple partitions aligns with JAX collective behavior and is
  // required by Pallas/Mosaic.
  // LINT.IfChange
  TT_RETURN_IF_ERROR(
      SetDeviceAssignmentOnCompileOptions(device_assignment, compile_options));

  // Enable SPMD partitioning in order to compile Pallas / Mosaic
  // kernels with RDMAs. Enable Shardy as it is needed for ragged_dot. Since
  // TorchTPU generates StableHLO without sharding annotations, the partitioning
  // will be a no-op.
  xla::ExecutableBuildOptions& options =
      compile_options.executable_build_options;
  options.set_use_spmd_partitioning(true);
  options.set_use_shardy_partitioner(true);
  // LINT.ThenChange(:xla_executable_build_options_fingerprint)
  return absl::OkStatus();
}

static absl::Status SetDefaultDeviceAssignment(
    xla::CompileOptions& compile_options) {
  TT_ASSIGN_OR_RETURN(const int num_devices,
                      PjrtBackend::GetInstance().GetGlobalDeviceCount());
  // These options are sensible for 1 partition and 1 replica per device,
  // which aligns with typical single-host parallelism in native PyTorch.
  // Every device runs identical HLO and collectives are included explicitly.
  // We will revisit this as we explore multiple hosts, shardy, etc.
  std::vector<int64_t> device_ids(num_devices);  // INT_VEC_OK
  if (num_devices == 1) {
    TT_ASSIGN_OR_RETURN(const int global_device_id,
                        PjrtBackend::GetInstance().GetGlobalDeviceId());
    device_ids[0] = global_device_id;
  } else {
    TT_ASSIGN_OR_RETURN(const xla::PjRtClient* const pjrt_client,
                        PjrtBackend::GetInstance().GetClient());
    for (int idx = 0; idx < num_devices; ++idx) {
      device_ids[idx] = pjrt_client->devices()[idx]->global_device_id().value();
    }
  }
  TT_RETURN_IF_ERROR(
      SetSpmdDeviceAssignmentOptions(device_ids, compile_options));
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

static void ApplyDefaultTpuEnvOptions(xla::CompileOptions& options) {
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

// Sets `options.env_option_overrides` to TPU-specific options, sorted by key
// in ascending order.
//
// Returns whether the current device is a TPU.
static absl::StatusOr<bool> SetTpuOptions(xla::CompileOptions& options) {
  TT_ASSIGN_OR_RETURN(const xla::PjRtClient* const client,
                      PjrtBackend::GetInstance().GetClient());
  const bool is_tpu = client->platform_id() == xla::TpuId();
  if (is_tpu) {
    ApplyDefaultTpuEnvOptions(options);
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

static void MergeEnvOptionOverride(const std::string& key, std::string value,
                                   const int original_size,
                                   int& cur_override_idx,
                                   xla::CompileOptions& compile_options) {
  // Apply a new override by replacing the entry with the same key, if present,
  // or by appending the new (key, value) pair at the end of the options.
  // Since the keys in `overrides` and `compile_options.env_option_overrides`
  // are both sorted alphabetically, we can continue searching from where we
  // left off in the previous iteration up to `original_size`.
  for (; cur_override_idx < original_size; ++cur_override_idx) {
    const auto& [existing_key, existing_value] =
        compile_options.env_option_overrides[cur_override_idx];
    if (existing_key == key) {
      compile_options.env_option_overrides[cur_override_idx].second =
          std::move(value);
      ++cur_override_idx;
      return;
    }
    if (existing_key > key) {
      break;
    }
  }
  compile_options.env_option_overrides.push_back(
      std::make_pair(key, std::move(value)));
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
      MergeEnvOptionOverride(key, std::move(value), original_size,
                             cur_override_idx, compile_options);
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

[[nodiscard]] CompileOptionsKey MakeCompileOptionsKey(
    const xla::CompileOptions& options) {
  return CompileOptionsKey(FingerprintCat(
      // Fingerprint of XLA_FLAGS and LIBTPU_INIT_ARGS environment variables,
      // effectively fingerprint of flags that might impact the compiled
      // executable.
      //
      // It is intended not to replicate parsing XLA_FLAGS into `tsl::Flag` or
      // LIBTPU_INIT_ARGS into `absl::Flag`. The current approach is simpler and
      // practically sufficient to capture XLA behavioral changes controlled by
      // these environment variables. Semantically identical flags in a
      // different order will yield different keys, but it is an acceptable
      // trade-off.
      // LINT.IfChange(xla_flags_fingerprint)
      Fingerprint(ExpandAndGetXlaFlagsEnvVarOnce().value_or("")),
      // LINT.ThenChange()
      Fingerprint(ExpandAndGetLibtpuInitArgsEnvVarOnce().value_or("")),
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
    TT_RETURN_IF_ERROR(SetDefaultDeviceAssignment(*compile_options));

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

namespace {

absl::Status ApplyDevicelessTpuCommonOptions(
    const CompilationMode mode, xla::CompileOptions& compile_options) {
  ApplyDefaultTpuEnvOptions(compile_options);
  // Propagate `xla_allow_excess_precision` via `env_option_overrides` instead
  // of calling `UpdateFromXlaFlags()`, so deviceless compilation does not
  // memoize or expand `${RANK}` in `XLA_FLAGS` / `LIBTPU_INIT_ARGS` before
  // distributed TPU initialization. Keep keys sorted alphabetically for
  // `ApplyCompilerOptionOverrides()`.
  constexpr std::string_view kExcessPrecisionKey = "xla_allow_excess_precision";
  const auto insert_pos = std::lower_bound(
      compile_options.env_option_overrides.begin(),
      compile_options.env_option_overrides.end(), kExcessPrecisionKey,
      [](const auto& entry, const std::string_view key) {
        return entry.first < key;
      });
  if (insert_pos != compile_options.env_option_overrides.end() &&
      insert_pos->first == kExcessPrecisionKey) {
    insert_pos->second = GetAllowExcessPrecisionUnmemoized();
  } else {
    compile_options.env_option_overrides.insert(
        insert_pos, {std::string(kExcessPrecisionKey),
                     GetAllowExcessPrecisionUnmemoized()});
  }

  // Read overrides via `GetContextState()` instead of `GetCompilationContext()`
  // so deviceless compilation never falls back to `EnsureInitialized()`.
  const std::optional<CustomCompilerOptionsContextState> context_state =
      GetContextState<CustomCompilerOptionsContextState>();
  const CompilerOptionOverrides empty_overrides;
  const CompilerOptionOverrides& context_overrides =
      context_state.has_value() ? (*context_state)->compiler_option_overrides()
                                : empty_overrides;
  return ApplyCompilerOptionOverrides(
      MakeCompilerOptionOverrides(/*is_tpu=*/true, mode, context_overrides),
      compile_options);
}

}  // namespace

absl::StatusOr<UniqueCompileOptions> MakeDevicelessTpuCompileOptions(
    const CompilationMode mode,
    const absl::Span<const int64_t> device_assignment) {
  auto compile_options = std::make_unique<xla::CompileOptions>();
  TT_RETURN_IF_ERROR(
      SetSpmdDeviceAssignmentOptions(device_assignment, *compile_options));
  TT_RETURN_IF_ERROR(ApplyDevicelessTpuCommonOptions(mode, *compile_options));
  return compile_options;
}

absl::StatusOr<UniqueCompileOptions> MakePortableDevicelessTpuCompileOptions(
    const CompilationMode mode) {
  auto compile_options = std::make_unique<xla::CompileOptions>();
  compile_options->compile_portable_executable = true;
  TT_RETURN_IF_ERROR(ApplyDevicelessTpuCommonOptions(mode, *compile_options));
  return compile_options;
}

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
  const std::optional<CustomCompilerOptionsContextState> current_state =
      GetContextState<CustomCompilerOptionsContextState>();
  CompilerOptionOverrides merged_overrides =
      current_state.has_value() ? (*current_state)->compiler_option_overrides()
                                : CompilerOptionOverrides{};
  UpdateMap(merged_overrides, std::move(overrides));

  // Validate option names and effort levels eagerly without initializing PJRT
  // so offline deviceless compilation can enter custom compiler option contexts
  // in a cold process.
  xla::CompileOptions validation_options;
  TT_RETURN_IF_ERROR(ApplyCompilerOptionOverrides(
      MakeCompilerOptionOverrides(
          /*is_tpu=*/true, CompilationMode::kFastRuntime, merged_overrides),
      validation_options));

  auto compilation_context = std::make_shared<const CompilationContext>(
      std::move(merged_overrides),
      [](const CompilerOptionOverrides& ctx_overrides)
          -> CompilationSpecsByMode {
        TT_THROW_IF_ERROR(PjrtBackend::GetInstance().EnsureInitialized());
        TT_ASSIGN_OR_THROW(CompilationSpecsByMode specs,
                           MakeCompilationSpecs(ctx_overrides));
        LockAllowExcessPrecision();
        return specs;
      });
  PushContextState<CustomCompilerOptionsContextState>(
      std::move(compilation_context));

  return absl::OkStatus();
}

void PopCompilerOptionOverrides() {
  PopContextState<CustomCompilerOptionsContextState>();
}

absl_nonnull std::shared_ptr<const CompilationContext> GetCompilationContext() {
  auto ctx = GetContextState<CustomCompilerOptionsContextState>(
      GetDefaultCompilationContext);
  // Materialize live specs on the calling thread so background workers never
  // trigger lazy PJRT initialization or throw while reading specs.
  static_cast<void>(ctx->compilation_specs());  // VOID_CAST_OK=materialize.
  return ctx;
}

CompilationSpec GetCompilationSpec(const CompilationMode mode) {
  auto current_state = GetCompilationContext();
  const CompilationSpec& spec = current_state->compilation_specs().at(mode);
  // Intentionally make a copy as the input `xla::CompileOptions` object is
  // moved into `PjRtClient::CompileAndLoad` for compilation.
  return spec.Copy();
}

absl::Status SetDeviceAssignmentOnCompileOptions(
    absl::Span<const int64_t> device_assignment,
    xla::CompileOptions& compile_options) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=C++-only helper covered by
                 // compilation_test.
      !device_assignment.empty(), error::kInvalidArgument)
      << "expected device_assignment to be non-empty";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=device_assignment exceeding INT_MAX
                 // entries cannot practically be constructed.
      device_assignment.size() <=
          static_cast<size_t>(std::numeric_limits<int>::max()),
      error::kInvalidArgument)
      << "device_assignment size exceeds int max: " << device_assignment.size();
  xla::ExecutableBuildOptions& build_opts =
      compile_options.executable_build_options;
  const int num_partitions = static_cast<int>(device_assignment.size());
  build_opts.set_num_replicas(1);
  build_opts.set_num_partitions(num_partitions);
  xla::DeviceAssignment da(1, num_partitions);
  for (int p = 0; p < num_partitions; ++p) {
    da(0, p) = device_assignment[p];
  }
  build_opts.set_device_assignment(da);
  return absl::OkStatus();
}

}  // namespace torch_tpu
