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

#ifndef TORCH_TPU_CSRC_COMMON_COMPILATION_H_
#define TORCH_TPU_CSRC_COMMON_COMPILATION_H_

// Utilities for compiling PyTorch to PjRt executables.

#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/shape.h"
#include "csrc/eager/device_assignment.h"
#include "csrc/ops/op_builder_utils.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "xla/layout.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"

namespace torch_tpu {

class LoadedExecutableWithMetadata;

// TODO(basioli): Rename to something more descriptive.
using SharedLoadedExecutableWithMetadata =
    absl_nonnull std::shared_ptr<const LoadedExecutableWithMetadata>;

// Metadata describing how logical runtime inputs and outputs map to physical
// PjRt executable parameters for precompiled unbounded-dynamic kernels
// (using disjoint S32[rank] runtime shape metadata parameters).
struct UnboundedDynamicExecutionMetadata {
  // The hooks below are plain function pointers because this metadata is
  // cached with the executable: a hook must not refer to a callable that can be
  // destroyed first.

  // Maps a logical output shape to the physical shape the executable's
  // parameter was compiled against, given that parameter's layout (e.g. a
  // differently-typed tiled view of the same bytes). If null, the donated
  // buffer is allocated with the logical shape and the parameter's layout.
  using PhysicalOutputShapeFunc =
      absl::StatusOr<xla::Shape> (*)(const Shape&, const xla::Layout&);

  // For dynamic outputs that do not alias an existing logical input,
  // specifies which logical output needs a pre-allocated device buffer passed
  // as a donated PjRt input parameter.
  struct DonatedOutputParam {
    int64_t logical_output_idx = 0;
    int64_t pjrt_param_idx = 0;
    PhysicalOutputShapeFunc absl_nullable physical_shape_fn = nullptr;
  };

  // Binds a physical PjRt parameter index for a disjoint S32[rank] metadata
  // buffer to the physical PjRt parameter index of the payload whose runtime
  // shape it describes (corresponding to operand_to_metadata). The payload may
  // be a logical input or a pre-allocated donated output; either way the
  // metadata reports the shape the executable actually receives, after any
  // physical shape mapping. Multiple payload operands sharing the same metadata
  // parameter require only a single binding entry.
  struct MetadataParamBinding {
    int64_t buffer_pjrt_idx = 0;
    int64_t shape_pjrt_idx = 0;
  };

  // Transforms the executable's results back into their logical representation
  // (e.g. bitcasts a differently-typed tiled view back to the logical type),
  // given the logical output shapes the caller passed to `Execute`. If null,
  // `Execute` returns the results unchanged.
  //
  // The shapes are required because a physical view is generally not
  // invertible from the result buffer alone: tile padding means several
  // logical extents map to the same physical one.
  using OutputTransform = absl::StatusOr<
      std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>>> (*)(
      std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>>,
      absl::Span<const Shape>);

  Indices logical_input_to_pjrt_param;
  std::vector<DonatedOutputParam> donated_output_params;
  std::vector<MetadataParamBinding> metadata_params;
  std::vector<xla::Shape> pjrt_param_shapes;

  // Returns whether this executable can serve a call with the given logical
  // input and output shapes. Consulted when scanning cache entries that share
  // an extentless key. `CompilationCache` never queries this predicate with
  // bounded-dynamic shapes (`on_device_shape_is_dynamic()` or non-empty
  // `dynamic_dimensions()`).
  using CompatibilityFunc = bool (*)(absl::Span<const Shape> input_shapes,
                                     absl::Span<const Shape> output_shapes);

  OutputTransform absl_nullable output_transform = nullptr;
  CompatibilityFunc is_compatible = nullptr;
};

// Whether a `CompilationCache` miss may be served by a kernel from
// `UnboundedDynamicKernelRegistry` instead of compiling the traced computation.
//
// Only eager execution may opt in: executables of unbounded dynamic kernels
// rely on their `UnboundedDynamicExecutionMetadata` (argument routing and
// output transforms applied at launch), which only the eager execution path
// is guaranteed to preserve (e.g. torch.compile's serialized executables drop
// it). The policy is passed by value with each request rather than kept as
// shared state, so concurrent eager and torch.compile requests (which run with
// the GIL released) cannot affect each other's lookups.
enum class UnboundedKernelPolicy {
  kDisallow,
  kAllow,
};

class LoadedExecutableWithMetadata {
 public:
  static absl::StatusOr<SharedLoadedExecutableWithMetadata> MakeShared(
      absl_nonnull std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      Indices argument_indices = {},
      std::optional<UnboundedDynamicExecutionMetadata>
          unbounded_dynamic_execution_metadata = std::nullopt,
      std::optional<xla::PjRtDeviceDimensions> subslice_origin = std::nullopt,
      std::optional<xla::PjRtDeviceDimensions> subslice_bounds = std::nullopt,
      std::optional<std::vector<int64_t>>  // INT_VEC_OK
          resolved_device_assignment = std::nullopt);

  static SharedLoadedExecutableWithMetadata WithArgumentIndices(
      const SharedLoadedExecutableWithMetadata& existing,
      Indices argument_indices) {
    return std::shared_ptr<const LoadedExecutableWithMetadata>(
        new LoadedExecutableWithMetadata(
            existing->executable_, existing->parameter_device_shapes_,
            existing->donated_parameters_, existing->output_shapes_,
            existing->output_shapes_kind_, existing->unique_identifier_,
            std::move(argument_indices),
            existing->unbounded_dynamic_execution_metadata_,
            existing->subslice_origin_, existing->subslice_bounds_,
            existing->resolved_device_assignment_));
  }

  static SharedLoadedExecutableWithMetadata WithDynamicExecutionMetadata(
      const SharedLoadedExecutableWithMetadata& existing,
      UnboundedDynamicExecutionMetadata unbounded_dynamic_execution_metadata) {
    return std::shared_ptr<const LoadedExecutableWithMetadata>(
        new LoadedExecutableWithMetadata(
            existing->executable_, existing->parameter_device_shapes_,
            existing->donated_parameters_, existing->output_shapes_,
            existing->output_shapes_kind_, existing->unique_identifier_,
            existing->argument_indices_,
            std::move(unbounded_dynamic_execution_metadata),
            existing->subslice_origin_, existing->subslice_bounds_,
            existing->resolved_device_assignment_));
  }

  const xla::PjRtExecutable* GetExecutable() const {
    return executable_->GetExecutable();
  }

  const xla::PjRtLoadedExecutable* GetLoadedExecutable() const {
    return executable_.get();
  }

  // Flattened output shapes of the executable (one per output buffer).
  absl::Span<const xla::Shape> output_shapes() const { return *output_shapes_; }
  // For each flat argument buffer the executable takes, the on-device shape
  // (including layout and bounded-dynamic dimension flags) it was compiled for.
  // Tuple parameters take one buffer per element and can't be nested. Empty if
  // the executable has 0 inputs or doesn't report them; use
  // `has_parameter_device_shapes()` to distinguish unavailable metadata from a
  // 0-input executable.
  absl::Span<const xla::Shape> parameter_device_shapes() const {
    return parameter_device_shapes_.has_value()
               ? absl::MakeConstSpan(*parameter_device_shapes_)
               : absl::Span<const xla::Shape>{};
  }
  bool has_parameter_device_shapes() const {
    return parameter_device_shapes_.has_value();
  }
  // The sorted indices of the flat argument buffers that the executable
  // donates to its outputs, unless `xla::ExecuteOptions` denies it. Empty if
  // the executable doesn't report them.
  absl::Span<const int> donated_parameters() const {
    return donated_parameters_;
  }
  // Shared immutable list of on-device shapes (including layout and
  // bounded-dynamic dimension flags) for each flat output buffer the executable
  // produces, allowing materialized DeviceBufferLists to retain output shapes
  // without keeping `executable_` alive. Null if the executable doesn't report
  // them or if an `output_transform` rewrites output buffers after execution.
  absl_nullable std::shared_ptr<const std::vector<xla::Shape>>
  shared_output_device_shapes() const {
    return output_shapes_kind_ == OutputShapesKind::kOnDevice ? output_shapes_
                                                              : nullptr;
  }
  absl::Span<const xla::Shape> output_device_shapes() const {
    return output_shapes_kind_ == OutputShapesKind::kOnDevice
               ? absl::MakeConstSpan(*output_shapes_)
               : absl::Span<const xla::Shape>{};
  }
  const Indices& argument_indices() const { return argument_indices_; }
  const std::optional<UnboundedDynamicExecutionMetadata>&
  unbounded_dynamic_execution_metadata() const {
    return unbounded_dynamic_execution_metadata_;
  }

  // The subslice origin the executable was loaded at (see
  // GetSubslicePlacement); nullopt if it was loaded for the full topology.
  // Needed to load it again, e.g. after pickling.
  const std::optional<xla::PjRtDeviceDimensions>& subslice_origin() const {
    return subslice_origin_;
  }

  // The chip bounding dimensions (x, y, z) of the subslice the executable was
  // compiled for (see GetSubslicePlacement); nullopt for full-topology
  // executables.
  const std::optional<xla::PjRtDeviceDimensions>& subslice_bounds() const {
    return subslice_bounds_;
  }

  // The pre-subslice global device assignment passed into compilation, or
  // nullopt if unset (e.g. portable executables or executables loaded directly
  // from serialized bytes).
  const std::optional<std::vector<int64_t>>&  // INT_VEC_OK
  resolved_device_assignment() const {
    return resolved_device_assignment_;
  }

  // The unique identifier of the executable.
  [[nodiscard]] const absl::StatusOr<std::string>& unique_identifier() const {
    return unique_identifier_;
  }

 private:
  enum class OutputShapesKind {
    // `output_shapes_` holds the post-execution on-device shapes (with layouts
    // and bounded-dynamic dimension flags).
    kOnDevice,
    // `output_shapes_` is only valid for inferring logical output shapes (HLO
    // layout metadata was unavailable or an `output_transform` rewrites output
    // buffers after execution).
    kLogicalOnly,
  };

  LoadedExecutableWithMetadata(
      absl_nonnull std::shared_ptr<const xla::PjRtLoadedExecutable> executable,
      std::optional<std::vector<xla::Shape>> parameter_device_shapes,
      std::vector<int> donated_parameters,
      absl_nonnull std::shared_ptr<const std::vector<xla::Shape>> output_shapes,
      const OutputShapesKind output_shapes_kind,
      absl::StatusOr<std::string> unique_identifier,
      Indices argument_indices = {},
      std::optional<UnboundedDynamicExecutionMetadata>
          unbounded_dynamic_execution_metadata = std::nullopt,
      std::optional<xla::PjRtDeviceDimensions> subslice_origin = std::nullopt,
      std::optional<xla::PjRtDeviceDimensions> subslice_bounds = std::nullopt,
      std::optional<std::vector<int64_t>>  // INT_VEC_OK
          resolved_device_assignment = std::nullopt)
      : executable_(std::move(executable)),
        parameter_device_shapes_(std::move(parameter_device_shapes)),
        donated_parameters_(std::move(donated_parameters)),
        output_shapes_(std::move(output_shapes)),
        output_shapes_kind_(
            unbounded_dynamic_execution_metadata.has_value() &&
                    unbounded_dynamic_execution_metadata->output_transform !=
                        nullptr
                ? OutputShapesKind::kLogicalOnly
                : output_shapes_kind),
        argument_indices_(std::move(argument_indices)),
        unbounded_dynamic_execution_metadata_(
            std::move(unbounded_dynamic_execution_metadata)),
        subslice_origin_(std::move(subslice_origin)),
        subslice_bounds_(std::move(subslice_bounds)),
        resolved_device_assignment_(std::move(resolved_device_assignment)),
        unique_identifier_(std::move(unique_identifier)) {}

  absl_nonnull std::shared_ptr<const xla::PjRtLoadedExecutable> executable_;
  // Cached on-device parameter shapes (with layout) for the executable, or
  // `std::nullopt` if the executable doesn't report parameter metadata.
  std::optional<std::vector<xla::Shape>> parameter_device_shapes_;
  std::vector<int> donated_parameters_;
  // Cached output shapes, shared with materialized output DeviceBufferLists
  // when `output_shapes_kind_ == OutputShapesKind::kOnDevice` so cache eviction
  // can still free `executable_`.
  absl_nonnull std::shared_ptr<const std::vector<xla::Shape>> output_shapes_;
  OutputShapesKind output_shapes_kind_;
  Indices argument_indices_;
  std::optional<UnboundedDynamicExecutionMetadata>
      unbounded_dynamic_execution_metadata_;
  std::optional<xla::PjRtDeviceDimensions> subslice_origin_;
  std::optional<xla::PjRtDeviceDimensions> subslice_bounds_;
  std::optional<std::vector<int64_t>>  // INT_VEC_OK
      resolved_device_assignment_;
  absl::StatusOr<std::string> unique_identifier_;
};

using LoadedExecutablePromise =
    std::promise<absl::StatusOr<SharedLoadedExecutableWithMetadata>>;
using SharedLoadedExecutableWithMetadataFuture =
    std::shared_future<absl::StatusOr<SharedLoadedExecutableWithMetadata>>;

// Holds the futures for a dynamic kernel adapter. These are lightweight
// executables, e.g. padding and slicing ops.
struct DynamicKernelAdapter {
  SharedLoadedExecutableWithMetadataFuture preamble;
  SharedLoadedExecutableWithMetadataFuture postamble;
};

// Holds the futures for a compiled kernel. For static kernels, only the
// fixed_shape_kernel future will be set. For bounded dynamic kernels, both the
// fixed_shape_kernel and dynamic_kernel_adapter will be set.
struct CompiledKernel {
  // TODO(b/563604764): Rename this field as it can also hold dynamic kernels.
  SharedLoadedExecutableWithMetadataFuture fixed_shape_kernel;
  std::optional<DynamicKernelAdapter> dynamic_kernel_adapter;
  // Whether the tier-1 lookup found an existing entry, possibly in flight.
  // Per-request view of `PerfStats::num_cache_hits`.
  bool cache_hit = false;
  // Whether an unbounded dynamic kernel is serving this request.
  // Per-request view of `PerfStats::num_unbounded_dynamic_hits`.
  bool is_unbounded_dynamic = false;
};

// Builder function for a loaded executable.
// It transfers ownership of the underlying MLIR module and context to the
// `PjRtClient` during compilation, and thus can only be invoked once. The `&&`
// qualifier enforces this constraint: it ensures that the builder's call
// operator may only be invoked when the builder is an rvalue, thus consuming
// the builder function and preventing it from being called more than once.
using LoadedExecutableBuilder = absl::AnyInvocable<
    absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>(
        xla::PjRtClient& client, UniqueCompileOptions compile_options) &&>;

// An MLIR module, with the MLIR context it requires.
// TODO(b/487928705): Remove this class and use `MaybeOwningMlirModule`
// directly.
class ContextedModule {
 public:
  explicit ContextedModule(std::unique_ptr<mlir::MLIRContext> context,
                           mlir::OwningOpRef<mlir::ModuleOp> module);

  // This class is move-only.
  ContextedModule(const ContextedModule&) = delete;
  ContextedModule& operator=(const ContextedModule&) = delete;
  ContextedModule(ContextedModule&&) noexcept;
  ContextedModule& operator=(ContextedModule&&) noexcept;
  ~ContextedModule();

  // Makes a ContextedSharedModule for the given computation builder.
  static absl::StatusOr<ContextedModule> Make(
      const MlirComputationBuilder& computation_builder);

  // Returns the underlying MLIR module for read-only inspection; callers that
  // run mutating passes must clone first rather than modifying it in place.
  [[nodiscard]] mlir::ModuleOp get() const { return *module_; }

  // Returns the underlying MLIR context.
  [[nodiscard]] mlir::MLIRContext& context() { return *context_; }

  // Destructively converts this ContextedModule into a MaybeOwningMlirModule.
  [[nodiscard]] xla::MaybeOwningMlirModule ToMaybeOwningMlirModule() &&;

  // Returns the cached module fingerprint for compilation cache keys
  // (location- and top-level `sym_name`-invariant; see
  // `FingerprintModuleForCacheKey`). Safe for concurrent calls to
  // `GetCacheKeyFingerprint()` and `GetSerializedBytecode()` while the
  // underlying MLIR module is not mutated.
  [[nodiscard]] FingerprintType GetCacheKeyFingerprint() const;

  // Returns the cached MLIR bytecode (preserving debug locations; see
  // `SerializeBytecode`). Safe for concurrent calls to
  // `GetCacheKeyFingerprint()` and `GetSerializedBytecode()` while the
  // underlying MLIR module is not mutated.
  absl::StatusOr<absl_nonnull std::shared_ptr<const std::string>>
  GetSerializedBytecode() const;

  // The resolved device assignment of the traced graph (empty if no op carries
  // one), which ops that embed this module (e.g. scans) must carry.
  [[nodiscard]] const DeviceAssignment& device_assignment() const {
    return device_assignment_;
  }

  void set_device_assignment(DeviceAssignment device_assignment) {
    device_assignment_ = std::move(device_assignment);
  }

 private:
  struct CachedArtifacts;

  ContextedModule() = delete;

  // The MLIR context for the module. This must outlive the module.
  // We use a unique_ptr to allow for moving, as MLIRContext is not
  // movable.
  absl_nonnull std::unique_ptr<mlir::MLIRContext> context_;
  // The module. If the context is dropped, the module will be invalidated.
  mlir::OwningOpRef<mlir::ModuleOp> module_;
  // See device_assignment().
  DeviceAssignment device_assignment_;
  std::unique_ptr<CachedArtifacts> cached_artifacts_;
};

// Lifts a MlirComputationBuilder into an ExecutableBuilder.
absl::StatusOr<LoadedExecutableBuilder>
MlirComputationBuilderToExecutableBuilder(
    const MlirComputationBuilder& computation_builder);

// Compiles and loads `module` with `options` on `client`.
//
// On TPU, if the main function of `module` takes many arguments, the program is
// compiled to take them as a single tuple. Callers still pass one buffer per
// argument.
absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CompileAndLoadMlirModule(xla::PjRtClient& client,
                         xla::MaybeOwningMlirModule module,
                         xla::CompileOptions options);

// Overload for `ContextedModule` that deserializes `module`'s bytecode into a
// fresh `mlir::MLIRContext` with `allow_in_place_mlir_modification = true`,
// isolating PJRT lowering from `module`'s context so concurrent compilations
// and readers remain safe and no lowered attributes leak into `module`.
absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CompileAndLoadMlirModule(xla::PjRtClient& client, const ContextedModule& module,
                         xla::CompileOptions options);

// Creates an MLIR context and registers all required TPU dialects.
absl_nonnull std::unique_ptr<mlir::MLIRContext> MakeMlirContext();

// Tuples the program arguments of `options` when `module_op`'s `main`
// function exceeds the TPU parameter count threshold.
void ApplyTupleArgumentsIfNeeded(mlir::ModuleOp module_op,
                                 xla::CompileOptions& options);

// Builds TPU compile options for deviceless compilation against an explicit
// device assignment without initializing PjrtBackend or expanding `${RANK}`.
absl::StatusOr<UniqueCompileOptions> MakeDevicelessTpuCompileOptions(
    CompilationMode mode, absl::Span<const int64_t> device_assignment);

// Builds deviceless single-chip TPU `xla::CompileOptions` with
// `compile_portable_executable = true` and no fixed device assignment, so
// collective-free programs can load on any chip in a live runtime.
absl::StatusOr<UniqueCompileOptions> MakePortableDevicelessTpuCompileOptions(
    CompilationMode mode);

// Computes a deterministic unique identifier combining the executable's
// fingerprint and its compiled device assignment.
absl::StatusOr<std::string> ComputeExecutableUniqueIdentifier(
    const xla::PjRtExecutableInterface& executable);

// Synchronously compiles a program, without any cache behavior.
absl::StatusOr<SharedLoadedExecutableWithMetadata> Compile(
    xla::PjRtClient& client, LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options);

// Returns resolved compilation settings for the given compilation mode.
// The returned spec includes XLA compile options (with thread-local context
// overrides applied) and its fingerprint.
[[nodiscard]] CompilationSpec GetCompilationSpec(CompilationMode mode);

// Returns a shared pointer to the active thread-local immutable
// CompilationContext (containing pre-resolved CompilationSpecs for all
// compilation modes) without deep-copying xla::CompileOptions.
//
// Because CompilationContext is immutable and PushCompilerOptionOverrides()
// always allocates a new CompilationContext instance rather than mutating an
// existing one in place, the returned shared_ptr safely keeps the resolved
// CompilationSpecs alive across scope exits or threads.
[[nodiscard]] absl_nonnull std::shared_ptr<const CompilationContext>
GetCompilationContext();

// Pushes the compile option overrides for the current thread on to the
// custom compiler option stack. Thread-safe.
//
// Returns an error when it fails to make XLA compile options due to invalid
// environment settings or user-specified options. On errors, the compiler
// option overrides take no effect, i.e. the stack remains unchanged.
absl::Status PushCompilerOptionOverrides(CompilerOptionOverrides overrides);

// Pops the compile option overrides for the current thread from the
// custom compiler option stack. Thread-safe. Requires that the stack is
// non-empty.
void PopCompilerOptionOverrides();

// Returns the compile options key for the given compile options.
[[nodiscard]] CompileOptionsKey MakeCompileOptionsKey(
    const xla::CompileOptions& options);

// Populates single-replica SPMD device assignment fields on `compile_options`
// from `device_assignment`.
absl::Status SetDeviceAssignmentOnCompileOptions(
    absl::Span<const int64_t> device_assignment,
    xla::CompileOptions& compile_options);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_COMPILATION_H_
