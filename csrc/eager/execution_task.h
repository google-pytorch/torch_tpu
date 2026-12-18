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

#ifndef TORCH_TPU_CSRC_EAGER_EXECUTION_TASK_H_
#define TORCH_TPU_CSRC_EAGER_EXECUTION_TASK_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/traversal.h"
#include "csrc/pjrt/pjrt_execute.h"
#include "mlir/IR/MLIRContext.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"

namespace torch_tpu {

// How the compiled kernel of an execution task was obtained, for TORCH_TRACE.
struct CompilationTraceInfo {
  // The traced StableHLO, if this request built it.
  std::string mlir_text;
  // See `CompiledKernel::cache_hit`.
  bool cache_hit = false;
  KernelType kernel_type = KernelType::kStatic;
};

struct CompiledTraversal {
  CompilationCacheKey compilation_cache_key;
  CompiledKernel compiled_kernel;
};

// Returns the StableHLO text of `traversal`, built and layout-annotated the
// same way `VerifyAndCompileTraversal` builds it, without compiling it.
absl::StatusOr<std::string> BuildTraversalMlirText(
    const Traversal& traversal, mlir::MLIRContext& mlir_context);

// Verifies and compiles `traversal` without mutating its outputs or consuming
// its DeferredOps. If `out_mlir_text` is non-null, stores the traced StableHLO
// module text there.
absl::StatusOr<CompiledTraversal> VerifyAndCompileTraversal(
    Traversal& traversal, mlir::MLIRContext& mlir_context,
    const CompilationSpec& compilation_spec,
    std::string* absl_nullable out_mlir_text = nullptr,
    UnboundedKernelPolicy unbounded_kernel_policy =
        UnboundedKernelPolicy::kAllow);

// To materialize a tensor's data, we need to execute it on-device.
// This requires identifying the arguments to the executable, the MLIR for the
// executable, both of which may only be available asynchronously due to async
// execution and compilation.
// Once these are available, we can start the execution and write the output
// back to the output tensors.
class ExecutionTask {
 public:
  // Creates an execution task from a traversal.
  // This will:
  //   * Propagate bounded dynamism annotations if needed. This requires a
  //     non-null mlir_context for a bounded dynamic traversal.
  //   * Mark all nodes in the traversal as having been executed
  //   * Begin compiling the traversal into a kernel (or kernels)
  //   * Set all outputs to the "pending materialization" state
  //   * Log the resulting MLIR to support TORCH_TRACE, if enabled.
  static absl::StatusOr<ExecutionTask> FromTraversalWithLogging(
      absl_nonnull std::unique_ptr<Traversal> traversal,
      mlir::MLIRContext& mlir_context, const CompilationSpec& compilation_spec,
      MaterializationReason reason = MaterializationReason::kUnknown);

  // Creates an execution task from a traversal.
  // This will:
  //   * Propagate bounded dynamism annotations if needed. This requires a
  //     non-null mlir_context for a bounded dynamic traversal.
  //   * Mark all nodes in the traversal as having been executed
  //   * Begin compiling the traversal into a kernel (or kernels)
  //   * Set all outputs to the "pending materialization" state
  //   * Skip runtime argument layout validation for fixed-shape device-only
  //     traversals, whose compilation cache key already encodes the exact
  //     argument layouts.
  //   * Fill `out_trace_info`, if not null.
  static absl::StatusOr<ExecutionTask> FromTraversal(
      absl_nonnull std::unique_ptr<Traversal> traversal,
      mlir::MLIRContext& mlir_context, const CompilationSpec& compilation_spec,
      CompilationTraceInfo* absl_nullable out_trace_info = nullptr);

  // Creates an execution task from a pre-compiled executable.
  // This will set all outputs to the "pending materialization" state.
  // `donation_policy` controls whether PJRT may donate logical arguments marked
  // `jax.buffer_donor` when executing this task. When `donation_policy` is
  // `kAllow`, the executable still doesn't donate parameters at
  // `non_donatable_parameters`.
  static absl::StatusOr<ExecutionTask> FromExecutable(
      SharedLoadedExecutableWithMetadata executable,
      std::vector<DeviceBufferRef> arguments,
      std::vector<DeviceBufferRef> outputs, std::string_view task_name = "",
      BufferDonationPolicy donation_policy = BufferDonationPolicy::kAllow,
      absl::flat_hash_set<int> non_donatable_parameters = {},
      ArgumentLayoutValidation layout_validation =
          ArgumentLayoutValidation::kValidate);

  // Runs the execution task. This will:
  //   * Wait for all arguments to be materialized
  //   * Wait for the compiled kernel(s) to be ready
  //   * Execute the compiled kernel(s) to get new PjRtBuffers
  //   * Set all outputs to the "materialized" state with these buffers
  // Any failures will be set as errors on the output buffers.
  absl::Status Run();

  // Sets all output nodes as having a specified error.
  void SetOutputNodesAsError(absl::Status status);

  absl::Span<const DeviceBufferRef> arguments() const { return arguments_; }
  absl::Span<const DeviceBufferRef> outputs() const { return outputs_; }
  [[nodiscard]] const std::string& name() const { return name_; }
  [[nodiscard]] const CompiledKernel& compiled_kernel() const {
    return compiled_kernel_;
  }

  [[nodiscard]] CorePinningMode core_pinning_mode() const {
    return core_pinning_mode_;
  }

  void set_trace_context_id(const uint64_t trace_context_id) {
    trace_context_id_ = trace_context_id;
  }

 private:
  explicit ExecutionTask(
      std::string name, std::vector<DeviceBufferRef> arguments,
      std::vector<DeviceBufferRef> outputs, CompiledKernel compiled_kernel,
      ArgumentLayoutValidation layout_validation =
          ArgumentLayoutValidation::kValidate,
      CorePinningMode core_pinning_mode = CorePinningMode::kUnpinned,
      BufferDonationPolicy donation_policy = BufferDonationPolicy::kAllow,
      absl::flat_hash_set<int> non_donatable_parameters = {})
      : name_(std::move(name)),
        arguments_(std::move(arguments)),
        outputs_(std::move(outputs)),
        compiled_kernel_(std::move(compiled_kernel)),
        layout_validation_(layout_validation),
        core_pinning_mode_(core_pinning_mode),
        donation_policy_(donation_policy),
        non_donatable_parameters_(std::move(non_donatable_parameters)) {}

  // Runs the execution task and early-returns if there is any failure.
  absl::Status RunInternal();

  // Gets cached executables from the compiled kernel.
  // This will always include a static, fixed-shape kernel, and may also include
  // a preamble and/or postamble for dynamic shape padding and unpadding.
  absl::StatusOr<std::vector<SharedLoadedExecutableWithMetadata>>
  GetCachedExecutables(std::string_view task_name);

  // Gets the inner PjRtBuffers for the argument DeviceBufferRefs.
  absl::StatusOr<std::vector<xla::PjRtBuffer* absl_nullable>>
  GetArgumentBuffers();

  // Marks the output nodes as materialized with `results` and their compiled
  // output shapes.
  absl::Status SetOutputNodesAsMaterialized(
      PjRtBufferPointers results,
      const absl_nullable std::shared_ptr<const std::vector<xla::Shape>>&
          output_device_shapes);

  // A human-readable name for the task. Debug use only.
  std::string name_;
  // The arguments to the compiled kernel.
  std::vector<DeviceBufferRef> arguments_;
  // The outputs of the compiled kernel.
  std::vector<DeviceBufferRef> outputs_;
  // The compiled kernel; or, more precisely, the futures for the compiled
  // kernel and any dynamic adapters.
  CompiledKernel compiled_kernel_;
  // Controls whether Execute() validates runtime argument layouts against the
  // compiled parameter layouts. Set to kSkip for fixed-shape device-only eager
  // traversals, which compile or look up the executable using the exact layouts
  // of `arguments_`.
  ArgumentLayoutValidation layout_validation_;
  // The core pinning mode of the originating Traversal, or kUnpinned for
  // pre-compiled executables.
  CorePinningMode core_pinning_mode_;
  // Optional XProf TraceMe context ID linking execution back to the enqueueing
  // thread so step grouping propagates across MaterializationWorker threads.
  std::optional<uint64_t> trace_context_id_;
  // Controls whether PJRT may donate logical inputs marked `jax.buffer_donor`.
  BufferDonationPolicy donation_policy_;
  // The parameters that the compiled kernel must not donate.
  absl::flat_hash_set<int> non_donatable_parameters_;
};

// The result of attempting to make a batch of ExecutionTasks from a list of
// deferred DeviceBufferLists.
struct MakeExecutionTasksResult {
  // All execution tasks that were successfully created.
  // These must be executed in order.
  std::vector<ExecutionTask> execution_tasks;
  // If any execution task failed to be created (typically due to a failed
  // compilation), the first error is stored here.
  absl::Status first_error = absl::OkStatus();
};

// Converts a sequence of Traversals to a sequence of ExecutionTasks.
// There will be one ExecutionTask per traversal, unless there are any
// task creation failures, in which case first_error will be set.
MakeExecutionTasksResult MakeExecutionTasks(
    std::vector<absl_nonnull std::unique_ptr<Traversal>>&& traversals,
    mlir::MLIRContext& mlir_context,
    const CompilationContext& compilation_context,
    CompilationMode compilation_mode, MaterializationReason reason);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_EXECUTION_TASK_H_
