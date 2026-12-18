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

#ifndef TORCH_TPU_CSRC_AOT_DEVICELESS_COMPILER_H_
#define TORCH_TPU_CSRC_AOT_DEVICELESS_COMPILER_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/base/attributes.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/aot/compatibility.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/distributed/types.h"
#include "mlir/IR/BuiltinOps.h"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu::aot {

// Resolved compatibility and physical/process-order topology metadata for a
// target TPU topology without acquiring hardware or initializing PjrtBackend.
struct DevicelessTopologyInfo {
  RuntimeCompatibilityInfo compatibility;
  // Logical device IDs ordered by `(process_index, id)` (matching live
  // `CLOUD_TPU_TASK_ID = rank` process mapping).
  std::vector<int64_t> ordered_device_ids;  // INT_VEC_OK
  // Physical topology order per rank as returned by
  // `ComputeRankToTopologyOrder`.
  std::vector<int64_t> rank_to_topo_order;  // INT_VEC_OK
};

// Creates a deviceless PJRT TPU topology description configured with
// TorchTPU's single-device-per-process host bounds and barrier settings.
absl::StatusOr<std::unique_ptr<xla::PjRtTopologyDescription>>
CreateDevicelessTpuTopology(std::string_view topology_name);

// Resolves compatibility metadata and rank/device ordering from `topology`.
absl::StatusOr<DevicelessTopologyInfo> ResolveDevicelessTopologyInfo(
    const xla::PjRtTopologyDescription& topology);

// Resolves compatibility metadata and rank/device ordering for `topology_name`.
absl::StatusOr<DevicelessTopologyInfo> ResolveDevicelessTopologyInfo(
    std::string_view topology_name);

// Specification for a hardware-free `ProcessGroupTpu` installed during
// deviceless FX tracing and MLIR lowering.
struct DevicelessProcessGroupSpec {
  std::string group_name;
  DeviceGroup member_world_ranks;
  DeviceGroupList subgroup_member_world_ranks;
};

// RAII guard that registers trace-private, hardware-free `ProcessGroupTpu`
// instances in `c10d` for deviceless tracing/lowering without mutating or
// removing any existing public process-group registrations.
class ScopedDevicelessProcessGroups {
 public:
  static absl::StatusOr<ScopedDevicelessProcessGroups> Create(
      std::string_view topology_name,
      absl::Span<const DevicelessProcessGroupSpec> specs);

  ScopedDevicelessProcessGroups() = default;
  ScopedDevicelessProcessGroups(const ScopedDevicelessProcessGroups&) = delete;
  ScopedDevicelessProcessGroups& operator=(
      const ScopedDevicelessProcessGroups&) = delete;
  ScopedDevicelessProcessGroups(ScopedDevicelessProcessGroups&& other) noexcept
      : registered_groups_(std::move(other.registered_groups_)),
        public_to_private_names_(std::move(other.public_to_private_names_)) {
    other.registered_groups_.clear();
    other.public_to_private_names_.clear();
  }
  ScopedDevicelessProcessGroups& operator=(
      ScopedDevicelessProcessGroups&& other) noexcept {
    if (this != &other) {
      Restore();
      registered_groups_ = std::move(other.registered_groups_);
      public_to_private_names_ = std::move(other.public_to_private_names_);
      other.registered_groups_.clear();
      other.public_to_private_names_.clear();
    }
    return *this;
  }
  ~ScopedDevicelessProcessGroups() noexcept { Restore(); }

  // Map from logical public group names (as written to `tpu_manifest.json`) to
  // the trace-private `c10d` names registered by this guard.
  [[nodiscard]] const absl::flat_hash_map<std::string, std::string>&
  public_to_private_names() const {
    return public_to_private_names_;
  }

  // Returns the trace-private `c10d` name for `public_name`, or `std::nullopt`
  // if `public_name` is not owned by this guard. The returned
  // `std::string_view` points into internal storage owned by this guard and is
  // invalidated when the guard is destroyed, moved from, or `Restore()` is
  // called.
  [[nodiscard]] std::optional<std::string_view> ResolvePrivateGroupName(
      std::string_view public_name) const ABSL_ATTRIBUTE_LIFETIME_BOUND;

  void Restore() noexcept;

 private:
  struct RegisteredGroup {
    std::string private_name;
    c10::intrusive_ptr<c10d::ProcessGroup> deviceless;
  };

  std::vector<RegisteredGroup> registered_groups_;
  absl::flat_hash_map<std::string, std::string> public_to_private_names_;
};

// Output of offline deviceless PJRT compilation of an MLIR module.
struct DevicelessCompiledExecutable {
  std::string serialized_executable;
  std::vector<int64_t> device_assignment;  // INT_VEC_OK
  std::optional<xla::PjRtDeviceDimensions> subslice_origin;
  std::optional<xla::PjRtDeviceDimensions> subslice_bounds;
  bool device_assignment_permutation_invariant = false;
};

// Returns whether executing `module` across `num_partitions` devices produces
// identical per-rank semantics under any bijection of partition indices
// (e.g. full-world `stablehlo.all_reduce` without order-sensitive collectives,
// IDs, shardings, or custom calls).
[[nodiscard]] bool IsDeviceAssignmentPermutationInvariant(
    mlir::ModuleOp module, int64_t num_partitions);

// Compiles an MLIR module against `topology` without a live `PjRtClient` or TPU
// hardware, including subslice extraction when `compile_options` targets a
// contiguous axis-aligned sub-mesh.
absl::StatusOr<DevicelessCompiledExecutable> CompileMlirForTopology(
    const xla::PjRtTopologyDescription& topology,
    xla::MaybeOwningMlirModule module, xla::CompileOptions compile_options);

// Options controlling offline deviceless traversal and compilation.
struct DevicelessCompileOptions {
  CompilationMode compilation_mode = CompilationMode::kFastRuntime;
  bool build_mlir_module = false;
  std::optional<std::string> module_name;
};

// Output of deviceless traversal and offline PJRT compilation from traced FX
// tensors.
struct DevicelessCompileResult {
  absl_nullable std::shared_ptr<ContextedModule> module;
  DevicelessCompiledExecutable executable;
  // Virtual world rank assigned to each partition in the compiled executable
  // (using the pre-subslice component device assignment for deviceless
  // subslices so callers can derive partition_replica_groups).
  std::vector<int64_t> partition_world_ranks;  // INT_VEC_OK
  RuntimeCompatibilityInfo compatibility;
};

// Traverses deferred ops from `result_tensors` back to `argument_tensors`,
// lowers to StableHLO MLIR, and compiles offline against `target_topology`
// without initializing `PjrtBackend`.
absl::StatusOr<DevicelessCompileResult> TraverseAndCompileDeviceless(
    const std::vector<at::Tensor>& result_tensors,
    const std::vector<at::Tensor>& argument_tensors,
    std::string_view target_topology,
    const DevicelessCompileOptions& options = {});

}  // namespace torch_tpu::aot

namespace torch_tpu::internal {

// Serializes `executable` and extracts its effective device assignment,
// falling back to `fallback_device_assignment` when `GetCompileOptions()` is
// unavailable.
absl::StatusOr<aot::DevicelessCompiledExecutable>
ExtractDevicelessCompiledExecutable(
    const xla::PjRtExecutableInterface& executable,
    std::vector<int64_t> fallback_device_assignment);  // INT_VEC_OK

}  // namespace torch_tpu::internal

#endif  // TORCH_TPU_CSRC_AOT_DEVICELESS_COMPILER_H_
