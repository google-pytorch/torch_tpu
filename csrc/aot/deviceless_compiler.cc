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

#include "csrc/aot/deviceless_compiler.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "ATen/core/ivalue_inl.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/strings/strip.h"
#include "absl/types/span.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/aot/compatibility.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/device_type.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/distributed/process_group_tpu.h"
#include "csrc/eager/device_assignment.h"
#include "csrc/eager/prepare_traversal.h"
#include "csrc/eager/traversal.h"
#include "csrc/pjrt/pjrt_state.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Region.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "torch/csrc/distributed/c10d/Backend.hpp"
#include "torch/csrc/distributed/c10d/GroupRegistry.hpp"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "xla/client/executable_build_options.h"
#include "xla/pjrt/c_api_client/pjrt_c_api_client.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/service/device_assignment.h"

namespace torch_tpu::aot {
namespace {

size_t CountTopologyDimensions(std::string_view topology_name) {
  absl::ConsumeSuffix(&topology_name, "_twisted");
  absl::ConsumeSuffix(&topology_name, "_untwisted");
  const size_t sep = topology_name.find_last_of(":=_");
  if (sep == std::string_view::npos || sep + 1 >= topology_name.size()) {
    return 3;
  }
  const std::vector<std::string_view> dims =
      absl::StrSplit(topology_name.substr(sep + 1), 'x', absl::SkipEmpty());
  return dims.size();
}

bool IsFullWorldReplicaGroups(const mlir::DenseIntElementsAttr attr,
                              const int64_t num_partitions) {
  if (!attr) {
    return false;
  }
  const auto shaped_type =
      mlir::dyn_cast<mlir::RankedTensorType>(attr.getType());
  if (!shaped_type || shaped_type.getRank() != 2 ||
      shaped_type.getDimSize(0) != 1 ||
      shaped_type.getDimSize(1) != num_partitions) {
    return false;
  }
  std::vector<bool> seen(static_cast<size_t>(num_partitions), false);
  for (const llvm::APInt& val : attr.getValues<llvm::APInt>()) {
    const int64_t partition = val.getSExtValue();
    if (partition < 0 || partition >= num_partitions ||
        seen[static_cast<size_t>(partition)]) {
      return false;
    }
    seen[static_cast<size_t>(partition)] = true;
  }
  return absl::c_all_of(seen, [](const bool v) { return v; });
}

bool IsShardingAttributeName(const llvm::StringRef name) {
  return name == "mhlo.sharding" || name == "sharding" ||
         name == "in_shardings" || name == "out_shardings" ||
         name.starts_with("sdy.");
}

std::string NormalizeDevicelessTopologyName(
    const std::string_view topology_name) {
  // TorchTPU's `torch.tpu.get_device_properties().name` uses canonical display
  // names (`TPU v7`, `TPU v8i`, `TPU v8t`), whereas XLA's topology parser
  // (`TpuVersionAndVariantFromExternalName`) expects `TPU7x`, `TPU8i`, `TPU8t`.
  struct PrefixMapping {
    std::string_view canonical;
    std::string_view xla_external;
  };
  constexpr PrefixMapping kMappings[] = {
      {"TPU v7", "TPU7x"},
      {"TPU v8i", "TPU8i"},
      {"TPU v8t", "TPU8t"},
  };
  for (const PrefixMapping& mapping : kMappings) {
    if (!absl::StartsWith(topology_name, mapping.canonical)) {
      continue;
    }
    const std::string_view rest =
        topology_name.substr(mapping.canonical.size());
    if (rest.empty() || rest[0] == ':' || rest[0] == '=' || rest[0] == '_') {
      return absl::StrCat(mapping.xla_external, rest);
    }
  }
  return std::string(topology_name);
}

bool HasDisallowedShardingAttr(const mlir::DictionaryAttr dict) {
  if (!dict) {
    return false;
  }
  return absl::c_any_of(dict, [](const mlir::NamedAttribute& attr) {
    return IsShardingAttributeName(attr.getName().strref());
  });
}

bool HasDisallowedShardingAttrs(mlir::Operation* const op) {
  if (absl::c_any_of(op->getAttrs(), [](const mlir::NamedAttribute& attr) {
        return IsShardingAttributeName(attr.getName().strref());
      })) {
    return true;
  }
  auto func = mlir::dyn_cast<mlir::func::FuncOp>(op);
  if (!func) {
    return false;
  }
  for (unsigned i = 0; i < func.getNumArguments(); ++i) {
    if (HasDisallowedShardingAttr(func.getArgAttrDict(i))) {
      return true;
    }
  }
  for (unsigned i = 0; i < func.getNumResults(); ++i) {
    if (HasDisallowedShardingAttr(func.getResultAttrDict(i))) {
      return true;
    }
  }
  return false;
}

bool IsAllowlistedDialect(mlir::Operation* const op) {
  const llvm::StringRef ns = op->getName().getDialectNamespace();
  return ns == "builtin" || ns == "func" || ns == "stablehlo" || ns == "chlo";
}

bool IsCommutativeBinaryReducer(mlir::Region& computation) {
  if (!computation.hasOneBlock()) {
    return false;
  }
  mlir::Block& block = computation.front();
  if (block.getNumArguments() != 2 || block.getOperations().empty()) {
    return false;
  }
  auto it = block.begin();
  mlir::Operation* const first_op = &(*it++);
  if (it == block.end()) {
    return false;
  }
  mlir::Operation* const second_op = &(*it++);
  if (it != block.end()) {
    return false;
  }
  auto return_op = mlir::dyn_cast<mlir::stablehlo::ReturnOp>(second_op);
  if (!return_op || return_op.getNumOperands() != 1 ||
      first_op->getNumResults() != 1 ||
      return_op.getOperand(0) != first_op->getResult(0) ||
      first_op->getNumOperands() != 2) {
    return false;
  }
  if (!mlir::isa<mlir::stablehlo::AddOp, mlir::stablehlo::MulOp,
                 mlir::stablehlo::MinOp, mlir::stablehlo::MaxOp,
                 mlir::stablehlo::AndOp, mlir::stablehlo::OrOp,
                 mlir::stablehlo::XorOp>(first_op)) {
    return false;
  }
  const mlir::Value lhs = block.getArgument(0);
  const mlir::Value rhs = block.getArgument(1);
  return (first_op->getOperand(0) == lhs && first_op->getOperand(1) == rhs) ||
         (first_op->getOperand(0) == rhs && first_op->getOperand(1) == lhs);
}

absl::StatusOr<std::vector<int64_t>>  // INT_VEC_OK
MapDeviceIdsToWorldRanks(const absl::Span<const int64_t> device_ids,
                         const absl::Span<const int64_t> ordered_device_ids) {
  absl::flat_hash_map<int64_t, int64_t> dev_to_rank;
  dev_to_rank.reserve(ordered_device_ids.size());
  for (size_t r = 0; r < ordered_device_ids.size(); ++r) {
    dev_to_rank.emplace(ordered_device_ids[r], static_cast<int64_t>(r));
  }
  std::vector<int64_t> partition_world_ranks;  // INT_VEC_OK
  partition_world_ranks.reserve(device_ids.size());
  for (const int64_t dev_id : device_ids) {
    const auto it = dev_to_rank.find(dev_id);
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Device assignment comes from
                   // topo_info.ordered_device_ids.
        it != dev_to_rank.end(), error::kInternal)
        << "compiled device ID " << dev_id
        << " not found in deviceless topology device list";
    partition_world_ranks.push_back(it->second);
  }
  return partition_world_ranks;
}

}  // namespace

bool IsDeviceAssignmentPermutationInvariant(mlir::ModuleOp module,
                                            const int64_t num_partitions) {
  if (num_partitions <= 1) {
    return true;
  }
  return !module
              .walk([num_partitions](mlir::Operation* const op) {
                if (!IsAllowlistedDialect(op) ||
                    HasDisallowedShardingAttrs(op)) {
                  return mlir::WalkResult::interrupt();
                }
                if (auto all_reduce =
                        mlir::dyn_cast<mlir::stablehlo::AllReduceOp>(op)) {
                  const auto replica_groups =
                      mlir::dyn_cast_or_null<mlir::DenseIntElementsAttr>(
                          all_reduce.getReplicaGroups());
                  if (!all_reduce.getUseGlobalDeviceIds() ||
                      !IsFullWorldReplicaGroups(replica_groups,
                                                num_partitions) ||
                      !IsCommutativeBinaryReducer(
                          all_reduce.getComputation()) ||
                      op->hasAttr("source_target_pairs")) {
                    return mlir::WalkResult::interrupt();
                  }
                  return mlir::WalkResult::advance();
                }
                if (mlir::isa<mlir::stablehlo::ReplicaIdOp,
                              mlir::stablehlo::PartitionIdOp,
                              mlir::stablehlo::AllGatherOp,
                              mlir::stablehlo::ReduceScatterOp,
                              mlir::stablehlo::AllToAllOp,
                              mlir::stablehlo::CollectivePermuteOp,
                              mlir::stablehlo::CollectiveBroadcastOp,
                              mlir::stablehlo::SendOp, mlir::stablehlo::RecvOp,
                              mlir::stablehlo::CustomCallOp>(op) ||
                    op->hasAttr("replica_groups") ||
                    op->hasAttr("source_target_pairs")) {
                  return mlir::WalkResult::interrupt();
                }
                return mlir::WalkResult::advance();
              })
              .wasInterrupted();
}

absl::StatusOr<std::unique_ptr<xla::PjRtTopologyDescription>>
CreateDevicelessTpuTopology(const std::string_view topology_name) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Validated by Python caller; covered in
                 // deviceless_compiler_test.cc.
      !topology_name.empty(), error::kInvalidArgument)
      << "target_topology must not be empty";

  TT_RETURN_IF_ERROR(PjrtBackend::EnsurePjrtPluginInitialized(
      "tpu", PjrtPluginInitMode::kDevicelessCompilation));

  const std::string normalized_topology =
      NormalizeDevicelessTopologyName(topology_name);
  absl::flat_hash_map<std::string, xla::PjRtValueType> create_options;
  const std::vector<int64_t> chips_per_host_bounds =  // INT_VEC_OK
      CountTopologyDimensions(normalized_topology) == 4
          ? std::vector<int64_t>{1, 1, 1, 1}  // INT_VEC_OK
          : std::vector<int64_t>{1, 1, 1};    // INT_VEC_OK
  create_options.emplace("chips_per_host_bounds", chips_per_host_bounds);
  create_options.emplace("enhanced_barrier_enabled", false);

  return WrapXlaError(
      xla::GetCApiTopology("tpu", normalized_topology, create_options),
      "failed to create deviceless TPU topology");
}

absl::StatusOr<DevicelessTopologyInfo> ResolveDevicelessTopologyInfo(
    const xla::PjRtTopologyDescription& topology) {
  TT_ASSIGN_OR_RETURN(RuntimeCompatibilityInfo compat,
                      CollectTopologyCompatibilityInfo(topology));

  std::vector<std::unique_ptr<const xla::PjRtDeviceDescription>> devices =
      topology.DeviceDescriptions();
  absl::c_sort(devices, [](const auto& a, const auto& b) {
    if (a->process_index() != b->process_index()) {
      return a->process_index() < b->process_index();
    }
    return a->id() < b->id();
  });
  if (IsSingleDevice4DTensorNodeTopology(topology) && devices.size() > 1) {
    devices.resize(1);
  }

  std::vector<PjRtDeviceAttributes> device_attrs;
  device_attrs.reserve(devices.size());
  DevicelessTopologyInfo info;
  info.compatibility = std::move(compat);
  info.ordered_device_ids.reserve(devices.size());
  for (const auto& dev : devices) {
    info.ordered_device_ids.push_back(dev->id());
    device_attrs.push_back(ExtractPjRtDeviceAttributes(*dev));
  }
  info.rank_to_topo_order = ComputeRankToTopologyOrder(device_attrs);
  return info;
}

absl::StatusOr<DevicelessTopologyInfo> ResolveDevicelessTopologyInfo(
    const std::string_view topology_name) {
  TT_ASSIGN_OR_RETURN(
      const std::unique_ptr<xla::PjRtTopologyDescription> topology,
      CreateDevicelessTpuTopology(topology_name));
  return ResolveDevicelessTopologyInfo(*topology);
}

absl::StatusOr<ScopedDevicelessProcessGroups>
ScopedDevicelessProcessGroups::Create(
    const std::string_view topology_name,
    const absl::Span<const DevicelessProcessGroupSpec> specs) {
  static std::atomic<uint64_t> next_scope_id{1};

  ScopedDevicelessProcessGroups guard;
  if (specs.empty()) {
    return guard;
  }
  TT_ASSIGN_OR_RETURN(const DevicelessTopologyInfo topo_info,
                      ResolveDevicelessTopologyInfo(topology_name));

  const uint64_t scope_id =
      next_scope_id.fetch_add(1, std::memory_order_relaxed);
  struct BuiltGroup {
    std::string public_name;
    std::string private_name;
    c10::intrusive_ptr<c10d::ProcessGroup> pg;
  };
  std::vector<BuiltGroup> built_groups;
  built_groups.reserve(specs.size());
  absl::flat_hash_set<std::string_view> seen_group_names;
  for (size_t idx = 0; idx < specs.size(); ++idx) {
    const DevicelessProcessGroupSpec& spec = specs[idx];
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal helper invariant; validated
                   // by c10d GroupName.
        !spec.group_name.empty(), error::kInvalidArgument)
        << "deviceless process group name must not be empty";
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal helper invariant; callers
                   // deduplicate group names by c10d GroupName.
        seen_group_names.insert(spec.group_name).second,
        error::kInvalidArgument)
        << "duplicate deviceless process group name '" << spec.group_name
        << "'";
    TT_ASSIGN_OR_RETURN(
        c10::intrusive_ptr<ProcessGroupTpu> backend,
        ProcessGroupTpu::CreateForDevicelessCompilation(
            /*rank=*/0, spec.member_world_ranks,
            spec.subgroup_member_world_ranks, topo_info.ordered_device_ids,
            topo_info.rank_to_topo_order));
    const std::string private_name =
        absl::StrCat("__tt_deviceless_pg_", scope_id, "_", idx);
    auto pg = c10::make_intrusive<c10d::ProcessGroup>(
        /*rank=*/0, static_cast<int>(spec.member_world_ranks.size()));
    pg->setDefaultBackend(c10d::ProcessGroup::BackendType::CUSTOM);
    pg->setBackend(
        GetPrivateUse1DeviceType(), c10d::ProcessGroup::BackendType::CUSTOM,
        c10::static_intrusive_pointer_cast<c10d::Backend>(std::move(backend)));
    pg->setGroupName(private_name);
    pg->setGroupDesc(spec.group_name);
    built_groups.push_back({.public_name = spec.group_name,
                            .private_name = private_name,
                            .pg = std::move(pg)});
  }

  // Register only trace-private names so existing public c10d registrations
  // remain untouched and concurrently visible to other threads. Uses only
  // `register_process_group`/`unregister_process_group` (available on PyTorch
  // 2.11+) and never calls `is_process_group_registered`.
  guard.registered_groups_.reserve(built_groups.size());
  guard.public_to_private_names_.reserve(built_groups.size());
  try {
    for (auto& [public_name, private_name, pg] : built_groups) {
      c10d::register_process_group(private_name, pg);
      guard.public_to_private_names_.emplace(std::move(public_name),
                                             private_name);
      guard.registered_groups_.push_back(
          {.private_name = std::move(private_name),
           .deviceless = std::move(pg)});
    }
  } catch (const c10::Error& ex) {
    guard.Restore();
    return WrapPyTorchError(  // ERROR_COV_INFEASIBLE=Trace-private names are
                              // unique per scope_id.
        ex, error::kInternal,
        "failed to register trace-private deviceless process group");
  } catch (const std::exception& ex) {
    guard.Restore();
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Trace-private names are unique per
                      // scope_id.
               error::kInternal)
           << "failed to register trace-private deviceless process group: "
           << ex.what();
  } catch (...) {
    guard.Restore();
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Trace-private names are unique per
                      // scope_id.
               error::kInternal)
           << "failed to register trace-private deviceless process group";
  }

  return guard;
}

std::optional<std::string_view>
ScopedDevicelessProcessGroups::ResolvePrivateGroupName(
    const std::string_view public_name) const {
  const auto it = public_to_private_names_.find(public_name);
  if (it == public_to_private_names_.end()) {
    return std::nullopt;
  }
  return it->second;
}

void ScopedDevicelessProcessGroups::Restore() noexcept {
  if (registered_groups_.empty()) {
    return;
  }
  for (auto it = registered_groups_.rbegin(); it != registered_groups_.rend();
       ++it) {
    try {
      c10d::unregister_process_group(it->private_name);
    } catch (...) {
      // Destructor / rollback path must never throw.
    }
  }
  registered_groups_.clear();
  public_to_private_names_.clear();
}

absl::StatusOr<DevicelessCompiledExecutable> CompileMlirForTopology(
    const xla::PjRtTopologyDescription& topology,
    xla::MaybeOwningMlirModule module, xla::CompileOptions compile_options) {
  ApplyTupleArgumentsIfNeeded(module.mlir_module(), compile_options);

  const xla::PjRtTopologyDescription* target_topology = &topology;
  std::optional<xla::PjRtDeviceDimensions> subslice_origin;
  std::optional<xla::PjRtDeviceDimensions> subslice_bounds;
  TT_ASSIGN_OR_RETURN(std::optional<TopologySubslice> subslice,
                      MaybeMakeSubsliceFromTopology(topology, compile_options));
  if (subslice.has_value()) {
    compile_options.executable_build_options.set_device_assignment(
        subslice->device_assignment);
    target_topology = subslice->topology.get();
    subslice_origin = subslice->origin;
    subslice_bounds = subslice->bounds;
  }

  std::vector<int64_t> fallback_device_assignment;  // INT_VEC_OK
  if (compile_options.executable_build_options.has_device_assignment()) {
    fallback_device_assignment = FlattenDeviceAssignment(
        compile_options.executable_build_options.device_assignment());
  }
  const int64_t num_partitions =
      compile_options.executable_build_options.has_device_assignment()
          ? compile_options.executable_build_options.device_assignment()
                .computation_count()
          : 1;
  const bool permutation_invariant = IsDeviceAssignmentPermutationInvariant(
      module.mlir_module(), num_partitions);

  absl::StatusOr<xla::PjRtExecutableRef> compiled_exec;
  // Temporarily strip `${RANK}`-containing flag tokens from `XLA_FLAGS` under
  // `env_vars`'s shared mutex so XLA's one-time flag parsing inside
  // `PjRtCompile` preserves unrelated flags without aborting on unexpanded
  // rank-templated paths or racing with `EnsureRankIsExpandedInEnvVars()`.
  RunWithSanitizedDevicelessXlaFlags(
      [&] {  // REF_CAPTURE_OK=called synchronously
        compiled_exec = WrapXlaError(
            xla::PjRtCompile(std::move(compile_options), std::move(module),
                             *target_topology, /*client=*/nullptr),
            "failed deviceless PJRT compilation");
      });
  TT_ASSIGN_OR_RETURN(const xla::PjRtExecutableRef executable,
                      std::move(compiled_exec));
  TT_ASSIGN_OR_RETURN(DevicelessCompiledExecutable compiled_result,
                      internal::ExtractDevicelessCompiledExecutable(
                          *executable, std::move(fallback_device_assignment)));
  compiled_result.subslice_origin = std::move(subslice_origin);
  compiled_result.subslice_bounds = std::move(subslice_bounds);
  compiled_result.device_assignment_permutation_invariant =
      permutation_invariant;
  return compiled_result;
}

absl::StatusOr<DevicelessCompileResult> TraverseAndCompileDeviceless(
    const std::vector<at::Tensor>& result_tensors,
    const std::vector<at::Tensor>& argument_tensors,
    const std::string_view target_topology,
    const DevicelessCompileOptions& options) {
  TT_ASSIGN_OR_RETURN(
      PreparedTraversal prepared,
      PrepareTraversalFromTensors(result_tensors, argument_tensors,
                                  /*donated_inputs=*/{}));
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Internal FX callers allocate distinct
                 // placeholder/cloned argument tensors; covered in
                 // deviceless_compiler_test.cc.
      !prepared.has_duplicates, error::kInvalidArgument)
      << "duplicate or aliased argument tensors are not supported during "
         "deviceless compilation";
  std::unique_ptr<Traversal> traversal = std::move(prepared.traversal);

  TT_ASSIGN_OR_RETURN(
      const std::unique_ptr<xla::PjRtTopologyDescription> topology,
      CreateDevicelessTpuTopology(target_topology));
  TT_ASSIGN_OR_RETURN(DevicelessTopologyInfo topo_info,
                      ResolveDevicelessTopologyInfo(*topology));

  TT_ASSIGN_OR_RETURN(DeviceAssignment resolved_da,
                      traversal->ResolveDeviceAssignment());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Valid PJRT topologies always expose
                 // at least one device.
      !topo_info.ordered_device_ids.empty(), error::kInternal)
      << "deviceless topology returned no devices";
  const bool has_collectives = !resolved_da.local.empty();

  TT_ASSIGN_OR_RETURN(
      ContextedModule contexted_module,
      ContextedModule::Make(
          [&]  // REF_CAPTURE_OK=called synchronously
          (mlir::MLIRContext& mlir_context)
              -> absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> {
            return traversal->BuildMlirModule(
                mlir_context, /*use_stablehlo_bounds=*/false,
                /*donated_inputs=*/{}, options.module_name,
                /*argument_layouts=*/{});
          }),
      _.SetPrepend() << "failed to build MLIR module: ");
  contexted_module.set_device_assignment(std::move(resolved_da));

  // Compile collective-free single-chip programs as portable so they can load
  // and execute on any chip in a live single- or multi-chip runtime.
  TT_ASSIGN_OR_RETURN(
      UniqueCompileOptions compile_options,
      has_collectives
          ? MakeDevicelessTpuCompileOptions(
                options.compilation_mode,
                contexted_module.device_assignment().local)
          : MakePortableDevicelessTpuCompileOptions(options.compilation_mode));
  TT_ASSIGN_OR_RETURN(
      DevicelessCompiledExecutable compiled,
      CompileMlirForTopology(*topology,
                             xla::MaybeOwningMlirModule(contexted_module.get()),
                             std::move(*compile_options)));

  std::vector<int64_t> partition_world_ranks;  // INT_VEC_OK
  if (has_collectives) {
    // For deviceless subslices, `compiled.device_assignment` holds
    // subslice-local device IDs while `contexted_module.device_assignment()`
    // retains the pre-subslice topology device IDs needed to map partitions
    // back to virtual world ranks.
    const absl::Span<const int64_t> global_device_assignment =
        compiled.subslice_bounds.has_value()
            ? absl::MakeConstSpan(contexted_module.device_assignment().local)
            : absl::MakeConstSpan(compiled.device_assignment);
    TT_ASSIGN_OR_RETURN(partition_world_ranks,
                        MapDeviceIdsToWorldRanks(global_device_assignment,
                                                 topo_info.ordered_device_ids));
  }

  absl_nullable std::shared_ptr<ContextedModule> out_module = nullptr;
  if (options.build_mlir_module) {
    out_module = std::make_shared<ContextedModule>(std::move(contexted_module));
  }

  return DevicelessCompileResult{
      .module = std::move(out_module),
      .executable = std::move(compiled),
      .partition_world_ranks = std::move(partition_world_ranks),
      .compatibility = std::move(topo_info.compatibility),
  };
}

}  // namespace torch_tpu::aot

namespace torch_tpu::internal {

absl::StatusOr<aot::DevicelessCompiledExecutable>
ExtractDevicelessCompiledExecutable(
    const xla::PjRtExecutableInterface& executable,
    std::vector<int64_t> fallback_device_assignment) {  // INT_VEC_OK
  TT_ASSIGN_OR_RETURN(std::string serialized,
                      WrapXlaError(executable.SerializeExecutable(),
                                   "failed to serialize deviceless PJRT "
                                   "executable"));

  std::vector<int64_t> device_assignment =  // INT_VEC_OK
      std::move(fallback_device_assignment);
  if (const absl::StatusOr<xla::CompileOptions> compiled_opts =
          executable.GetCompileOptions();
      compiled_opts.ok() &&
      compiled_opts->executable_build_options.has_device_assignment()) {
    device_assignment = FlattenDeviceAssignment(
        compiled_opts->executable_build_options.device_assignment());
  }

  return aot::DevicelessCompiledExecutable{
      .serialized_executable = std::move(serialized),
      .device_assignment = std::move(device_assignment),
  };
}

}  // namespace torch_tpu::internal
