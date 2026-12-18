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

#include "csrc/api/distributed.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "ATen/core/ivalue_inl.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/time.h"
#include "c10/core/Device.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/api/runtime_internal.h"
#include "csrc/common/device_type.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/distributed/process_group_tpu.h"
#include "torch/csrc/distributed/c10d/Backend.hpp"
#include "torch/csrc/distributed/c10d/GroupRegistry.hpp"
#include "torch/csrc/distributed/c10d/PrefixStore.hpp"
#include "torch/csrc/distributed/c10d/ProcessGroup.hpp"
#include "torch/csrc/distributed/c10d/Store.hpp"
#include "torch/csrc/distributed/c10d/TCPStore.hpp"
#include "torch/csrc/distributed/c10d/Types.hpp"
#include "torch/csrc/distributed/c10d/Work.hpp"

namespace torch_tpu {
namespace {

constexpr absl::Duration kMinStoreTimeout = absl::Milliseconds(1);
constexpr absl::Duration kMaxStoreTimeout = absl::Hours(24 * 365);

struct DistributedGroupRegistryState {
  // Serializes teardown (`pg->shutdown()`) against `Shutdown()` ->
  // `DestroyAllProcessGroups()` so `PjrtBackend::Shutdown()` cannot run while
  // an in-flight `DestroyProcessGroup()` is still shutting down a group.
  // Lock ordering: always acquire `destroy_mutex` before `mutex`.
  absl::Mutex destroy_mutex;
  absl::Mutex mutex;
  bool creating ABSL_GUARDED_BY(mutex) = false;
  absl::flat_hash_map<std::string, c10::intrusive_ptr<c10d::ProcessGroup>>
      groups ABSL_GUARDED_BY(mutex);
};

// `c10d::ProcessGroup` subclass that defaults `barrier()` to TPU device 0 when
// `BarrierOptions::device` is unset instead of falling back to an unregistered
// CPU backend for `BackendType::CUSTOM`.
class TpuProcessGroup final : public c10d::ProcessGroup {
 public:
  using c10d::ProcessGroup::ProcessGroup;

  c10::intrusive_ptr<c10d::Work> barrier(
      const c10d::BarrierOptions& opts) override {
    if (opts.device.has_value()) {
      return c10d::ProcessGroup::barrier(opts);
    }
    c10d::BarrierOptions effective_opts = opts;
    effective_opts.device = c10::Device(GetPrivateUse1DeviceType(), 0);
    return c10d::ProcessGroup::barrier(effective_opts);
  }
};

DistributedGroupRegistryState& GetGroupRegistryState() {
  static absl::NoDestructor<DistributedGroupRegistryState> state;
  return *state;
}

absl::Status ValidateOptions(const DistributedProcessGroupOptions& options) {
  if (options.group_name.empty()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                      // distributed_test.
               error::kInvalidArgument)
           << "group_name must not be empty";
  }
  if (options.group_size <= 0) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                      // distributed_test.
               error::kInvalidArgument)
           << "expected group_size > 0, got " << options.group_size;
  }
  if (options.rank < 0 || options.rank >= options.group_size) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                      // distributed_test.
               error::kInvalidArgument)
           << "expected rank in [0, " << options.group_size << "), got "
           << options.rank;
  }
  if (options.timeout < kMinStoreTimeout ||
      options.timeout > kMaxStoreTimeout ||
      options.timeout == absl::InfiniteDuration()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                      // distributed_test.
               error::kInvalidArgument)
           << "expected finite timeout in [1ms, 365d], got "
           << absl::FormatDuration(options.timeout);
  }
  return absl::OkStatus();
}

absl::StatusOr<c10::intrusive_ptr<c10d::Store>> CreateBaseStore(
    const DistributedProcessGroupOptions& options) {
  if (options.store != nullptr) {
    return options.store;
  }

  TT_ASSIGN_OR_RETURN(std::string master_addr,
                      GetRequiredEnvOnce<kMasterAddrEnvVar>());
  if (master_addr.empty()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                      // distributed_tpu_test.
               error::kInvalidArgument)
           << "the MASTER_ADDR environment variable must not be empty when "
              "creating TCPStore";
  }

  TT_ASSIGN_OR_RETURN(const int64_t master_port,
                      GetRequiredIntegerEnvOnce<kMasterPortEnvVar>());
  if (master_port <= 0 || master_port > 65535) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                      // distributed_tpu_test.
               error::kInvalidArgument)
           << "expected MASTER_PORT in [1, 65535], got " << master_port;
  }

  c10d::TCPStoreOptions tcp_opts;
  tcp_opts.port = static_cast<uint16_t>(master_port);
  tcp_opts.isServer = (options.rank == 0);
  tcp_opts.numWorkers = static_cast<size_t>(options.group_size);
  tcp_opts.waitWorkers = true;
  tcp_opts.timeout = absl::ToChronoMilliseconds(options.timeout);

  try {
    return c10::static_intrusive_pointer_cast<c10d::Store>(
        c10::make_intrusive<c10d::TCPStore>(std::move(master_addr), tcp_opts));
  } catch (const c10::Error& e) {
    return WrapPyTorchError(e, error::kUnavailable,
                            "failed to initialize c10d TCPStore");
  } catch (const std::exception& e) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API; TCPStore connect
                      // failure covered by distributed_tpu_test.
               error::kUnavailable)
           << "failed to initialize c10d TCPStore: " << e.what();
  }
}

absl::StatusOr<c10::intrusive_ptr<c10d::ProcessGroup>> CreateProcessGroup(
    const DistributedProcessGroupOptions& options,
    c10::intrusive_ptr<c10d::Store> effective_store) {
  try {
    auto backend = c10::make_intrusive<ProcessGroupTpu>(
        effective_store, options.rank, options.group_size);
    auto pg = c10::static_intrusive_pointer_cast<c10d::ProcessGroup>(
        c10::make_intrusive<TpuProcessGroup>(std::move(effective_store),
                                             options.rank, options.group_size));
    pg->setDefaultBackend(c10d::ProcessGroup::BackendType::CUSTOM);
    pg->setBackend(GetPrivateUse1DeviceType(),
                   c10d::ProcessGroup::BackendType::CUSTOM,
                   c10::static_intrusive_pointer_cast<c10d::Backend>(backend));
    pg->setGroupName(options.group_name);
    pg->setGroupDesc(options.group_name);
    return pg;
  } catch (const TtError& e) {
    return e.status();
  } catch (const c10::Error& e) {
    return WrapPyTorchError(
        e, error::kInternal,
        absl::StrCat("failed to construct ProcessGroupTpu '",
                     options.group_name, "'"));
  } catch (const std::exception& e) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Defensive catch for non-TtError
                      // exceptions from ProcessGroupTpu or c10d::ProcessGroup.
               error::kInternal)
           << "failed to construct ProcessGroupTpu '" << options.group_name
           << "': " << e.what();
  }
}

// Uses `c10d::resolve_process_group` instead of
// `c10d::is_process_group_registered` because pinned OSS PyTorch builds lack
// the latter in `c10d/GroupRegistry.hpp`.
bool IsProcessGroupRegistered(const std::string& group_name) {
  try {
    return c10d::resolve_process_group(group_name) != nullptr;
  } catch (const c10::Error&) {
    return false;
  }
}

absl::StatusOr<c10::intrusive_ptr<c10d::Store>> WrapWithPrefixStore(
    const DistributedProcessGroupOptions& options,
    c10::intrusive_ptr<c10d::Store> base_store) {
  // Wrap `base_store` in a distributed `(namespace, generation)` PrefixStore.
  // Keeping `base_store` as the wrapped underlying store preserves
  // `UnwrapPrefixStoreChain` to the shared root store for topology discovery,
  // while isolating per-group P2P/alltoall keys across groups and across
  // destroy/recreate cycles without relying on process-local counters.
  const std::string store_ns =
      options.store_prefix.empty()
          ? absl::StrCat("tt_pg/", options.group_name.size(), ":",
                         options.group_name)
          : absl::StrCat("tt_prefix/", options.store_prefix.size(), ":",
                         options.store_prefix);
  int64_t generation = 0;
  try {
    generation = base_store->add(
        absl::StrCat("tt_pg_gen:", store_ns, ":rank:", options.rank), 1);
  } catch (const c10::Error& e) {
    return WrapPyTorchError(
        e, error::kUnavailable,
        absl::StrCat("failed to allocate store generation for process group '",
                     options.group_name, "'"));
  } catch (const std::exception& e) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Defensive catch for non-c10
                      // store exceptions.
               error::kUnavailable)
           << "failed to allocate store generation for process group '"
           << options.group_name << "': " << e.what();
  }
  return c10::static_intrusive_pointer_cast<c10d::Store>(
      c10::make_intrusive<c10d::PrefixStore>(
          absl::StrCat(store_ns, "/g", generation), std::move(base_store)));
}

}  // namespace

absl::StatusOr<c10::intrusive_ptr<c10d::ProcessGroup>> InitProcessGroup(
    const DistributedProcessGroupOptions& options) {
  TT_RETURN_IF_ERROR(ValidateOptions(options));
  if (!internal::IsRuntimeInitialized()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                      // distributed_test.
               error::kFailedPrecondition)
           << "torch_tpu runtime must be initialized before calling "
              "InitProcessGroup";
  }

  DistributedGroupRegistryState& state = GetGroupRegistryState();
  {
    absl::MutexLock lock(state.mutex);
    if (state.creating) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                        // distributed_test.
                 error::kFailedPrecondition)
             << "concurrent InitProcessGroup calls are not supported; create "
                "process groups sequentially in the same order on all ranks";
    }
    if (state.groups.contains(options.group_name) ||
        IsProcessGroupRegistered(options.group_name)) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                        // distributed_test.
                 error::kAlreadyExists)
             << "process group '" << options.group_name
             << "' is already registered";
    }
    state.creating = true;
  }
  const absl::Cleanup clear_creating = [&state]() {
    absl::MutexLock lock(state.mutex);
    state.creating = false;
  };

  // Pin the runtime against concurrent Shutdown() so PJRT client reads and
  // WorldTopology() initialization stay valid during store/group creation.
  const std::optional<internal::ScopedRuntimeOperation> runtime_guard =
      internal::ScopedRuntimeOperation::TryAcquire();
  if (!runtime_guard.has_value()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Concurrent Shutdown() raced with
                      // InitProcessGroup() before ProcessGroupTpu construction.
               error::kFailedPrecondition)
           << "torch_tpu runtime must be initialized before calling "
              "InitProcessGroup";
  }

  TT_ASSIGN_OR_RETURN(c10::intrusive_ptr<c10d::Store> base_store,
                      CreateBaseStore(options));
  TT_ASSIGN_OR_RETURN(c10::intrusive_ptr<c10d::Store> effective_store,
                      WrapWithPrefixStore(options, std::move(base_store)));

  TT_ASSIGN_OR_RETURN(c10::intrusive_ptr<c10d::ProcessGroup> pg,
                      CreateProcessGroup(options, std::move(effective_store)));

  absl::Status registration_status = absl::OkStatus();
  const bool registered = internal::TryRunWithRuntimeLock(
      &DestroyAllProcessGroups,
      [&]()  // REF_CAPTURE_OK=called synchronously under runtime lock
      {
        absl::MutexLock lock(state.mutex);
        if (state.groups.contains(options.group_name) ||
            IsProcessGroupRegistered(options.group_name)) {
          registration_status = TT_ERROR(  // ERROR_COV_INFEASIBLE=Concurrent
                                           // registration race between
                                           // pre-check and registry insertion.
                                    error::kAlreadyExists)
                                << "process group '" << options.group_name
                                << "' is already registered";
          return;
        }
        try {
          c10d::register_process_group(options.group_name, pg);
        } catch (const c10::Error& e) {
          registration_status = WrapPyTorchError(
              e, error::kInternal,
              absl::StrCat("failed to register process group '",
                           options.group_name, "'"));
          return;
        } catch (const std::exception& e) {
          registration_status =
              TT_ERROR(  // ERROR_COV_INFEASIBLE=Defensive catch for c10d
                         // GroupRegistry insertion error.
                  error::kInternal)
              << "failed to register process group '" << options.group_name
              << "': " << e.what();
          return;
        }
        state.groups.emplace(options.group_name, pg);
      });
  if (!registered) {
    pg->shutdown();
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Concurrent Shutdown() raced with
                      // InitProcessGroup() before registry insertion.
               error::kFailedPrecondition)
           << "torch_tpu runtime must remain initialized while registering "
              "process group '"
           << options.group_name << "'";
  }
  if (!registration_status.ok()) {
    pg->shutdown();
    return registration_status;
  }
  return pg;
}

absl::Status DestroyProcessGroup(std::string_view group_name) {
  if (group_name.empty()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                      // distributed_test.
               error::kInvalidArgument)
           << "group_name must not be empty";
  }

  DistributedGroupRegistryState& state = GetGroupRegistryState();
  absl::MutexLock destroy_lock(state.destroy_mutex);
  c10::intrusive_ptr<c10d::ProcessGroup> pg;
  {
    absl::MutexLock lock(state.mutex);
    auto it = state.groups.find(group_name);
    if (it == state.groups.end()) {
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=C++-only API covered by
                        // distributed_test.
                 error::kNotFound)
             << "process group '" << group_name << "' was not registered";
    }
    pg = std::move(it->second);
    state.groups.erase(it);
    c10d::unregister_process_group(std::string(group_name));
  }

  if (pg != nullptr) {
    pg->shutdown();
  }
  return absl::OkStatus();
}

void DestroyAllProcessGroups() {
  DistributedGroupRegistryState& state = GetGroupRegistryState();
  absl::MutexLock destroy_lock(state.destroy_mutex);
  absl::flat_hash_map<std::string, c10::intrusive_ptr<c10d::ProcessGroup>>
      to_destroy;
  {
    absl::MutexLock lock(state.mutex);
    for (const auto& [name, unused_pg] : state.groups) {
      c10d::unregister_process_group(name);
    }
    to_destroy.swap(state.groups);
  }
  for (auto& [name, pg] : to_destroy) {
    if (pg != nullptr) {
      pg->shutdown();
    }
  }
}

}  // namespace torch_tpu
