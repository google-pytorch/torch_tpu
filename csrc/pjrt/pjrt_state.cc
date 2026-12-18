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

#include "csrc/pjrt/pjrt_state.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "csrc/common/contain.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/discovery.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/environment.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/tpu_hardware.h"
#include "csrc/common/utils.h"
#include "csrc/distributed/slicebuilder/discovery.h"
#include "csrc/pjrt/pjrt_client.h"
#include "tsl/profiler/lib/profiler_factory.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "xla/backends/profiler/plugin/plugin_tracer.h"  // IWYU pragma: keep for xla::profiler::PluginTracer
#include "xla/backends/profiler/plugin/profiler_c_api.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/pjrt/c/pjrt_c_api.h"
#include "xla/pjrt/c/pjrt_c_api_helpers.h"
#include "xla/pjrt/c/pjrt_c_api_profiler_extension.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/pjrt_api.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/plugin/plugin_names.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

// Creates a PluginTracer instance to collect TPU profile metrics.
// Returns nullptr in environments where libtpu is statically linked to prevent
// TSL global mutex deadlocks.
std::unique_ptr<tsl::profiler::ProfilerInterface> absl_nullable
CreateTpuProfiler(const PLUGIN_Profiler_Api* absl_nonnull profiler_api,
                  const tensorflow::ProfileOptions& opts) {
#if TT_IS_INTERNAL_TORCH_TPU
  // In Google-internal TorchTPU builds, libtpu is linked statically into the
  // torch_tpu binary. When the framework starts tracing, it calls
  // `tsl::profiler::CreateProfilers`, which acquires a global non-recursive
  // mutex in TSL.
  //
  // 1. Framework acquires Global Mutex A.
  // 2. Calls this factory lambda to create `PluginTracer`.
  // 3. `PluginTracer` constructor calls libtpu.
  // 4. libtpu attempts to initialize its own profilers by calling
  //    `tsl::profiler::CreateProfilers` again (nested call).
  // 5. The nested call tries to acquire Global Mutex A and deadlocks!
  //
  // This is not a problem when libtpu is linked dynamically, in which case
  // the dynamic library has its own copy of the TSL global mutex.
  //
  // Since we cannot modify TSL (to make it re-entrant safe or using
  // recursive mutexes) and we cannot modify libtpu (to stop it
  // from calling out), the only safe solution in this statically-linked
  // environment is to SKIP creating the `PluginTracer`.
  //
  // TODO(b/549484939): Remove this workaround when libtpu is no longer linked
  // statically.
  ABSL_LOG(WARNING)
      << "Skipping PluginTracer when libtpu is statically linked to avoid "
         "shared TSL mutex deadlock.";
  return nullptr;
#else
  return std::make_unique<xla::profiler::PluginTracer>(profiler_api, opts);
#endif
}

// Dynamically discovers the PJRT Profiler Extension within the given plugin
// and registers the factory to collect performance metrics
void MaybeRegisterProfiler(std::string_view plugin_name) {
  // Retrieve the core PJRT C-API interface for this plugin (e.g. libtpu).
  absl::StatusOr<const PJRT_Api*> api = pjrt::PjrtApi(plugin_name);
  if (!api.ok() || *api == nullptr) {
    return;
  }

  // Attempt to discover the standard PJRT Profiler Extension within the plugin.
  auto* profiler_ext = pjrt::FindExtension<PJRT_Profiler_Extension>(
      *api, PJRT_Extension_Type::PJRT_Extension_Type_Profiler);
  if (profiler_ext == nullptr || profiler_ext->profiler_api == nullptr) {
    ABSL_VLOG(1) << "PJRT Profiler Extension not found for plugin: "
                 << plugin_name;
    return;
  }

  // Ensure that the profiler factory is registered exactly once per process,
  // even if multiple client initializations occur concurrently.
  static const bool factory_registered = [profiler_ext]() {
    const PLUGIN_Profiler_Api* profiler_api = profiler_ext->profiler_api;
    tsl::profiler::RegisterProfilerFactory(
        [profiler_api](const tensorflow::ProfileOptions& opts) {
          return CreateTpuProfiler(profiler_api, opts);
        });
    return true;
  }();
  static_cast<void>(factory_registered);  // VOID_CAST_OK=dummy result.
}

std::optional<int64_t> GetIntAttribute(
    const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>&
        attributes,
    const std::string_view key) {
  if (const auto it = attributes.find(key); it != attributes.end()) {
    if (const auto* const val = std::get_if<int64_t>(&it->second)) {
      return *val;
    }
  }
  return std::nullopt;
}

std::optional<std::vector<int64_t>> GetIntVecAttribute(  // INT_VEC_OK
    const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>&
        attributes,
    const std::string_view key) {
  if (const auto it = attributes.find(key); it != attributes.end()) {
    if (const auto* const val =
            std::get_if<std::vector<int64_t>>(&it->second)) {  // INT_VEC_OK
      return *val;
    }
  }
  return std::nullopt;
}

// Sets SKIP_MEGASCALE_PJRT_CLIENT if the device belongs to a MegaScale client
// (only those publish `slice_index`), so that later PJRT clients in this
// process, e.g. JAX's for Pallas, skip MegaScale. A second MegaScale client
// would redo slice discovery, which the coordinator rejects. The variable is
// never unset, since any later MegaScale client would fail the same way.
void MaybeSkipMegascaleForLaterClients(
    const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>&
        device_attributes) {
  if (!device_attributes.contains("slice_index")) {
    return;
  }
  SafeSetEnv<kSkipMegascalePjrtClientEnvVar>("true");
  ABSL_LOG(INFO) << "TorchTPU owns the MegaScale PJRT client; set "
                 << kSkipMegascalePjrtClientEnvVar
                 << " so that later PJRT clients in this process skip "
                    "MegaScale.";
}

}  // namespace

absl::StatusOr<xla::Layout> DefaultLayoutCache::Get(
    xla::PjRtClient& client, const xla::PrimitiveType element_type,
    const absl::Span<const int64_t> dims) {
  {
    absl::ReaderMutexLock lock(mu_);
    if (const auto it =
            layouts_.find(KeyView{.element_type = element_type, .dims = dims});
        it != layouts_.end()) {
      return it->second;
    }
  }
  TT_ASSIGN_OR_RETURN(xla::Layout layout,
                      client.GetDefaultLayout(element_type, dims));
  absl::MutexLock lock(mu_);
  // The cache is very unlikely to fill up. If it does, one client query is
  // quite cheap. Clearing also keeps lookups read-only so they can share `mu_`.
  // An LRU policy would have to write on every hit.
  if (static_cast<int64_t>(layouts_.size()) >= max_entries_) {
    layouts_.clear();
  }
  layouts_.emplace(Key{.element_type = element_type,
                       .dims = Dimensions(dims.begin(), dims.end())},
                   layout);
  return layout;
}

void DefaultLayoutCache::Clear() {
  absl::MutexLock lock(mu_);
  layouts_.clear();
}

PjrtBackend& PjrtBackend::GetInstance() {
  static absl::NoDestructor<PjrtBackend> instance;
  return *instance;
}

void PjrtBackend::SetPjRtInitializationOptions(
    const PjRtInitializationOptions& options) {
  bad_fork_checker_.store(options.bad_fork_checker, std::memory_order_relaxed);
  on_initialized_hook_.store(options.on_initialized_hook,
                             std::memory_order_relaxed);
  absl::MutexLock lock(mutex_);
  options_ = options;
}

absl::Status PjrtBackend::EnsureInitialized() {
  if (IsInBadFork()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=covered in C++ pjrt_init_test.
               error::kFailedPrecondition)
           << "cannot access or re-initialize TPU in a forked subprocess. "
           << "To use TPU with multiprocessing, you must use the 'spawn' "
           << "start method";
  }

  {
    absl::ReaderMutexLock lock(mutex_);
    if (init_attempted_) {
      return init_status_;
    }
  }

  absl::MutexLock lock(mutex_);
  if (!init_attempted_) {
    // Early check for VFIO collisions during initialization to yield
    // actionable errors instead of low-level crashes.
    init_status_ = AdaptVfioDeviceCollisionError(InitializeInternal());
    init_attempted_ = true;
    if (init_status_.ok()) {
      if (const auto hook =
              on_initialized_hook_.load(std::memory_order_relaxed);
          hook != nullptr) {
        hook();
      }
    }
  }
  return init_status_;
}

absl::Status PjrtBackend::InitializeInternal() {
  // Expand ${RANK} to the actual rank in relevant environment variables.
  // Required for dumping debug information separately per rank.
  EnsureRankIsExpandedInEnvVars();

  PjRtDeviceType device_type = PjRtDeviceType::kUnknown;
  std::string plugin_name;
  int64_t visible_device_count = 0;
  if (options_.device_type == "tpu") {
    // On a host without TPUs but with libtpu installed (e.g. a CPU-only CI
    // worker), initializing the runtime can take ~10 minutes before it fails.
    // Without a device node it cannot find a TPU, so fail right away. Any call
    // that needs the runtime, e.g. a device guard validating a device index
    // while tracing with fake TPU tensors, gets this cached error.
    //
    // Known gaps: device nodes at non-default paths are only found if they are
    // configured explicitly, and TPU device-plugin setups
    // (VBAR_CONTROL_SERVICE_URL) are assumed to expose /dev/vfio.
    if (!MayReachTpuDevice()) {
      tpu_reachable_ = false;
      // Error coverage runs on TPU hosts, so it can't reach this error;
      // pjrt_state_test and tests/device:cpu_backward_no_tpu_test cover it.
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=unreachable on TPU hosts.
                 error::kFailedPrecondition)
             << "no TPU device found: no TPU device node exists (checked "
             << kTpuDeviceNodePathsDescription
             << ") and no TPU device paths are configured explicitly. If this "
                "host has a TPU, please file a bug at "
                "https://github.com/google-pytorch/torch_tpu/issues with the "
                "TPU device paths of this host";
    }
    device_type = PjRtDeviceType::kTpu;
    plugin_name = kTpuPjrtName;

    ApplyTpuVisibleDevices();
    // When WORLD_SIZE is not set (or is 1), TorchTPU defaults to single-device
    // mode.
    const auto& world_size_or = GetRequiredIntegerEnvOnce<kWorldSizeEnvVar>();
    const bool single_device = !world_size_or.ok() || *world_size_or == 1;
    if (single_device) {
      // Count before the runtime is restricted to one device (in OSS, by
      // rewriting `TPU_VISIBLE_DEVICES`), so `device_count()` doesn't change.
      visible_device_count = GetVisibleTpuDeviceCount();
      TT_RETURN_IF_ERROR(InitializeSingleDeviceEnvironment()).SetPrepend()
          << "failed to initialize single-device environment: ";
    } else {
      // A worker uses only its own device, and PyTorch picks device
      // `rank % device_count()`, so count only addressable devices.
      TT_ASSIGN_OR_RETURN(auto config, GetDistributedWorkerConfiguration());
      TT_RETURN_IF_ERROR(InitializeDistributedEnvironment(config)).SetPrepend()
          << "failed to initialize distributed environment: ";
    }
  } else {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=device_type is hardcoded to "tpu"
                      // outside C++ pjrt_init_test.
               error::kInvalidArgument)
           << "unsupported device type: " << options_.device_type;
  }
  // Move active thread into container for memory tracking, if the flag is
  // enabled.
  torch_tpu::ScopedMemMeasuringContainer container;

  // Read and default TPU_PREMAPPED_BUFFER_SIZE before initializing the PJRT
  // plugin so that libtpu does not overwrite an unset env var with its 4 GiB
  // default during InitializePjrtPlugin.
  const int64_t premapped_buffer_size_bytes =
      GetPremappedBufferSizeFromEnvOnce().value_or(0);

  TT_RETURN_IF_ERROR(EnsurePjrtPluginInitialized(
      plugin_name, PjrtPluginInitMode::kLiveRuntime));

  // Mem tracking note: Background threads in XLA spun up during GetPjRtClient.
  TT_ASSIGN_OR_RETURN(client_,
                      torch_tpu::GetPjRtClient(options_.device_type,
                                               premapped_buffer_size_bytes),
                      _.SetPrepend() << "failed to retrieve the PjRt client: ");

  ABSL_CHECK_NE(client_, nullptr)  // CRASH_OK
      << "PjRtClient should not be null after initialization.";
  ABSL_CHECK(!client_->devices().empty())  // CRASH_OK
      << "No PjRt devices found after client initialization.";

  if (options_.device_type == "tpu") {
    MaybeRegisterProfiler(plugin_name);
  }

  const auto& addressable_devices = client_->addressable_devices();
  ABSL_CHECK(!addressable_devices.empty())  // CRASH_OK
      << "No addressable PjRt devices found.";
  // Do this before anything else in this process can create a PJRT client.
  MaybeSkipMegascaleForLaterClients(addressable_devices[0]->Attributes());

  int world_size = 1;
  if (const auto& world_size_or = GetRequiredIntegerEnvOnce<kWorldSizeEnvVar>();
      world_size_or.ok()) {
    world_size = *world_size_or;
  }

  const int device_count = client_->device_count();

  // Initialize the global device count. This is used by the CompilationCache
  // to determine the number of replicas of the XLA computation.
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=We can hit this error check, but we
                 // currently do not propagate its status.
      world_size == 1 || world_size == device_count, error::kInvalidArgument)
      << "invalid world_size configuration: expected 1 or " << device_count
      << ", but got " << world_size
      << ". Please check your environment variables";

  if (addressable_devices.size() > 1 && world_size == 1) {
    ABSL_LOG(WARNING) << "Only using 1 device out of all the "
                      << addressable_devices.size() << " addressable devices.";
  }

  device_ = addressable_devices[0];
  device_type_ = device_type;
  global_device_count_ = world_size;
  visible_device_count_ = static_cast<int>(std::max<int64_t>(
      visible_device_count, static_cast<int64_t>(addressable_devices.size())));
  global_device_id_ = device_->global_device_id().value();
  return absl::OkStatus();
}

bool PjrtBackend::IsInitialized() const {
  if (IsInBadFork()) {
    return false;
  }
  absl::ReaderMutexLock lock(mutex_);
  return client_ != nullptr;
}

bool PjrtBackend::IsTpuReachable() const {
  absl::ReaderMutexLock lock(mutex_);
  return tpu_reachable_;
}

bool PjrtBackend::InitAttempted() const {
  absl::ReaderMutexLock lock(mutex_);
  return init_attempted_;
}

bool PjrtBackend::IsInBadFork() const {
  const BadForkChecker checker =
      bad_fork_checker_.load(std::memory_order_relaxed);
  return checker != nullptr && checker();
}
absl::StatusOr<xla::PjRtClient* absl_nonnull> PjrtBackend::GetClient() {
  TT_RETURN_IF_ERROR(EnsureInitialized());
  absl::ReaderMutexLock lock(mutex_);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Only reachable if Shutdown() races
                 // with a successful EnsureInitialized().
      client_ != nullptr, error::kInternal)
      << "PjRt client is not initialized";
  return client_.get();
}

absl::StatusOr<absl_nonnull std::shared_ptr<xla::PjRtClient>>
PjrtBackend::GetSharedClient() {
  TT_RETURN_IF_ERROR(EnsureInitialized());
  absl::ReaderMutexLock lock(mutex_);
  return client_;
}

absl::StatusOr<xla::PjRtDevice* absl_nonnull> PjrtBackend::GetDevice() {
  TT_RETURN_IF_ERROR(EnsureInitialized());
  absl::ReaderMutexLock lock(mutex_);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Only reachable if Shutdown() races
                 // with a successful EnsureInitialized().
      device_ != nullptr, error::kInternal)
      << "PjRt device is not initialized";
  return device_;
}

absl::StatusOr<int> PjrtBackend::GetGlobalDeviceCount() {
  TT_RETURN_IF_ERROR(EnsureInitialized());
  absl::ReaderMutexLock lock(mutex_);
  if (client_ == nullptr) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Only reachable if Shutdown() races
                      // with a successful EnsureInitialized().
               error::kInternal)
           << "PjRt is not initialized";
  }
  return global_device_count_;
}

absl::StatusOr<int> PjrtBackend::GetVisibleDeviceCount() {
  TT_RETURN_IF_ERROR(EnsureInitialized());
  absl::ReaderMutexLock lock(mutex_);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Only reachable if Shutdown() races
                 // with a successful EnsureInitialized().
      client_ != nullptr, error::kInternal)
      << "PjRt client is not initialized";
  return visible_device_count_;
}

absl::StatusOr<int> PjrtBackend::GetGlobalDeviceId() {
  TT_RETURN_IF_ERROR(EnsureInitialized());
  absl::ReaderMutexLock lock(mutex_);
  if (client_ == nullptr) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Only reachable if Shutdown() races
                      // with a successful EnsureInitialized().
               error::kInternal)
           << "PjRt is not initialized";
  }
  return global_device_id_;
}

PjRtDeviceType PjrtBackend::GetDeviceType() {
  absl::ReaderMutexLock lock(mutex_);
  return device_type_;
}

absl::StatusOr<PjRtDeviceAttributes> PjrtBackend::GetDeviceAttributes() {
  TT_RETURN_IF_ERROR(EnsureInitialized());
  absl::ReaderMutexLock lock(mutex_);
  if (device_ == nullptr) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Only reachable if Shutdown() races
                      // with a successful EnsureInitialized().
               error::kInternal)
           << "PjRt device is not initialized";
  }

  return ExtractPjRtDeviceAttributes(device_->description());
}

PjRtDeviceAttributes ExtractPjRtDeviceAttributes(
    const xla::PjRtDeviceDescription& description) {
  const auto& attributes = description.Attributes();
  return PjRtDeviceAttributes{
      .id = static_cast<int64_t>(description.id()),
      .process_index = static_cast<int64_t>(description.process_index()),
      .device_kind = std::string(description.device_kind()),
      .coords = GetIntVecAttribute(attributes, "coords"),
      .core_on_chip = GetIntAttribute(attributes, "core_on_chip"),
      .slice_index = GetIntAttribute(attributes, "slice_index"),
  };
}

namespace {

// Temporarily sets deviceless TPU plugin init env vars (skipping GCE MDS probes
// on CPU/RBE hosts) and restores `TPU_SKIP_MDS_QUERY` on scope exit so child
// TPU worker processes do not inherit it.
class ScopedDevicelessTpuPluginEnv {
 public:
  explicit ScopedDevicelessTpuPluginEnv(bool enable) {
    if (!enable) {
      return;
    }
    if (std::getenv(  // GETENV_OK=skip /tmp/libtpu_lockfile only if unset.
            kAllowMultipleLibtpuLoadEnvVar) == nullptr) {
      SafeSetEnv<kAllowMultipleLibtpuLoadEnvVar>("1");
    }
    const char* const orig_skip_mds =
        std::getenv(  // GETENV_OK=temporarily bypass GCE MDS probe during
                      // deviceless plugin init.
            kTpuSkipMdsQueryEnvVar);
    if (orig_skip_mds == nullptr || orig_skip_mds[0] == '\0') {
      had_empty_skip_mds_query_ = (orig_skip_mds != nullptr);
      SafeSetEnv<kTpuSkipMdsQueryEnvVar>("1");
      set_skip_mds_query_ = true;
    }
  }

  ~ScopedDevicelessTpuPluginEnv() {
    if (!set_skip_mds_query_) {
      return;
    }
    if (had_empty_skip_mds_query_) {
      SafeSetEnv<kTpuSkipMdsQueryEnvVar>("");
    } else {
      SafeUnsetEnv<kTpuSkipMdsQueryEnvVar>();
    }
  }

  ScopedDevicelessTpuPluginEnv(const ScopedDevicelessTpuPluginEnv&) = delete;
  ScopedDevicelessTpuPluginEnv& operator=(const ScopedDevicelessTpuPluginEnv&) =
      delete;

 private:
  bool set_skip_mds_query_ = false;
  bool had_empty_skip_mds_query_ = false;
};

}  // namespace

absl::Status PjrtBackend::EnsurePjrtPluginInitialized(
    const std::string_view plugin_name, const PjrtPluginInitMode mode) {
  static absl::NoDestructor<absl::Mutex> plugin_init_mu;
  static bool deviceless_tpu_plugin_initialized = false;
  absl::MutexLock lock(*plugin_init_mu);
  if (plugin_name == "tpu") {
    // Memoize TPU_PREMAPPED_BUFFER_SIZE before InitializePjrtPlugin can let
    // libtpu overwrite an unset env var with its 4 GiB default.
    [[maybe_unused]] const auto& premapped_size =
        GetPremappedBufferSizeFromEnvOnce();
  }
  TT_ASSIGN_OR_RETURN(const bool is_initialized,
                      pjrt::IsPjrtPluginInitialized(plugin_name));
  if (!is_initialized) {
    const bool is_deviceless_tpu =
        mode == PjrtPluginInitMode::kDevicelessCompilation &&
        plugin_name == "tpu";
    const ScopedDevicelessTpuPluginEnv env_guard(is_deviceless_tpu);
    TT_RETURN_IF_ERROR(pjrt::InitializePjrtPlugin(plugin_name)).SetPrepend()
        << "failed to initialize the PjRt plugin: ";
    if (is_deviceless_tpu) {
      deviceless_tpu_plugin_initialized = true;
    }
  }
#if !TT_IS_INTERNAL_TORCH_TPU
  if (mode == PjrtPluginInitMode::kLiveRuntime && plugin_name == "tpu" &&
      deviceless_tpu_plugin_initialized) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=OSS-only path where libtpu.so
                      // freezes environment flags on first plugin init.
               error::kFailedPrecondition)
           << "cannot initialize live TPU runtime in the same process after "
              "deviceless compilation in OSS builds because libtpu plugin "
              "flags were already initialized; run deviceless compilation in "
              "a separate process";
  }
#endif
  return absl::OkStatus();
}

absl::StatusOr<tsl::AllocatorStats> PjrtBackend::GetAllocatorStats() {
  TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const device, GetDevice());
  return device->GetAllocatorStats();
}

absl::Status PjrtBackend::ClearAllocatorStats() {
  TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const device, GetDevice());
  return device->ClearMemoryStats();
}

absl::StatusOr<xla::HostMemoryAllocator*> PjrtBackend::GetHostAllocator() {
  TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client, GetClient());
  if (auto host_allocator = client->GetHostMemoryAllocator();
      host_allocator != nullptr) {
    return host_allocator;
  }
  return TT_ERROR(  // ERROR_COV_INFEASIBLE=TPU PJRT client implements
                    // GetHostMemoryAllocator().
             error::kPythonNotImplementedError)
         << "host memory allocator is not implemented for this client";
}

absl::StatusOr<xla::Layout> PjrtBackend::GetDefaultLayout(
    const xla::PrimitiveType element_type,
    const absl::Span<const int64_t> dims) {
  TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client, GetClient());
  return default_layout_cache_.Get(*client, element_type, dims);
}

void PjrtBackend::RetainUntilReady(
    xla::Future<> future,
    std::vector<std::shared_ptr<xla::PjRtBuffer>> ephemeral_buffers) {
  {
    absl::MutexLock lock(ephemeral_callbacks_mu_);
    ++pending_ephemeral_callbacks_;
  }
  std::move(future).OnReady([this, buffers = std::move(ephemeral_buffers)](
                                const absl::Status&) mutable {
    // Destroy buffers before the decrement lets `Shutdown()` destroy the
    // client.
    buffers.clear();
    absl::MutexLock lock(ephemeral_callbacks_mu_);
    --pending_ephemeral_callbacks_;
  });
}

void PjrtBackend::Shutdown() {
  if (IsInBadFork()) {
    return;
  }
  // Wait until every `RetainUntilReady()` callback has destroyed its buffers.
  // Do not hold `mutex_` while waiting: a runtime thread that must run one of
  // these callbacks can first block on `mutex_`, for example in `GetClient()`.
  {
    const auto no_pending_callbacks = [this] {
      ephemeral_callbacks_mu_.AssertReaderHeld();  // For annotalysis.
      return pending_ephemeral_callbacks_ == 0;
    };
    absl::MutexLock cb_lock(ephemeral_callbacks_mu_);
    ephemeral_callbacks_mu_.Await(absl::Condition(&no_pending_callbacks));
  }
  absl::MutexLock lock(mutex_);
  if (!init_attempted_) {
    return;
  }
  ABSL_VLOG(1) << "ShutdownPjRt";

  client_.reset();
  default_layout_cache_.Clear();
  device_ = nullptr;
  device_type_ = PjRtDeviceType::kUnknown;
  global_device_count_ = 0;
  visible_device_count_ = 0;
  init_attempted_ = false;
  init_status_ = absl::OkStatus();
  tpu_reachable_ = true;
  ABSL_VLOG(1) << "PjRt shut down.";
}

}  // namespace torch_tpu
