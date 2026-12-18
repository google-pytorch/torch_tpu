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

#ifndef TORCH_TPU_CSRC_PJRT_PJRT_STATE_H_
#define TORCH_TPU_CSRC_PJRT_PJRT_STATE_H_

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/hash/hash.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/pjrt/host_memory_allocator.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/tsl/framework/allocator.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

// Function pointer hooks for fork detection and runtime initialization.
using BadForkChecker = bool (*)();
using OnInitializedHook = void (*)();

// PjRt initialization options. Defaults to TPU.
struct PjRtInitializationOptions {
  std::string device_type = "tpu";
  BadForkChecker bad_fork_checker = nullptr;
  OnInitializedHook on_initialized_hook = nullptr;
};

// PJRT device attributes populated from the PJRT runtime.
struct PjRtDeviceAttributes {
  int64_t id;
  int64_t process_index;
  std::string device_kind;
  std::optional<std::vector<int64_t>> coords;  // INT_VEC_OK
  std::optional<int64_t> core_on_chip;
  std::optional<int64_t> slice_index;
};

// Extracts `PjRtDeviceAttributes` from a PJRT device description.
[[nodiscard]] PjRtDeviceAttributes ExtractPjRtDeviceAttributes(
    const xla::PjRtDeviceDescription& description);

// Controls how `PjrtBackend::EnsurePjrtPluginInitialized()` prepares libtpu
// before invoking `pjrt::InitializePjrtPlugin()`.
enum class PjrtPluginInitMode {
  kLiveRuntime,
  kDevicelessCompilation,
};

// Caches a PjRt client's default on-device layouts per `(element_type, dims)`.
// Clears itself when it holds `max_entries` layouts and a new one is added.
class DefaultLayoutCache {
 public:
  // Entries are small and should rarely if ever exceed this limit.
  static constexpr int64_t kDefaultMaxEntries = 16384;

  explicit DefaultLayoutCache(int64_t max_entries = kDefaultMaxEntries)
      : max_entries_(max_entries) {}

  DefaultLayoutCache(const DefaultLayoutCache&) = delete;
  DefaultLayoutCache& operator=(const DefaultLayoutCache&) = delete;

  // Returns `client.GetDefaultLayout(element_type, dims)`, querying `client`
  // only if no layout is cached for `(element_type, dims)`. Errors are not
  // cached. Callers must pass the same `client` until the next `Clear()`.
  absl::StatusOr<xla::Layout> Get(xla::PjRtClient& client,
                                  xla::PrimitiveType element_type,
                                  absl::Span<const int64_t> dims)
      ABSL_LOCKS_EXCLUDED(mu_);

  // Removes all cached layouts.
  void Clear() ABSL_LOCKS_EXCLUDED(mu_);

 private:
  struct Key {
    xla::PrimitiveType element_type;
    Dimensions dims;
  };

  // Lets lookups use `dims` without copying them into a `Key`.
  struct KeyView {
    xla::PrimitiveType element_type;
    absl::Span<const int64_t> dims;
  };

  // Hashes `dims` as a span for both `Key` and `KeyView`, so that equal keys
  // hash the same.
  struct KeyHash {
    using is_transparent = void;
    template <typename K>
    size_t operator()(const K& key) const {
      return absl::HashOf(  // HASH_OK=in-memory map
          key.element_type, absl::MakeConstSpan(key.dims));
    }
  };

  struct KeyEq {
    using is_transparent = void;
    template <typename A, typename B>
    bool operator()(const A& a, const B& b) const {
      return a.element_type == b.element_type &&
             absl::MakeConstSpan(a.dims) == absl::MakeConstSpan(b.dims);
    }
  };

  const int64_t max_entries_;
  absl::Mutex mu_;
  absl::flat_hash_map<Key, xla::Layout, KeyHash, KeyEq> layouts_
      ABSL_GUARDED_BY(mu_);
};

// PjrtBackend manages the lifecycle and state of the PjRt runtime.
//
// It provides a singleton interface to initialize and access the PjRt client
// and devices. Initialization is lazy and thread-safe.
class PjrtBackend {
 public:
  // PjrtBackend is neither copyable nor movable.
  PjrtBackend(const PjrtBackend&) = delete;
  PjrtBackend& operator=(const PjrtBackend&) = delete;
  PjrtBackend(PjrtBackend&&) = delete;
  PjrtBackend& operator=(PjrtBackend&&) = delete;

  // Returns the singleton PjrtBackend instance.
  [[nodiscard]] static PjrtBackend& GetInstance();

  // Ensures the PJRT plugin for `plugin_name` is initialized exactly once in a
  // thread-safe manner without creating a `PjRtClient` or touching hardware.
  static absl::Status EnsurePjrtPluginInitialized(
      std::string_view plugin_name,
      PjrtPluginInitMode mode = PjrtPluginInitMode::kLiveRuntime);

  // Sets the global PjRt initialization options. These options will be used
  // for lazy initialization when the first device or client is requested.
  void SetPjRtInitializationOptions(const PjRtInitializationOptions& options)
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Ensures that the PjRt singleton state is initialized. This method is
  // idempotent and is triggered by any operation that requires the PjRt
  // infrastructure (e.g., GetClient, GetDevice).
  absl::Status EnsureInitialized() ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns whether the PjRt runtime is initialized.
  [[nodiscard]] bool IsInitialized() const ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns true if initialization did not fail because this process cannot
  // reach a TPU (see MayReachTpuDevice() in environment.h), and false if it
  // failed for that reason. Returns true before initialization is attempted.
  // Does not initialize the runtime.
  [[nodiscard]] bool IsTpuReachable() const ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns whether initialization has been attempted since startup or the
  // last Shutdown(), whether or not it succeeded. For tests.
  [[nodiscard]] bool InitAttempted() const ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns whether the current process is in an unsafe forked child state
  // (i.e. forked after PjRt runtime initialization occurred in the parent).
  [[nodiscard]] bool IsInBadFork() const;

  // Returns the PjRtClient singleton. Triggers lazy initialization if needed,
  // and returns the initialization error on failure.
  absl::StatusOr<xla::PjRtClient* absl_nonnull> GetClient()
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns a shared pointer to the PjRtClient. Triggers lazy initialization if
  // needed.
  absl::StatusOr<absl_nonnull std::shared_ptr<xla::PjRtClient>>
  GetSharedClient() ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns the PjRtDevice singleton. Triggers lazy initialization if needed,
  // and returns the initialization error on failure.
  absl::StatusOr<xla::PjRtDevice* absl_nonnull> GetDevice()
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns the global device count. Triggers lazy initialization if needed.
  absl::StatusOr<int> GetGlobalDeviceCount() ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns GetVisibleTpuDeviceCount() at initialization, or the addressable
  // device count if larger. In distributed mode (WORLD_SIZE > 1), returns PJRT
  // addressable device count. Triggers lazy initialization if needed.
  absl::StatusOr<int> GetVisibleDeviceCount() ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns the global ID of the current device. Triggers lazy initialization
  // if needed.
  absl::StatusOr<int> GetGlobalDeviceId() ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns the PjRt device type.
  [[nodiscard]] PjRtDeviceType GetDeviceType() ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns explicitly needed attributes and properties of the current PJRT
  // device.
  absl::StatusOr<PjRtDeviceAttributes> GetDeviceAttributes()
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns allocator stats for the current PjRt device.
  absl::StatusOr<tsl::AllocatorStats> GetAllocatorStats()
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Clears allocator stats for the current PjRt device.
  absl::Status ClearAllocatorStats() ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns the PjRt host allocator from the PjRt client.
  absl::StatusOr<xla::HostMemoryAllocator*> GetHostAllocator()
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Returns the PjRt client's default on-device layout for `element_type` and
  // `dims`, cached until Shutdown().
  absl::StatusOr<xla::Layout> GetDefaultLayout(xla::PrimitiveType element_type,
                                               absl::Span<const int64_t> dims)
      ABSL_LOCKS_EXCLUDED(mutex_);

  // Retains `ephemeral_buffers` until `future` becomes ready, and tracks the
  // pending callback so `Shutdown()` waits for those buffers to be destroyed
  // before destroying the PjRt client. Callers must stop calling
  // `RetainUntilReady()` before `Shutdown()` (and must not call it
  // concurrently with `Shutdown()`). Deleters of `ephemeral_buffers` must not
  // call `Shutdown()`, which waits for them.
  void RetainUntilReady(
      xla::Future<> future,
      std::vector<std::shared_ptr<xla::PjRtBuffer>> ephemeral_buffers)
      ABSL_LOCKS_EXCLUDED(ephemeral_callbacks_mu_);

  // Shuts down the PjRt runtime and resets the global state. Waits for pending
  // `RetainUntilReady()` callbacks without holding `mutex_`, and then destroys
  // the PjRt client.
  void Shutdown() ABSL_LOCKS_EXCLUDED(mutex_, ephemeral_callbacks_mu_);

 private:
  friend class absl::NoDestructor<PjrtBackend>;

  PjrtBackend() = default;
  ~PjrtBackend() = default;

  // Internal initialization logic that returns an absl::Status.
  absl::Status InitializeInternal() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  mutable absl::Mutex mutex_;
  // The PjRtClient singleton. Nullable because it is lazily initialized on the
  // first device/client request and is reset to nullptr on Shutdown.
  std::shared_ptr<xla::PjRtClient> absl_nullable client_
      ABSL_GUARDED_BY(mutex_);
  xla::PjRtDevice* absl_nullable device_ ABSL_GUARDED_BY(mutex_) = nullptr;
  PjRtDeviceType device_type_ ABSL_GUARDED_BY(mutex_) =
      PjRtDeviceType::kUnknown;
  int global_device_count_ ABSL_GUARDED_BY(mutex_) = 0;
  int visible_device_count_ ABSL_GUARDED_BY(mutex_) = 0;
  int global_device_id_ ABSL_GUARDED_BY(mutex_) = -1;
  PjRtInitializationOptions options_ ABSL_GUARDED_BY(mutex_) = {};
  bool init_attempted_ ABSL_GUARDED_BY(mutex_) = false;
  absl::Status init_status_ ABSL_GUARDED_BY(mutex_) = absl::OkStatus();
  // True iff `init_status_` is not the error for a process that cannot reach
  // a TPU.
  bool tpu_reachable_ ABSL_GUARDED_BY(mutex_) = true;
  // Default layouts of `client_`, cleared on Shutdown.
  DefaultLayoutCache default_layout_cache_;
  absl::Mutex ephemeral_callbacks_mu_;
  // Number of `RetainUntilReady()` callbacks that still hold buffers.
  // `Shutdown()` waits until it is zero.
  int64_t pending_ephemeral_callbacks_
      ABSL_GUARDED_BY(ephemeral_callbacks_mu_) = 0;
  std::atomic<BadForkChecker> bad_fork_checker_{nullptr};
  std::atomic<OnInitializedHook> on_initialized_hook_{nullptr};
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_PJRT_PJRT_STATE_H_
