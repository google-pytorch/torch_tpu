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

#ifndef TORCH_TPU_CSRC_COMMON_COMPILATION_CACHE_H_
#define TORCH_TPU_CSRC_COMMON_COMPILATION_CACHE_H_

#include <cstdint>
#include <future>
#include <memory>
#include <optional>
#include <ostream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/functional/any_invocable.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/shape.h"
#include "csrc/common/thread_pool.h"
#include "csrc/common/tier2_compilation_cache.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/common/utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_device_dimensions.h"

namespace torch_tpu {

struct CompilationCacheInitializationOptions {
  bool cache_only = false;
};

// Statistics for a single entry in the tier-1 compilation cache.
struct CacheEntryStats {
  // If the entry was successfully compiled by this process, this is the time it
  // took to compile. Otherwise (e.g. if the compilation failed, or if the entry
  // was read from the tier-2 cache), it is zero.
  absl::Duration compilation_duration;
  // The last time this entry was read. The initial compilation counts as one
  // read as the executable will be used by whoever triggered the compilation.
  absl::Time last_read = absl::Now();
  // How many times this entry has been read. The initial compilation counts as
  // one read as the executable will be used by whoever triggered the
  // compilation.
  int64_t read_count = 1;
  // Set only when the entry is populated from the tier-2 cache as opposed to
  // being compiled from scratch.
  std::optional<Tier2CacheEntryStats> tier2;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const CacheEntryStats& stats) {
    absl::Format(&sink, "compilation_duration=%v, last_read=%v, read_count=%d",
                 stats.compilation_duration, stats.last_read, stats.read_count);
    // TODO(@lukeboyer): Handle tier2 if present.
  }
};

class CompilationCache;

// A cache entry, which is a future executable with its metadata.
// Invariant: executable_future is associated with executable_promise.
class CacheEntry {
 public:
  // `unbounded_dynamic_execution_metadata` is set when the entry holds an
  // unbounded dynamic kernel executable.
  explicit CacheEntry(std::optional<UnboundedDynamicExecutionMetadata>
                          unbounded_dynamic_execution_metadata = std::nullopt)
      : executable_promise_(std::make_shared<LoadedExecutablePromise>()),
        executable_future_(executable_promise_->get_future().share()),
        unbounded_dynamic_execution_metadata_(
            std::move(unbounded_dynamic_execution_metadata)) {}

  // This class is movable but not copyable.
  CacheEntry(CacheEntry&&) = default;
  CacheEntry& operator=(CacheEntry&&) = default;
  CacheEntry(const CacheEntry&) = delete;
  CacheEntry& operator=(const CacheEntry&) = delete;

  [[nodiscard]] const SharedLoadedExecutableWithMetadataFuture&
  executable_future() const {
    return executable_future_;
  }

  [[nodiscard]] const std::shared_ptr<LoadedExecutablePromise>&
  executable_promise() const {
    return executable_promise_;
  }

  [[nodiscard]] CacheEntryStats& stats() const { return stats_; }

  // Execution metadata for an unbounded dynamic kernel entry, or nullopt for
  // static entries.
  [[nodiscard]] const std::optional<UnboundedDynamicExecutionMetadata>&
  unbounded_dynamic_execution_metadata() const {
    return unbounded_dynamic_execution_metadata_;
  }

 private:
  // Order the fields so that the promise is constructed before the future
  // and destroyed after it.
  std::shared_ptr<LoadedExecutablePromise> executable_promise_;
  SharedLoadedExecutableWithMetadataFuture executable_future_;
  mutable CacheEntryStats stats_;
  std::optional<UnboundedDynamicExecutionMetadata>
      unbounded_dynamic_execution_metadata_;
};

struct BoundedDynamicCacheEntry {
  // The key for the cache entry corresponding to the middle part of the
  // bounded dynamic compilation. BoundedDynamicCacheEntries can be thought of
  // as triplets [preamble, middle, postamble] where the preamble and postamble
  // are lightweight computations.
  CompilationCacheKey middle_executable_key;
  // The shape dynamism metadata required to generate the adapters around the
  // middle executable.
  ShapeDynamismMetadata shape_dynamism_metadata;
};

// Aggregated statistics for the compilation cache.
struct PerfStats {
  // Statistics for a single entry in the compilation cache.
  struct EntryStats : public CacheEntryStats {
    CompilationCacheKey key;

    template <typename Sink>
    friend void AbslStringify(Sink& sink, const EntryStats& stats) {
      absl::Format(&sink, "%v{%v}", stats.key,
                   static_cast<const CacheEntryStats&>(stats));
    }
  };

  // These fields refer to the tier-1 cache. E.g. a hit here means the entry was
  // found in the tier-1 cache. A miss means the entry was not found in the
  // tier-1 cache, and we had to look it up in the tier-2 cache, where it may
  // or may not be found.
  int64_t num_cache_misses() const { return num_cache_reqs - num_cache_hits; }
  int64_t num_cache_reqs = 0;
  int64_t num_cache_hits = 0;
  int64_t num_compilations = 0;
  // Tracks the number of dynamic kernels that actually ran
  int64_t num_unbounded_dynamic_hits = 0;
  // Peak memory usage (host) during compilation in bytes across all concurrent
  // calls. std::nullopt represents failed to retrieve or unknown.
  std::optional<int64_t> peak_compilation_memory_bytes;

  std::vector<EntryStats> per_entry_stats;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const PerfStats& stats) {
    absl::Format(&sink, "num_cache_reqs=%d\n", stats.num_cache_reqs);
    absl::Format(&sink, "num_cache_hits=%d {%s}\n", stats.num_cache_hits,
                 PercAsStr(stats.num_cache_hits, stats.num_cache_reqs));
    absl::Format(&sink, "num_compilations=%d\n", stats.num_compilations);
    absl::Format(&sink, "num_unbounded_dynamic_hits=%d\n",
                 stats.num_unbounded_dynamic_hits);
    if (stats.peak_compilation_memory_bytes.has_value()) {
      absl::Format(&sink, "peak_compilation_memory_bytes=%d\n",
                   *stats.peak_compilation_memory_bytes);
    } else {
      absl::Format(&sink, "peak_compilation_memory_bytes=unknown\n");
    }
    if (stats.per_entry_stats.empty()) {
      return;
    }
    absl::Duration total_comp_time = absl::ZeroDuration();
    for (const auto& entry : stats.per_entry_stats) {
      // TODO(@lukeboyer): Aggregate cache read stats as well.
      total_comp_time += entry.compilation_duration;
    }
    absl::Format(&sink, "num_compilation_events=%d\n",
                 stats.per_entry_stats.size());
    absl::Format(&sink, "sum_compilation_time=%v\n", total_comp_time);
  }
};

// Which registered unbounded dynamic kernels a cache miss may load, as selected
// by TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS.
enum class UnboundedDynamicKernelMode {
  kNone,     // No kernel.
  kDefault,  // Kernels enabled by default.
  kAll,      // Every kernel.
};

// An in-memory cache for compiled XLA programs. The ownership of cached
// executables is shared between the cache and the user of the executable.
// This shared ownership is needed to avoid deleting an executable still in use
// when the cache decides to evict it.
//
// This class uses a lazy initialization pattern. The singleton instance is
// created upon the first call to GetInstance(), but internal resources like
// thread pools are only allocated when they are first needed (e.g., during the
// first compilation request) or when specific options are set. This is needed
// to support lazy initialization of PjRt, as the compilation thread pool
// initialization needs Pj Rt to be initialized (and PJRT initialization is
// lazy).
class CompilationCache {
 public:
  // CompilationCache is neither copyable nor movable.
  CompilationCache(const CompilationCache&) = delete;
  CompilationCache& operator=(const CompilationCache&) = delete;
  CompilationCache(CompilationCache&&) = delete;
  CompilationCache& operator=(CompilationCache&&) = delete;

  // Which tier-1 cache a key lives in. The tiered lookup/compile path is shared
  // between the two, so callers state explicitly which one they operate on.
  enum class CacheEntryKind {
    kStatic,
    kUnboundedDynamic,
  };

  // Formats a CacheEntryKind as "STATIC" / "UNBOUNDED DYNAMIC". Friends
  // so that both absl (StrCat, LOG, %v) and iostream (<<) formatting work via
  // ADL on the nested enum.
  template <typename Sink>
  friend void AbslStringify(Sink& sink, CacheEntryKind kind) {
    sink.Append(kind == CacheEntryKind::kStatic ? "STATIC"
                                                : "UNBOUNDED DYNAMIC");
  }

  friend std::ostream& operator<<(std::ostream& os, CacheEntryKind kind) {
    return os << (kind == CacheEntryKind::kStatic ? "STATIC"
                                                  : "UNBOUNDED DYNAMIC");
  }

  ~CompilationCache();

  // Returns the singleton cache instance. Note that this returns the instance
  // without performing full internal initialization (e.g., creating compilation
  // thread pools). Internal resources are initialized only when they are first
  // needed.
  //
  // Cannot be called after ShutDown().
  [[nodiscard]] static CompilationCache& GetInstance()
      ABSL_LOCKS_EXCLUDED(cache_instance_mutex_);

  // Shuts down the cache and its thread pool, evicting all entries.
  //
  // Cannot be called before GetInstance() or more than once.
  static void ShutDown() ABSL_LOCKS_EXCLUDED(cache_instance_mutex_);

  // Shuts down the cache and its thread pool, evicting all entries, and then
  // creates a new instance of the compilation cache.
  //
  // Only used in testing to restore the cache to a clean state after
  // shutdown.
  static void Restart() ABSL_LOCKS_EXCLUDED(cache_instance_mutex_);

  // Returns whether the global compilation cache is initialized.
  [[nodiscard]] bool IsInitialized() const ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Sets the global compilation cache initialization options. These options
  // will be applied to the cache and used during its internal initialization.
  //
  // Calling this method after internal resources (like thread pools) have
  // already been initialized will update runtime-adjustable options (e.g.,
  // cache-only mode), but will not re-configure already established resources.
  void SetOptions(const CompilationCacheInitializationOptions& options)
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Evicts all existing executables from the cache. The function waits for all
  // in-flight compilations to complete.
  void EvictAll() ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Sets the cache to allow caching or not. On initialization, the cache is
  // in allow-cache mode by default. We only need to call this function if we
  // want to disable caching (e.g. for debugging or perf analysis).
  void SetAllowCacheMode(bool allow = true) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Sets the cache to only lookup and not compile if cache_only is true.
  // In this mode, the cache will not compile any programs, and will return
  // errors for all cache misses.
  void SetCacheOnlyMode(bool cache_only = true)
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Cache statistics.
  [[nodiscard]] int64_t GetCacheRequests() const
      ABSL_LOCKS_EXCLUDED(cache_mutex_);
  [[nodiscard]] int64_t GetCacheHits() const ABSL_LOCKS_EXCLUDED(cache_mutex_);
  [[nodiscard]] int64_t GetCacheMisses() const
      ABSL_LOCKS_EXCLUDED(cache_mutex_);
  [[nodiscard]] PerfStats GetCacheStats() const
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Returns true if the executable associated with a cache key in the given
  // tier-1 cache is compiled and ready for execution.
  bool IsExecutableReady(const CompilationCacheKey& key,
                         CacheEntryKind kind) const
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Fetches a CompiledKernel with the right executable futures from the cache,
  // and enqueues compilations if necessary.
  //
  // A static cache miss is served by a compatible kernel from
  // `UnboundedDynamicKernelRegistry` only if `unbounded_dynamic_op_info` is
  // populated (for an eligible single-op eager graph) and
  // TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS enables the kernel (by
  // default, only kernels that are `enabled_by_default`).
  absl::StatusOr<CompiledKernel> GetOrCompile(
      const CompilationCacheKey& key, const std::vector<Shape>& input_shapes,
      const std::vector<Shape>& output_shapes,
      MlirComputationBuilder computation_builder,
      UniqueCompileOptions compile_options,
      std::optional<UnboundedDynamicOpInfo> unbounded_dynamic_op_info =
          std::nullopt,
      bool use_dynamic_adapters = true) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Zero-copy fast path overload for cache hits: reads `compile_options`
  // synchronously on the calling thread only when needed, and allocates an
  // owning `UniqueCompileOptions` copy on cache misses before enqueuing
  // background compilation on the compilation threadpool.
  absl::StatusOr<CompiledKernel> GetOrCompile(
      const CompilationCacheKey& key, const std::vector<Shape>& input_shapes,
      const std::vector<Shape>& output_shapes,
      MlirComputationBuilder computation_builder,
      const xla::CompileOptions& compile_options,
      std::optional<UnboundedDynamicOpInfo> unbounded_dynamic_op_info =
          std::nullopt,
      bool use_dynamic_adapters = true) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Schedules compilation of the given module associated to the key.
  //
  // Parameters:
  //  - key: The key where this entry is stored in the cache, used for tiered
  //    cache lookups.
  //  - contexted_module: The MLIR computation to compile.
  //  - compile_options: The compile options to use for the compilation.
  void EnqueueCompilation(const CompilationCacheKey& key,
                          ContextedModule contexted_module,
                          UniqueCompileOptions compile_options)
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Sets the cache to dump the input StableHLO module for any cache misses.
  void SetDumpOnCacheMissMode(bool enable = true)
      ABSL_LOCKS_EXCLUDED(cache_mutex_);
  bool GetDumpOnCacheMissMode() const ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Debugging function to return the total resident size of the loaded
  // executables in HBM.
  std::string HbmUsageSummary() const ABSL_LOCKS_EXCLUDED(cache_mutex_);

 private:
  friend class CompilationCacheTestHelper;

  // Returns the raw serialized executable bytes stored in tier-3 for a key,
  // matching `ReadFromTier3Cache` and `LoadSerializedExecutable`.
  using Tier3Reader = absl::AnyInvocable<absl::StatusOr<std::string>(
      const CompilationCacheKey&) const>;
  using Tier3ReadDoneCallback = absl::AnyInvocable<void() const>;

  struct LocalCompileResult {
    absl::StatusOr<SharedLoadedExecutableWithMetadata> executable;
    absl::Duration duration;
  };

  struct Tier3OrCompileResult {
    absl::StatusOr<SharedLoadedExecutableWithMetadata> executable;
    CacheEntryStats stats;
    // Raw serialized bytes from tier-3 when tier-3 won, used to backfill tier-2
    // without re-serializing `executable`; unset when local compilation won.
    std::optional<std::string> raw_tier3_bytes;
    // True when local compilation won and the tier-3 read finished with a miss
    // or load error, avoiding writes to a stalled tier-3 mount.
    bool should_write_tier3 = false;
  };

  // Mutex-protected rendezvous state shared across the coordinator thread, the
  // in-flight tier-3 read task, and (after a timeout) the backup compile task.
  class Tier3ReadState;

  // Typical tier-3 reads take milliseconds to a few seconds while local XLA
  // compiles take seconds to minutes; 15s absorbs normal remote storage jitter
  // and starts backup compilation only on rare stalled reads.
  static constexpr absl::Duration kDefaultTier3ReadGraceTimeout =
      absl::Seconds(15);

  // Protects the creation and lifecycle of the CompilationCache singleton
  // object itself. This is distinct from cache_mutex_ (a non-static member of
  // the class), which protects the internal state (cache entries, stats, etc.)
  // of a specific instance.
  static absl::Mutex cache_instance_mutex_;

  // Private constructor to enforce singleton pattern.
  explicit CompilationCache(
      const UnboundedDynamicKernelRegistry* absl_nonnull
          unbounded_dynamic_kernel_registry =
              &UnboundedDynamicKernelRegistry::GetInstance());

  // Returns the singleton cache instance without performing full internal
  // initialization. Unlike GetInstance(), this function doesn't acquire any
  // locks.
  [[nodiscard]] static absl_nullable std::unique_ptr<CompilationCache>&
  GetInstanceNoLock();

  // Tries to evict `key` from whichever tier-1 cache holds it. Returns true if
  // the key was evicted or already absent; false if still in flight.
  [[nodiscard]] bool TryEvictKeyLocked(const CompilationCacheKey& key)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(cache_mutex_);

  // Ensures that the internal resources (like thread pools) of the compilation
  // cache are initialized. This method is idempotent and is triggered by any
  // operation that requires the compilation infrastructure (e.g.,
  // GetOrCompile, EnqueueCompilation).
  void EnsureInitialized() ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // The internal variant type for GetOrCreateCacheEntry, which returns
  // CacheEntry internal data that can be used outside of a lock, given a
  // CompilationCacheKey. The lookup tries, in order: the static cache
  // (executable_cache_) keyed by `key`; the unbounded dynamic kernel registry,
  // serving or creating the entry of a registered kernel that accepts the
  // shapes; and the bounded_dynamic_cache_, matching the ExtentlessKey and
  // returning the internals of the middle executable cache entry along with
  // the shape dynamism metadata. If an entry was created or if
  // allow_cache_mode_ is false, needs_compilation is set to true.
  struct CacheLookupInternal {
    absl_nonnull std::shared_ptr<LoadedExecutablePromise> executable_promise;
    SharedLoadedExecutableWithMetadataFuture executable_future;
    std::optional<ShapeDynamismMetadata> shape_dynamism_metadata;
    bool needs_compilation = false;
    bool dump_on_cache_miss = false;
    bool is_unbounded_dynamic = false;
    // Set only on an unbounded dynamic tier-1 cache miss (`needs_compilation`
    // is true); moved into `EnqueueCompilation` instead of building the traced
    // computation.
    std::optional<CompilationCacheKey> unbounded_dynamic_key;
    LoadedExecutableBuilder unbounded_dynamic_builder;
  };

  // Returns a pointer to the tier-1 cache entry for `key` in the cache selected
  // by `kind`, or nullptr if it is not there.
  [[nodiscard]] const CacheEntry* FindCacheEntryOrNull(
      const CompilationCacheKey& key, CacheEntryKind kind) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(cache_mutex_);

  // Retrieves the entry for `key` from the tier-1 cache selected by `kind`,
  // recording the hit. If the key is not found in that cache, returns nullopt.
  // Unbounded dynamic entries whose build failed are returned without recording
  // a hit, since callers skip them.
  std::optional<CacheLookupInternal> GetCacheEntry(
      const CompilationCacheKey& key, CacheEntryKind kind) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(cache_mutex_);

  using BoundedDynamicCache =
      absl::flat_hash_map<ExtentlessKey, std::vector<BoundedDynamicCacheEntry>,
                          ExtentlessKey::Hash>;

  // Looks up a compatible bounded dynamic cache entry in `dynamic_it` and
  // returns its middle executable lookup if found.
  std::optional<absl::StatusOr<CacheLookupInternal>>
  TryLookupBoundedDynamicEntryLocked(const CompilationCacheKey& key,
                                     const std::vector<Shape>& input_shapes,
                                     const std::vector<Shape>& output_shapes,
                                     BoundedDynamicCache::iterator dynamic_it)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(cache_mutex_);

  // Retrieves the bounded dynamic cache entries that match this key. If the
  // key is not found in the bounded dynamic cache, returns nullopt.
  std::optional<BoundedDynamicCache::iterator> GetBoundedDynamicCacheEntries(
      ExtentlessKey extentless_key) ABSL_EXCLUSIVE_LOCKS_REQUIRED(cache_mutex_);

  // Looks `unbounded_dynamic_op_info` up in `UnboundedDynamicKernelRegistry`.
  // Returns nullopt without querying the registry if any shape in
  // `input_shapes` or `output_shapes` is bounded-dynamic
  // (`on_device_shape_is_dynamic()` or non-empty `dynamic_dimensions()`), since
  // unbounded dynamic kernels read physical `on_device_shape()` dimensions and
  // allocate static donated outputs. Otherwise, if the built kernel has a
  // tier-1 entry that is in flight or succeeded, returns a lookup for it.
  // Otherwise, if `unbounded_dynamic_kernel_mode_` enables the kernel,
  // materializes its execution metadata via `make_metadata`, creates a pending
  // entry, and returns a lookup carrying `unbounded_dynamic_key` and
  // `unbounded_dynamic_builder` so the kernel is built instead of the traced
  // computation. Returns nullopt in every other case, in which the caller falls
  // back to the other tiers.
  std::optional<CacheLookupInternal> GetOrCreateUnboundedDynamicCacheEntry(
      const UnboundedDynamicOpInfo& unbounded_dynamic_op_info,
      absl::Span<const Shape> input_shapes,
      absl::Span<const Shape> output_shapes)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(cache_mutex_);

  // Creates a pending entry for `key` in the static tier-1 cache, or, if
  // `unbounded_dynamic_execution_metadata` is set, in the unbounded dynamic
  // tier-1 cache. Crashes if the key is already present in that cache.
  CacheLookupInternal AddCacheEntry(
      const CompilationCacheKey& key,
      std::optional<UnboundedDynamicExecutionMetadata>
          unbounded_dynamic_execution_metadata = std::nullopt)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(cache_mutex_);

  // Creates a new bounded dynamic cache entry for the given key and input
  // shapes. If dynamic_it is not nullopt, we check that the extentless key
  // matches the dynamic iterator key, and we add it to the existing vector of
  // bounded dynamic cache entries. Otherwise, we create a new vector of bounded
  // dynamic cache entries.
  CacheLookupInternal AddBoundedDynamicCacheEntry(
      ExtentlessKey extentless_key, CompileOptionsKey compile_options_key,
      ShapeDynamismMetadata shape_dynamism_metadata,
      std::optional<BoundedDynamicCache::iterator> dynamic_it)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(cache_mutex_);

  // Schedules `executable_builder` on the compilation threadpool and publishes
  // its result to the tier-1 entry for `key` in the cache selected by `kind`,
  // going through the tier-2/3 caches first.
  void EnqueueCompilation(const CompilationCacheKey& key, CacheEntryKind kind,
                          LoadedExecutableBuilder executable_builder,
                          UniqueCompileOptions compile_options)
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Retrieves a cache entry or create a new one as needed. This updates the
  // access count and last accessed time for the cache entry if it is found.
  //
  // Parameters:
  //  - key: The key to look up in the cache.
  //  - input_shapes: The input shapes to the computation, in the order given by
  // a Traversal. This is used for checking compatibility with existing bounded
  // dynamic cache entries, or to create metadata for a new one.
  //  - output_shapes: The output shapes to the computation, in the order given
  // by a Traversal. This is used to create metadata for bounded dynamic cache
  // entries.
  //  - unbounded_dynamic_op_info: Single-op metadata when a static cache miss
  //    may be served by a compatible kernel from
  //    `UnboundedDynamicKernelRegistry`.
  //  - skip_dynamic_lookup_and_compilation: If true, only do lookups in the
  // static cache, and create a new static cache entry if needed.
  //
  // Returns:
  //   A `CacheLookupInternal` struct containing the cache lookup result.
  absl::StatusOr<CacheLookupInternal> GetOrCreateCacheEntry(
      const CompilationCacheKey& key, const std::vector<Shape>& input_shapes,
      const std::vector<Shape>& output_shapes,
      std::optional<UnboundedDynamicOpInfo> unbounded_dynamic_op_info,
      bool skip_dynamic_lookup_and_compilation = false)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(cache_mutex_);

  // Creates a dynamic kernel adapter for the given shape dynamism metadata and
  // input and output shapes.
  absl::StatusOr<DynamicKernelAdapter> CreateDynamicKernelAdapter(
      const ShapeDynamismMetadata& shape_dynamism_metadata,
      const std::vector<Shape>& input_shapes,
      const std::vector<Shape>& output_shapes,
      CompileOptionsKey compile_options_key,
      UniqueCompileOptions compile_options) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  absl::StatusOr<CompiledKernel> GetOrCompileImpl(
      const CompilationCacheKey& key, const std::vector<Shape>& input_shapes,
      const std::vector<Shape>& output_shapes,
      MlirComputationBuilder computation_builder,
      const xla::CompileOptions& compile_options,
      absl_nullable std::unique_ptr<xla::CompileOptions> owned_compile_options,
      std::optional<UnboundedDynamicOpInfo> unbounded_dynamic_op_info,
      bool use_dynamic_adapters) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Creates a padding kernel for the dynamic kernel adapter based on the shape
  // dynamism metadata and resolved dynamic shapes.
  absl::StatusOr<SharedLoadedExecutableWithMetadataFuture> CreatePaddingKernel(
      const ShapeDynamismMetadata& shape_dynamism_metadata,
      const std::vector<Shape>& static_runtime_input_shapes,
      const std::vector<Shape>& static_padded_input_shapes,
      std::vector<Shape> input_shapes_with_updated_dynamism,
      CompileOptionsKey compile_options_key,
      UniqueCompileOptions compile_options);

  // Creates a slicing kernel for the dynamic kernel adapter that executes slice
  // ops on the outputs if original padding operations induced layout changes.
  absl::StatusOr<SharedLoadedExecutableWithMetadataFuture> CreateSlicingKernel(
      const ShapeDynamismMetadata& shape_dynamism_metadata,
      const std::vector<Shape>& output_shapes,
      CompileOptionsKey compile_options_key,
      UniqueCompileOptions compile_options);

  // Sets the executable for the given key in the cache selected by `kind` if
  // it is not already set. Also sets the stats for the cache entry. For
  // `kUnboundedDynamic`, the entry's dynamic metadata is attached to the
  // executable first.
  //
  // Precondition:
  //  - `key` is already in the cache selected by `kind`.
  //  - `cache_mutex_` is not held.
  void SetExecutable(
      const CompilationCacheKey& key, CacheEntryKind kind,
      absl::StatusOr<SharedLoadedExecutableWithMetadata> executable,
      CacheEntryStats stats) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Returns true if the cache is enabled and the tier-2 cache is configured.
  [[nodiscard]] bool ShouldUseTier2Cache() const
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Tries to get the compilation result from the tier-2 cache; if not
  // found, compiles the graph and stores the executable in the tier-1/2/3
  // caches. `kind` selects the tier-1 cache the result is published to.
  //
  // Precondition:
  //  - `key` is already in the cache selected by `kind` but the executable is
  //    not set.
  //  - `cache_mutex_` is not held.
  // After the compilation is done successfully, the cache entry for `key` will
  // be updated with the compiled executable.
  void GetFromTier2OrCompile(const CompilationCacheKey& key,
                             CacheEntryKind kind,
                             LoadedExecutableBuilder executable_builder,
                             UniqueCompileOptions compile_options)
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Returns the lazily created backup compilation pool, creating it on first
  // tier-3 read timeout.
  [[nodiscard]] ThreadPool* absl_nonnull GetOrCreateBackupCompilationPool()
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Handles a tier-3 read that completed within the grace timeout.
  [[nodiscard]] Tier3OrCompileResult HandleFastTier3ReadResult(
      const CompilationCacheKey& key, absl::StatusOr<std::string> read_result,
      LoadedExecutableBuilder executable_builder,
      UniqueCompileOptions compile_options,
      const std::optional<xla::PjRtDeviceDimensions>& subslice_origin,
      const std::optional<xla::PjRtDeviceDimensions>& subslice_bounds,
      const std::optional<std::vector<int64_t>>&  // INT_VEC_OK
          resolved_device_assignment) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // After a tier-3 read timeout, races a backup local compilation against the
  // in-flight tier-3 read sharing rendezvous `state` and returns the winner.
  [[nodiscard]] Tier3OrCompileResult RunBackupCompileRace(
      const CompilationCacheKey& key, absl::Duration grace_timeout,
      absl_nonnull std::shared_ptr<Tier3ReadState> state,
      LoadedExecutableBuilder executable_builder,
      UniqueCompileOptions compile_options) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Resolves a tier-2 miss using a read-first tier-3 lookup bounded by
  // `kDefaultTier3ReadGraceTimeout`, falling back to a local compile on miss,
  // corrupt entry, or timeout.
  [[nodiscard]] Tier3OrCompileResult ResolveFromTier3OrCompile(
      const CompilationCacheKey& key,
      LoadedExecutableBuilder executable_builder,
      UniqueCompileOptions compile_options,
      const std::optional<xla::PjRtDeviceDimensions>& subslice_origin,
      const std::optional<xla::PjRtDeviceDimensions>& subslice_bounds,
      const std::optional<std::vector<int64_t>>&  // INT_VEC_OK
          resolved_device_assignment) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Writes the executable (or raw tier-3 bytes when present) to tier-2,
  // releases `lock`, and records tier-2 write stats on the tier-1 entry.
  void WriteTier2CacheAndUpdateStats(
      const CompilationCacheKey& key, CacheEntryKind kind,
      std::optional<std::string_view> raw_bytes,
      const SharedLoadedExecutableWithMetadata& executable,
      Tier2CacheEntryLock& lock, absl::Duration pre_compile_duration)
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Tries to get the compilation result from the tier-3 cache; if not found,
  // compiles the graph and stores the executable in the tier-1/2/3 caches.
  // `kind` selects the tier-1 cache the result is published to.
  //
  // Precondition:
  //  - `key` is already in the cache selected by `kind` but the executable is
  //    not set.
  //  - `key` is not in the tier-2 cache.
  //  - `cache_mutex_` is not held.
  //  - `lock` is the lock for the tier-2 cache entry for `key` and held.
  // `subslice_origin` and `subslice_bounds` record where a tier-3 cached
  // executable is loaded (see GetSubslicePlacement).
  // After the compilation is done successfully, the cache entry for `key` will
  // be updated with the compiled executable.
  void GetFromTier3OrCompile(
      const CompilationCacheKey& key, CacheEntryKind kind,
      LoadedExecutableBuilder executable_builder,
      UniqueCompileOptions compile_options,
      const std::optional<xla::PjRtDeviceDimensions>& subslice_origin,
      const std::optional<xla::PjRtDeviceDimensions>& subslice_bounds,
      const std::optional<std::vector<int64_t>>&  // INT_VEC_OK
          resolved_device_assignment,
      Tier2CacheEntryLock& lock, absl::Time request_start)
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Compiles `executable_builder` on the local PjRt client and measures compile
  // duration without publishing the result to the tier-1 cache.
  [[nodiscard]] LocalCompileResult CompileLocal(
      LoadedExecutableBuilder executable_builder,
      UniqueCompileOptions compile_options) ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Compiles the graph and stores the executable in the tier-1 cache selected
  // by `kind`.
  //
  // Precondition:
  //  - `key` is already in the cache selected by `kind`.
  //  - `cache_mutex_` is not held.
  // After the compilation is done successfully, the cache entry for `key` will
  // be updated with the compiled executable.
  //
  // This function is used by `GetFromTier2OrCompile()` to compile the graph
  // after a failed tier-2 cache lookup.
  void Compile(const CompilationCacheKey& key, CacheEntryKind kind,
               LoadedExecutableBuilder executable_builder,
               UniqueCompileOptions compile_options)
      ABSL_LOCKS_EXCLUDED(cache_mutex_);

  // Main mutex for protecting cache statistics and cache-only mode.
  mutable absl::Mutex cache_mutex_;

  // Thread pool for running compilations concurrently.
  std::unique_ptr<ThreadPool> compilation_pool_;

  // Worker count of `compilation_pool_`, cached so lazy backup-pool creation
  // does not dereference `compilation_pool_` while `~CompilationCache()` resets
  // it.
  int num_compilation_threads_ ABSL_GUARDED_BY(cache_mutex_) = 0;

  // Thread pool for running tier-3 cache reads so slow remote reads can be
  // bounded by `kDefaultTier3ReadGraceTimeout` without blocking compilation.
  absl_nullable std::unique_ptr<ThreadPool> tier3_read_pool_;

  // Lower-priority thread pool for running backup compilations when a tier-3
  // cache read exceeds `kDefaultTier3ReadGraceTimeout`. Created lazily on the
  // first timeout.
  absl_nullable std::unique_ptr<ThreadPool> backup_compilation_pool_
      ABSL_GUARDED_BY(cache_mutex_);

  // The cache of successfully compiled and in flight executables.
  absl::flat_hash_map<CompilationCacheKey, CacheEntry,
                      CompilationCacheKey::Hash>
      executable_cache_ ABSL_GUARDED_BY(cache_mutex_);

  // The cache of successfully compiled and in flight executables with bounded
  // dynamic shapes.
  BoundedDynamicCache bounded_dynamic_cache_ ABSL_GUARDED_BY(cache_mutex_);

  // The tier-1 entries of registered unbounded dynamic kernels, keyed by the
  // kernel's key. Holds in-flight, successful and failed builds alike; failed
  // entries stay until eviction and are skipped by lookups.
  absl::flat_hash_map<CompilationCacheKey, CacheEntry,
                      CompilationCacheKey::Hash>
      unbounded_dynamic_cache_ ABSL_GUARDED_BY(cache_mutex_);

  // Cache statistics.
  mutable PerfStats perf_stats_ ABSL_GUARDED_BY(cache_mutex_);
  // If true, the cache will be enabled. If false, the cache will be disabled
  // and every computation graph will be compiled from scratch (this is useful
  // for debugging and perf analysis).
  bool allow_cache_mode_ ABSL_GUARDED_BY(cache_mutex_) = true;
  // If true, the cache will only lookup and not compile. Any cache miss will
  // result in an error.
  bool cache_only_mode_ ABSL_GUARDED_BY(cache_mutex_) = false;
  // If true, the cache will dump the input StableHLO module for any cache
  // misses.
  bool dump_on_cache_miss_ ABSL_GUARDED_BY(cache_mutex_) = false;
  // Which kernels of the `UnboundedDynamicKernelRegistry` a cache miss may load
  // instead of compiling the traced computation, provided
  // `unbounded_dynamic_op_info` is populated. Initialized from
  // TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS when the cache is created,
  // which crashes if the value is invalid; `kDefault` when unset.
  UnboundedDynamicKernelMode unbounded_dynamic_kernel_mode_
      ABSL_GUARDED_BY(cache_mutex_) = UnboundedDynamicKernelMode::kDefault;

  // Override for `kDefaultTier3ReadGraceTimeout`, used only in tests so
  // timeout tests do not wait 15s each.
  absl::Duration tier3_read_grace_timeout_for_testing_
      ABSL_GUARDED_BY(cache_mutex_) = kDefaultTier3ReadGraceTimeout;

  // Optional override for `ReadFromTier3Cache`, used only in tests.
  absl_nullable std::shared_ptr<const Tier3Reader> tier3_reader_for_testing_
      ABSL_GUARDED_BY(cache_mutex_);

  // Optional callback invoked after `Tier3ReadState::RunRead` finishes updating
  // `Tier3ReadState`, used only in tests.
  absl_nullable std::shared_ptr<const Tier3ReadDoneCallback>
      tier3_read_done_for_testing_ ABSL_GUARDED_BY(cache_mutex_);

  // Registry queried for unbounded dynamic kernels on static cache misses.
  // Defaults to `&UnboundedDynamicKernelRegistry::GetInstance()`, and may be
  // overridden in tests via `CompilationCacheTestHelper::RestartWithRegistry`.
  const UnboundedDynamicKernelRegistry* absl_nonnull
      unbounded_dynamic_kernel_registry_;

  // The current initialization options.
  CompilationCacheInitializationOptions options_ ABSL_GUARDED_BY(cache_mutex_);

  // Whether the cache has been fully initialized (thread pools started).
  bool initialized_ ABSL_GUARDED_BY(cache_mutex_) = false;
};

// Returns the number of threads to use for compilation based on the flag value,
// the NPROC environment variable, or the number of logical CPUs this process
// may run on. Guaranteed to be > 0.
[[nodiscard]] int GetNumCompilationThreads();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_COMPILATION_CACHE_H_
