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

#include "csrc/common/compilation_cache.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <future>
#include <ios>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/base/const_init.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/flags/flag.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/log/check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/mutex.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache_utils.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/contain.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/flags.h"
#include "csrc/common/reroute_warnings.h"
#include "csrc/common/shape.h"
#include "csrc/common/thread_pool.h"
#include "csrc/common/tier2_compilation_cache.h"
#include "csrc/common/tier3_compilation_cache.h"
#include "csrc/common/to_string.h"
#include "csrc/common/tpu_subslice_utils.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/common/utils.h"
#include "csrc/internal/dynamism/dynamism_ops.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/pjrt/pjrt_state.h"
#include "mlir/IR/MLIRContext.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "tsl/platform/cpu_info.h"
#include "tsl/platform/numbers.h"
#include "xla/hlo/utils/concurrency/concurrency_utils.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"

ABSL_FLAG(int32_t, torch_tpu_internal_num_compilation_threads, 0,
          "The number of threads to use for compilation. If 0, use the default "
          "number of threads based on the number of logical CPUs the process "
          "may run on.");

namespace torch_tpu {

namespace {

// Returns true if the future is ready.
bool IsFutureReady(const SharedLoadedExecutableWithMetadataFuture& future) {
  return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
}

// Returns the value of the NPROC environment variable (a positive integer), or
// 0 if it is not set or has an invalid value. This function is memoized, so
// the environment variable is only read once.
[[nodiscard]] int GetNumProcs() {
  static const int num_procs = [] {
    const auto env_var = GetIntegerEnvOnce<kNprocEnvVar>();
    return (env_var.has_value() && *env_var > 0) ? *env_var : 0;
  }();
  return num_procs;
}

// Reads TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS, treating an unset
// value as "default". Returns an error for any other value, which is likely a
// typo that would otherwise go unnoticed.
absl::StatusOr<UnboundedDynamicKernelMode>
GetUnboundedDynamicKernelModeFromEnv() {
  const std::string value =
      GetEnvOnce<kTorchTpuInternalUseUnboundedDynamicKernelsEnvVar>().value_or(
          "default");
  if (value == "none") {
    return UnboundedDynamicKernelMode::kNone;
  }
  if (value == "all") {
    return UnboundedDynamicKernelMode::kAll;
  }
  if (value == "default") {
    return UnboundedDynamicKernelMode::kDefault;
  }
  return TT_ERROR(error::kInvalidArgument)
         << "expected " << kTorchTpuInternalUseUnboundedDynamicKernelsEnvVar
         << " to be \"none\", \"default\" or \"all\", got \"" << value << "\"";
}

// Returns true if any shape in `shapes` is bounded-dynamic.
[[nodiscard]] bool HasBoundedDynamicShape(
    const absl::Span<const Shape> shapes) {
  for (const Shape& shape : shapes) {
    if (shape.on_device_shape_is_dynamic() ||
        !shape.dynamic_dimensions().empty()) {
      return true;
    }
  }
  return false;
}

}  // namespace

// Returns the number of threads to use for compilation.
//
// `num_procs` is the value of the `NPROC` environment variable, or 0 if it is
// not set or has an invalid value.
int GetNumCompilationThreads(const int num_procs) {
  // Is the flag set?
  if (const int num_threads =
          GetFlagOnce<int32_t,
                      &FLAGS_torch_tpu_internal_num_compilation_threads>();
      num_threads != 0) {
    ABSL_CHECK_GE(num_threads, 0)  // CRASH_OK
        << "Invalid number of flag "
           "--torch_tpu_internal_num_compilation_threads: "
        << num_threads << ". Must be >= 0.";
    ABSL_VLOG(1) << "Using " << num_threads
                 << " compilation threads based on "
                    "--torch_tpu_internal_num_compilation_threads.";
    return num_threads;
  }

  int num_cpus;
  int num_hyperthreads_per_cpu;
  std::string_view method;
  // The flag is not set. Is NPROC set?
  if (num_procs > 0) {
    num_cpus = num_procs;
    num_hyperthreads_per_cpu = 4;
    method = "NPROC";
  } else {
    // NPROC is not set; use one thread per logical CPU that this process may
    // run on (its CPU affinity mask), as XLA's default executor does. Unlike
    // the number of online CPUs, this respects `taskset`, cpuset cgroups and
    // per-rank CPU pinning.
    num_cpus = tsl::port::MaxParallelism();
    num_hyperthreads_per_cpu = 1;
    method = "CPU affinity";
  }

  // Take out one entire CPU core so as to not interfere with the PyTorch main
  // thread. If the machine has only 1 CPU core, then use only 1 thread for the
  // compilation cache.
  int concurrency =
      (num_cpus > 1) ? std::max(1, num_cpus - 1) * num_hyperthreads_per_cpu : 1;

  ABSL_VLOG(1) << "Using " << concurrency << " compilation threads based on "
               << method;
  return concurrency;
}

int GetNumCompilationThreads() {
  return GetNumCompilationThreads(GetNumProcs());
}

void CompilationCache::EnsureInitialized() {
  absl::MutexLock lock(cache_mutex_);
  if (initialized_) return;

  // Spawn worker threads in the container for memory tracking, if memory
  // tracking flag is enabled.

  ScopedMemMeasuringContainer container;
  // Force initialization of XLA concurrency threads inside the container so
  // they are tracked.
  xla::concurrency::DefaultExecutor();

  compilation_pool_ = std::make_unique<torch_tpu::ThreadPool>(
      // The actual thread name will be "tf_tt_compile" in logs.
      "tt_compile", GetNumCompilationThreads());
  num_compilation_threads_ = compilation_pool_->NumThreads();

  // Spawn a dedicated pool for tier-3 reads so remote I/O can be bounded by a
  // grace timeout without blocking coordinator threads; the backup compilation
  // pool is created lazily on the first timeout.
  if (UsesTier3CompilationCache()) {
    tier3_read_pool_ = std::make_unique<torch_tpu::ThreadPool>(
        // The actual thread name will be "tf_tt_tier3_rd" in logs.
        "tt_tier3_rd", num_compilation_threads_,
        /*low_latency_hint=*/false);
  }

  initialized_ = true;
}

CompilationCache::CompilationCache(
    const UnboundedDynamicKernelRegistry* absl_nonnull const
        unbounded_dynamic_kernel_registry)
    : unbounded_dynamic_kernel_registry_(unbounded_dynamic_kernel_registry) {
  TT_ASSIGN_OR_CRASH(  // CRASH_OK=invalid env var, fail at startup
      unbounded_dynamic_kernel_mode_, GetUnboundedDynamicKernelModeFromEnv());
}

CompilationCache::~CompilationCache() {
  ABSL_VLOG(1) << "CompilationCache shutting down.";
  // Join coordinators first while backup and tier-3 read pools are still alive,
  // then drain backup workers and tier-3 readers before evicting entries.
  compilation_pool_.reset();
  std::unique_ptr<ThreadPool> backup_pool;
  {
    absl::MutexLock lock(cache_mutex_);
    backup_pool = std::move(backup_compilation_pool_);
  }
  backup_pool.reset();
  tier3_read_pool_.reset();
  EvictAll();
  absl::MutexLock lock(cache_mutex_);
  ABSL_LOG(INFO) << "CompilationCache final stats: " << perf_stats_;
}

absl::Mutex CompilationCache::cache_instance_mutex_(absl::kConstInit);

absl_nullable std::unique_ptr<CompilationCache>&
CompilationCache::GetInstanceNoLock() {
  static absl::NoDestructor<std::unique_ptr<CompilationCache>> instance(
      // Cannot call std::make_unique here as the ctor is private.
      new CompilationCache());
  return *instance;
}

CompilationCache& CompilationCache::GetInstance() {
  absl::MutexLock lock(cache_instance_mutex_);
  auto& instance = GetInstanceNoLock();
  ABSL_CHECK(instance != nullptr)  // CRASH_OK
      << "Cannot use CompilationCache after it has been shut down.";
  return *instance;
}

void CompilationCache::ShutDown() {
  absl::MutexLock lock(cache_instance_mutex_);
  auto& instance = GetInstanceNoLock();
  ABSL_CHECK(instance != nullptr)  // CRASH_OK
      << "The CompilationCache has already been shut down. Don't shut down "
         "twice.";
  instance.reset();
}

void CompilationCache::Restart() {
  absl::MutexLock lock(cache_instance_mutex_);
  auto& instance = GetInstanceNoLock();
  // Cannot call std::make_unique here as the ctor is private.
  instance.reset(new CompilationCache());
}

bool CompilationCache::IsInitialized() const {
  absl::MutexLock lock(cache_mutex_);
  return initialized_;
}

void CompilationCache::SetOptions(
    const CompilationCacheInitializationOptions& options) {
  absl::MutexLock lock(cache_mutex_);
  options_ = options;
  // TODO(jparkerh): Consolidate cache_only_mode_ into options_.cache_only.
  cache_only_mode_ = options.cache_only;
}

// Sets the executable promise for the given key. If the promise is already
// satisfied, this function will do nothing.
static void TrySetExecutablePromise(
    const CompilationCacheKey& key, LoadedExecutablePromise& promise,
    const absl::StatusOr<SharedLoadedExecutableWithMetadata>& executable) {
  try {
    promise.set_value(std::move(executable));
    ABSL_VLOG(1) << "Set executable for key: " << key;
  } catch (const std::future_error& e) {
    // Check if it's the specific "already satisfied" error.
    if (e.code() == std::future_errc::promise_already_satisfied) {
      // This is expected, as another thread may have already compiled the
      // executable. If we are trying to set a status, print it here so
      // it's logged.
      ABSL_VLOG(1) << "Another thread already set the executable for key: "
                   << key;
      if (!executable.ok()) {
        ABSL_VLOG(1) << "Couldn't set " << key
                     << " with status: " << executable.status();
      }
    } else {
      ABSL_LOG(FATAL)  // CRASH_OK=TorchTPU bug
          << "Unexpected future_error: " << e.what();
    }
  }
}

bool CompilationCache::TryEvictKeyLocked(const CompilationCacheKey& key) {
  // A key lives in at most one of the tier-1 maps.
  for (auto* cache : {&executable_cache_, &unbounded_dynamic_cache_}) {
    const auto it = cache->find(key);
    if (it == cache->end()) {
      continue;
    }
    ABSL_VLOG_EVERY_N(1, 100) << "Evicting compilation future for key: " << key;
    if (IsFutureReady(it->second.executable_future())) {
      // The compilation is completed, so we can evict it immediately.
      cache->erase(it);
      ABSL_VLOG(1) << "Evicted compilation future for key: " << key;
      return true;
    }
    ABSL_VLOG_EVERY_N(1, 100)
        << "Waiting for compilation to complete for key: " << key;
    return false;
  }
  ABSL_VLOG(1) << "Key already evicted by another thread: " << key;
  return true;
}

void CompilationCache::EvictAll() {
  {
    auto stats = GetCacheStats();
    ABSL_VLOG(1) << "Evicted compilation state: " << stats;
    std::for_each(stats.per_entry_stats.begin(), stats.per_entry_stats.end(),
                  [](const auto& entry) { ABSL_VLOG(1) << entry; });
  }
  // Get all existing keys from the cache - these are the entries we need to
  // evict. We cannot promise to evict new entries created during the eviction
  // process, as that work may never end.
  absl::flat_hash_set<CompilationCacheKey, CompilationCacheKey::Hash>
      keys_to_evict;
  {
    absl::MutexLock lock(cache_mutex_);
    for (const auto& [key, cache_entry] : executable_cache_) {
      keys_to_evict.insert(key);
    }
    for (const auto& [key, cache_entry] : unbounded_dynamic_cache_) {
      keys_to_evict.insert(key);
    }
  }

  // Keep evicting compiled keys until there are no more keys to evict,
  // waiting 1 second between iterations to give in-flight compilations a
  // chance to complete and update the cache.
  //
  // We chose a busy-wait loop as the alternative is much more complex.
  for (; !keys_to_evict.empty(); absl::SleepFor(absl::Seconds(1))) {
    absl::MutexLock lock(cache_mutex_);
    const auto keys = keys_to_evict;
    // Loop over a copy of keys_to_evict, as we will modify it during
    // the loop and invalidate its iterator.
    for (const auto& key : keys) {
      if (TryEvictKeyLocked(key)) {
        keys_to_evict.erase(key);
      }
    }
    // Release the lock here to give in-flight compilations a chance to
    // complete and update the cache.
  }
  // Clear bounded dynamic cache entries.
  {
    absl::MutexLock lock(cache_mutex_);
    bounded_dynamic_cache_.clear();
  }

  ABSL_LOG(INFO) << "Compilation cache evicted.";
}

void CompilationCache::SetAllowCacheMode(bool allow) {
  absl::MutexLock lock(cache_mutex_);
  allow_cache_mode_ = allow;
  ABSL_LOG(INFO) << "CompilationCache allow-cache mode set to: " << allow;
}

void CompilationCache::SetCacheOnlyMode(bool cache_only) {
  absl::MutexLock lock(cache_mutex_);
  cache_only_mode_ = cache_only;
  ABSL_LOG(INFO) << "CompilationCache cache-only mode set to: " << cache_only;
}

void CompilationCache::SetDumpOnCacheMissMode(bool enable) {
  absl::MutexLock lock(cache_mutex_);
  dump_on_cache_miss_ = enable;
  ABSL_LOG(INFO) << "CompilationCache dump-on-miss mode set to: " << enable;
}

bool CompilationCache::GetDumpOnCacheMissMode() const {
  absl::MutexLock lock(cache_mutex_);
  return dump_on_cache_miss_;
}

int64_t CompilationCache::GetCacheRequests() const {
  absl::MutexLock lock(cache_mutex_);
  return perf_stats_.num_cache_reqs;
}

int64_t CompilationCache::GetCacheHits() const {
  absl::MutexLock lock(cache_mutex_);
  return perf_stats_.num_cache_hits;
}

int64_t CompilationCache::GetCacheMisses() const {
  absl::MutexLock lock(cache_mutex_);
  return perf_stats_.num_cache_misses();
}

PerfStats CompilationCache::GetCacheStats() const {
  absl::MutexLock lock(cache_mutex_);
  PerfStats stats = perf_stats_;

  auto peak_mem_or = ContainerPeakHostMemoryBytes();
  if (peak_mem_or.ok()) {
    stats.peak_compilation_memory_bytes = peak_mem_or.value();
  } else {
    ABSL_LOG(WARNING) << "Failed to get peak memory usage for stats: "
                      << peak_mem_or.status();
  }

  stats.per_entry_stats.reserve(executable_cache_.size());
  for (const auto& [key, cache_entry] : executable_cache_) {
    stats.per_entry_stats.push_back({
        {cache_entry.stats()},
        key,
    });
  }
  return stats;
}

const CacheEntry* CompilationCache::FindCacheEntryOrNull(
    const CompilationCacheKey& key, const CacheEntryKind kind) const {
  const auto& cache = (kind == CacheEntryKind::kStatic)
                          ? executable_cache_
                          : unbounded_dynamic_cache_;
  const auto it = cache.find(key);
  return it == cache.end() ? nullptr : &it->second;
}

std::optional<CompilationCache::CacheLookupInternal>
CompilationCache::GetCacheEntry(const CompilationCacheKey& key,
                                const CacheEntryKind kind) const {
  const CacheEntry* cache_entry = FindCacheEntryOrNull(key, kind);
  if (cache_entry == nullptr) {
    return std::nullopt;
  }

  // Failed unbounded dynamic entries are skipped by the caller, which falls
  // back to the static path, so they don't count as hits.
  const SharedLoadedExecutableWithMetadataFuture& future =
      cache_entry->executable_future();
  const bool skipped = kind == CacheEntryKind::kUnboundedDynamic &&
                       IsFutureReady(future) && !future.get().ok();
  if (!skipped) {
    perf_stats_.num_cache_hits++;
    cache_entry->stats().read_count++;
    cache_entry->stats().last_read = absl::Now();
    ABSL_VLOG(2) << "Compilation cache " << kind << " HIT for key: " << key;
  }
  return CacheLookupInternal{
      .executable_promise = cache_entry->executable_promise(),
      .executable_future = cache_entry->executable_future(),
      .needs_compilation = false,
      .dump_on_cache_miss = false,
      .is_unbounded_dynamic = kind == CacheEntryKind::kUnboundedDynamic,
  };
}

std::optional<CompilationCache::BoundedDynamicCache::iterator>
CompilationCache::GetBoundedDynamicCacheEntries(ExtentlessKey extentless_key) {
  if (auto it = bounded_dynamic_cache_.find(extentless_key);
      it != bounded_dynamic_cache_.end()) {
    return it;
  }
  return std::nullopt;
}

CompilationCache::CacheLookupInternal CompilationCache::AddCacheEntry(
    const CompilationCacheKey& key,
    std::optional<UnboundedDynamicExecutionMetadata>
        unbounded_dynamic_execution_metadata) {
  const bool is_unbounded = unbounded_dynamic_execution_metadata.has_value();
  if (is_unbounded) {
    ABSL_CHECK_GE(  // CRASH_OK=negative id_key is reserved for static keys
        key.id_key(), 0)
        << "Unbounded dynamic cache key must have non-negative id_key, got "
        << key << ". This is a TorchTPU bug.";
  }
  // Bind by reference: both operands are lvalues of the same type, so the
  // conditional is an lvalue and no map copy happens.
  auto& cache = is_unbounded ? unbounded_dynamic_cache_ : executable_cache_;
  const auto [entry, inserted] = cache.insert(
      {key, CacheEntry(std::move(unbounded_dynamic_execution_metadata))});
  ABSL_CHECK(inserted)  // CRASH_OK
      << "Key already exists in "
      << (is_unbounded ? "unbounded dynamic" : "static") << " cache: " << key;
  return CacheLookupInternal{
      .executable_promise = entry->second.executable_promise(),
      .executable_future = entry->second.executable_future(),
      .needs_compilation = true,
      .dump_on_cache_miss = false,
      .is_unbounded_dynamic = is_unbounded,
  };
}

CompilationCache::CacheLookupInternal
CompilationCache::AddBoundedDynamicCacheEntry(
    ExtentlessKey extentless_key, CompileOptionsKey compile_options_key,
    ShapeDynamismMetadata shape_dynamism_metadata,
    std::optional<CompilationCache::BoundedDynamicCache::iterator> dynamic_it) {
  std::vector<BoundedDynamicCacheEntry>* entries;
  if (dynamic_it.has_value()) {
    ABSL_CHECK(extentless_key == (*dynamic_it)->first)  // CRASH_OK
        << "Extentless key does not match dynamic iterator"
        << ToString(extentless_key)
        << ", dynamic iterator key: " << ToString((*dynamic_it)->first);
    entries = &(*dynamic_it)->second;
  } else {
    auto [entry, inserted] = bounded_dynamic_cache_.insert(
        {extentless_key, std::vector<BoundedDynamicCacheEntry>()});
    ABSL_CHECK(inserted)  // CRASH_OK
        << "Key already exists in bounded dynamic cache: "
        << ToString(extentless_key);
    entries = &entry->second;
  }

  const GraphKey graph_key(extentless_key,
                           DimensionsKey(shape_dynamism_metadata));
  CompilationCacheKey middle_executable_key(graph_key, compile_options_key);
  entries->push_back(BoundedDynamicCacheEntry{
      .middle_executable_key = middle_executable_key,
      .shape_dynamism_metadata = shape_dynamism_metadata,
  });

  auto cache_lookup = AddCacheEntry(middle_executable_key);
  cache_lookup.shape_dynamism_metadata = shape_dynamism_metadata;
  return cache_lookup;
}

std::optional<CompilationCache::CacheLookupInternal>
CompilationCache::GetOrCreateUnboundedDynamicCacheEntry(
    const UnboundedDynamicOpInfo& unbounded_dynamic_op_info,
    const absl::Span<const Shape> input_shapes,
    const absl::Span<const Shape> output_shapes) {
  if (unbounded_dynamic_kernel_mode_ == UnboundedDynamicKernelMode::kNone) {
    return std::nullopt;
  }
  // Unbounded dynamic kernels receive physical `on_device_shape().dimensions()`
  // from `PrepareDynamicExecutionArguments` and static donated outputs, so
  // bounded-dynamic shapes (which carry padded upper bounds and on-device size
  // metadata) must bypass the registry and fall back to XLA.
  const bool input_is_bounded_dynamic = HasBoundedDynamicShape(input_shapes);
  const bool output_is_bounded_dynamic = HasBoundedDynamicShape(output_shapes);
  if (input_is_bounded_dynamic || output_is_bounded_dynamic) {
    return std::nullopt;
  }
  std::optional<UnboundedDynamicKernel> dynamic_kernel =
      unbounded_dynamic_kernel_registry_->FindUnboundedDynamicKernel(
          {.op_name = unbounded_dynamic_op_info.op_name,
           .input_shapes = input_shapes,
           .output_shapes = output_shapes,
           .op_param_cache_keys =
               unbounded_dynamic_op_info.op_param_cache_keys});
  if (!dynamic_kernel.has_value()) {
    return std::nullopt;
  }

  const CompilationCacheKey dynamic_key = dynamic_kernel->key;
  std::optional<CacheLookupInternal> cache_lookup =
      GetCacheEntry(dynamic_key, CacheEntryKind::kUnboundedDynamic);
  if (!cache_lookup.has_value()) {
    const bool mode_enables_kernel =
        unbounded_dynamic_kernel_mode_ == UnboundedDynamicKernelMode::kAll ||
        (unbounded_dynamic_kernel_mode_ ==
             UnboundedDynamicKernelMode::kDefault &&
         dynamic_kernel->enabled_by_default);
    if (cache_only_mode_ || !mode_enables_kernel) {
      return std::nullopt;
    }
    ABSL_CHECK(  // CRASH_OK=null kernel callback is a registration bug
        dynamic_kernel->build != nullptr &&
        dynamic_kernel->make_metadata != nullptr)
        << "Unbounded dynamic kernel for op "
        << unbounded_dynamic_op_info.op_name
        << " must provide non-null build and make_metadata callbacks. This is "
           "a TorchTPU bug.";
    ABSL_VLOG(2) << "Creating an unbounded dynamic cache entry for key: "
                 << dynamic_key;
    cache_lookup = AddCacheEntry(dynamic_key, dynamic_kernel->make_metadata());
    cache_lookup->unbounded_dynamic_key = dynamic_key;
    cache_lookup->unbounded_dynamic_builder = std::move(dynamic_kernel->build);
    perf_stats_.num_unbounded_dynamic_hits++;
    return cache_lookup;
  }

  // In-flight entries are served as well: callers then wait on the same future
  // as the thread that created the entry instead of compiling themselves.
  const SharedLoadedExecutableWithMetadataFuture& future =
      cache_lookup->executable_future;
  if (!IsFutureReady(future) || future.get().ok()) {
    perf_stats_.num_unbounded_dynamic_hits++;
    return cache_lookup;
  }

  // A failed entry stays in the cache until eviction and is skipped by every
  // later lookup (falling back to the static path), so log once.
  ABSL_LOG_FIRST_N(WARNING, 1)
      << "Skipping unbounded dynamic cache entry whose compilation failed for "
         "key: "
      << dynamic_key;
  return std::nullopt;
}

std::optional<absl::StatusOr<CompilationCache::CacheLookupInternal>>
CompilationCache::TryLookupBoundedDynamicEntryLocked(
    const CompilationCacheKey& key, const std::vector<Shape>& input_shapes,
    const std::vector<Shape>& output_shapes,
    const BoundedDynamicCache::iterator dynamic_it) {
  for (const auto& entry : dynamic_it->second) {
    if (entry.shape_dynamism_metadata.IsStaticShapeCompatible(input_shapes) &&
        entry.middle_executable_key.compile_options_key() ==
            key.compile_options_key()) {
      ABSL_VLOG(2) << "Compilation cache DYNAMIC HIT for key: " << key;

      // The registry is only consulted for the original request (step 2),
      // so the middle executable is only looked up statically.
      absl::StatusOr<CacheLookupInternal> cache_lookup = GetOrCreateCacheEntry(
          entry.middle_executable_key, input_shapes, output_shapes,
          /*unbounded_dynamic_op_info=*/std::nullopt,
          /*skip_dynamic_lookup_and_compilation=*/true);
      if (cache_lookup.ok()) {
        cache_lookup->shape_dynamism_metadata = entry.shape_dynamism_metadata;
      }
      return cache_lookup;
    }
  }
  return std::nullopt;
}

absl::StatusOr<CompilationCache::CacheLookupInternal>
CompilationCache::GetOrCreateCacheEntry(
    const CompilationCacheKey& key, const std::vector<Shape>& input_shapes,
    const std::vector<Shape>& output_shapes,
    const std::optional<UnboundedDynamicOpInfo> unbounded_dynamic_op_info,
    bool skip_dynamic_lookup_and_compilation) {
  if (!allow_cache_mode_) {
    ABSL_LOG(WARNING) << "CompilationCache is disabled. key: " << key;
    // We insert an entry into the cache anyway so we can keep track of it and
    // safely evict it later.
    auto cache_lookup_or = GetCacheEntry(key, CacheEntryKind::kStatic);
    if (cache_lookup_or.has_value()) {
      return *std::move(cache_lookup_or);
    }
    return AddCacheEntry(key);
  }

  // 1. Try to find a static CacheEntry.
  if (auto cache_lookup_or = GetCacheEntry(key, CacheEntryKind::kStatic);
      cache_lookup_or.has_value()) {
    return *std::move(cache_lookup_or);
  }
  ABSL_VLOG(2) << "Compilation cache STATIC MISS #"
               << perf_stats_.num_cache_misses() << " for key: " << key;

  // 2. Try the unbounded dynamic kernel registry, if the caller allows it: a
  // compatible kernel is served from its existing entry or gets a pending entry
  // created for it. Unbounded dynamic entries live in their own tier-1 cache
  // under the kernel's key, so requests that disallow them can never observe
  // one through the static lookups above or below.
  //
  // Note that the static lookup above takes precedence: if a disallowing
  // request (e.g. torch.compile) already created a static entry for this exact
  // key, an allowing request is served the traced executable instead.
  if (unbounded_dynamic_op_info.has_value()) {
    if (std::optional<CacheLookupInternal> cache_lookup =
            GetOrCreateUnboundedDynamicCacheEntry(*unbounded_dynamic_op_info,
                                                  input_shapes, output_shapes);
        cache_lookup.has_value()) {
      return *std::move(cache_lookup);
    }
    ABSL_VLOG(2) << "Compilation cache UNBOUNDED DYNAMIC MISS for key: " << key;
  }

  // 3. Try to find a bounded dynamic cache entry. We hold on to the iterator to
  // avoid having to look up the extentless key again later.
  std::optional<BoundedDynamicCache::iterator> dynamic_it =
      skip_dynamic_lookup_and_compilation
          ? std::nullopt
          : GetBoundedDynamicCacheEntries(key.graph_key().extentless_key());
  if (dynamic_it.has_value()) {
    if (auto lookup = TryLookupBoundedDynamicEntryLocked(
            key, input_shapes, output_shapes, *dynamic_it);
        lookup.has_value()) {
      return *std::move(lookup);
    }
  }

  ABSL_VLOG(2) << "Compilation cache DYNAMIC MISS for key: " << key;

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Only reachable via internal
                 // _set_cache_only() API.
      !cache_only_mode_, error::kFailedPrecondition)
      << "The user has asserted that no more compilation should happen; yet "
         "compilation is needed for key: "
      << key;

  // 4. We didn't find a compatible entry, so we need to create a new one.
  ABSL_VLOG(2) << "[TtPerf] Compilation cache MISS #"
               << perf_stats_.num_cache_misses() << " for key: " << key;

  // Do we need to create a dynamic cache entry?
  bool create_dynamic_entry =
      !skip_dynamic_lookup_and_compilation &&
      std::any_of(input_shapes.begin(), input_shapes.end(), [](const Shape& s) {
        return !s.dynamic_dimensions().empty();
      });
  if (create_dynamic_entry) {
    auto dynamism_metadata = ShapeDynamismMetadata(input_shapes, output_shapes);
    ABSL_VLOG(2) << "Creating a dynamic cache entry for key: " << key;
    return AddBoundedDynamicCacheEntry(key.graph_key().extentless_key(),
                                       key.compile_options_key(),
                                       dynamism_metadata, dynamic_it);
  }

  // 5. Lastly, create a static cache entry.
  ABSL_VLOG(2) << "Creating a static cache entry for key: " << key;
  return AddCacheEntry(key);
}

bool CompilationCache::IsExecutableReady(const CompilationCacheKey& key,
                                         const CacheEntryKind kind) const {
  absl::MutexLock lock(cache_mutex_);
  if (const CacheEntry* cache_entry = FindCacheEntryOrNull(key, kind);
      cache_entry != nullptr) {
    return IsFutureReady(cache_entry->executable_future());
  }
  return false;
}

namespace {

// Returns true if the default layout is different between any input / output
// shape pair. If we are unable to retrieve layouts, or the vector sizes don't
// match, we return true.
bool AnyInducesLayoutChange(const std::vector<Shape>& input_shapes,
                            const std::vector<Shape>& output_shapes,
                            xla::PjRtClient* client) {
  if (input_shapes.size() != output_shapes.size()) {
    return true;
  }
  for (int i = 0; i < input_shapes.size(); ++i) {
    const Shape& input_shape = input_shapes[i];
    auto input_element_type =
        ConvertTo<xla::PrimitiveType>(input_shape.dtype());
    auto input_layout =
        client->GetDefaultLayout(input_element_type, input_shape.dimensions());
    const Shape& output_shape = output_shapes[i];
    auto output_element_type =
        ConvertTo<xla::PrimitiveType>(output_shape.dtype());
    auto output_layout = client->GetDefaultLayout(output_element_type,
                                                  output_shape.dimensions());
    // If we were unable to retrieve layouts, we assume the layout has changed.
    if (!input_layout.ok() || !output_layout.ok() ||
        input_layout != output_layout) {
      ABSL_VLOG(3) << "[AnyInducesLayoutChange] Input layout: " << input_layout
                   << " Output layout: " << output_layout
                   << " Input shape: " << ToString(input_shape.dimensions())
                   << " Output shape: " << ToString(output_shape.dimensions());
      return true;
    }
  }
  return false;
}

// Resolves runtime dynamic input shapes, static padded input shapes and updated
// dynamism shapes based on shape dynamism metadata.
void ResolvePaddingShapes(
    const ShapeDynamismMetadata& shape_dynamism_metadata,
    const std::vector<Shape>& input_shapes,
    std::vector<Shape>& static_runtime_input_shapes,
    std::vector<Shape>& static_padded_input_shapes,
    std::vector<Shape>& input_shapes_with_updated_dynamism) {
  absl::Span<const DimensionBounds> input_dimension_bounds =
      shape_dynamism_metadata.input_dimension_bounds();
  for (int i = 0; i < input_shapes.size(); ++i) {
    const Shape& shape = input_shapes[i];
    absl::Span<const DimensionBounds> bounds =
        input_dimension_bounds.first(shape.dimensions().size());
    input_dimension_bounds =
        input_dimension_bounds.subspan(shape.dimensions().size());
    Dimensions dimensions = shape.dimensions();
    static_runtime_input_shapes.push_back(Shape(dimensions, shape.dtype()));
    Shape dynamic_shape = Shape(dimensions, shape.dtype());
    for (int j = 0; j < bounds.size(); ++j) {
      if (bounds[j].lower != bounds[j].upper) {
        dynamic_shape.dynamic_dimensions().push_back(BoundedDynamicDimension{
            .dimension = j,
            .lower_bound = bounds[j].lower,
            .upper_bound = bounds[j].upper,
        });
      }
    }
    static_padded_input_shapes.push_back(
        Shape(GetUpperBounds(bounds), shape.dtype()));
    input_shapes_with_updated_dynamism.push_back(std::move(dynamic_shape));
  }
}

}  // namespace

// Creates a padding kernel for the dynamic kernel adapter.
absl::StatusOr<SharedLoadedExecutableWithMetadataFuture>
CompilationCache::CreatePaddingKernel(
    const ShapeDynamismMetadata& shape_dynamism_metadata,
    const std::vector<Shape>& static_runtime_input_shapes,
    const std::vector<Shape>& static_padded_input_shapes,
    std::vector<Shape> input_shapes_with_updated_dynamism,
    CompileOptionsKey compile_options_key,
    UniqueCompileOptions compile_options) {
  CompilationCacheKey padding_cache_key(
      PadModuleCacheKey(input_shapes_with_updated_dynamism),
      compile_options_key);

  MlirComputationBuilder padding_module_builder =
      [input_shapes_with_updated_dynamism =
           std::move(input_shapes_with_updated_dynamism)](
          mlir::MLIRContext& mlir_context) {
        return GetPadModule(mlir_context, input_shapes_with_updated_dynamism);
      };

  TT_ASSIGN_OR_RETURN(
      CompiledKernel padding_kernel,
      GetOrCompile(padding_cache_key, static_runtime_input_shapes,
                   static_padded_input_shapes,
                   std::move(padding_module_builder),
                   std::move(compile_options),
                   /*unbounded_dynamic_op_info=*/std::nullopt));
  return std::move(padding_kernel.fixed_shape_kernel);
}

// Creates a slicing kernel for the dynamic kernel adapter.
absl::StatusOr<SharedLoadedExecutableWithMetadataFuture>
CompilationCache::CreateSlicingKernel(
    const ShapeDynamismMetadata& shape_dynamism_metadata,
    const std::vector<Shape>& output_shapes,
    CompileOptionsKey compile_options_key,
    UniqueCompileOptions compile_options) {
  std::vector<Dimensions> runtime_output_dims_vec;
  runtime_output_dims_vec.reserve(output_shapes.size());
  for (const auto& shape : output_shapes) {
    runtime_output_dims_vec.push_back(shape.dimensions());
  }
  std::vector<mlir::ElementType> output_dtypes;
  output_dtypes.reserve(output_shapes.size());
  for (const auto& shape : output_shapes) {
    output_dtypes.push_back(shape.dtype());
  }
  std::vector<Dimensions> padded_output_dims_vec;
  padded_output_dims_vec.reserve(runtime_output_dims_vec.size());
  absl::Span<const DimensionBounds> output_dimension_bounds =
      shape_dynamism_metadata.output_dimension_bounds();
  for (const auto& dims : runtime_output_dims_vec) {
    absl::Span<const DimensionBounds> bounds =
        output_dimension_bounds.first(dims.size());
    output_dimension_bounds = output_dimension_bounds.subspan(dims.size());
    padded_output_dims_vec.push_back(GetUpperBounds(bounds));
  }

  std::vector<Shape> runtime_output_shapes;
  runtime_output_shapes.reserve(output_shapes.size());
  for (int i = 0; i < output_shapes.size(); ++i) {
    runtime_output_shapes.push_back(
        Shape(runtime_output_dims_vec[i], output_dtypes[i]));
  }

  std::vector<Shape> padded_output_shapes;
  padded_output_shapes.reserve(output_shapes.size());
  for (int i = 0; i < output_shapes.size(); ++i) {
    padded_output_shapes.push_back(
        Shape(padded_output_dims_vec[i], output_dtypes[i]));
  }

  CompilationCacheKey slicing_cache_key(
      shape_dynamism_metadata.GetSliceModuleCacheKey(runtime_output_shapes),
      compile_options_key);

  MlirComputationBuilder slice_module_builder =
      [runtime_output_dims_vec = std::move(runtime_output_dims_vec),
       padded_output_dims_vec = std::move(padded_output_dims_vec),
       output_dtypes =
           std::move(output_dtypes)](mlir::MLIRContext& mlir_context) {
        return GetSliceModule(mlir_context, runtime_output_dims_vec,
                              padded_output_dims_vec, output_dtypes);
      };

  TT_ASSIGN_OR_RETURN(
      CompiledKernel slice_kernel,
      GetOrCompile(slicing_cache_key, padded_output_shapes, output_shapes,
                   std::move(slice_module_builder), std::move(compile_options),
                   /*unbounded_dynamic_op_info=*/std::nullopt));
  return std::move(slice_kernel.fixed_shape_kernel);
}

// Creates a dynamic kernel adapter for the given shape dynamism metadata, input
// shapes, output shapes, and compile options. If the padding operation does
// not induce a layout change, returns an adapter with only the padding kernel.
absl::StatusOr<DynamicKernelAdapter>
CompilationCache::CreateDynamicKernelAdapter(
    const ShapeDynamismMetadata& shape_dynamism_metadata,
    const std::vector<Shape>& input_shapes,
    const std::vector<Shape>& output_shapes,
    CompileOptionsKey compile_options_key,
    UniqueCompileOptions compile_options) {
  DynamicKernelAdapter adapter;
  // TODO(unda): is it possible to reuse the compile options? We make a copy
  // for now.
  // Do this first, before we move the compile options.
  auto padding_compile_options =
      std::make_unique<xla::CompileOptions>(*compile_options);

  std::vector<Shape> static_runtime_input_shapes;
  std::vector<Shape> static_padded_input_shapes;
  std::vector<Shape> input_shapes_with_updated_dynamism;

  ResolvePaddingShapes(shape_dynamism_metadata, input_shapes,
                       static_runtime_input_shapes, static_padded_input_shapes,
                       input_shapes_with_updated_dynamism);

  TT_ASSIGN_OR_RETURN(
      adapter.preamble,
      CreatePaddingKernel(shape_dynamism_metadata, static_runtime_input_shapes,
                          static_padded_input_shapes,
                          std::move(input_shapes_with_updated_dynamism),
                          compile_options_key,
                          std::move(padding_compile_options)));

  // Before doing any work for the slicing kernel, we check if we need to do it
  // at all. We know that if the padding kernel doesn't induce a layout change,
  // then the current mechanisms in the TPU backend already handle the slicing
  // for us.
  TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client,
                      PjrtBackend::GetInstance().GetClient());
  if (!AnyInducesLayoutChange(static_runtime_input_shapes,
                              static_padded_input_shapes, client)) {
    return adapter;
  }

  ABSL_VLOG(1) << "A padding operation induces a layout change, adding a "
                  "slicing kernel to the dynamic adapter.";

  TT_ASSIGN_OR_RETURN(
      adapter.postamble,
      CreateSlicingKernel(shape_dynamism_metadata, output_shapes,
                          compile_options_key, std::move(compile_options)));
  return adapter;
}

absl::StatusOr<CompiledKernel> CompilationCache::GetOrCompileImpl(
    const CompilationCacheKey& key, const std::vector<Shape>& input_shapes,
    const std::vector<Shape>& output_shapes,
    MlirComputationBuilder computation_builder,
    const xla::CompileOptions& compile_options,
    absl_nullable std::unique_ptr<xla::CompileOptions> owned_compile_options,
    const std::optional<UnboundedDynamicOpInfo> unbounded_dynamic_op_info,
    bool use_dynamic_adapters) {
  // Critical section for cache lookups and insertion.
  TT_ASSIGN_OR_RETURN(
      auto cache_lookup,
      [&]  // REF_CAPTURE_OK=called synchronously
      () -> absl::StatusOr<CacheLookupInternal> {
        absl::MutexLock lock(cache_mutex_);
        perf_stats_.num_cache_reqs++;
        TT_ASSIGN_OR_RETURN(
            auto lookup, GetOrCreateCacheEntry(key, input_shapes, output_shapes,
                                               unbounded_dynamic_op_info));
        lookup.dump_on_cache_miss = dump_on_cache_miss_;
        return lookup;
      }());

  // Everything we are recovering from the cache is a shared pointer, so it
  // is safe to access them without the lock.

  // Fast path: for static-shape cache hits (the steady-state case in eager
  // execution), return immediately without allocating or deep-copying
  // xla::CompileOptions.
  if (!cache_lookup.needs_compilation &&
      !cache_lookup.shape_dynamism_metadata.has_value()) {
    return CompiledKernel{
        .fixed_shape_kernel = cache_lookup.executable_future,
        .cache_hit = true,
        .is_unbounded_dynamic = cache_lookup.is_unbounded_dynamic};
  }

  CompiledKernel compiled_kernel{
      .fixed_shape_kernel = cache_lookup.executable_future,
      .cache_hit = !cache_lookup.needs_compilation,
      .is_unbounded_dynamic = cache_lookup.is_unbounded_dynamic};
  CompilationCacheKey storage_key = key;
  if (cache_lookup.shape_dynamism_metadata.has_value()) {
    // Create a key for the storage of the dynamic executable.
    const GraphKey graph_key(
        key.graph_key().extentless_key(),
        DimensionsKey(*cache_lookup.shape_dynamism_metadata));
    storage_key = CompilationCacheKey(graph_key, key.compile_options_key());
    ABSL_VLOG(2) << "Storage key for dynamic executable: " << storage_key;

    if (use_dynamic_adapters) {
      ABSL_VLOG(1) << "Found shape dynamism metadata for key: " << key;
      // Create a copy of the compile options for the adapter.
      auto adapter_compile_options =
          std::make_unique<xla::CompileOptions>(compile_options);
      TT_ASSIGN_OR_RETURN(
          compiled_kernel.dynamic_kernel_adapter,
          CreateDynamicKernelAdapter(*cache_lookup.shape_dynamism_metadata,
                                     input_shapes, output_shapes,
                                     key.compile_options_key(),
                                     std::move(adapter_compile_options)));
    }
  }

  if (cache_lookup.needs_compilation) {
    if (cache_lookup.unbounded_dynamic_key.has_value()) {
      const CompilationCacheKey& dynamic_key =
          *cache_lookup.unbounded_dynamic_key;
      EnqueueCompilation(dynamic_key, CacheEntryKind::kUnboundedDynamic,
                         std::move(cache_lookup.unbounded_dynamic_builder),
                         std::make_unique<xla::CompileOptions>());
      ABSL_VLOG(1) << "[TtPerf] Scheduled compilation of unbounded dynamic "
                      "kernel for key: "
                   << dynamic_key;
      return compiled_kernel;
    }

    // Only create the contexted module if we need to compile.
    auto contexted_module_or = ContextedModule::Make(computation_builder);
    if (!contexted_module_or.ok()) {
      TrySetExecutablePromise(storage_key, *cache_lookup.executable_promise,
                              contexted_module_or.status());
      return contexted_module_or.status();
    }
    if (cache_lookup.dump_on_cache_miss) {
      LogLines(absl::StrCat(
          "Dumping StableHLO module due to cache miss for key: ", storage_key,
          "\n",
          DebugString(contexted_module_or->get(),
                      DebugStringOptions::kEnableDebugInfo)));
    }
    // Reuse the caller-provided UniqueCompileOptions when available; otherwise
    // allocate an owning copy on the calling thread before enqueuing background
    // compilation.
    UniqueCompileOptions options_for_compilation =
        owned_compile_options != nullptr
            ? std::move(owned_compile_options)
            : std::make_unique<xla::CompileOptions>(compile_options);
    EnqueueCompilation(storage_key, *std::move(contexted_module_or),
                       std::move(options_for_compilation));
    ABSL_VLOG(1) << "[TtPerf] Scheduled compilation for key: " << storage_key;
  }

  return compiled_kernel;
}

absl::StatusOr<CompiledKernel> CompilationCache::GetOrCompile(
    const CompilationCacheKey& key, const std::vector<Shape>& input_shapes,
    const std::vector<Shape>& output_shapes,
    MlirComputationBuilder computation_builder,
    const xla::CompileOptions& compile_options,
    const std::optional<UnboundedDynamicOpInfo> unbounded_dynamic_op_info,
    bool use_dynamic_adapters) {
  return GetOrCompileImpl(key, input_shapes, output_shapes,
                          std::move(computation_builder), compile_options,
                          /*owned_compile_options=*/nullptr,
                          unbounded_dynamic_op_info, use_dynamic_adapters);
}

absl::StatusOr<CompiledKernel> CompilationCache::GetOrCompile(
    const CompilationCacheKey& key, const std::vector<Shape>& input_shapes,
    const std::vector<Shape>& output_shapes,
    MlirComputationBuilder computation_builder,
    UniqueCompileOptions compile_options,
    const std::optional<UnboundedDynamicOpInfo> unbounded_dynamic_op_info,
    bool use_dynamic_adapters) {
  const xla::CompileOptions& compile_options_ref = *compile_options;
  return GetOrCompileImpl(key, input_shapes, output_shapes,
                          std::move(computation_builder), compile_options_ref,
                          std::move(compile_options), unbounded_dynamic_op_info,
                          use_dynamic_adapters);
}

void CompilationCache::EnqueueCompilation(
    const CompilationCacheKey& key, ContextedModule contexted_module,
    UniqueCompileOptions compile_options) {
  auto executable_builder = [contexted_module = std::move(contexted_module)](
                                xla::PjRtClient& client,
                                UniqueCompileOptions options) mutable {
    return CompileAndLoadMlirModule(
        client, std::move(contexted_module).ToMaybeOwningMlirModule(),
        std::move(*options));
  };
  EnqueueCompilation(key, CacheEntryKind::kStatic,
                     std::move(executable_builder), std::move(compile_options));
}

void CompilationCache::EnqueueCompilation(
    const CompilationCacheKey& key, const CacheEntryKind kind,
    LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options) {
  EnsureInitialized();
  compilation_pool_->Schedule(
      [this, key, kind, builder = std::move(executable_builder),
       compile_options = std::move(compile_options)]() mutable {
        // Prevent compilation threads from accessing thread-local context
        // states to enforce they always rely on resolved compiler options
        // passed down from the dispatch thread.
        DisallowThisThreadToAccessContextState();
        // Let dispatch threads surface this thread's warnings to Python.
        RouteWarningsOnThisThreadToDispatchThread();
        torch_tpu::ScopedMemMeasuringContainer container;
        this->GetFromTier2OrCompile(key, kind, std::move(builder),
                                    std::move(compile_options));
      });
}

void CompilationCache::SetExecutable(
    const CompilationCacheKey& key, const CacheEntryKind kind,
    absl::StatusOr<SharedLoadedExecutableWithMetadata> executable,
    CacheEntryStats stats) {
  absl::MutexLock lock(cache_mutex_);
  // If the user requested to evict the cache while we were compiling this
  // executable, the key may be missing. In this case, adding the key back to
  // the cache doesn't help as EvictAll() already set the executable future
  // to a failed state, so we just log and return.
  const CacheEntry* cache_entry = FindCacheEntryOrNull(key, kind);
  if (cache_entry == nullptr) {
    ABSL_LOG(WARNING) << "Key already evicted when setting executable for key "
                      << key;
    return;
  }

  if (IsFutureReady(cache_entry->executable_future())) {
    // Another thread has already set the executable future.
    return;
  }

  cache_entry->stats() = std::move(stats);
  if (cache_entry->stats().compilation_duration > absl::ZeroDuration()) {
    ABSL_VLOG(1) << "Compile duration for key " << key << ": "
                 << absl::ToInt64Milliseconds(
                        cache_entry->stats().compilation_duration)
                 << " ms";
  }

  const std::optional<UnboundedDynamicExecutionMetadata>& metadata =
      cache_entry->unbounded_dynamic_execution_metadata();
  if (metadata.has_value() && executable.ok()) {
    // Executables loaded from the persistent tiers carry no metadata, so it is
    // attached here for every source alike.
    executable = LoadedExecutableWithMetadata::WithDynamicExecutionMetadata(
        *executable, *metadata);
  }

  TrySetExecutablePromise(key, *cache_entry->executable_promise(),
                          std::move(executable));

  if (kind == CacheEntryKind::kStatic && !allow_cache_mode_) {
    // If the cache is disabled, we remove the executable from the cache.
    // Note that this is done after the executable future is set, so a
    // user holding another shared pointer to the executable future will still
    // be able to retrieve the executable.
    executable_cache_.erase(key);
    ABSL_VLOG(1) << "Evicted key from cache because allow_cache_mode is false: "
                 << key;
  }
}

bool CompilationCache::ShouldUseTier2Cache() const {
  bool allow_cache = true;
  {
    absl::MutexLock lock(cache_mutex_);
    allow_cache = allow_cache_mode_;
  }
  return allow_cache && UsesTier2CompilationCache();
}

// Returns the subslice placement (origin and bounds) for executables compiled
// with `options` (see GetSubslicePlacement).
static absl::StatusOr<std::optional<SubslicePlacement>>
GetSubslicePlacementForCompileOptions(const xla::CompileOptions& options) {
  TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client,
                      PjrtBackend::GetInstance().GetClient());
  return GetSubslicePlacement(*client, options);
}

void CompilationCache::GetFromTier2OrCompile(
    const CompilationCacheKey& key, const CacheEntryKind kind,
    LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options) {
  const bool uses_tier2 = ShouldUseTier2Cache();
  ABSL_VLOG(1) << "Compiling executable for key: " << key
               << (uses_tier2 ? absl::StrCat(" with tier-2 cache at ",
                                             GetTier2CompilationCachePath())
                              : "");

  if (!uses_tier2) {
    Compile(key, kind, std::move(executable_builder),
            std::move(compile_options));
    return;
  }

  // The subslice placement (origin and bounds) for loading cached executables.
  // If it cannot be computed, skip the persistent caches; the compilation
  // reports the error.
  absl::StatusOr<std::optional<SubslicePlacement>> placement =
      GetSubslicePlacementForCompileOptions(*compile_options);
  if (!placement.ok()) {
    ABSL_LOG(WARNING) << "Not using the tier-2/3 caches for key " << key
                      << ": cannot compute the TPU subslice placement: "
                      << placement.status();
    Compile(key, kind, std::move(executable_builder),
            std::move(compile_options));
    return;
  }
  const std::optional<xla::PjRtDeviceDimensions> subslice_origin =
      placement->has_value() ? std::optional((*placement)->origin)
                             : std::nullopt;
  const std::optional<xla::PjRtDeviceDimensions> subslice_bounds =
      placement->has_value() ? std::optional((*placement)->bounds)
                             : std::nullopt;
  std::optional<std::vector<int64_t>> resolved_device_assignment;  // INT_VEC_OK
  if (compile_options->executable_build_options.has_device_assignment()) {
    resolved_device_assignment = FlattenDeviceAssignment(
        compile_options->executable_build_options.device_assignment());
  }

  // Using tier-2 cache.
  const absl::Time request_start = absl::Now();

  // Check 1: if the compilation result is already in the tier-2 cache, use it.
  Tier2CacheEntryStats tier2_stats;
  auto executable_or =
      GetFromTier2Cache(key, request_start, tier2_stats, subslice_origin,
                        subslice_bounds, resolved_device_assignment);
  if (executable_or.ok()) {
    SetExecutable(key, kind, std::move(executable_or),
                  {.tier2 = std::move(tier2_stats)});
    return;
  }
  ABSL_VLOG(2) << "Tier-2 cache MISS for key: " << key;

  // Otherwise, try to compile the graph.
  // Critical section for updating the tier-2 cache entry.
  {
    // Lock the tier-2 cache entry for the key to avoid multiple processes
    // doing the same compilation. This is a blocking call.
    Tier2CacheEntryLock lock(key);
    {
      // Check again if the compilation result is already in the tier-2 cache,
      // in case another thread or process has just finished the compilation and
      // released the lock.
      Tier2CacheEntryStats tier2_stats;
      auto executable_or =
          GetFromTier2Cache(key, request_start, tier2_stats, subslice_origin,
                            subslice_bounds, resolved_device_assignment);
      if (executable_or.ok()) {
        SetExecutable(key, kind, std::move(executable_or),
                      {.tier2 = std::move(tier2_stats)});
        return;
      }
    }

    GetFromTier3OrCompile(key, kind, std::move(executable_builder),
                          std::move(compile_options), subslice_origin,
                          subslice_bounds, resolved_device_assignment, lock,
                          request_start);
  }  // End of critical section.
}

// Shared synchronization state between a coordinator thread, a tier-3 read
// task, and (if the read times out) a backup local compilation task.
class CompilationCache::Tier3ReadState {
 public:
  Tier3ReadState() = default;
  Tier3ReadState(const Tier3ReadState&) = delete;
  Tier3ReadState& operator=(const Tier3ReadState&) = delete;

  // Executes the tier-3 read and publishes either a fast read result (before
  // `WaitForFastRead` times out) or a late-hit loaded executable (during the
  // backup compile race).
  void RunRead(const CompilationCacheKey& key,
               const std::optional<xla::PjRtDeviceDimensions>& subslice_origin,
               const std::optional<xla::PjRtDeviceDimensions>& subslice_bounds,
               const std::optional<std::vector<int64_t>>&  // INT_VEC_OK
                   resolved_device_assignment,
               const Tier3Reader* absl_nullable reader)
      ABSL_LOCKS_EXCLUDED(mu_) {
    {
      absl::MutexLock lock(mu_);
      if (has_result_) {
        read_finished_ = true;
        return;
      }
    }

    absl::StatusOr<std::string> bytes =
        reader != nullptr ? (*reader)(key) : ReadFromTier3Cache(key);
    {
      absl::MutexLock lock(mu_);
      if (!timed_out_) {
        read_result_ = std::move(bytes);
        read_finished_ = true;
        return;
      }
      if (has_result_) {
        read_finished_ = true;
        return;
      }
      if (!bytes.ok()) {
        ABSL_VLOG(1) << "Late tier-3 cache MISS for key " << key
                     << " with status: " << bytes.status();
        tier3_failed_ = true;
        read_finished_ = true;
        return;
      }
    }

    absl::StatusOr<SharedLoadedExecutableWithMetadata> loaded =
        LoadSerializedExecutable(CacheTier::kTier3, key, *bytes,
                                 subslice_origin, subslice_bounds,
                                 resolved_device_assignment);
    absl::MutexLock lock(mu_);
    read_finished_ = true;
    if (!loaded.ok()) {
      ABSL_LOG(WARNING) << "Failed to load late tier-3 cache entry for key "
                        << key << ": " << loaded.status();
      tier3_failed_ = true;
      return;
    }
    if (has_result_) {
      return;
    }
    ABSL_VLOG(1) << "Late tier-3 cache HIT for key " << key;
    has_result_ = true;
    winner_is_tier3_ = true;
    winning_tier3_bytes_ = std::move(*bytes);
    final_executable_ = std::move(loaded);
    final_stats_ = {};
  }

  // Waits up to `grace_timeout` for `RunRead` to finish. Returns the read
  // result if it completed in time; otherwise marks the read as timed out and
  // returns nullopt so the caller can start a backup compile race.
  [[nodiscard]] std::optional<absl::StatusOr<std::string>> WaitForFastRead(
      const absl::Duration grace_timeout) ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (mu_.AwaitWithTimeout(absl::Condition(&read_finished_), grace_timeout)) {
      return std::move(read_result_);
    }
    timed_out_ = true;
    return std::nullopt;
  }

  // Returns true if either the late tier-3 read or backup compilation has
  // already published the winning result.
  [[nodiscard]] bool HasResult() const ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    return has_result_;
  }

  // Publishes the backup local compilation result if the late tier-3 read has
  // not already won the race.
  void CompleteBackupCompile(LocalCompileResult local)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (has_result_) {
      return;
    }
    has_result_ = true;
    winner_is_tier3_ = false;
    final_executable_ = std::move(local.executable);
    final_stats_ = {.compilation_duration = local.duration};
  }

  // Blocks until either the late tier-3 read or backup compilation publishes a
  // result, and returns the winning result.
  [[nodiscard]] Tier3OrCompileResult WaitForRaceWinner()
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    mu_.Await(absl::Condition(&has_result_));
    return Tier3OrCompileResult{
        .executable = std::move(final_executable_),
        .stats = std::move(final_stats_),
        .raw_tier3_bytes =
            winner_is_tier3_
                ? std::optional<std::string>(std::move(winning_tier3_bytes_))
                : std::nullopt,
        // Skip writing to tier-3 if tier-3 won or if the slow tier-3 read has
        // not failed (avoiding blocking on a stalled remote filesystem).
        .should_write_tier3 = !winner_is_tier3_ && tier3_failed_,
    };
  }

 private:
  mutable absl::Mutex mu_;
  bool read_finished_ ABSL_GUARDED_BY(mu_) = false;
  bool timed_out_ ABSL_GUARDED_BY(mu_) = false;
  bool tier3_failed_ ABSL_GUARDED_BY(mu_) = false;
  bool has_result_ ABSL_GUARDED_BY(mu_) = false;
  bool winner_is_tier3_ ABSL_GUARDED_BY(mu_) = false;
  absl::StatusOr<std::string> read_result_ ABSL_GUARDED_BY(mu_);
  std::string winning_tier3_bytes_ ABSL_GUARDED_BY(mu_);
  absl::StatusOr<SharedLoadedExecutableWithMetadata> final_executable_
      ABSL_GUARDED_BY(mu_);
  CacheEntryStats final_stats_ ABSL_GUARDED_BY(mu_);
};

namespace {

void WriteTier3CacheBestEffort(
    const CompilationCacheKey& key,
    const SharedLoadedExecutableWithMetadata& executable) {
  const std::string tier3_entry_path = GetTier3CacheEntryPath(key);
  ABSL_VLOG(1) << "Writing to tier-3 cache for key " << key << " at path "
               << tier3_entry_path;
  const absl::Status status =
      AtomicWriteToCacheFile(tier3_entry_path, executable);
  if (!status.ok()) {
    // Writing to the tier-3 cache is best-effort - we don't need to fail the
    // user if it fails (the program will just run slower).
    ABSL_LOG(ERROR) << status;
  }
}

}  // namespace

ThreadPool* absl_nonnull CompilationCache::GetOrCreateBackupCompilationPool() {
  absl::MutexLock lock(cache_mutex_);
  if (backup_compilation_pool_ == nullptr) {
    ScopedMemMeasuringContainer container;
    backup_compilation_pool_ = std::make_unique<torch_tpu::ThreadPool>(
        // The actual thread name will be "tf_tt_compile2" in logs.
        "tt_compile2", std::max(1, num_compilation_threads_ / 2),
        /*low_latency_hint=*/false);
  }
  return backup_compilation_pool_.get();
}

CompilationCache::Tier3OrCompileResult
CompilationCache::HandleFastTier3ReadResult(
    const CompilationCacheKey& key, absl::StatusOr<std::string> read_result,
    LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_origin,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_bounds,
    const std::optional<std::vector<int64_t>>&  // INT_VEC_OK
        resolved_device_assignment) {
  if (read_result.ok()) {
    absl::StatusOr<SharedLoadedExecutableWithMetadata> loaded =
        LoadSerializedExecutable(CacheTier::kTier3, key, *read_result,
                                 subslice_origin, subslice_bounds,
                                 resolved_device_assignment);
    if (loaded.ok()) {
      ABSL_VLOG(1) << "Tier-3 cache HIT for key " << key;
      return Tier3OrCompileResult{
          .executable = std::move(loaded),
          .stats = {},
          .raw_tier3_bytes = std::move(*read_result),
          .should_write_tier3 = false,
      };
    }
    ABSL_LOG(WARNING) << "Failed to load tier-3 cache entry for key " << key
                      << ": " << loaded.status()
                      << "; falling back to local compilation.";
  } else {
    ABSL_VLOG(1) << "Tier-3 cache MISS for key " << key
                 << " with status: " << read_result.status();
  }

  LocalCompileResult local =
      CompileLocal(std::move(executable_builder), std::move(compile_options));
  return Tier3OrCompileResult{
      .executable = std::move(local.executable),
      .stats = {.compilation_duration = local.duration},
      .raw_tier3_bytes = std::nullopt,
      .should_write_tier3 = true,
  };
}

CompilationCache::Tier3OrCompileResult CompilationCache::RunBackupCompileRace(
    const CompilationCacheKey& key, const absl::Duration grace_timeout,
    absl_nonnull std::shared_ptr<Tier3ReadState> state,
    LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options) {
  ABSL_LOG(WARNING) << "Tier-3 cache read timed out after " << grace_timeout
                    << " for key " << key
                    << "; starting backup local compilation.";
  GetOrCreateBackupCompilationPool()->Schedule(
      [this, state, builder = std::move(executable_builder),
       options = std::move(compile_options)]() mutable {
        // Prevent backup compilation threads from accessing thread-local
        // context states to enforce they always rely on resolved compiler
        // options passed down from the dispatch thread.
        DisallowThisThreadToAccessContextState();
        // Let dispatch threads surface this thread's warnings to Python.
        RouteWarningsOnThisThreadToDispatchThread();
        ScopedMemMeasuringContainer container;
        if (state->HasResult()) {
          return;
        }
        state->CompleteBackupCompile(
            this->CompileLocal(std::move(builder), std::move(options)));
      });

  return state->WaitForRaceWinner();
}

CompilationCache::Tier3OrCompileResult
CompilationCache::ResolveFromTier3OrCompile(
    const CompilationCacheKey& key, LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_origin,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_bounds,
    const std::optional<std::vector<int64_t>>&  // INT_VEC_OK
        resolved_device_assignment) {
  absl::Duration grace_timeout;
  absl_nullable std::shared_ptr<const Tier3Reader> reader;
  absl_nullable std::shared_ptr<const Tier3ReadDoneCallback> read_done;
  {
    absl::MutexLock cache_lock(cache_mutex_);
    grace_timeout = tier3_read_grace_timeout_for_testing_;
    reader = tier3_reader_for_testing_;
    read_done = tier3_read_done_for_testing_;
  }

  ABSL_CHECK(tier3_read_pool_ != nullptr)  // CRASH_OK=initialized with tier-3
      << "The tier-3 read pool must be initialized when tier-3 cache is "
         "enabled. This is a TorchTPU bug.";
  absl_nonnull std::shared_ptr<Tier3ReadState> state =
      std::make_shared<Tier3ReadState>();
  tier3_read_pool_->Schedule(
      [key, subslice_origin, subslice_bounds, resolved_device_assignment, state,
       reader = std::move(reader), read_done = std::move(read_done)]() {
        DisallowThisThreadToAccessContextState();
        RouteWarningsOnThisThreadToDispatchThread();
        state->RunRead(key, subslice_origin, subslice_bounds,
                       resolved_device_assignment, reader.get());
        if (read_done != nullptr) {
          (*read_done)();
        }
      });

  if (std::optional<absl::StatusOr<std::string>> fast_read_result =
          state->WaitForFastRead(grace_timeout);
      fast_read_result.has_value()) {
    return HandleFastTier3ReadResult(
        key, std::move(*fast_read_result), std::move(executable_builder),
        std::move(compile_options), subslice_origin, subslice_bounds,
        resolved_device_assignment);
  }
  return RunBackupCompileRace(key, grace_timeout, std::move(state),
                              std::move(executable_builder),
                              std::move(compile_options));
}

void CompilationCache::WriteTier2CacheAndUpdateStats(
    const CompilationCacheKey& key, const CacheEntryKind kind,
    const std::optional<std::string_view> raw_bytes,
    const SharedLoadedExecutableWithMetadata& executable,
    Tier2CacheEntryLock& lock, const absl::Duration pre_compile_duration) {
  const absl::Time write_start = absl::Now();
  const std::string tier2_entry_path = GetTier2CacheEntryPath(key);
  ABSL_VLOG(1) << "Writing to tier-2 cache for key " << key << " at path "
               << tier2_entry_path;
  const absl::Status status =
      raw_bytes.has_value()
          ? AtomicWriteToCacheFile(tier2_entry_path, *raw_bytes)
          : AtomicWriteToCacheFile(tier2_entry_path, executable);
  // Release the lock on the tier-2 cache entry now to unblock processes that
  // are waiting for it sooner.
  lock.Release();

  const absl::Duration write_duration = absl::Now() - write_start;
  if (!status.ok()) {
    // Writing to the tier-2 cache is best-effort - we don't need to fail the
    // user if it fails (the program will just run slower).
    ABSL_LOG(ERROR) << status;
    return;
  }

  ABSL_VLOG(2) << "Tier-2 cache WRITE for key: " << key
               << "\n  Pre-compile wait: " << pre_compile_duration
               << "\n  Write duration: " << write_duration;
  absl::MutexLock cache_lock(cache_mutex_);
  // Skip updating stats if the cache entry has been concurrently evicted.
  const CacheEntry* const cache_entry = FindCacheEntryOrNull(key, kind);
  if (cache_entry == nullptr) {
    return;
  }
  auto& tier2_stats = cache_entry->stats().tier2;
  if (!tier2_stats.has_value()) {
    tier2_stats.emplace();
  }
  tier2_stats->pre_compile_duration = pre_compile_duration;
  tier2_stats->write_duration = write_duration;
}

void CompilationCache::GetFromTier3OrCompile(
    const CompilationCacheKey& key, const CacheEntryKind kind,
    LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_origin,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_bounds,
    const std::optional<std::vector<int64_t>>&  // INT_VEC_OK
        resolved_device_assignment,
    Tier2CacheEntryLock& lock, const absl::Time request_start) {
  const absl::Duration pre_compile_duration = absl::Now() - request_start;
  Tier3OrCompileResult result =
      [this, &key, &subslice_origin, &subslice_bounds,
       &resolved_device_assignment, builder = std::move(executable_builder),
       options = std::move(compile_options)]() mutable {
        if (UsesTier3CompilationCache()) {
          return ResolveFromTier3OrCompile(
              key, std::move(builder), std::move(options), subslice_origin,
              subslice_bounds, resolved_device_assignment);
        }
        LocalCompileResult local =
            CompileLocal(std::move(builder), std::move(options));
        return Tier3OrCompileResult{
            .executable = std::move(local.executable),
            .stats = {.compilation_duration = local.duration},
            .raw_tier3_bytes = std::nullopt,
            .should_write_tier3 = false,
        };
      }();

  if (!result.executable.ok()) {
    SetExecutable(key, kind, std::move(result.executable),
                  std::move(result.stats));
    return;
  }

  const SharedLoadedExecutableWithMetadata executable = *result.executable;
  SetExecutable(key, kind, executable, std::move(result.stats));

  const std::optional<std::string_view> raw_bytes =
      result.raw_tier3_bytes.has_value()
          ? std::optional<std::string_view>(*result.raw_tier3_bytes)
          : std::nullopt;
  WriteTier2CacheAndUpdateStats(key, kind, raw_bytes, executable, lock,
                                pre_compile_duration);

  if (result.should_write_tier3) {
    WriteTier3CacheBestEffort(key, executable);
  }
}

CompilationCache::LocalCompileResult CompilationCache::CompileLocal(
    LoadedExecutableBuilder executable_builder,
    UniqueCompileOptions compile_options) {
  absl::StatusOr<xla::PjRtClient* absl_nonnull> client_or =
      PjrtBackend::GetInstance().GetClient();
  if (!client_or.ok()) {
    ABSL_LOG(ERROR) << client_or.status().message();
    return LocalCompileResult{
        .executable = std::move(client_or).status(),
        .duration = absl::ZeroDuration(),
    };
  }
  xla::PjRtClient* const client = *client_or;

  {
    absl::MutexLock lock(cache_mutex_);
    perf_stats_.num_compilations++;
  }
  const absl::Time compile_start = absl::Now();
  absl::StatusOr<SharedLoadedExecutableWithMetadata> executable =
      torch_tpu::Compile(*client, std::move(executable_builder),
                         std::move(compile_options));
  return LocalCompileResult{
      .executable = std::move(executable),
      .duration = absl::Now() - compile_start,
  };
}

void CompilationCache::Compile(const CompilationCacheKey& key,
                               const CacheEntryKind kind,
                               LoadedExecutableBuilder executable_builder,
                               UniqueCompileOptions compile_options) {
  LocalCompileResult result =
      CompileLocal(std::move(executable_builder), std::move(compile_options));
  SetExecutable(key, kind, std::move(result.executable),
                {.compilation_duration = result.duration});
}

std::string CompilationCache::HbmUsageSummary() const {
  absl::MutexLock lock(cache_mutex_);
  int64_t total_size_bytes = 0;
  int64_t num_executables = 0;
  for (const auto* cache : {&executable_cache_, &unbounded_dynamic_cache_}) {
    for (const auto& [key, cache_entry] : *cache) {
      if (!IsFutureReady(cache_entry.executable_future())) {
        continue;
      }
      const auto& executable = cache_entry.executable_future().get();
      if (!executable.ok() || *executable == nullptr) {
        continue;
      }
      const auto memory_stats =
          (*executable)->GetLoadedExecutable()->GetCompiledMemoryStats();
      if (!memory_stats.ok()) {
        ABSL_LOG(WARNING) << "Failed to get memory stats for key: " << std::hex
                          << key << " with status: " << memory_stats.status();
        continue;
      }
      total_size_bytes += memory_stats->generated_code_size_in_bytes;
      num_executables++;
    }
  }
  return absl::StrCat("CompilationCache HBM usage: ",
                      tsl::strings::HumanReadableNumBytes(total_size_bytes),
                      " for ", num_executables, " executables.");
}

}  // namespace torch_tpu
