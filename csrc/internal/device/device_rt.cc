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

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ATen/core/Generator.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/statusor.h"
#include "absl/time/time.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/device_type.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/excess_precision.h"
#include "csrc/common/pybind_error_utils.h"
#include "csrc/distributed/window_tpu.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_gen_impl.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/internal/device/vmem_capacity.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_utils.h"
#include "pybind11/chrono.h"
#include "pybind11/gil.h"
#include "pybind11/native_enum.h"
#include "pybind11/pybind11.h"
#include "pybind11/stl.h"
#include "torch/csrc/Event.h"
#include "torch/csrc/utils/device_lazy_init.h"
#include "torch/csrc/utils/pybind.h"  // IWYU pragma: keep, needed for at::Tensor mapping
#include "xla/pjrt/pjrt_client.h"

namespace torch_tpu {

namespace py = pybind11;

namespace {

// A wrapper around a TPU event snapshot to be returned to Python.
// This mostly exists so that the methods can throw errors, rather than return
// a status.
class PyTpuEventBase {
 public:
  explicit PyTpuEventBase(EventSnapshot event_snapshot)
      : event_snapshot_(std::move(event_snapshot)) {}

  // Block the calling thread until the event snapshot is complete.
  void Synchronize() { TT_THROW_IF_ERROR(event_snapshot_.Synchronize()); }

  // Query whether the event snapshot has completed.
  bool Query() {
    TT_ASSIGN_OR_THROW(bool is_ready, event_snapshot_.Query());
    return is_ready;
  }

 private:
  // The wrapped event snapshot.
  EventSnapshot event_snapshot_;
};

void PySynchronizeDevice(int device_index, bool wait) {
  if (wait) {
    const c10::impl::DeviceGuardImplInterface* impl =
        c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=TpuDeviceGuardImpl is statically
                     // registered via C10_REGISTER_GUARD_IMPL.
        impl != nullptr, error::kInternal)
        << "TPU DeviceGuardImpl not found";

    impl->synchronizeDevice(device_index);
  } else {
    TT_THROW_IF_ERROR(
        MaterializeDevice(device_index, MaterializationReason::kExplicitSync));
  }
}

PyTpuEventBase PyRecordEvent(std::optional<int> device_index,
                             std::optional<int64_t> stream_id) {
  const c10::impl::DeviceGuardImplInterface* impl =
      c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=TpuDeviceGuardImpl is statically
                   // registered via C10_REGISTER_GUARD_IMPL.
      impl != nullptr, error::kInternal)
      << "TPU DeviceGuardImpl not found";

  c10::DeviceIndex index = device_index.has_value()
                               ? static_cast<c10::DeviceIndex>(*device_index)
                               : impl->getDevice().index();

  c10::StreamId id;
  if (stream_id.has_value()) {
    id = *stream_id;
  } else {
    c10::Stream current_stream =
        impl->getStream(c10::Device(GetPrivateUse1DeviceType(), index));
    id = current_stream.id();
  }
  TT_ASSIGN_OR_THROW(
      EventSnapshot event_snapshot,
      MaterializeStream(index, id, MaterializationReason::kExplicitSync));
  return PyTpuEventBase(std::move(event_snapshot));
}

// Returns the type name of the given Python object.
const char* GetPyTypeName(py::handle h) {
  return h.is_none() ? "None" : Py_TYPE(h.ptr())->tp_name;
};

// Returns the milliseconds from the completion of `start` to the completion of
// `end`. torch.Event.elapsed_time() only accepts an end event of the exact type
// torch.Event, so its subclasses reach the timing of the two events here.
double PyEventElapsedTime(py::handle start, py::handle end) {
  ABSL_CHECK(THPEvent_Check(start.ptr()))  // CRASH_OK
      << "expected start to be a torch.Event object";

  TT_CHECK_THROW(THPEvent_Check(end.ptr()), error::kInvalidArgument)
      << "expected other to be a torch.Event object, got "
      << GetPyTypeName(end);
  THPEvent* start_event = reinterpret_cast<THPEvent*>(start.ptr());
  THPEvent* end_event = reinterpret_cast<THPEvent*>(end.ptr());
  return start_event->event.elapsedTime(end_event->event);
}

bool CheckIsInBadFork() {
  return torch::utils::is_device_in_bad_fork(at::kPrivateUse1);
}

void RegisterForkHandler() {
  torch::utils::register_fork_handler_for_device_init(at::kPrivateUse1);
}

// Runs once the TPU runtime has initialized successfully, whichever call
// triggered the initialization.
void OnTpuRuntimeInitialized() { RegisterForkHandler(); }

int PyGetAddressableDeviceCount() {
  TT_ASSIGN_OR_THROW(xla::PjRtClient* const client,
                     PjrtBackend::GetInstance().GetClient());
  return client->addressable_device_count();
}

void InitRuntimeOptions(const std::string& device_type) {
  const bool is_tpu = device_type == "tpu";
  if (is_tpu) {
    TT_THROW_IF_ERROR(AddTpuHooks()) << "Failed to add TPU hooks.";
    RegisterTpuAllocator();
  }
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = device_type,
       .bad_fork_checker = &CheckIsInBadFork,
       .on_initialized_hook =
           is_tpu ? &OnTpuRuntimeInitialized : &RegisterForkHandler});
  ABSL_LOG(INFO) << "PjRt runtime initialization deferred for " << device_type;
  CompilationCache::GetInstance().SetOptions({});
}

int64_t PyGetCurrentStreamId(std::optional<int> device_index) {
  const c10::impl::DeviceGuardImplInterface* impl =
      c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=TpuDeviceGuardImpl is statically
                   // registered via C10_REGISTER_GUARD_IMPL.
      impl != nullptr, error::kInternal)
      << "TPU DeviceGuardImpl not found";

  c10::DeviceIndex index = device_index.has_value()
                               ? static_cast<c10::DeviceIndex>(*device_index)
                               : impl->getDevice().index();
  c10::Stream current_stream =
      impl->getStream(c10::Device(GetPrivateUse1DeviceType(), index));
  return current_stream.id();
}

c10::Stream MakeStream(const c10::impl::DeviceGuardImplInterface& impl,
                       int64_t stream_id, std::optional<int> device_index) {
  c10::DeviceIndex index = device_index.has_value()
                               ? static_cast<c10::DeviceIndex>(*device_index)
                               : impl.getDevice().index();
  c10::Stream s =
      c10::Stream(c10::Stream::UNSAFE,
                  c10::Device(GetPrivateUse1DeviceType(), index), stream_id);
  return s;
}

void PySetCurrentStreamId(int64_t stream_id, std::optional<int> device_index) {
  const c10::impl::DeviceGuardImplInterface* impl =
      c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=TpuDeviceGuardImpl is statically
                   // registered via C10_REGISTER_GUARD_IMPL.
      impl != nullptr, error::kInternal)
      << "TPU DeviceGuardImpl not found";
  impl->exchangeStream(MakeStream(*impl, stream_id, device_index));
}

void PySynchronizeStream(int64_t stream_id, std::optional<int> device_index) {
  const c10::impl::DeviceGuardImplInterface* impl =
      c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=TpuDeviceGuardImpl is statically
                   // registered via C10_REGISTER_GUARD_IMPL.
      impl != nullptr, error::kInternal)
      << "TPU DeviceGuardImpl not found";
  impl->synchronizeStream(MakeStream(*impl, stream_id, device_index));
}

int64_t PyNextStreamId(int64_t device_index) {
  TT_CHECK_THROW(device_index >= 0 && device_index < 8, error::kInvalidArgument)
      << "expected device index to be in range [0, 8), got " << device_index;
  return NextStreamId(device_index);
}

void PySetCorePinningMode(const c10::DeviceIndex device_index,
                          const c10::StreamId stream_id,
                          const CorePinningMode pinned) {
  if (pinned == CorePinningMode::kSparseCore) {
    // Otherwise a runtime that fails to start reads as missing SparseCores.
    TT_THROW_IF_ERROR(PjrtBackend::GetInstance().EnsureInitialized());
    TT_CHECK_THROW(TpuDeviceSupportsSparseCore(), error::kFailedPrecondition)
        << "sparse-pinned streams require a TPU device with SparseCore support";
  }
  SetCorePinningMode(device_index, stream_id, pinned);
}

py::dict PyGetLocalDeviceAttributes() {
  absl::StatusOr<PjRtDeviceAttributes> attrs_or =
      PjrtBackend::GetInstance().GetDeviceAttributes();
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=PjrtBackend is always initialized in
                   // Python test environment.
      attrs_or.ok(), error::kInternal)
      << attrs_or.status().message();

  py::dict attrs;
  attrs["id"] = attrs_or->id;
  attrs["process_index"] = attrs_or->process_index;
  attrs["device_kind"] = attrs_or->device_kind;
  if (attrs_or->coords.has_value()) {
    attrs["coords"] = *attrs_or->coords;
  }
  if (attrs_or->core_on_chip.has_value()) {
    attrs["core_on_chip"] = *attrs_or->core_on_chip;
  }
  if (attrs_or->slice_index.has_value()) {
    attrs["slice_index"] = *attrs_or->slice_index;
  }

  return attrs;
}

void PySetManualSeed(uint64_t seed) { TT_THROW_IF_ERROR(SetManualSeed(seed)); }

void PySetManualSeedAll(uint64_t seed) {
  TT_THROW_IF_ERROR(SetManualSeedAll(seed));
}

void PySetRngState(at::Tensor state, int device_index) {
  TT_ASSIGN_OR_THROW(at::Generator * gen,
                     GetDefaultDeviceGenerator(device_index));
  gen->set_state(state);
}

void PySetExportModeDefaultDeviceGenerator(at::Generator gen,
                                           int device_index) {
  TT_THROW_IF_ERROR(
      SetExportModeDefaultDeviceGenerator(std::move(gen), device_index));
}

}  // namespace

TT_PYBIND11_MODULE(_device_ops_backend, m) {
  PyBindModule::Import("torch");
  m.doc() =
      "PjRt backend utilities for PyTorch PrivateUse1 integration. "
      "Core ops are registered via C++ TORCH_LIBRARY_IMPL.";

  m.def("_init_runtime_options", &InitRuntimeOptions,
        py::arg("device_type") = "tpu",
        "Initializes the PjRt runtime options for the specified device type. "
        "This function configures backend options and hooks, but actual "
        "hardware initialization is deferred until the first device request.");

  m.def(
      "_is_initialized",
      []() -> bool { return PjrtBackend::GetInstance().IsInitialized(); },
      "Returns whether the PjRt runtime is initialized.");

  m.def(
      "_is_in_bad_fork",
      []() -> bool { return PjrtBackend::GetInstance().IsInBadFork(); },
      "Returns whether the current process is in an unsafe forked child "
      "state.");

  m.def("_register_fork_handler", &RegisterForkHandler,
        "Registers PyTorch fork handlers for device initialization.");

  m.def(
      "_shutdown_runtime",
      []() {
        if (PjrtBackend::GetInstance().IsInBadFork()) {
          return;
        }
        ShutDownMaterializationState();
        CompilationCache::ShutDown();
        PjrtBackend::GetInstance().Shutdown();
      },
      // Release the GIL before blocking on background worker threads during
      // shutdown (e.g., via atexit). Background MaterializationWorker threads
      // may hold the last reference to a Python-backed at::Tensor and attempt
      // to acquire the GIL in its destructor, which would deadlock if the main
      // thread held the GIL while waiting for them to join.
      py::call_guard<py::gil_scoped_release>(), "Shuts down the PjRt runtime.");

  m.def("_get_current_stream_id", &PyGetCurrentStreamId,
        py::arg("device_index") = py::none(),
        "Returns the current stream ID for the specified device.");

  m.def("_set_current_stream_id", &PySetCurrentStreamId, py::arg("stream_id"),
        py::arg("device_index") = py::none(),
        "Sets the current stream ID for the specified device.");

  m.def("_synchronize_stream", &PySynchronizeStream, py::arg("stream_id"),
        py::arg("device_index") = py::none(),
        py::call_guard<py::gil_scoped_release>(),
        "Blocks until all operations on the specified stream have completed.");

  m.def("_synchronize_device", &PySynchronizeDevice, py::arg("device_index"),
        py::arg("wait"), py::call_guard<py::gil_scoped_release>(),
        "Starts a device synchronization, optionally blocking until all async "
        "d2h copies and deferred operations on the "
        "specified device have completed.");

  PyBindClass<PyTpuEventBase, py::smart_holder>(m, "TpuEventBase")
      .def(
          "synchronize", [](PyTpuEventBase& self) { self.Synchronize(); },
          py::call_guard<py::gil_scoped_release>(),
          "Blocks until the recorded event snapshot has completed.")
      .def(
          "query", [](PyTpuEventBase& self) { return self.Query(); },
          "Returns whether the recorded event snapshot has completed.");

  m.def("_record_event", &PyRecordEvent, py::arg("device_index") = py::none(),
        py::arg("stream_id") = py::none(),
        "Records a fence over async d2h copies already enqueued on the "
        "specified device and stream.");

  m.def("_event_elapsed_time", &PyEventElapsedTime, py::arg("start"),
        py::arg("end"),
        "Returns the milliseconds from the completion of the `start` event to "
        "the completion of the `end` event.");

  m.def("_get_next_stream_id", &PyNextStreamId, py::arg("device_index"),
        "Returns the next available stream ID for the given device.");

  m.def(
      "_get_device_type",
      []() -> int { return static_cast<int>(GetPrivateUse1DeviceType()); },
      "Returns the integer c10::DeviceType enum value for the TPU backend.");

  m.def(
      "_get_current_device_id",
      []() -> int {
        TT_ASSIGN_OR_THROW(xla::PjRtClient* const client,
                           PjrtBackend::GetInstance().GetClient());
        TT_ASSIGN_OR_THROW(xla::PjRtDevice* const device,
                           PjrtBackend::GetInstance().GetDevice());

        const auto& addressable_devices = client->addressable_devices();
        for (size_t i = 0; i < addressable_devices.size(); ++i) {
          if (addressable_devices[i] == device) {
            return i;
          }
        }
        ABSL_LOG(FATAL)  // CRASH_OK
            << "Current device is not addressable: global_device_id="
            << device->global_device_id();
      },
      "Returns the local addressable ID of the current PJRT device.");

  m.def(
      "_get_device_count",
      []() -> int {
        TT_ASSIGN_OR_THROW(const int visible_device_count,
                           PjrtBackend::GetInstance().GetVisibleDeviceCount());
        return visible_device_count;
      },
      "Returns the number of TPU devices visible to this process.");

  m.def("get_addressable_device_count", &PyGetAddressableDeviceCount,
        "Returns the PJRT addressable device count, i.e. the devices this "
        "process uses.");

  m.def(
      "_get_local_device_attributes", &PyGetLocalDeviceAttributes,
      "Returns explicitly needed attributes and properties of the current PJRT "
      "device.");

  m.def("_get_vmem_capacity_bytes", &GetDeviceVmemCapacityBytes,
        "Returns the VMEM capacity of the current device.");

  m.def(
      "_set_allow_cache",
      [](bool allow) {
        CompilationCache::GetInstance().SetAllowCacheMode(allow);
      },
      py::arg("allow"),
      "If True (default), the compilation cache will be enabled. If False, "
      "the compilation cache will be disabled and every computation graph "
      "will be compiled from scratch (this is useful for debugging and perf "
      "analysis).");

  m.def(
      "_set_cache_only",
      [](bool cache_only) {
        CompilationCache::GetInstance().SetCacheOnlyMode(cache_only);
      },
      py::arg("cache_only"),
      "If True, the compilation cache will only lookup and not compile. Any "
      "cache miss will result in an error.");

  m.def(
      "_set_dump_on_cache_miss",
      [](bool enable) {
        CompilationCache::GetInstance().SetDumpOnCacheMissMode(enable);
      },
      py::arg("enable"),
      "If True, the compilation cache will dump the input StableHLO module for "
      "any cache misses.");
  m.def(
      "_get_dump_on_cache_miss",
      []() { return CompilationCache::GetInstance().GetDumpOnCacheMissMode(); },
      "Check if compilation cache dumping is enabled.");
  m.def(
      "_get_cache_requests",
      []() { return CompilationCache::GetInstance().GetCacheRequests(); },
      "Get compilation cache requests.");
  m.def(
      "_get_cache_hits",
      []() { return CompilationCache::GetInstance().GetCacheHits(); },
      "Get compilation cache hits.");
  m.def(
      "_get_cache_misses",
      []() { return CompilationCache::GetInstance().GetCacheMisses(); },
      "Get compilation cache misses.");
  m.def(
      "_clear_cache", []() { CompilationCache::GetInstance().EvictAll(); },
      "Evict all existing entries in the compilation cache. The function "
      "waits for all in-flight compilations to complete.");
  m.def("_set_allow_excess_precision", &SetAllowExcessPrecision,
        py::arg("allow"),
        "Sets whether XLA is allowed to use excess precision for all "
        "compilations.");
  m.def("_get_allow_excess_precision", &GetAllowExcessPrecision,
        "Returns whether XLA is allowed to use excess precision for all "
        "compilations.");
  m.def(
      "_hbm_usage_summary",
      []() { return CompilationCache::GetInstance().HbmUsageSummary(); },
      "Return the total HBM usage of the compilation cache.");
  m.def("manual_seed", &PySetManualSeed, py::arg("seed"),
        "Manually set the seed for the generator of the current device.");
  m.def("manual_seed_all", &PySetManualSeedAll, py::arg("seed"),
        "Manually set the seed for all generators (one per device).");

  m.def(
      "get_rng_state",
      [](int device_index) -> at::Tensor {
        // Gets the current internal state of the generator for a given device
        // index. The internal state is returned as a CPU byte tensor.
        TT_ASSIGN_OR_THROW(const at::Generator* gen,
                           GetDefaultDeviceGenerator(device_index));
        return gen->get_state();
      },
      py::arg("device_index"), "Get RNG state for the given device index.");

  m.def("set_rng_state", &PySetRngState, py::arg("state"),
        py::arg("device_index"), "Set RNG state for the given device index.");

  m.def(
      "get_default_generator",
      [](int device_index) -> at::Generator {
        TT_ASSIGN_OR_THROW(at::Generator * gen,
                           GetDefaultDeviceGenerator(device_index));
        return *gen;
      },
      py::arg("device_index"),
      "Get the default generator for the given device index.");

  m.def(
      "make_export_mode_placeholder_generator",
      [](int device_index) -> at::Generator {
        TT_ASSIGN_OR_THROW(at::Generator gen,
                           MakeExportModePlaceholderGenerator(device_index));
        return gen;
      },
      py::arg("device_index"),
      "Construct an export mode placeholder generator for the given device"
      " index.");

  m.def("set_export_mode_default_device_generator",
        &PySetExportModeDefaultDeviceGenerator, py::arg("generator"),
        py::arg("device_index"),
        "Sets the export-mode default generator override for the given device"
        " index.");

  m.def(
      "_has_isolated_export_mode_generator",
      []() -> bool { return HasIsolatedExportModeGenerator(); },
      "Returns whether isolated export-mode generator tracing is active.");

  PyBindClass<CacheEntryStats>(m, "CacheEntryStats")
      .def_property_readonly(
          "compilation_duration",
          [](const CacheEntryStats& stats) {
            // Pybind doesn't support absl::Duration, so we convert to
            // microseconds.
            return absl::ToChronoMicroseconds(stats.compilation_duration);
          })
      .def_property_readonly("last_read",
                             [](const CacheEntryStats& stats) {
                               // Pybind doesn't support absl::Time, so we
                               // convert to chrono time.
                               return absl::ToChronoTime(stats.last_read);
                             })
      .def_readonly("read_count", &CacheEntryStats::read_count);

  // Suppress the clang-tidy warning that the variable is destroyed immediately
  // after the definition. We are just using the ctor's side effect to register
  // the class with pybind11.
  PyBindClass<PerfStats::EntryStats, CacheEntryStats>(  // NOLINT
      m, "EntryStats");

  PyBindClass<PerfStats>(m, "PerfStats")
      .def_readonly("num_cache_reqs", &PerfStats::num_cache_reqs)
      .def_readonly("num_cache_hits", &PerfStats::num_cache_hits)
      .def_readonly("num_compilations", &PerfStats::num_compilations)
      .def_readonly("num_unbounded_dynamic_hits",
                    &PerfStats::num_unbounded_dynamic_hits)
      // Gets the peak memory used by the host during compilation. Resetting
      // value during eviction is not supported, limitation with cgroups v2.
      .def_readonly("peak_compilation_host_memory_bytes",
                    &PerfStats::peak_compilation_memory_bytes)
      .def_readonly("per_entry_stats", &PerfStats::per_entry_stats);

  m.def(
      "_get_cache_stats",
      []() { return CompilationCache::GetInstance().GetCacheStats(); },
      "Get compilation cache statistics.");

  m.def(
      "_is_optimized_build",
      []() -> bool {
#ifdef NDEBUG
        return true;
#else
        return false;
#endif
      },
      "Returns True if this is an optimized build (compiled with -c opt / "
      "NDEBUG defined).");

  py::native_enum<CorePinningMode>(
      // TODO(b/593055793): Pass GetPyBindHandle(m) directly.
      py::reinterpret_borrow<py::object>(GetPyBindHandle(m)), "CorePinningMode",
      "enum.Enum")
      .value("UNPINNED", CorePinningMode::kUnpinned)
      .value("TENSOR_CORE", CorePinningMode::kTensorCore)
      .value("SPARSE_CORE", CorePinningMode::kSparseCore)
      .export_values()
      .finalize();

  m.def("_set_core_pinning_mode", &PySetCorePinningMode,
        py::arg("device_index"), py::arg("stream_id"), py::arg("pinned"),
        "Sets the pinning mode for the specified stream.");

  m.def("_set_window_num_stripes", &PySetWindowNumStripes,
        py::arg("num_stripes"),
        "Sets the maximum number of concurrent DMA stripes for WindowTpu peer "
        "transfers.");
  m.def("_get_window_num_stripes", &PyGetWindowNumStripes,
        "Gets the maximum number of concurrent DMA stripes for WindowTpu peer "
        "transfers.");
  m.def("_set_window_stripe_chunk_mb", &PySetWindowStripeChunkMb,
        py::arg("chunk_mb"),
        "Sets the minimum stripe chunk size in megabytes for WindowTpu DMA.");
  m.def("_get_window_stripe_chunk_mb", &PyGetWindowStripeChunkMb,
        "Gets the minimum stripe chunk size in megabytes for WindowTpu DMA.");
  m.def("_compute_window_stripe_count", &PyComputeWindowStripeCount,
        py::arg("total_bytes"),
        "Computes the optimal stripe count for a tensor of given byte size.");
}

}  // namespace torch_tpu
