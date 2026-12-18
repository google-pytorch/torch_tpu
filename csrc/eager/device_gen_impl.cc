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

#include "csrc/eager/device_gen_impl.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Generator.h"
#include "absl/base/no_destructor.h"
#include "absl/base/nullability.h"
#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "c10/core/Device.h"
#include "c10/core/DeviceGuard.h"
#include "c10/core/DispatchKey.h"
#include "c10/core/DispatchKeySet.h"
#include "c10/core/GeneratorImpl.h"
#include "c10/core/InferenceMode.h"
#include "c10/core/ScalarType.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "c10/core/impl/LocalDispatchKeySet.h"
#include "c10/util/ArrayRef.h"
#include "c10/util/CallOnce.h"
#include "c10/util/Optional.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/common/api_error_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/op_name_stack.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/copy_from/copy_common.h"
#include "csrc/ops/copy_from/tpu_to_cpu.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/DeviceType.h"
#include "torch/headeronly/core/Layout.h"

namespace torch_tpu {

namespace {

absl::StatusOr<DeviceBufferRef> UpdateDeviceRngState(at::Tensor rng_state,
                                                     uint64_t value,
                                                     int64_t position) {
  ABSL_VLOG(3) << "[UpdateDeviceRngState] rng_state: "
               << ", value: " << value << ", position: " << position;
  ABSL_CHECK(position == 0 || position == 1)  // CRASH_OK
      << "Position must be 0 or 1, got " << position;

  auto set_seed_builder =
      [value, position](mlir::MlirOp input) -> absl::StatusOr<mlir::MlirOp> {
    auto& builder = input.getBuilder();
    auto& op_builder = builder.getOpBuilder();

    mlir::Type ui64_type = op_builder.getIntegerType(64, /*isSigned=*/false);
    mlir::RankedTensorType tensor_ui64_type =
        mlir::RankedTensorType::get({1}, ui64_type);
    mlir::DenseElementsAttr value_attr = mlir::DenseElementsAttr::get(
        tensor_ui64_type, llvm::ArrayRef<uint64_t>({value}));
    mlir::MlirOp value_op = mlir::stablehlo::Constant(builder, value_attr);

    mlir::MlirOp start_indices =
        MakeScalarConstant(builder, position, op_builder.getI64Type());
    return mlir::stablehlo::DynamicUpdateSlice(input, value_op, start_indices);
  };

  TT_ASSIGN_OR_RETURN(auto params,
                      TT_MAKE_OP_PARAM_CACHE_KEYS(value, position));
  return DispatchOp<1>(std::move(set_seed_builder), {rng_state},
                       // Override the op name as this is a subroutine rather
                       // than a top-level op.
                       {.op_name = OpName::kRngSetStateComponent,
                        .out_dtype = mlir::ElementType::UI64,
                        .out_dims = {2},
                        .op_param_cache_keys = std::move(params)});
}

absl::StatusOr<DeviceBufferRef> UpdateDeviceRngOffset(at::Tensor rng_state,
                                                      uint64_t value) {
  return UpdateDeviceRngState(rng_state, value, /*position=*/1);
}

// Creates a `{first, second}` `UI64[2]` tensor on `device_index` via an H2D
// transfer on the calling thread's current device and stream.
absl::StatusOr<at::Tensor> CreateUi64PairTensorOnCurrentDevice(
    const c10::DeviceIndex device_index, const uint64_t first,
    const uint64_t second) {
  const c10::InferenceMode inference_guard(false);
  TT_RET_CHECK(GetEagerMode() != EagerMode::kInternalCompileFxGraph,
               error::kFailedPrecondition)
      << "cannot initialize or seed a TPU generator inside "
         "`set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH)`; move "
         "generator creation or seeding outside this context";
  const uint64_t host_data[2] = {first, second};
  std::vector<uint8_t> host_data_bytes(
      reinterpret_cast<const uint8_t*>(host_data),
      reinterpret_cast<const uint8_t*>(host_data) + sizeof(host_data));
  auto transfer = HostToDeviceTransfer::FromBytesVectorWithLayout(
      std::move(host_data_bytes), mlir::ElementType::UI64, /*dimensions=*/{2},
      /*layout=*/std::nullopt);
  TT_ASSIGN_OR_RETURN(auto rng_state_buffer,
                      ScheduleHostToDeviceTransfer(std::move(transfer)));
  return MakeTensor(std::move(rng_state_buffer), device_index);
}

// Allocates and initializes the 1D uint64 RNG state tensor ({seed, offset})
// eagerly on the device using host-to-device memory copy.
//
// This function must be used for generator state initialization and host-driven
// seed/offset updates (like manual seeding).
//
// Standard alternatives like `MakeEmptyTensor` or `at::full` cannot be used
// here because:
// 1. They are deferred and require an active `ScopedPythonContextCapturer`
//    to track the operation. Seeding from Python utility scripts (e.g., in test
//    setup) does not run inside an operator context, so no capturer is alive,
//    causing deferred allocations to crash.
// 2. They dispatch through PyTorch, which violates operator isolation and
//    causes `CompositeOpCheck` failures when lazy generator initialization is
//    triggered from inside a native operator (like `normal_`).
absl::StatusOr<at::Tensor> CreateDeviceRngStateTensor(c10::Device device,
                                                      uint64_t seed,
                                                      uint64_t offset) {
  // Ensure H2D allocation and memory copy target the intended TPU device
  // rather than the calling thread's currently active device, and never create
  // the internal state tensor as an inference tensor.
  const c10::DeviceGuard guard(device);
  return CreateUi64PairTensorOnCurrentDevice(device.index(), seed, offset);
}

// A modifiable string that can be used to force the next default generator
// initialization to fail. This is non-sticky: only the next call is affected.
// Used for testing.
[[nodiscard]] std::string& GetInjectedInitDefaultGeneratorFailure() {
  static absl::NoDestructor<std::string> msg;
  return *msg;
}

absl::flat_hash_map<c10::DeviceIndex, at::Generator>&
GetExportModeDefaultGenerators() {
  thread_local  // CPP_THREAD_LOCAL_OK=Export overrides are per-thread.
      absl::flat_hash_map<c10::DeviceIndex, at::Generator>
          kInstance;
  return kInstance;
}

c10::optional<at::Generator>& GetIsolatedExportModeGenerator() {
  thread_local  // CPP_THREAD_LOCAL_OK=Subgraph tracing isolation is
                // per-thread.
      c10::optional<at::Generator>
          kIsolatedGenerator;
  return kIsolatedGenerator;
}

struct CapturedGeneratorEntry {
  c10::intrusive_ptr<DeviceGeneratorState> state;
  uint64_t accumulated_steps = 0;
};

void OnGraphCaptureGeneratorsCleared(
    const std::optional<uint64_t> cleared_capture_id) {
  // Drop captured `DeviceGeneratorState` references immediately on stream
  // clear rather than waiting for any live aborted `TpuGraphImpl` to be
  // destroyed.
  if (cleared_capture_id.has_value()) {
    DiscardActiveGraphCaptureGenerators(*cleared_capture_id);
  }
}

class ActiveCaptureGeneratorTable {
 public:
  ActiveCaptureGeneratorTable() {
    internal::RegisterGraphCaptureClearHook(&OnGraphCaptureGeneratorsCleared);
  }

  void ResetAccumulatedSteps(const uint64_t capture_id,
                             const DeviceGeneratorState* state)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (active_capture_id_ != capture_id) {
      return;
    }
    for (CapturedGeneratorEntry& entry : entries_) {
      if (entry.state.get() == state) {
        entry.accumulated_steps = 0;
        break;
      }
    }
  }

  [[nodiscard]] uint64_t GetAccumulatedSteps(
      const uint64_t capture_id, const DeviceGeneratorState* state) const
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (active_capture_id_ != capture_id) {
      return 0;
    }
    for (const CapturedGeneratorEntry& entry : entries_) {
      if (entry.state.get() == state) {
        return entry.accumulated_steps;
      }
    }
    return 0;
  }

  void AccumulateSteps(const uint64_t capture_id,
                       const c10::intrusive_ptr<DeviceGeneratorState>& state,
                       const uint64_t step_delta) ABSL_LOCKS_EXCLUDED(mu_) {
    // Release dropped `DeviceGeneratorState` refs outside `mu_`.
    std::vector<CapturedGeneratorEntry> dropped;
    {
      absl::MutexLock lock(mu_);
      if (active_capture_id_ != capture_id) {
        if (capture_id <= max_capture_id_) {
          return;
        }
        dropped = std::move(entries_);
        entries_.clear();
        max_capture_id_ = capture_id;
        active_capture_id_ = capture_id;
      }
      for (CapturedGeneratorEntry& entry : entries_) {
        if (entry.state.get() == state.get()) {
          entry.accumulated_steps += step_delta;
          return;
        }
      }
      entries_.push_back(CapturedGeneratorEntry{
          .state = state,
          .accumulated_steps = step_delta,
      });
    }
  }

  [[nodiscard]] std::vector<CapturedGeneratorEntry> TakeEntries(
      const uint64_t capture_id) ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    max_capture_id_ = std::max(max_capture_id_, capture_id);
    if (active_capture_id_ != capture_id) {
      return {};
    }
    active_capture_id_.reset();
    std::vector<CapturedGeneratorEntry> entries = std::move(entries_);
    entries_.clear();
    return entries;
  }

  void Discard(const uint64_t capture_id) ABSL_LOCKS_EXCLUDED(mu_) {
    // Release dropped `DeviceGeneratorState` refs outside `mu_`.
    std::vector<CapturedGeneratorEntry> dropped;
    {
      absl::MutexLock lock(mu_);
      max_capture_id_ = std::max(max_capture_id_, capture_id);
      if (active_capture_id_ != capture_id) {
        return;
      }
      active_capture_id_.reset();
      dropped = std::move(entries_);
      entries_.clear();
    }
  }

 private:
  mutable absl::Mutex mu_;
  std::optional<uint64_t> active_capture_id_ ABSL_GUARDED_BY(mu_);
  uint64_t max_capture_id_ ABSL_GUARDED_BY(mu_) = 0;
  std::vector<CapturedGeneratorEntry> entries_ ABSL_GUARDED_BY(mu_);
};

ActiveCaptureGeneratorTable& GetActiveCaptureGeneratorTable() {
  static absl::NoDestructor<ActiveCaptureGeneratorTable> table;
  return *table;
}

[[nodiscard]] std::optional<uint64_t> ActiveEagerGraphCaptureId() {
  if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
    return std::nullopt;
  }
  return GetActiveGraphCaptureId();
}

absl::StatusOr<at::Tensor> DispatchRngStepOffset(
    const at::Tensor& rng_input_state, const uint64_t step_offset,
    const c10::DeviceIndex device_index) {
  std::optional<ScopedPythonContextCapturer> capturer;
  if (!ScopedPythonContextCapturer::MaybeGetContext().has_value()) {
    capturer.emplace(OpName::kRngStateUpdate);
  }
  std::optional<internal::ScopedOpName> op_name_scope;
  const std::optional<OpName> current_op_name =
      internal::OpNameStack::MaybeTop();
  if (!current_op_name.has_value()) {
    op_name_scope.emplace(OpName::kRngStateUpdate);
  }
  const std::optional<OpName> override_op_name =
      (!current_op_name.has_value() ||
       *current_op_name == OpName::kRngStateUpdate)
          ? std::nullopt
          : std::make_optional(OpName::kRngStateUpdate);
  if (ActiveEagerGraphCaptureId().has_value()) {
    // Validate capture stream/storage access first so invalid cross-device or
    // cross-stream calls fail closed before scheduling any H2D transfer.
    // Passing cumulative `step_offset` as a runtime `UI64[2]` delta buffer
    // avoids baking per-step constants into cache keys across split capture
    // segments and keeps `kSplitBoth` disabled so capture fusion stays intact.
    TT_RETURN_IF_ERROR(GetBuffer(rng_input_state).status());
    TT_ASSIGN_OR_RETURN(at::Tensor step_delta_tensor,
                        CreateUi64PairTensorOnCurrentDevice(
                            device_index, /*first=*/0, /*second=*/step_offset));
    auto runtime_state_op_builder =
        [](const FixedSizeSpan<mlir::MlirOp, 2> inputs)
        -> absl::StatusOr<mlir::MlirOp> {
      return {{mlir::stablehlo::Add(inputs[0], inputs[1])}};
    };
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRef output_buf,
        (DispatchOp<2>(std::move(runtime_state_op_builder),
                       {rng_input_state, std::move(step_delta_tensor)},
                       {.op_name = override_op_name,
                        .out_dtype = mlir::ElementType::UI64,
                        .out_dims = {2},
                        .op_param_cache_keys = OpParamCacheKeys::Empty(),
                        .split_mode = OpSplitMode::kNone})));
    return MakeTensor(std::move(output_buf), device_index);
  }

  auto state_op_builder =
      [step_offset](mlir::MlirOp state) -> absl::StatusOr<mlir::MlirOp> {
    return {{BuildRngStepOffsetShlo(state, step_offset)}};
  };
  TT_ASSIGN_OR_RETURN(auto state_param_keys,
                      TT_MAKE_OP_PARAM_CACHE_KEYS(step_offset));
  const OpSplitMode split_mode =
      (!IsGraphCaptureActive() &&
       GetBooleanEnvOnce<kTorchTpuInternalSplitRngStateUpdate>().value_or(
           false))
          ? OpSplitMode::kSplitBoth
          : OpSplitMode::kNone;
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef output_buf,
      DispatchOp<1>(std::move(state_op_builder), {rng_input_state},
                    {.op_name = override_op_name,
                     .out_dtype = mlir::ElementType::UI64,
                     .out_dims = {2},
                     .op_param_cache_keys = std::move(state_param_keys),
                     .split_mode = split_mode}));
  return MakeTensor(std::move(output_buf), device_index);
}

}  // namespace

// A singleton that holds one generator per device. The generators are lazily
// initialized.
// TODO: make the methods return Status instead of throwing on error.
class DeviceGenerators {
 public:
  // This class is neither copyable nor movable.
  DeviceGenerators(const DeviceGenerators&) = delete;
  DeviceGenerators& operator=(const DeviceGenerators&) = delete;
  DeviceGenerators(DeviceGenerators&&) = delete;
  DeviceGenerators& operator=(DeviceGenerators&&) = delete;

  static absl::StatusOr<DeviceGenerators* absl_nonnull> GetDefaultInstance();

  // Returns the eager default generator for the given device index. If idx is
  // -1, returns the eager default generator for the current device.
  absl::StatusOr<at::Generator* absl_nonnull> GetEagerDefaultGenerator(
      c10::DeviceIndex idx = -1);

  // Creates a new generator for the given device index. If idx is -1, creates a
  // new generator for the current device.
  absl::StatusOr<at::Generator> CreateGenerator(
      c10::DeviceIndex idx = -1) const;

  [[nodiscard]] int num_devices() const { return num_devices_; }

  static void ClearExportModeDefaultGenerators() {
    GetExportModeDefaultGenerators().clear();
  }

 private:
  friend void PyResetDefaultDeviceGeneratorsForTesting();

  explicit DeviceGenerators(int num_devices);

  // Resets all generators to uninitialized state.
  void ResetGenerators() {
    generators_.clear();
    generators_.resize(num_devices_);
    generator_init_flags_.clear();
    generator_init_flags_.resize(num_devices_);
  }

  std::vector<absl::StatusOr<at::Generator>> generators_;
  std::deque<c10::once_flag> generator_init_flags_;
  const int num_devices_ = -1;
};

namespace {

absl::StatusOr<c10::DeviceIndex> NormalizeDeviceIndex(c10::DeviceIndex idx) {
  TT_ASSIGN_OR_RETURN(DeviceGenerators* const instances,
                      DeviceGenerators::GetDefaultInstance());
  const int32_t num_devices = instances->num_devices();
  if (idx == -1) {
    const auto* guard =
        c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1);
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=TpuDeviceGuardImpl is statically
                   // registered
        guard != nullptr, error::kFailedPrecondition)
        << "PrivateUse1 device guard is not registered.";
    idx = guard->getDevice().index();
  }
  TT_RET_CHECK(idx >= 0 && idx < num_devices, error::kFailedPrecondition)
      << "expected device_index between 0 and " << num_devices - 1 << ", got "
      << static_cast<int32_t>(idx);
  return idx;
}

// Resolves `idx` without triggering PJRT hardware initialization when tracing
// an offline deviceless FX graph.
absl::StatusOr<c10::DeviceIndex> ResolveExportModeDeviceIndex(
    c10::DeviceIndex idx) {
  if (GetEagerMode() == EagerMode::kInternalCompileFxGraph &&
      IsDevicelessTracing()) {
    if (idx == -1) {
      const auto* guard =
          c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1);
      idx = guard != nullptr ? guard->getDevice().index() : 0;
    }
    TT_RET_CHECK(idx >= 0, error::kInvalidArgument)
        << "expected device_index >= 0, got " << static_cast<int32_t>(idx);
    return idx;
  }
  return NormalizeDeviceIndex(idx);
}

absl::Status SetExportModeDefaultGeneratorImpl(
    const c10::DeviceIndex idx, c10::optional<at::Generator> gen) {
  if (gen.has_value()) {
    at::check_generator<ExportModeDeviceGeneratorImpl>(*gen);
    TT_RET_CHECK(gen->device().index() == idx, error::kInvalidArgument)
        << "generator device index ("
        << static_cast<int32_t>(gen->device().index())
        << ") does not match target device index (" << static_cast<int32_t>(idx)
        << ")";
    GetExportModeDefaultGenerators()[idx] = std::move(*gen);
  } else {
    GetExportModeDefaultGenerators().erase(idx);
  }
  return absl::OkStatus();
}

}  // namespace

absl::Status DeviceGeneratorState::MaybeMaterializeDeviceStateTensor(
    bool force_materialization) {
  const auto eager_mode = GetEagerMode();
  if (ABSL_PREDICT_FALSE(eager_mode == EagerMode::kInternalCompileFxGraph ||
                         IsGraphCaptureActive())) {
    // In FX graph compilation mode or graph capture, bypass materialization,
    // including updating the state counter, as materialization is not allowed.
    return absl::OkStatus();
  }

  // Materialize if:
  // - force_materialization is true, or
  // - the materialization threshold is reached and we're not in
  //   kInternalDeferAll mode.
  // TODO(b/551978063): this should also materialize in kDeferNever or
  // kDeferNeverAndLaunchBlocking modes, but this breaks excess precision
  // functionality currently.
  const bool should_materialize =
      force_materialization ||
      (++materialize_state_counter_ >= kMaterializationThreshold &&
       eager_mode != EagerMode::kInternalDeferAll);

  if (!should_materialize) {
    return absl::OkStatus();
  }

  // Do a materialization, and block on it if we're in launch blocking mode.
  materialize_state_counter_ = 0;
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buf, GetBuffer(device_state_tensor_));
  TT_RETURN_IF_ERROR(Materialize(buf, MaterializationReason::kExplicitSync));
  if (eager_mode == EagerMode::kDeferNeverAndLaunchBlocking) {
    TT_RETURN_IF_ERROR(buf.Synchronize());
  }
  return absl::OkStatus();
}

absl::Status DeviceGeneratorState::SetDeviceStateTensor(
    const at::Tensor& device_state_tensor,
    const std::optional<uint64_t> new_seed) {
  ABSL_DCHECK(device_state_tensor_.defined())
      << "DeviceGeneratorState::device_state_tensor_ must be defined. This is "
         "a TorchTPU bug.";
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buf, GetBuffer(device_state_tensor));
  // The state tensor is internal to the generator and never saved by autograd.
  TT_RETURN_IF_ERROR(AssignBufferToAtTensor(
      std::move(buf), device_state_tensor_, /*enable_autodonation=*/false,
      /*bump_version=*/false));
  if (new_seed.has_value()) {
    seed_ = *new_seed;
  }
  // During graph capture, precompiled `@torch.compile` RNG executables write
  // their updated device RNG state tensor here directly (since the host does
  // not know the compiled step count). Reset accumulated eager steps so later
  // eager RNG ops build on the new state.
  if (const std::optional<uint64_t> capture_id = ActiveEagerGraphCaptureId();
      ABSL_PREDICT_FALSE(capture_id.has_value())) {
    GetActiveCaptureGeneratorTable().ResetAccumulatedSteps(*capture_id, this);
  }
  TT_RETURN_IF_ERROR(MaybeMaterializeDeviceStateTensor());
  return absl::OkStatus();
}

absl::Status DeviceGeneratorState::WriteStateToDevice(const uint64_t seed,
                                                      const uint64_t offset) {
  ABSL_DCHECK(!IsGraphCaptureActive())
      << "WriteStateToDevice must not run while capturing a graph. This is a "
         "TorchTPU bug.";
  const c10::Device device = DeviceStateTensor().device();
  TT_ASSIGN_OR_RETURN(const at::Tensor new_rng_state,
                      CreateDeviceRngStateTensor(device, seed, offset));
  return SetDeviceStateTensor(new_rng_state, seed);
}

c10::intrusive_ptr<DeviceGeneratorState> DeviceGeneratorState::clone() const {
  TT_CHECK_THROW(!IsGraphCaptureActive(), error::kFailedPrecondition)
      << "cannot clone a generator while capturing a graph";
  const c10::InferenceMode inference_guard(false);
  auto new_state = c10::make_intrusive<DeviceGeneratorState>(
      device_state_tensor_.clone(), seed_);
  TT_THROW_IF_ERROR(new_state->MaybeMaterializeDeviceStateTensor(
      /*force_materialization=*/true));
  return new_state;
}

absl::StatusOr<DeviceGenerators* absl_nonnull>
DeviceGenerators::GetDefaultInstance() {
  // If TPU initialization failed, `deviceCount()` reports 0 devices, which
  // would be cached below and make every generator operation (e.g. sampling
  // random numbers) fail with an unrelated error later. Surface the underlying
  // initialization error instead.
  TT_RETURN_IF_ERROR(PjrtBackend::GetInstance().EnsureInitialized());
  // We cannot use absl::NoDestructor here because the constructor is private.
  static auto* const kInstance = []() -> DeviceGenerators* {
    const auto* const guard =
        c10::impl::getDeviceGuardImpl(c10::DeviceType::PrivateUse1);
    ABSL_CHECK(guard != nullptr)  // CRASH_OK
        << "TPU device guard is not registered. This is a TorchTPU bug.";
    return new DeviceGenerators(guard->deviceCount());
  }();
  return kInstance;
}

DeviceGenerators::DeviceGenerators(int num_devices)
    : num_devices_(num_devices) {
  ResetGenerators();
}

absl::StatusOr<at::Generator* absl_nonnull>
DeviceGenerators::GetEagerDefaultGenerator(at::DeviceIndex idx) {
  ABSL_VLOG(1) << "[DeviceGenerators::GetEagerDefaultGenerator] idx: "
               << static_cast<int>(idx);
  TT_ASSIGN_OR_RETURN(idx, NormalizeDeviceIndex(idx));
  TT_RET_CHECK(
      !IsGraphCaptureActive() || generator_init_flags_[idx].test_once(),
      error::kFailedPrecondition)
      << "cannot initialize the default generator while capturing a graph";

  auto& generator = generators_[idx];
  c10::call_once(
      generator_init_flags_[idx],
      [&] {  // REF_CAPTURE_OK=called synchronously
        auto& failure_msg = GetInjectedInitDefaultGeneratorFailure();
        if (!failure_msg.empty()) {
          const std::string err = std::move(failure_msg);
          failure_msg.clear();
          generator = TT_ERROR(error::kInternal) << err;
          return;
        }
        const uint64_t random = c10::detail::getNonDeterministicRandom(false);
        generator = EagerModeDeviceGeneratorImpl::Create(idx, random);
      });

  // IMPORTANT: if the generator failed to initialize before, we must fail now
  // instead of returning an uninitialized generator.
  if (!generator.ok()) {
    return generator.status();
  }
  return &*generator;
}

absl::StatusOr<at::Generator> DeviceGenerators::CreateGenerator(
    c10::DeviceIndex idx) const {
  ABSL_VLOG(1) << "[CreateGenerator] idx: " << static_cast<int>(idx);
  TT_ASSIGN_OR_RETURN(idx, NormalizeDeviceIndex(idx));
  return EagerModeDeviceGeneratorImpl::Create(idx);
}

/*static*/ c10::DeviceType DeviceGeneratorImplBase::device_type() {
  return c10::DeviceType::PrivateUse1;
}

DeviceGeneratorImplBase::DeviceGeneratorImplBase(
    const c10::DeviceIndex device_index)
    : c10::GeneratorImpl(
          c10::Device(c10::DeviceType::PrivateUse1, device_index),
          c10::DispatchKeySet(c10::DispatchKey::PrivateUse1)) {}

absl::Status DeviceGeneratorImplBase::ValidateDeviceStateTensor(
    const at::Tensor& rng_state) const {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal invariant; callers construct
                 // or move rng_state to device()
      rng_state.device() == device(), error::kFailedPrecondition)
      << "expected rng_state to be on device " << device() << ", got "
      << rng_state.device();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal invariant; callers construct
                 // uint64 rng_state
      rng_state.dtype() == at::kUInt64, error::kFailedPrecondition)
      << "expected rng_state to be of dtype uint64, got "
      << ToString(rng_state.scalar_type());
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal invariant; callers construct
                 // 1D rng_state
      rng_state.dim() == 1, error::kFailedPrecondition)
      << "expected rng_state to be a 1D tensor, got " << rng_state.dim();
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=internal invariant; callers construct
                 // size-2 rng_state
      rng_state.size(0) == 2, error::kFailedPrecondition)
      << "expected rng_state size 2, got " << rng_state.size(0);
  return absl::OkStatus();
}

absl::Status DeviceGeneratorImplBase::AdvanceDeviceStateTensor(
    const int64_t num_elements, const int64_t bit_width) {
  TT_ASSIGN_OR_RETURN(const uint64_t step_offset,
                      ComputePhiloxStepCount(num_elements, bit_width));
  if (step_offset == 0) {
    return absl::OkStatus();
  }
  const at::Tensor rng_input_state = DeviceStateTensor();
  TT_ASSIGN_OR_RETURN(at::Tensor rng_output_state,
                      DispatchRngStepOffset(rng_input_state, step_offset,
                                            this->device().index()));
  TT_RETURN_IF_ERROR(ValidateDeviceStateTensor(rng_output_state));
  TT_RETURN_IF_ERROR(SetDeviceStateTensor(std::move(rng_output_state)));

  return absl::OkStatus();
}

// ============================================================================
// EagerModeDeviceGeneratorImpl (non-export mode)
// ============================================================================

namespace {

// Reads the offset (element 1) of a {seed, offset} uint64 TPU RNG state tensor
// without signed int64 overflow.
absl::StatusOr<uint64_t> ReadDeviceOffset(const at::Tensor& state_tensor) {
  TT_ASSIGN_OR_RETURN(DeviceBufferRef state_buf, GetBuffer(state_tensor));
  uint64_t state[2] = {0, 0};
  ABSL_CHECK_EQ(state_buf.size_bytes(), sizeof(state))  // CRASH_OK
      << "Expected 16-byte RNG state buffer, got " << state_buf.size_bytes()
      << ". This is a TorchTPU bug.";
  TT_RETURN_IF_ERROR(CopyDeviceBufferRefToCpuPtr(
      state_buf, state, GetTransferSyncMode(/*non_blocking=*/false)));
  return state[1];
}

}  // namespace

absl::StatusOr<at::Generator> EagerModeDeviceGeneratorImpl::Create(
    const c10::DeviceIndex device_index, const uint64_t seed) {
  TT_RET_CHECK(!IsGraphCaptureActive(), error::kFailedPrecondition)
      << "cannot construct a new generator while capturing a graph";
  const c10::Device dev(c10::DeviceType::PrivateUse1, device_index);
  TT_ASSIGN_OR_RETURN(at::Tensor tensor,
                      CreateDeviceRngStateTensor(dev, seed, /*offset=*/0));
  auto state =
      c10::make_intrusive<DeviceGeneratorState>(std::move(tensor), seed);
  return at::make_generator<EagerModeDeviceGeneratorImpl>(device_index,
                                                          std::move(state));
}

EagerModeDeviceGeneratorImpl::EagerModeDeviceGeneratorImpl(
    const c10::DeviceIndex device_index,
    c10::intrusive_ptr<DeviceGeneratorState> state)
    : DeviceGeneratorImplBase(device_index), state_(std::move(state)) {}

at::Tensor EagerModeDeviceGeneratorImpl::DeviceStateTensor() const {
  const at::Tensor base_tensor = state_->DeviceStateTensor();
  const std::optional<uint64_t> capture_id = ActiveEagerGraphCaptureId();
  if (ABSL_PREDICT_TRUE(!capture_id.has_value())) {
    return base_tensor;
  }
  const uint64_t accumulated_steps =
      GetActiveCaptureGeneratorTable().GetAccumulatedSteps(*capture_id,
                                                           state_.get());
  if (accumulated_steps == 0) {
    return base_tensor;
  }
  TT_ASSIGN_OR_THROW(at::Tensor shifted_tensor,
                     DispatchRngStepOffset(base_tensor, accumulated_steps,
                                           this->device().index()));
  return shifted_tensor;
}

absl::Status EagerModeDeviceGeneratorImpl::AdvanceDeviceStateTensor(
    const int64_t num_elements, const int64_t bit_width) {
  const std::optional<uint64_t> capture_id = ActiveEagerGraphCaptureId();
  if (ABSL_PREDICT_TRUE(!capture_id.has_value())) {
    return DeviceGeneratorImplBase::AdvanceDeviceStateTensor(num_elements,
                                                             bit_width);
  }
  TT_ASSIGN_OR_RETURN(const uint64_t step_delta,
                      ComputePhiloxStepCount(num_elements, bit_width));
  if (step_delta == 0) {
    return absl::OkStatus();
  }
  const at::Tensor base_tensor = state_->DeviceStateTensor();
  // Ensure the preexisting state storage has its capture placeholder installed
  // even when a shifted state tensor was passed to DispatchOp.
  TT_RETURN_IF_ERROR(GetBuffer(base_tensor).status());
  GetActiveCaptureGeneratorTable().AccumulateSteps(*capture_id, state_,
                                                   step_delta);
  return absl::OkStatus();
}

absl::Status FinalizeActiveGraphCaptureGenerators(const uint64_t capture_id) {
  // `TakeEntries()` drains `entries_` and releases `mu_` before dispatching so
  // `DispatchOp` / `SetDeviceStateTensor` cannot invert lock ordering with
  // stream or active-capture locks. Reading and updating each generator's
  // `device_state_tensor_` here does not race because graph capture is
  // capture-exclusive and `CaptureEndImpl()` runs before `capture_id` ends.
  std::vector<CapturedGeneratorEntry> entries =
      GetActiveCaptureGeneratorTable().TakeEntries(capture_id);
  for (CapturedGeneratorEntry& entry : entries) {
    if (entry.accumulated_steps == 0) {
      continue;
    }
    const at::Tensor base_tensor = entry.state->DeviceStateTensor();
    TT_ASSIGN_OR_RETURN(
        at::Tensor final_tensor,
        DispatchRngStepOffset(base_tensor, entry.accumulated_steps,
                              base_tensor.device().index()));
    TT_RETURN_IF_ERROR(
        entry.state->SetDeviceStateTensor(std::move(final_tensor)));
  }
  return absl::OkStatus();
}

void DiscardActiveGraphCaptureGenerators(const uint64_t capture_id) {
  GetActiveCaptureGeneratorTable().Discard(capture_id);
}

absl::Status EagerModeDeviceGeneratorImpl::SetDeviceStateTensor(
    const at::Tensor t) {
  TT_RETURN_IF_ERROR(ValidateDeviceStateTensor(t));
  return state_->SetDeviceStateTensor(t);
}

absl::Status EagerModeDeviceGeneratorImpl::SetCurrentSeedStatus(
    const uint64_t seed) {
  const c10::DeviceGuard device_guard(device());
  if (IsGraphCaptureActive()) {
    // Like on CUDA, setting the current seed is a no-op during capture, which
    // keeps the offset. Writing the state would make every replay restart from
    // the same state.
    TT_RET_CHECK(state_->seed() == seed, error::kFailedPrecondition)
        << "cannot set the seed of a generator while capturing a graph, except "
           "to its current seed";
    return absl::OkStatus();
  }
  return state_->WriteStateToDevice(seed, 0);
}

void EagerModeDeviceGeneratorImpl::set_current_seed(uint64_t seed) {
  // set_current_seed() is invoked by PyTorch and behaves like an op.
  TT_KERNEL(OpName::kRngSetSeed, _,
            (IgnoreInCacheKey(seed, "updates device RNG state directly")),
            { TT_THROW_IF_ERROR(SetCurrentSeedStatus(seed)); });
}

void EagerModeDeviceGeneratorImpl::set_offset(uint64_t offset) {
  // set_offset() is invoked by PyTorch and behaves like an op.
  TT_KERNEL(
      OpName::kRngSetOffset, _,
      (IgnoreInCacheKey(offset, "delegates to UpdateRngOffset()")), {
        TT_CHECK_THROW(!IsGraphCaptureActive(), error::kFailedPrecondition)
            << "cannot set the offset of a generator while capturing a "
               "graph";
        const c10::DeviceGuard device_guard(device());
        TT_ASSIGN_OR_THROW(
            DeviceBufferRef rng_state_buffer,
            UpdateDeviceRngOffset(state_->DeviceStateTensor(), offset));
        at::Tensor new_rng_state =
            MakeTensor(std::move(rng_state_buffer), this->device().index());
        TT_THROW_IF_ERROR(ValidateDeviceStateTensor(new_rng_state));
        TT_THROW_IF_ERROR(SetDeviceStateTensor(std::move(new_rng_state)));
      });
}

uint64_t EagerModeDeviceGeneratorImpl::get_offset() const {
  return RunWithApiErrorHandling(
      "get_offset", &EagerModeDeviceGeneratorImpl::GetOffsetImpl, this);
}

uint64_t EagerModeDeviceGeneratorImpl::GetOffsetImpl() const {
  TT_CHECK_THROW(!IsGraphCaptureActive(), error::kFailedPrecondition)
      << "cannot read the offset of a generator while capturing a graph";
  const c10::DeviceGuard device_guard(device());
  TT_ASSIGN_OR_THROW(const uint64_t offset,
                     ReadDeviceOffset(state_->DeviceStateTensor()));
  return offset;
}

uint64_t EagerModeDeviceGeneratorImpl::current_seed() const {
  return state_->seed();
}

uint64_t EagerModeDeviceGeneratorImpl::seed() {
  // seed() is invoked by PyTorch and behaves like an op.
  TT_KERNEL(OpName::kRngSeed, _, (), {
    TT_CHECK_THROW(!IsGraphCaptureActive(), error::kFailedPrecondition)
        << "cannot seed a generator randomly while capturing a graph";
    const c10::DeviceGuard device_guard(device());
    auto random = c10::detail::getNonDeterministicRandom(false);
    TT_THROW_IF_ERROR(state_->WriteStateToDevice(random, 0));
    return random;
  });
}

c10::intrusive_ptr<c10::TensorImpl> EagerModeDeviceGeneratorImpl::get_state()
    const {
  return RunWithApiErrorHandling(
      "get_state", &EagerModeDeviceGeneratorImpl::GetStateImpl, this);
}

c10::intrusive_ptr<c10::TensorImpl> EagerModeDeviceGeneratorImpl::GetStateImpl()
    const {
  ABSL_VLOG(1) << "[get_state]";
  // Unlike on CUDA, the offset is only on the device, which cannot be read
  // during capture (so torch.utils.checkpoint(preserve_rng_state=True) and
  // torch.random.fork_rng() are also unsupported during capture).
  TT_CHECK_THROW(!IsGraphCaptureActive(), error::kFailedPrecondition)
      << "cannot read the state of a generator while capturing a graph";
  const c10::DeviceGuard device_guard(device());
  c10::impl::ExcludeDispatchKeyGuard guard(c10::DispatchKey::Python);
  return state_->DeviceStateTensor()
      .view(at::kByte)
      .to(at::kCPU)
      .getIntrusivePtr();
}

void EagerModeDeviceGeneratorImpl::set_state(
    const c10::TensorImpl& new_state_impl) {
  RunWithApiErrorHandling("set_state",
                          &EagerModeDeviceGeneratorImpl::SetStateImpl, this,
                          new_state_impl);
}

void EagerModeDeviceGeneratorImpl::SetStateImpl(
    const c10::TensorImpl& new_state_impl) {
  ABSL_VLOG(1) << "[EagerModeDeviceGeneratorImpl::set_state]"
               << new_state_impl.dtype();
  // Unlike on CUDA, the offset is on the device, so a captured graph would
  // restore it on every replay.
  TT_CHECK_THROW(!IsGraphCaptureActive(), error::kFailedPrecondition)
      << "cannot set the state of a generator while capturing a graph";
  const c10::DeviceGuard device_guard(device());

  auto impl_ptr = c10::intrusive_ptr<c10::TensorImpl>::reclaim_copy(
      const_cast<c10::TensorImpl*>(&new_state_impl));
  at::Tensor new_state = at::Tensor(std::move(impl_ptr));

  TT_CHECK_THROW(new_state.device().type() == at::kCPU &&
                     new_state.dtype() == at::kByte &&
                     new_state.layout() == at::kStrided,
                 error::kFailedPrecondition)
      << "expected rng state to be a CPU ByteTensor (uint8, strided), got "
      << GetDeviceTypeName(new_state.device().type()) << " "
      << ToString(new_state.scalar_type()) << " ("
      << (new_state.layout() == at::kStrided ? "strided" : "non-strided")
      << ")";
  TT_CHECK_THROW(new_state.is_contiguous(), error::kFailedPrecondition)
      << "expected rng state to be contiguous, got non-contiguous tensor with "
         "strides "
      << new_state.strides();
  TT_CHECK_THROW(new_state.sizes() == c10::IntArrayRef({16}),
                 error::kFailedPrecondition)
      << "expected rng state to have shape [16], got " << new_state.sizes();
  // The state is {seed, offset}.
  uint64_t state[2] = {0, 0};
  // `new_state.dtype()` is uint8, so `storage_offset()` is in bytes.
  const size_t storage_nbytes =
      new_state.has_storage() ? new_state.storage().nbytes() : 0;
  const int64_t storage_offset = new_state.storage_offset();
  TT_CHECK_THROW(new_state.has_storage() && storage_offset >= 0 &&
                     storage_nbytes >= sizeof(state) &&
                     static_cast<size_t>(storage_offset) <=
                         storage_nbytes - sizeof(state) &&
                     new_state.storage().data() != nullptr,
                 error::kFailedPrecondition)
      << "expected rng state storage to hold at least " << sizeof(state)
      << " bytes at offset " << storage_offset << ", got " << storage_nbytes
      << " bytes";
  std::memcpy(state, new_state.const_data_ptr(), sizeof(state));
  TT_THROW_IF_ERROR(state_->WriteStateToDevice(state[0], state[1]));
}

c10::intrusive_ptr<c10::GeneratorImpl>
EagerModeDeviceGeneratorImpl::graphsafe_get_state() const {
  return c10::make_intrusive<EagerModeDeviceGeneratorImpl>(device().index(),
                                                           state_);
}

void EagerModeDeviceGeneratorImpl::graphsafe_set_state(
    const c10::intrusive_ptr<c10::GeneratorImpl>& state) {
  RunWithApiErrorHandling("graphsafe_set_state",
                          &EagerModeDeviceGeneratorImpl::GraphsafeSetStateImpl,
                          this, state);
}

void EagerModeDeviceGeneratorImpl::GraphsafeSetStateImpl(
    const c10::intrusive_ptr<c10::GeneratorImpl>& state) {
  if (const auto* eager_other =
          dynamic_cast<const EagerModeDeviceGeneratorImpl*>(state.get())) {
    TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Requires multi-TPU host.
        eager_other->device() == device(), error::kInvalidArgument)
        << "expected generator on device " << device() << ", got "
        << eager_other->device();
    state_ = eager_other->state_;
    return;
  }
  TT_CHECK_THROW(dynamic_cast<const ExportModeDeviceGeneratorImpl*>(
                     state.get()) == nullptr,
                 error::kInvalidArgument)
      << "cannot set an eager TPU generator to an export-mode generator state";
  TT_CHECK_THROW(false, error::kInvalidArgument)
      << "expected a TPU generator, got "
      << (state ? GetDeviceTypeName(state->device().type()) : "null")
      << " generator";
}

DeviceGeneratorImplBase* EagerModeDeviceGeneratorImpl::clone_impl() const {
  return RunWithApiErrorHandling(
      "clone_state", [this]() -> DeviceGeneratorImplBase* {
        // Ensure state tensor cloning occurs in the generator's device
        // context.
        c10::DeviceGuard guard(device());
        c10::impl::ExcludeDispatchKeyGuard no_python_guard(
            c10::DispatchKey::Python);
        return new EagerModeDeviceGeneratorImpl(device().index(),
                                                state_->clone());
      });
}

// ============================================================================
// ExportModeDeviceGeneratorImpl
// ============================================================================

namespace {
DeviceGeneratorImplBase& ValidateAndGetEagerBase(
    const at::Generator& default_generator) {
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Defensive check against undefined
                   // generator.
      default_generator.defined(), error::kInvalidArgument)
      << "expected defined generator in ExportModeDeviceGeneratorImpl "
         "constructor";
  auto* eager_base = default_generator.get<DeviceGeneratorImplBase>();
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Defensive check against
                   // non-DeviceGeneratorImplBase generator.
      eager_base != nullptr, error::kInvalidArgument)
      << "expected DeviceGeneratorImplBase in ExportModeDeviceGeneratorImpl "
         "constructor";
  return *eager_base;
}
}  // namespace

ExportModeDeviceGeneratorImpl::ExportModeDeviceGeneratorImpl(
    DeviceGeneratorImplBase& eager_base)
    : DeviceGeneratorImplBase(eager_base.device().index()) {
  // Ensure the eager state tensor clone is allocated on the generator's
  // device and not as an inference tensor.
  const c10::DeviceGuard guard(eager_base.device());
  const c10::InferenceMode inference_guard(false);
  export_state_ = c10::make_intrusive<ExportModeDeviceGeneratorState>(
      eager_base.DeviceStateTensor().clone());
}

ExportModeDeviceGeneratorImpl::ExportModeDeviceGeneratorImpl(
    const at::Generator& default_generator)
    : ExportModeDeviceGeneratorImpl(
          ValidateAndGetEagerBase(default_generator)) {}

ExportModeDeviceGeneratorImpl::ExportModeDeviceGeneratorImpl(
    const c10::DeviceIndex device_index, at::Tensor device_state_tensor)
    : DeviceGeneratorImplBase(device_index) {
  TT_THROW_IF_ERROR(ValidateDeviceStateTensor(device_state_tensor));
  export_state_ = c10::make_intrusive<ExportModeDeviceGeneratorState>(
      std::move(device_state_tensor));
}

ExportModeDeviceGeneratorImpl::ExportModeDeviceGeneratorImpl(
    const c10::DeviceIndex device_index,
    c10::intrusive_ptr<ExportModeDeviceGeneratorState> state)
    : DeviceGeneratorImplBase(device_index), export_state_(std::move(state)) {
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Defensive check against null state.
      export_state_ != nullptr, error::kInvalidArgument)
      << "expected non-null state in ExportModeDeviceGeneratorImpl";
}

at::Tensor ExportModeDeviceGeneratorImpl::DeviceStateTensor() const {
  return export_state_->DeviceStateTensor();
}

absl::Status ExportModeDeviceGeneratorImpl::SetDeviceStateTensor(
    at::Tensor device_state_tensor) {
  TT_RETURN_IF_ERROR(ValidateDeviceStateTensor(device_state_tensor));
  return export_state_->SetDeviceStateTensor(std::move(device_state_tensor));
}

namespace {
// Helper for unsupported eager accessors on export-mode placeholder generators.
// User code tracing directly (without Dynamo graph breaks) can invoke eager RNG
// APIs such as `get_rng_state` or `initial_seed`, so raise a clean error rather
// than aborting the process.
[[noreturn]] void ThrowExportModeGeneratorUnsupported(std::string_view name) {
  ScopedPythonContextCapturer capturer(PythonApiName{name});
  TranslateToC10ErrorAndThrow(
      TtError(TT_ERROR(error::kFailedPrecondition)
                  << "not supported on an export-mode TPU generator because "
                     "RNG state is symbolic during graph capture; move RNG "
                     "seed or state access outside the tracing context",
              TT_SOURCE_LOCATION));
}
}  // namespace

uint64_t ExportModeDeviceGeneratorImpl::get_offset() const {
  ThrowExportModeGeneratorUnsupported("get_offset");
}
uint64_t ExportModeDeviceGeneratorImpl::current_seed() const {
  ThrowExportModeGeneratorUnsupported("current_seed");
}
uint64_t ExportModeDeviceGeneratorImpl::seed() {
  ThrowExportModeGeneratorUnsupported("seed");
}
c10::intrusive_ptr<c10::TensorImpl> ExportModeDeviceGeneratorImpl::get_state()
    const {
  ThrowExportModeGeneratorUnsupported("get_state");
}
void ExportModeDeviceGeneratorImpl::set_current_seed(uint64_t seed) {
  ThrowExportModeGeneratorUnsupported("set_current_seed");
}
void ExportModeDeviceGeneratorImpl::set_offset(uint64_t offset) {
  ThrowExportModeGeneratorUnsupported("set_offset");
}
void ExportModeDeviceGeneratorImpl::set_state(
    const c10::TensorImpl& new_state) {
  ThrowExportModeGeneratorUnsupported("set_state");
}

c10::intrusive_ptr<c10::GeneratorImpl>
ExportModeDeviceGeneratorImpl::graphsafe_get_state() const {
  return c10::make_intrusive<ExportModeDeviceGeneratorImpl>(device().index(),
                                                            export_state_);
}

void ExportModeDeviceGeneratorImpl::graphsafe_set_state(
    const c10::intrusive_ptr<c10::GeneratorImpl>& state) {
  RunWithApiErrorHandling("graphsafe_set_state",
                          &ExportModeDeviceGeneratorImpl::GraphsafeSetStateImpl,
                          this, state);
}

void ExportModeDeviceGeneratorImpl::GraphsafeSetStateImpl(
    const c10::intrusive_ptr<c10::GeneratorImpl>& state) {
  if (const auto* exp_other =
          dynamic_cast<const ExportModeDeviceGeneratorImpl*>(state.get())) {
    export_state_ = exp_other->export_state_;
    return;
  }
  if (const auto* base_other =
          dynamic_cast<const DeviceGeneratorImplBase*>(state.get())) {
    at::Tensor state_tensor = base_other->DeviceStateTensor();
    TT_THROW_IF_ERROR(SetDeviceStateTensor(std::move(state_tensor)));
    return;
  }
  TT_CHECK_THROW(  // ERROR_COV_INFEASIBLE=Defensive check against
                   // non-DeviceGeneratorImplBase generator state.
      false, error::kInvalidArgument)
      << "expected a TPU generator, got "
      << (state ? GetDeviceTypeName(state->device().type()) : "null")
      << " generator";
}

DeviceGeneratorImplBase* ExportModeDeviceGeneratorImpl::clone_impl() const {
  // Ensure state tensor cloning occurs in the generator's device context and
  // never creates an inference tensor.
  const c10::DeviceGuard guard(device());
  const c10::InferenceMode inference_guard(false);
  c10::impl::ExcludeDispatchKeyGuard no_python_guard(c10::DispatchKey::Python);
  return new ExportModeDeviceGeneratorImpl(device().index(),
                                           export_state_->clone());
}

absl::StatusOr<at::Generator> MakeDeviceGenerator(c10::DeviceIndex idx) {
  TT_ASSIGN_OR_RETURN(DeviceGenerators* const instances,
                      DeviceGenerators::GetDefaultInstance());
  return instances->CreateGenerator(idx);
}

namespace {

// Initializes the TPU so that its generators can be seeded.
//
// Returns the initialization error so that callers skip seeding instead of
// raising, as a process can call `torch.manual_seed()` without ever using the
// TPU, e.g. an HTTP client running next to a server that owns the TPU devices,
// where initialization fails because the devices are busy. The initialization
// error is raised once the process actually uses the TPU.
//
// TODO: b/572861883 - Defer seeding until the TPU is initialized, instead of
// initializing the TPU here.
absl::Status InitializeTpuForSeeding() {
  const absl::Status status = PjrtBackend::GetInstance().EnsureInitialized();
  if (PjrtBackend::GetInstance().IsInBadFork()) {
    // Using the TPU in a forked child after the parent initialized it is a
    // usage error, so don't skip seeding:
    // `DeviceGenerators::GetDefaultInstance()` raises the fork error.
    return absl::OkStatus();
  }
  TT_RETURN_IF_ERROR(status).SetPrepend()
      << "skipping seeding the TPU generators because TPU initialization "
         "failed. The error will be raised when the TPU is used: ";
  return absl::OkStatus();
}

}  // namespace

absl::Status InitializeAllDefaultDeviceGenerators() {
  TT_ASSIGN_OR_RETURN(DeviceGenerators* const instances,
                      DeviceGenerators::GetDefaultInstance());
  const int num_devices = instances->num_devices();
  for (int i = 0; i < num_devices; ++i) {
    TT_RETURN_IF_ERROR(instances->GetEagerDefaultGenerator(i).status());
  }
  return absl::OkStatus();
}

absl::Status SetManualSeed(uint64_t seed, c10::DeviceIndex idx) {
  if (const absl::Status status = InitializeTpuForSeeding(); !status.ok()) {
    ABSL_LOG_FIRST_N(WARNING, 1) << status;
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(DeviceGenerators* const instances,
                      DeviceGenerators::GetDefaultInstance());
  TT_ASSIGN_OR_RETURN(at::Generator* const gen,
                      instances->GetEagerDefaultGenerator(idx));
  auto* const gen_impl = gen->get<EagerModeDeviceGeneratorImpl>();
  const ScopedGeneratorLock lock(*gen_impl);
  return gen_impl->SetCurrentSeedStatus(seed);
}

absl::Status SetManualSeedAll(uint64_t seed) {
  if (const absl::Status status = InitializeTpuForSeeding(); !status.ok()) {
    ABSL_LOG_FIRST_N(WARNING, 1) << status;
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(DeviceGenerators* const instances,
                      DeviceGenerators::GetDefaultInstance());
  const int num_devices = instances->num_devices();
  for (int i = 0; i < num_devices; ++i) {
    TT_RETURN_IF_ERROR(SetManualSeed(seed, i));
  }
  return absl::OkStatus();
}

void PySetInitDefaultGeneratorFailureForTesting(std::string failure_message) {
  GetInjectedInitDefaultGeneratorFailure() = std::move(failure_message);
}

void PyResetDefaultDeviceGeneratorsForTesting() {
  TT_ASSIGN_OR_THROW(DeviceGenerators* const instances,
                     DeviceGenerators::GetDefaultInstance());
  instances->ResetGenerators();
}

absl::Status SetExportModeDefaultDeviceGenerator(
    c10::optional<at::Generator> gen, c10::DeviceIndex idx) {
  TT_ASSIGN_OR_RETURN(idx, ResolveExportModeDeviceIndex(idx));
  return SetExportModeDefaultGeneratorImpl(idx, std::move(gen));
}

void ClearExportModeDefaultDeviceGenerators() {
  DeviceGenerators::ClearExportModeDefaultGenerators();
}

ExportModeGeneratorScope::ExportModeGeneratorScope()
    : previous_(std::exchange(GetExportModeDefaultGenerators(), {})) {}

ExportModeGeneratorScope::~ExportModeGeneratorScope() {
  GetExportModeDefaultGenerators() = std::move(previous_);
}

c10::optional<at::Generator> SwapIsolatedExportModeGenerator(
    c10::optional<at::Generator> gen) {
  if (gen.has_value()) {
    at::check_generator<ExportModeDeviceGeneratorImpl>(*gen);
  }
  return std::exchange(GetIsolatedExportModeGenerator(), std::move(gen));
}

bool HasIsolatedExportModeGenerator() {
  return GetIsolatedExportModeGenerator().has_value();
}

absl::StatusOr<at::Generator* absl_nonnull> GetDefaultDeviceGenerator(
    c10::DeviceIndex idx) {
  if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
    TT_ASSIGN_OR_RETURN(idx, ResolveExportModeDeviceIndex(idx));
    auto& overrides = GetExportModeDefaultGenerators();
    const auto it = overrides.find(idx);
    TT_RET_CHECK(it != overrides.end(), error::kFailedPrecondition)
        << "expected export mode default generator to be set for device "
        << static_cast<int32_t>(idx) << ", got none";
    return &it->second;
  }
  TT_ASSIGN_OR_RETURN(DeviceGenerators* const instances,
                      DeviceGenerators::GetDefaultInstance());
  return instances->GetEagerDefaultGenerator(idx);
}

absl::StatusOr<DeviceGeneratorImplBase*> GetDeviceGeneratorImpl(
    const c10::optional<at::Generator>& generator) {
  if (generator.has_value() && generator->defined()) {
    DeviceGeneratorImplBase* const gen =
        at::check_generator<DeviceGeneratorImplBase>(*generator);
    const c10::optional<at::Generator>& isolated_gen =
        GetIsolatedExportModeGenerator();
    const bool allowed_in_compile =
        gen->is_export_mode() &&
        (!isolated_gen.has_value() ||
         gen == isolated_gen->unsafeGetGeneratorImpl());
    TT_RET_CHECK(GetEagerMode() != EagerMode::kInternalCompileFxGraph ||
                     allowed_in_compile,
                 error::kPythonNotImplementedError)
        << "explicit TPU generator is not supported during graph tracing (e.g. "
           "inside torch.while_loop or torch.compile)";
    return gen;
  }
  TT_ASSIGN_OR_RETURN(at::Generator* const default_gen,
                      GetDefaultDeviceGenerator());
  return at::check_generator<DeviceGeneratorImplBase>(*default_gen);
}

absl::StatusOr<at::Generator> MakeExportModePlaceholderGenerator(
    c10::DeviceIndex device_index) {
  TT_ASSIGN_OR_RETURN(const c10::DeviceIndex normalized_index,
                      ResolveExportModeDeviceIndex(device_index));
  c10::DeviceGuard guard(
      c10::Device(c10::DeviceType::PrivateUse1, normalized_index));
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef placeholder,
      DeviceBufferList::CreatePlaceholder(Dimensions({2}),
                                          mlir::ElementType::UI64,
                                          /*is_pinned_host=*/false),
      _.SetPrepend() << "failed to create export generator placeholder: ");
  at::Tensor placeholder_tensor =
      MakeTensor(std::move(placeholder), normalized_index);
  return at::make_generator<ExportModeDeviceGeneratorImpl>(
      normalized_index, std::move(placeholder_tensor));
}

absl::Status SetDeviceGeneratorStateTensor(const at::Generator& gen,
                                           at::Tensor rng_state) {
  auto* device_gen = at::check_generator<DeviceGeneratorImplBase>(gen);
  return device_gen->SetDeviceStateTensor(std::move(rng_state));
}

}  // namespace torch_tpu
