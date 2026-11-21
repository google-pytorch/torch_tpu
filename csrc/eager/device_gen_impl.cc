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

#include <atomic>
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
#include "absl/container/flat_hash_map.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "c10/core/Device.h"
#include "c10/core/DeviceGuard.h"
#include "c10/core/DeviceType.h"
#include "c10/core/DispatchKey.h"
#include "c10/core/DispatchKeySet.h"
#include "c10/core/GeneratorImpl.h"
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
  // rather than the calling thread's currently active device.
  c10::DeviceGuard guard(device);
  TT_RET_CHECK(GetEagerMode() != EagerMode::kInternalCompileFxGraph,
               error::kFailedPrecondition)
      << "cannot initialize or seed a TPU generator inside "
         "`set_eager_mode(EagerMode._INTERNAL_COMPILE_FX_GRAPH)`; move "
         "generator creation or seeding outside this context";
  MaybeEndOrphanedGraphCaptures();
  const uint64_t host_data[2] = {seed, offset};
  std::vector<uint8_t> host_data_bytes(
      reinterpret_cast<const uint8_t*>(host_data),
      reinterpret_cast<const uint8_t*>(host_data) + sizeof(host_data));
  auto transfer = HostToDeviceTransfer::FromBytesVector(
      std::move(host_data_bytes), mlir::ElementType::UI64, /*dimensions=*/{2});
  TT_ASSIGN_OR_RETURN(auto rng_state_buffer,
                      ScheduleHostToDeviceTransfer(std::move(transfer)));
  return MakeTensor(std::move(rng_state_buffer), device.index());
}

// A modifiable string that can be used to force the next InitDefaultGenerator()
// call to fail. This is non-sticky: only the next call is affected. Used for
// testing.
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

struct CapturedGeneratorEntry {
  c10::intrusive_ptr<DeviceGeneratorState> state;
  uint64_t accumulated_steps = 0;
};

struct ThreadCaptureGeneratorTable {
  uint64_t epoch = 0;
  std::vector<CapturedGeneratorEntry> entries;
};

ThreadCaptureGeneratorTable& GetThreadCaptureGeneratorTable() {
  thread_local  // CPP_THREAD_LOCAL_OK=per-thread graph capture RNG state
      ThreadCaptureGeneratorTable table;
  return table;
}

std::optional<uint64_t> ActiveEagerGraphCaptureEpoch() {
  if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
    return std::nullopt;
  }
  return GetCurrentThreadGraphCaptureEpoch();
}

absl::StatusOr<DeviceBufferRef> DispatchRngStepOffset(
    const at::Tensor& rng_input_state, const uint64_t step_offset) {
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
  auto state_op_builder =
      [step_offset](mlir::MlirOp state) -> absl::StatusOr<mlir::MlirOp> {
    auto& builder = state.getBuilder();
    const mlir::RankedTensorType tensor_ui64_type = mlir::makeTensorType(
        builder.getContext(), {2}, mlir::ElementType::UI64);
    const mlir::DenseElementsAttr value_attr = mlir::DenseElementsAttr::get(
        tensor_ui64_type, llvm::ArrayRef<uint64_t>({0, step_offset}));
    mlir::MlirOp increment_tensor =
        mlir::stablehlo::Constant(builder, value_attr);
    return {{mlir::stablehlo::Add(state, increment_tensor)}};
  };
  const bool is_step_offset = true;
  TT_ASSIGN_OR_RETURN(auto state_param_keys,
                      TT_MAKE_OP_PARAM_CACHE_KEYS(step_offset, is_step_offset));
  const OpSplitMode split_mode =
      GetBooleanEnvOnce<kTorchTpuInternalSplitRngStateUpdate>().value_or(false)
          ? OpSplitMode::kSplitBoth
          : OpSplitMode::kNone;
  return DispatchOp<1>(std::move(state_op_builder), {rng_input_state},
                       {.op_name = override_op_name,
                        .out_dtype = mlir::ElementType::UI64,
                        .out_dims = {2},
                        .op_param_cache_keys = std::move(state_param_keys),
                        .split_mode = split_mode});
}

}  // namespace

absl::Status InitDefaultGenerator(DeviceGeneratorImpl* gen_impl,
                                  uint64_t seed) {
  auto& failure_msg = GetInjectedInitDefaultGeneratorFailure();
  if (!failure_msg.empty()) {
    std::string err = std::move(failure_msg);
    failure_msg.clear();
    return TT_ERROR(error::kInternal) << err;
  }
  return gen_impl->GetState()->WriteStateToDevice(seed, 0);
}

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

  // Returns the default generator for the given device index. If idx is -1,
  // returns the default generator for the current device.
  absl::StatusOr<at::Generator* absl_nonnull> GetDefaultGenerator(
      c10::DeviceIndex idx = -1);

  // Returns the eager default generator for the given device index. If idx is
  // -1, returns the eager default generator for the current device.
  absl::StatusOr<at::Generator* absl_nonnull> GetEagerDefaultGenerator(
      c10::DeviceIndex idx = -1);

  // Creates a new generator for the given device index. If idx is -1, creates a
  // new generator for the current device.
  absl::StatusOr<at::Generator> CreateGenerator(
      c10::DeviceIndex idx = -1) const;

  [[nodiscard]] int num_devices() const { return num_devices_; }

  absl::Status SetExportModeDefaultGenerator(c10::DeviceIndex idx,
                                             c10::optional<at::Generator> gen);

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
    generator_initialized_.clear();
    generator_initialized_.resize(num_devices_);
  }

  std::vector<absl::StatusOr<at::Generator>> generators_;
  std::deque<c10::once_flag> generator_init_flags_;
  std::deque<std::atomic<bool>> generator_initialized_;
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

}  // namespace

absl::Status DeviceGeneratorState::MaybeMaterializeDeviceStateTensor(
    bool force_materialization) {
  const auto eager_mode = GetEagerMode();
  if (eager_mode == EagerMode::kInternalCompileFxGraph) {
    // In FX graph compilation mode, fully bypass materialization, including
    // updating the state counter, and ignore force_materialization as no
    // materialization is possible.
    return absl::OkStatus();
  }
  if (IsCurrentThreadCapturingGraph()) {
    // Likewise, nothing can be materialized while the current thread captures
    // a graph: only the replays of the graph compute the state.
    return absl::OkStatus();
  }

  // Materialize if:
  // - force_materialization is true, or
  // - the materialization threshold is reached and we're not in
  //   kInternalDeferAll mode.
  // TODO(b/551978063): this should also materialize in kDeferNever or
  // kDeferNeverAndLaunchBlocking modes, but this breaks excess precision
  // functionality currently.
  const std::optional<at::Tensor> state_tensor =
      [this, force_materialization, eager_mode]() -> std::optional<at::Tensor> {
    absl::MutexLock lock(mu_);
    const bool should_materialize =
        force_materialization ||
        (++materialize_state_counter_ >= kMaterializationThreshold &&
         eager_mode != EagerMode::kInternalDeferAll);

    if (!should_materialize) {
      return std::nullopt;
    }

    // Do a materialization, and block on it if we're in launch blocking mode.
    materialize_state_counter_ = 0;
    return device_state_tensor_;
  }();
  if (!state_tensor.has_value()) {
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buf, GetBuffer(*state_tensor));
  TT_RETURN_IF_ERROR(Materialize(buf, MaterializationReason::kExplicitSync));
  if (eager_mode == EagerMode::kDeferNeverAndLaunchBlocking) {
    TT_RETURN_IF_ERROR(buf.Synchronize());
  }
  return absl::OkStatus();
}

absl::Status DeviceGeneratorState::SetDeviceStateTensor(
    at::Tensor device_state_tensor) {
  return SetDeviceStateTensor(std::move(device_state_tensor), seed());
}

absl::Status DeviceGeneratorState::SetDeviceStateTensor(
    at::Tensor device_state_tensor, const std::optional<uint64_t> seed) {
  const at::Tensor existing_tensor = DeviceStateTensor();
  if (existing_tensor.defined()) {
    TT_ASSIGN_OR_RETURN(DeviceBufferRef buf, GetBuffer(device_state_tensor));
    TT_RETURN_IF_ERROR(AssignBufferToAtTensor(std::move(buf), existing_tensor));
    absl::MutexLock lock(mu_);
    seed_ = seed;
  } else {
    absl::MutexLock lock(mu_);
    device_state_tensor_ = std::move(device_state_tensor);
    seed_ = seed;
  }
  if (const std::optional<uint64_t> epoch = ActiveEagerGraphCaptureEpoch();
      ABSL_PREDICT_FALSE(epoch.has_value())) {
    ThreadCaptureGeneratorTable& table = GetThreadCaptureGeneratorTable();
    if (table.epoch == *epoch) {
      for (CapturedGeneratorEntry& entry : table.entries) {
        if (entry.state.get() == this) {
          entry.accumulated_steps = 0;
          break;
        }
      }
    }
  }
  TT_RETURN_IF_ERROR(MaybeMaterializeDeviceStateTensor());
  return absl::OkStatus();
}

absl::Status DeviceGeneratorState::WriteStateToDevice(uint64_t seed,
                                                      uint64_t offset) {
  const c10::Device device = DeviceStateTensor().device();
  TT_ASSIGN_OR_RETURN(at::Tensor new_rng_state,
                      CreateDeviceRngStateTensor(device, seed, offset));
  return SetDeviceStateTensor(std::move(new_rng_state), seed);
}

c10::intrusive_ptr<DeviceGeneratorState> DeviceGeneratorState::clone() const {
  auto new_state = [this] {
    absl::MutexLock lock(mu_);
    return c10::make_intrusive<DeviceGeneratorState>(
        device_state_tensor_.clone(), seed_);
  }();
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

absl::Status DeviceGenerators::SetExportModeDefaultGenerator(
    c10::DeviceIndex idx, c10::optional<at::Generator> gen) {
  if (gen.has_value()) {
    at::check_generator<ExportModeDeviceGeneratorImpl>(*gen);
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Defensive check against device
                   // mismatch.
        gen->device().index() == idx, error::kInvalidArgument)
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

absl::StatusOr<at::Generator* absl_nonnull>
DeviceGenerators::GetEagerDefaultGenerator(at::DeviceIndex idx) {
  ABSL_VLOG(1) << "[DeviceGenerators::GetEagerDefaultGenerator] idx: "
               << static_cast<int>(idx);
  TT_ASSIGN_OR_RETURN(idx, NormalizeDeviceIndex(idx));
  MaybeEndOrphanedGraphCaptures();
  TT_RET_CHECK(!IsCurrentThreadCapturingGraph() ||
                   generator_initialized_[idx].load(std::memory_order_acquire),
               error::kFailedPrecondition)
      << "cannot initialize the default generator while capturing a graph";

  auto& generator = generators_[idx];
  c10::call_once(generator_init_flags_[idx],
                 [&] {  // REF_CAPTURE_OK=called synchronously
                   absl::StatusOr<at::Generator> gen =
                       EagerModeDeviceGeneratorImpl::Create(idx);
                   if (!gen.ok()) {
                     generator = gen.status();
                     return;
                   }
                   auto* gen_impl = gen->get<EagerModeDeviceGeneratorImpl>();
                   auto random = c10::detail::getNonDeterministicRandom(false);
                   auto status = InitDefaultGenerator(gen_impl, random);
                   if (!status.ok()) {
                     generator = status;
                   } else {
                     generator = std::move(*gen);
                     generator_initialized_[idx].store(
                         true, std::memory_order_release);
                   }
                 });

  // IMPORTANT: if the generator failed to initialize before, we must fail now
  // instead of returning an uninitialized generator.
  if (!generator.ok()) {
    return generator.status();
  }
  return &*generator;
}

absl::StatusOr<at::Generator* absl_nonnull>
DeviceGenerators::GetDefaultGenerator(at::DeviceIndex idx) {
  ABSL_VLOG(1) << "[DeviceGenerators::GetDefaultGenerator] idx: "
               << static_cast<int>(idx);
  TT_ASSIGN_OR_RETURN(idx, NormalizeDeviceIndex(idx));

  if (GetEagerMode() == EagerMode::kInternalCompileFxGraph) {
    const auto it = GetExportModeDefaultGenerators().find(idx);
    TT_RET_CHECK(it != GetExportModeDefaultGenerators().end(),
                 error::kFailedPrecondition)
        << "expected export mode default generator to be set for device "
        << static_cast<int32_t>(idx) << ", got none";
    return &it->second;
  }

  return GetEagerDefaultGenerator(idx);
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
    int64_t num_elements, int64_t bit_width) {
  ABSL_CHECK_GE(num_elements, 0)  // CRASH_OK
      << "num_elements must be non-negative.";
  ABSL_CHECK_GE(bit_width, 0) << "bit_width must be non-negative.";  // CRASH_OK

  auto rng_input_state = DeviceStateTensor();
  if (num_elements == 0 || bit_width == 0) {
    return absl::OkStatus();
  }

  // Snapshot the original buffer so that we can return it after updating the
  // state.
  TT_ASSIGN_OR_RETURN(DeviceBufferRef original_buf, GetBuffer(rng_input_state));

  // Dispatch the state update.
  TT_ASSIGN_OR_RETURN(auto state_param_keys,
                      TT_MAKE_OP_PARAM_CACHE_KEYS(num_elements, bit_width));
  auto state_op_builder = [num_elements,
                           bit_width](mlir::MlirOp rng_input_state) {
    return BuildRngStateUpdateShlo(rng_input_state, num_elements, bit_width);
  };
  const OpSplitMode split_mode =
      GetBooleanEnvOnce<kTorchTpuInternalSplitRngStateUpdate>().value_or(false)
          ? OpSplitMode::kSplitBoth
          : OpSplitMode::kNone;

  TT_ASSIGN_OR_RETURN(
      auto rng_output_state_buf,
      (DispatchOp<1>(std::move(state_op_builder), {rng_input_state},
                     // Override the op name as this is a subroutine rather than
                     // a top-level op.
                     {.op_name = OpName::kRngStateUpdate,
                      .out_dtype = mlir::ElementType::UI64,
                      .out_dims = {2},
                      .op_param_cache_keys = std::move(state_param_keys),
                      .split_mode = split_mode})));

  // Give back the updated state to the generator.
  auto rng_output_state =
      MakeTensor(std::move(rng_output_state_buf), this->device().index());
  TT_RETURN_IF_ERROR(ValidateDeviceStateTensor(rng_output_state));
  TT_RETURN_IF_ERROR(SetDeviceStateTensor(std::move(rng_output_state)));

  return absl::OkStatus();
}

// ============================================================================
// EagerModeDeviceGeneratorImpl (non-export mode)
// ============================================================================

namespace {

// Reads element `index` (0 = seed, 1 = offset) of a {seed, offset} uint64
// device RNG state tensor without signed int64 overflow.
uint64_t ReadDeviceStateElement(const at::Tensor& state_tensor,
                                const int64_t index) {
  c10::impl::ExcludeDispatchKeyGuard guard(c10::DispatchKey::Python);
  at::Tensor cpu_state = state_tensor.view(at::kByte).to(at::kCPU).contiguous();
  uint64_t value = 0;
  std::memcpy(&value,
              static_cast<const uint8_t*>(cpu_state.const_data_ptr()) +
                  index * sizeof(value),
              sizeof(value));
  return value;
}

}  // namespace

absl::StatusOr<at::Generator> EagerModeDeviceGeneratorImpl::Create(
    const c10::DeviceIndex device_index) {
  TT_RET_CHECK(!IsCurrentThreadCapturingGraph(), error::kFailedPrecondition)
      << "cannot construct a new generator while capturing a graph";
  const c10::Device dev(c10::DeviceType::PrivateUse1, device_index);
  const c10::DeviceGuard device_guard(dev);
  TT_ASSIGN_OR_RETURN(at::Tensor tensor, CreateDeviceRngStateTensor(dev, 0, 0));
  auto state =
      c10::make_intrusive<DeviceGeneratorState>(std::move(tensor), /*seed=*/0);
  return at::make_generator<EagerModeDeviceGeneratorImpl>(device_index,
                                                          std::move(state));
}

EagerModeDeviceGeneratorImpl::EagerModeDeviceGeneratorImpl(
    const c10::DeviceIndex device_index,
    c10::intrusive_ptr<DeviceGeneratorState> state)
    : DeviceGeneratorImplBase(device_index), state_(std::move(state)) {}
at::Tensor EagerModeDeviceGeneratorImpl::DeviceStateTensor() const {
  const c10::intrusive_ptr<DeviceGeneratorState> state = GetState();
  const at::Tensor base_tensor = state->DeviceStateTensor();
  const std::optional<uint64_t> epoch = ActiveEagerGraphCaptureEpoch();
  if (ABSL_PREDICT_TRUE(!epoch.has_value())) {
    return base_tensor;
  }
  ThreadCaptureGeneratorTable& table = GetThreadCaptureGeneratorTable();
  if (table.epoch != *epoch) {
    table.epoch = *epoch;
    table.entries.clear();
    return base_tensor;
  }
  for (const CapturedGeneratorEntry& entry : table.entries) {
    if (entry.state.get() == state.get()) {
      if (entry.accumulated_steps == 0) {
        return base_tensor;
      }
      const c10::DeviceGuard guard(this->device());
      TT_ASSIGN_OR_THROW(
          DeviceBufferRef shifted_buf,
          DispatchRngStepOffset(base_tensor, entry.accumulated_steps));
      return MakeTensor(std::move(shifted_buf), this->device().index());
    }
  }
  return base_tensor;
}

absl::Status EagerModeDeviceGeneratorImpl::AdvanceDeviceStateTensor(
    const int64_t num_elements, const int64_t bit_width) {
  const std::optional<uint64_t> epoch = ActiveEagerGraphCaptureEpoch();
  if (ABSL_PREDICT_TRUE(!epoch.has_value())) {
    return DeviceGeneratorImplBase::AdvanceDeviceStateTensor(num_elements,
                                                             bit_width);
  }
  ABSL_CHECK_GE(num_elements, 0)  // CRASH_OK
      << "num_elements must be non-negative.";
  ABSL_CHECK_GE(bit_width, 0) << "bit_width must be non-negative.";  // CRASH_OK
  if (num_elements == 0 || bit_width == 0) {
    return absl::OkStatus();
  }
  const c10::intrusive_ptr<DeviceGeneratorState> state = GetState();
  const at::Tensor base_tensor = state->DeviceStateTensor();
  // Ensure the preexisting state storage has its capture placeholder installed
  // even when a shifted state tensor was passed to DispatchOp.
  TT_RETURN_IF_ERROR(GetBuffer(base_tensor).status());
  TT_ASSIGN_OR_RETURN(const uint64_t num_bits_u64,
                      SafeMultiply(static_cast<uint64_t>(num_elements),
                                   static_cast<uint64_t>(bit_width)));
  const uint64_t step_delta = (num_bits_u64 + 127u) / 128u;
  ThreadCaptureGeneratorTable& table = GetThreadCaptureGeneratorTable();
  if (table.epoch != *epoch) {
    table.epoch = *epoch;
    table.entries.clear();
  }
  for (CapturedGeneratorEntry& entry : table.entries) {
    if (entry.state.get() == state.get()) {
      entry.accumulated_steps += step_delta;
      return absl::OkStatus();
    }
  }
  table.entries.push_back(CapturedGeneratorEntry{
      .state = state,
      .accumulated_steps = step_delta,
  });
  return absl::OkStatus();
}

absl::Status FinalizeCurrentThreadGraphCaptureGenerators() {
  const std::optional<uint64_t> epoch = GetCurrentThreadGraphCaptureEpoch();
  ThreadCaptureGeneratorTable& table = GetThreadCaptureGeneratorTable();
  if (!epoch.has_value() || table.epoch != *epoch) {
    table.epoch = 0;
    table.entries.clear();
    return absl::OkStatus();
  }
  std::vector<CapturedGeneratorEntry> entries = std::move(table.entries);
  table.epoch = 0;
  table.entries.clear();
  for (CapturedGeneratorEntry& entry : entries) {
    if (entry.accumulated_steps == 0) {
      continue;
    }
    const at::Tensor base_tensor = entry.state->DeviceStateTensor();
    const c10::DeviceGuard guard(base_tensor.device());
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRef final_buf,
        DispatchRngStepOffset(base_tensor, entry.accumulated_steps));
    at::Tensor final_tensor =
        MakeTensor(std::move(final_buf), base_tensor.device().index());
    TT_RETURN_IF_ERROR(
        entry.state->SetDeviceStateTensor(std::move(final_tensor)));
  }
  return absl::OkStatus();
}

void DiscardCurrentThreadGraphCaptureGenerators() {
  ThreadCaptureGeneratorTable& table = GetThreadCaptureGeneratorTable();
  table.epoch = 0;
  table.entries.clear();
}

absl::Status EagerModeDeviceGeneratorImpl::SetDeviceStateTensor(at::Tensor t) {
  TT_RETURN_IF_ERROR(ValidateDeviceStateTensor(t));
  return GetState()->SetDeviceStateTensor(std::move(t));
}

absl::Status EagerModeDeviceGeneratorImpl::SetCurrentSeedStatus(
    const uint64_t seed) {
  const c10::DeviceGuard device_guard(device());
  c10::intrusive_ptr<DeviceGeneratorState> state = GetState();
  if (IsCurrentThreadCapturingGraph()) {
    // Like on CUDA, setting the current seed is a no-op during capture, which
    // keeps the offset. Writing the state would make every replay restart from
    // the same state.
    TT_RET_CHECK(state->seed() == seed, error::kFailedPrecondition)
        << "cannot set the seed of a generator while capturing a graph, except "
           "to its current seed";
    return absl::OkStatus();
  }
  return state->WriteStateToDevice(seed, 0);
}

void EagerModeDeviceGeneratorImpl::set_current_seed(uint64_t seed) {
  // set_current_seed() is invoked by PyTorch and behaves like an op.
  TT_KERNEL(OpName::kRngSetSeed, _,
            (IgnoreInCacheKey(seed, "delegates to WriteStateToDevice")),
            { TT_THROW_IF_ERROR(SetCurrentSeedStatus(seed)); });
}

void EagerModeDeviceGeneratorImpl::set_offset(uint64_t offset) {
  // set_offset() is invoked by PyTorch and behaves like an op.
  TT_KERNEL(OpName::kRngSetOffset, _,
            (IgnoreInCacheKey(offset, "delegates to UpdateRngOffset()")), {
              TT_CHECK_THROW(!IsCurrentThreadCapturingGraph(),
                             error::kFailedPrecondition)
                  << "cannot set the offset of a generator while capturing a "
                     "graph";
              const c10::DeviceGuard device_guard(device());
              TT_ASSIGN_OR_THROW(DeviceBufferRef rng_state_buffer,
                                 UpdateDeviceRngOffset(
                                     GetState()->DeviceStateTensor(), offset));
              at::Tensor new_rng_state = MakeTensor(std::move(rng_state_buffer),
                                                    this->device().index());
              TT_THROW_IF_ERROR(ValidateDeviceStateTensor(new_rng_state));
              TT_THROW_IF_ERROR(SetDeviceStateTensor(std::move(new_rng_state)));
            });
}

uint64_t EagerModeDeviceGeneratorImpl::get_offset() const {
  TT_CHECK_THROW(!IsCurrentThreadCapturingGraph(), error::kFailedPrecondition)
      << "cannot read the offset of a generator while capturing a graph";
  const c10::DeviceGuard device_guard(device());
  return ReadDeviceStateElement(GetState()->DeviceStateTensor(), /*index=*/1);
}

uint64_t EagerModeDeviceGeneratorImpl::current_seed() const {
  const c10::intrusive_ptr<DeviceGeneratorState> state = GetState();
  if (IsCurrentThreadCapturingGraph()) {
    // The device state tensor cannot be read during capture.
    const std::optional<uint64_t> seed = state->seed();
    TT_CHECK_THROW(seed.has_value(), error::kFailedPrecondition)
        << "cannot read the seed of this generator while capturing a graph "
           "because only the device has it";
    return *seed;
  }
  const c10::DeviceGuard device_guard(device());
  return ReadDeviceStateElement(state->DeviceStateTensor(), /*index=*/0);
}

uint64_t EagerModeDeviceGeneratorImpl::seed() {
  // seed() is invoked by PyTorch and behaves like an op.
  TT_KERNEL(OpName::kRngSeed, _, (), {
    TT_CHECK_THROW(!IsCurrentThreadCapturingGraph(), error::kFailedPrecondition)
        << "cannot seed a generator randomly while capturing a graph";
    const c10::DeviceGuard device_guard(device());
    auto random = c10::detail::getNonDeterministicRandom(false);
    TT_THROW_IF_ERROR(GetState()->WriteStateToDevice(random, 0));
    return random;
  });
}

c10::intrusive_ptr<c10::TensorImpl> EagerModeDeviceGeneratorImpl::get_state()
    const {
  ABSL_VLOG(1) << "[get_state]";
  // Unlike on CUDA, the offset is only on the device, which cannot be read
  // during capture.
  TT_CHECK_THROW(!IsCurrentThreadCapturingGraph(), error::kFailedPrecondition)
      << "cannot read the state of a generator while capturing a graph";
  const c10::DeviceGuard device_guard(device());
  c10::impl::ExcludeDispatchKeyGuard guard(c10::DispatchKey::Python);
  return GetState()
      ->DeviceStateTensor()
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
  TT_CHECK_THROW(!IsCurrentThreadCapturingGraph(), error::kFailedPrecondition)
      << "cannot set the state of a generator while capturing a graph";
  const c10::DeviceGuard device_guard(device());
  c10::impl::ExcludeDispatchKeyGuard guard(c10::DispatchKey::Python);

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
  uint64_t seed = 0;
  std::memcpy(&seed, new_state.const_data_ptr(), sizeof(seed));
  at::Tensor state_tensor = new_state.view(at::kUInt64).to(device());
  TT_THROW_IF_ERROR(ValidateDeviceStateTensor(state_tensor));
  TT_THROW_IF_ERROR(
      GetState()->SetDeviceStateTensor(std::move(state_tensor), seed));
}

c10::intrusive_ptr<c10::GeneratorImpl>
EagerModeDeviceGeneratorImpl::graphsafe_get_state() const {
  return c10::make_intrusive<EagerModeDeviceGeneratorImpl>(device().index(),
                                                           GetState());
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
    c10::intrusive_ptr<DeviceGeneratorState> other_state =
        eager_other->GetState();
    absl::MutexLock lock(state_mu_);
    state_ = std::move(other_state);
    return;
  }
  if (const auto* base_other =
          dynamic_cast<const DeviceGeneratorImplBase*>(state.get())) {
    at::Tensor state_tensor = base_other->DeviceStateTensor();
    TT_THROW_IF_ERROR(ValidateDeviceStateTensor(state_tensor));
    // Only the device has the seed of the other generator.
    TT_THROW_IF_ERROR(GetState()->SetDeviceStateTensor(std::move(state_tensor),
                                                       std::nullopt));
    return;
  }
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
                                                GetState()->clone());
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
  // device.
  c10::DeviceGuard guard(eager_base.device());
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
// Helper for unsupported eager accessors. In Python, user-level calls to these
// generator methods (e.g., manual_seed, seed, get_state, set_state) trigger a
// Dynamo graph break, falling back to eager execution on the eager generator.
// Consequently, these methods should never be reached on an export placeholder
// generator during graph capture; this crash serves as a defensive fail-safe.
[[noreturn]] void CrashExportModeGeneratorUnsupported(std::string_view name) {
  ABSL_CHECK(false)  // CRASH_OK
      << "method " << name
      << " is not supported in ExportModeDeviceGeneratorImpl";
}
}  // namespace

uint64_t ExportModeDeviceGeneratorImpl::get_offset() const {
  CrashExportModeGeneratorUnsupported("get_offset");
}
uint64_t ExportModeDeviceGeneratorImpl::current_seed() const {
  CrashExportModeGeneratorUnsupported("current_seed");
}
uint64_t ExportModeDeviceGeneratorImpl::seed() {
  CrashExportModeGeneratorUnsupported("seed");
}
c10::intrusive_ptr<c10::TensorImpl> ExportModeDeviceGeneratorImpl::get_state()
    const {
  CrashExportModeGeneratorUnsupported("get_state");
}
void ExportModeDeviceGeneratorImpl::set_current_seed(uint64_t seed) {
  CrashExportModeGeneratorUnsupported("set_current_seed");
}
void ExportModeDeviceGeneratorImpl::set_offset(uint64_t offset) {
  CrashExportModeGeneratorUnsupported("set_offset");
}
void ExportModeDeviceGeneratorImpl::set_state(
    const c10::TensorImpl& new_state) {
  CrashExportModeGeneratorUnsupported("set_state");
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
  // Ensure state tensor cloning occurs in the generator's device context.
  c10::DeviceGuard guard(device());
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

absl::Status SetManualSeed(uint64_t seed, c10::DeviceIndex idx) {
  if (const absl::Status status = InitializeTpuForSeeding(); !status.ok()) {
    ABSL_LOG_FIRST_N(WARNING, 1) << status;
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(DeviceGenerators* const instances,
                      DeviceGenerators::GetDefaultInstance());
  TT_ASSIGN_OR_RETURN(at::Generator* const gen,
                      instances->GetEagerDefaultGenerator(idx));
  // Ensure state write targets the specified device even if called from a
  // thread with a different active device context.
  return gen->get<EagerModeDeviceGeneratorImpl>()->SetCurrentSeedStatus(seed);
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
  TT_ASSIGN_OR_RETURN(idx, NormalizeDeviceIndex(idx));
  TT_ASSIGN_OR_RETURN(DeviceGenerators* const instances,
                      DeviceGenerators::GetDefaultInstance());
  return instances->SetExportModeDefaultGenerator(idx, std::move(gen));
}

void ClearExportModeDefaultDeviceGenerators() {
  DeviceGenerators::ClearExportModeDefaultGenerators();
}

absl::StatusOr<at::Generator* absl_nonnull> GetDefaultDeviceGenerator(
    c10::DeviceIndex idx) {
  TT_ASSIGN_OR_RETURN(DeviceGenerators* const instances,
                      DeviceGenerators::GetDefaultInstance());
  return instances->GetDefaultGenerator(idx);
}

absl::StatusOr<at::Generator> MakeExportModePlaceholderGenerator(
    c10::DeviceIndex device_index) {
  TT_ASSIGN_OR_RETURN(const c10::DeviceIndex normalized_index,
                      NormalizeDeviceIndex(device_index));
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

}  // namespace torch_tpu
