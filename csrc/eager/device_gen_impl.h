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

#ifndef TORCH_TPU_CSRC_EAGER_DEVICE_GEN_IMPL_H_
#define TORCH_TPU_CSRC_EAGER_DEVICE_GEN_IMPL_H_

// RNG Generator Isolation Design:
//
// TorchTPU provides strict RNG generator state isolation between eager
// execution mode and graph export mode (e.g., during torch.compile or
// torch.export tracing). This isolation prevents graph tracing passes (which
// inspect and advance RNG states) from mutating or polluting the global default
// eager RNG state.
//
// Structure:
// - DeviceGeneratorImplBase: Abstract base class defining the unified
//   interface for device RNG generators, exposing virtual state tensor
//   accessors.
// - EagerModeDeviceGeneratorImpl: Concrete subclass used during standard eager
//   execution. Manages the active device RNG state tensor via
//   DeviceGeneratorState.
// - ExportModeDeviceGeneratorImpl: Concrete subclass used exclusively during
//   graph export tracing. Wraps placeholder tensors and rejects unreachable
//   eager accessors.
//
// Isolation Mechanism:
// - EagerMode::kInternalCompileFxGraph dictates which generator instance
//   is returned by GetDefaultDeviceGenerator().
// - During compilation or graph export (under
//   EagerMode::kInternalCompileFxGraph), overrides registered via
//   SetExportModeDefaultDeviceGenerator (which are
//   ExportModeDeviceGeneratorImpl instances) are returned.
// - Outside compilation mode, standard eager EagerModeDeviceGeneratorImpl
//   instances are returned.

#include <cstdint>
#include <mutex>  // NOLINT(build/c++11) - std::mutex required by PyTorch
#include <optional>
#include <string>
#include <utility>

#include "ATen/core/Generator.h"
#include "ATen/ops/tensor.h"  // IWYU pragma: keep
#include "absl/base/nullability.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "c10/core/Device.h"
#include "c10/core/GeneratorImpl.h"
#include "c10/core/TensorImpl.h"
#include "c10/util/Optional.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/ops/python_context.h"
#include "torch/headeronly/core/DeviceType.h"

namespace torch_tpu {

class DeviceBufferRef;
class EagerModeDeviceGeneratorImpl;
using DeviceGeneratorImpl = EagerModeDeviceGeneratorImpl;

// Resets all default device generators for testing.
void PyResetDefaultDeviceGeneratorsForTesting();

// Injects a failure message to be returned by the next default generator
// initialization. For testing only.
void PySetInitDefaultGeneratorFailureForTesting(std::string failure_message);

// Holds the device-resident state of the generator (seed and offset) as a
// tensor. This is the TPU equivalent of PyTorch's CUDAGeneratorState,
// encapsulating the current generation state of the device.
class DeviceGeneratorState : public c10::intrusive_ptr_target {
 public:
  static constexpr int kMaterializationThreshold = 4;

  DeviceGeneratorState(at::Tensor device_state_tensor, uint64_t seed)
      : device_state_tensor_(std::move(device_state_tensor)), seed_(seed) {}

  c10::intrusive_ptr<DeviceGeneratorState> clone() const;

  [[nodiscard]] at::Tensor DeviceStateTensor() const {
    return device_state_tensor_;
  }

  // Returns the seed in the device state tensor.
  [[nodiscard]] uint64_t seed() const { return seed_; }

  // Writes the buffer of `device_state_tensor` into the existing state tensor
  // in place, so that graph capture records the update as a write to the
  // generator's state and tensors returned by `DeviceStateTensor()` observe it.
  // If `new_seed` is provided, updates the cached seed; otherwise preserves the
  // existing seed.
  absl::Status SetDeviceStateTensor(
      const at::Tensor& device_state_tensor,
      std::optional<uint64_t> new_seed = std::nullopt);

  // Writes seed and offset to device state tensor.
  absl::Status WriteStateToDevice(uint64_t seed, uint64_t offset);

 private:
  // Materializes the RNG state tensor if the materialization counter reaches
  // the kMaterializationThreshold. It does not materialize while tracing an FX
  // graph (where the tensor is or depends on a placeholder) or while capturing
  // a graph, where materialization would invalidate the capture.
  //
  // To prevent the deferred execution graph from growing indefinitely (which
  // causes host-side memory leaks and OOM during compilation), this method
  // throttles the materialization of the state tensor.
  //
  // Every `kMaterializationThreshold` updates, it materializes the state
  // tensor, compiling and executing the deferred updates up to this point.
  absl::Status MaybeMaterializeDeviceStateTensor(
      bool force_materialization = false);

  // 1D uint64 tensor of 2 elements: {seed, offset}
  at::Tensor device_state_tensor_ = at::Tensor();

  // The seed in `device_state_tensor_`.
  uint64_t seed_ = 0;

  // Counter to throttle materialization of RNG state updates.
  int materialize_state_counter_ = 0;
};

// Lightweight RNG state container for export mode.
class ExportModeDeviceGeneratorState : public c10::intrusive_ptr_target {
 public:
  ExportModeDeviceGeneratorState() = default;
  explicit ExportModeDeviceGeneratorState(at::Tensor device_state_tensor)
      : device_state_tensor_(std::move(device_state_tensor)) {}

  c10::intrusive_ptr<ExportModeDeviceGeneratorState> clone() const {
    return c10::make_intrusive<ExportModeDeviceGeneratorState>(
        device_state_tensor_.defined() ? device_state_tensor_.clone()
                                       : device_state_tensor_);
  }

  [[nodiscard]] at::Tensor DeviceStateTensor() const {
    return device_state_tensor_;
  }
  absl::Status SetDeviceStateTensor(at::Tensor t) {
    device_state_tensor_ = std::move(t);
    return absl::OkStatus();
  }

 private:
  at::Tensor device_state_tensor_ = at::Tensor();
};

// Forward declarations for friends.
at::Tensor PyGetDeviceStateTensor(const at::Generator& gen);
absl::Status SetDeviceGeneratorStateTensor(const at::Generator& gen,
                                           at::Tensor rng_state);

// Abstract base class defining the common interface and pure virtual state
// tensor accessors for TPU RNG generators across eager and export execution
// modes.
class DeviceGeneratorImplBase : public c10::GeneratorImpl {
 public:
  DeviceGeneratorImplBase(const DeviceGeneratorImplBase&) = delete;
  DeviceGeneratorImplBase& operator=(const DeviceGeneratorImplBase&) = delete;
  DeviceGeneratorImplBase(DeviceGeneratorImplBase&&) = delete;
  DeviceGeneratorImplBase& operator=(DeviceGeneratorImplBase&&) = delete;

  ~DeviceGeneratorImplBase() override = default;

  // Advances the underlying RNG state tensor by the specified number of random
  // bits consumed by a kernel execution.
  virtual absl::Status AdvanceDeviceStateTensor(int64_t num_elements,
                                                int64_t bit_width);

  // Returns the active TPU RNG state tensor {seed, offset}. During eager graph
  // capture, eager generators may return a deferred tensor shifted by any
  // uncommitted captured step offsets without mutating persistent state.
  [[nodiscard]] virtual at::Tensor DeviceStateTensor() const = 0;

  // Returns true if this generator is an export-mode generator used during
  // graph tracing.
  virtual bool is_export_mode() const { return false; }

  static c10::DeviceType device_type();

  // Validates the shape, dtype, and device of the RNG state tensor.
  absl::Status ValidateDeviceStateTensor(const at::Tensor& rng_state) const;

 protected:
  // Constructs the generator base on the specified TPU device. If device_index
  // is -1, the generator is bound to the current accelerator device.
  explicit DeviceGeneratorImplBase(c10::DeviceIndex device_index = -1);

 private:
  friend class EagerModeDeviceGeneratorImpl;
  friend class ExportModeDeviceGeneratorImpl;

  friend at::Tensor PyGetDeviceStateTensor(const at::Generator& gen);
  friend absl::Status SetDeviceGeneratorStateTensor(const at::Generator& gen,
                                                    at::Tensor rng_state);

  DeviceGeneratorImplBase* clone_impl() const override = 0;

  // The following RNG state accessors are private as it is dangerous to
  // modify the state directly, and only approved friends are intended to call
  // them. Note that callers holding a c10::GeneratorImpl reference or pointer
  // can still invoke these virtual methods through base dispatch, so this
  // provides interface guidance rather than strict access protection.

  uint64_t seed() override = 0;
  void set_current_seed(uint64_t seed) override = 0;
  void set_offset(uint64_t offset) override = 0;
  void set_state(const c10::TensorImpl& new_state) override = 0;
  void graphsafe_set_state(
      const c10::intrusive_ptr<c10::GeneratorImpl>& new_state) override = 0;

  // Overwrites the active TPU RNG state tensor, preserving the current seed.
  // `t` must be a 1D tensor of dtype UInt64 and size 2 on this generator's TPU
  // device containing {seed, offset} with the generator's current seed.
  virtual absl::Status SetDeviceStateTensor(at::Tensor t) = 0;
};

// Acquires `gen.mutex_` after ensuring any pending lazy Python traceback
// capture has run, preserving PyTorch's `GIL -> gen.mutex_` lock ordering.
class [[nodiscard]] ScopedGeneratorLock {
 public:
  explicit ScopedGeneratorLock(DeviceGeneratorImplBase& gen)
      : lock_(gen.mutex_, std::defer_lock) {
    CapturePythonTracebackIfNeeded();
    lock_.lock();
  }

  ScopedGeneratorLock(const ScopedGeneratorLock&) = delete;
  ScopedGeneratorLock& operator=(const ScopedGeneratorLock&) = delete;
  ScopedGeneratorLock(ScopedGeneratorLock&&) = delete;
  ScopedGeneratorLock& operator=(ScopedGeneratorLock&&) = delete;

 private:
  // NOLINTNEXTLINE(build/c++11) - std::mutex required by PyTorch
  std::unique_lock<std::mutex> lock_;
};

// Concrete generator implementation used during normal eager execution.
// Throttles host-device synchronization and manages state via
// DeviceGeneratorState.
class EagerModeDeviceGeneratorImpl : public DeviceGeneratorImplBase {
 public:
  static absl::StatusOr<at::Generator> Create(c10::DeviceIndex device_index,
                                              uint64_t seed = 0);

  EagerModeDeviceGeneratorImpl(c10::DeviceIndex device_index,
                               c10::intrusive_ptr<DeviceGeneratorState> state);

  [[nodiscard]] at::Tensor DeviceStateTensor() const override;
  absl::Status AdvanceDeviceStateTensor(int64_t num_elements,
                                        int64_t bit_width) override;

  // Implement eager RNG read accessors.
  [[nodiscard]] uint64_t get_offset() const override;
  [[nodiscard]] uint64_t current_seed() const override;
  [[nodiscard]] c10::intrusive_ptr<c10::TensorImpl> get_state() const override;
  [[nodiscard]] c10::intrusive_ptr<c10::GeneratorImpl> graphsafe_get_state()
      const override;

 private:
  friend absl::Status SetManualSeed(uint64_t seed, c10::DeviceIndex idx);

  friend at::Tensor PyGetDeviceStateTensor(const at::Generator& gen);
  friend absl::Status SetDeviceGeneratorStateTensor(const at::Generator& gen,
                                                    at::Tensor rng_state);

  DeviceGeneratorImplBase* clone_impl() const override;

  // The following RNG state accessors are private as it's dangerous to modify
  // the state. Only approved friends are allowed to call them.

  uint64_t seed() override;
  [[nodiscard]] uint64_t GetOffsetImpl() const;
  [[nodiscard]] c10::intrusive_ptr<c10::TensorImpl> GetStateImpl() const;
  absl::Status SetCurrentSeedStatus(uint64_t seed);
  void set_current_seed(uint64_t seed) override;
  void set_offset(uint64_t offset) override;
  void set_state(const c10::TensorImpl& new_state) override;
  void SetStateImpl(const c10::TensorImpl& new_state);
  void graphsafe_set_state(
      const c10::intrusive_ptr<c10::GeneratorImpl>& new_state) override;
  void GraphsafeSetStateImpl(
      const c10::intrusive_ptr<c10::GeneratorImpl>& new_state);

  absl::Status SetDeviceStateTensor(at::Tensor t) override;

  c10::intrusive_ptr<DeviceGeneratorState> state_;
};

// Concrete generator implementation used exclusively during graph export
// tracing. Manages symbolic MLIR placeholder state tensors via
// ExportModeDeviceGeneratorState and raises a RuntimeError if unsupported
// eager accessors are invoked.
class ExportModeDeviceGeneratorImpl : public DeviceGeneratorImplBase {
 public:
  // Constructs an export mode generator by cloning the underlying state tensor
  // of the incoming eager default generator.
  explicit ExportModeDeviceGeneratorImpl(
      const at::Generator& default_generator);

  // Constructs an export mode generator directly with a placeholder state
  // tensor without accessing eager default generator state.
  ExportModeDeviceGeneratorImpl(c10::DeviceIndex device_index,
                                at::Tensor device_state_tensor);

  at::Tensor DeviceStateTensor() const override;

  bool is_export_mode() const override { return true; }

  // Export mode does not support eager read accessors.
  // Implemented to raise a RuntimeError.
  uint64_t get_offset() const override;
  uint64_t current_seed() const override;
  c10::intrusive_ptr<c10::TensorImpl> get_state() const override;
  c10::intrusive_ptr<c10::GeneratorImpl> graphsafe_get_state() const override;

 private:
  friend class c10::intrusive_ptr<ExportModeDeviceGeneratorImpl>;

  ExportModeDeviceGeneratorImpl(
      c10::DeviceIndex device_index,
      c10::intrusive_ptr<ExportModeDeviceGeneratorState> state);
  explicit ExportModeDeviceGeneratorImpl(DeviceGeneratorImplBase& eager_base);

  DeviceGeneratorImplBase* clone_impl() const override;

  // The following RNG state accessors are private as it's dangerous to modify
  // the state. Only approved friends are allowed to call them.

  uint64_t seed() override;
  void set_current_seed(uint64_t seed) override;
  void set_offset(uint64_t offset) override;
  void set_state(const c10::TensorImpl& new_state) override;
  void graphsafe_set_state(
      const c10::intrusive_ptr<c10::GeneratorImpl>& new_state) override;
  void GraphsafeSetStateImpl(
      const c10::intrusive_ptr<c10::GeneratorImpl>& new_state);

  absl::Status SetDeviceStateTensor(at::Tensor device_state_tensor) override;

  c10::intrusive_ptr<ExportModeDeviceGeneratorState> export_state_;
};

// Constructs a pure export-mode placeholder generator for the specified device
// index without initializing eager default generators.
absl::StatusOr<at::Generator> MakeExportModePlaceholderGenerator(
    c10::DeviceIndex device_index);

// Convenience functions.

// Returns the default generator for the given device index. If idx is -1,
// returns the default generator for the current device.
// If EagerMode::kInternalCompileFxGraph is active, returns the export-mode
// default generator or returns FailedPrecondition if not set, otherwise returns
// the eager default generator.
absl::StatusOr<at::Generator* absl_nonnull> GetDefaultDeviceGenerator(
    c10::DeviceIndex idx = -1);

// Initializes the eager default generators for all addressable TPU devices
// before graph capture begins so the first RNG op on any device does not
// transfer its initial state from host memory during capture and
// `torch.tpu.default_generators` sees initialized generators for all devices.
absl::Status InitializeAllDefaultDeviceGenerators();

// Resolves the TPU generator implementation for an RNG op. If `generator` is
// provided and defined, validates that it is a TPU generator and rejects
// non-export generators during `EagerMode::kInternalCompileFxGraph` graph
// tracing so external generator state is not mutated during tracing.
// Otherwise returns the active default TPU generator.
absl::StatusOr<DeviceGeneratorImplBase*> GetDeviceGeneratorImpl(
    const c10::optional<at::Generator>& generator);
// Sets the export-mode default generator for override. If idx is -1, sets the
// export-mode default generator for the current device.
// When EagerMode::kInternalCompileFxGraph is active,
// GetDefaultDeviceGenerator() will return this overridden generator instead of
// the standard eager generator.
absl::Status SetExportModeDefaultDeviceGenerator(
    c10::optional<at::Generator> gen, c10::DeviceIndex idx = -1);

// Clears all export-mode default generator overrides. Under
// EagerMode::kInternalCompileFxGraph, subsequent calls to
// GetDefaultDeviceGenerator() will return FailedPrecondition if no override is
// set.
void ClearExportModeDefaultDeviceGenerators();

// RAII guard that clears the current thread's export-mode default generator
// overrides on construction and restores the previous overrides on destruction.
class [[nodiscard]] ExportModeGeneratorScope {
 public:
  ExportModeGeneratorScope();
  ~ExportModeGeneratorScope();

  ExportModeGeneratorScope(const ExportModeGeneratorScope&) = delete;
  ExportModeGeneratorScope& operator=(const ExportModeGeneratorScope&) = delete;

 private:
  absl::flat_hash_map<c10::DeviceIndex, at::Generator> previous_;
};

// Swaps the active isolated export-mode generator guard for the current
// thread, returning the previous value. When set under
// EagerMode::kInternalCompileFxGraph, `GetDeviceGeneratorImpl` rejects any
// explicit generator other than this instance. Does not affect or get cleared
// by `ClearExportModeDefaultDeviceGenerators()`.
c10::optional<at::Generator> SwapIsolatedExportModeGenerator(
    c10::optional<at::Generator> gen);

// Returns whether the current thread has an active isolated export-mode
// generator guard.
[[nodiscard]] bool HasIsolatedExportModeGenerator();

// Creates a new generator for the given device index. If idx is -1, creates a
// new generator for the current device.
absl::StatusOr<at::Generator> MakeDeviceGenerator(c10::DeviceIndex idx = -1);

// Sets the seed for the generator of the given device index. If idx is -1,
// sets the seed for the generator of the current device.
//
// This initializes the TPU. If that fails, seeding is skipped with a warning;
// the initialization error is raised when the TPU is used.
absl::Status SetManualSeed(uint64_t seed, c10::DeviceIndex idx = -1);

// Sets the seed for all TPU generators.
//
// This initializes the TPU. If that fails, seeding is skipped with a warning;
// the initialization error is raised when the TPU is used.
absl::Status SetManualSeedAll(uint64_t seed);

// Emits the final RNG state tensor advancement on the current capture stream
// for all generators whose offsets were accumulated during `capture_id`.
absl::Status FinalizeActiveGraphCaptureGenerators(uint64_t capture_id);

// Drops any accumulated RNG state offsets for `capture_id` without modifying
// generator state tensors.
void DiscardActiveGraphCaptureGenerators(uint64_t capture_id);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EAGER_DEVICE_GEN_IMPL_H_
