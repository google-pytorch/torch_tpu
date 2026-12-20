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

#ifndef TORCH_TPU_CSRC_AOT_RUNNER_H_
#define TORCH_TPU_CSRC_AOT_RUNNER_H_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <thread>  // NOLINT(build/c++11)
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/base/thread_annotations.h"
#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/mutex.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "csrc/aot/manifest.h"
#include "csrc/common/compilation.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/macro_utils.h"
#include "torch/csrc/inductor/aoti_runner/model_container_runner.h"
#include "torch/csrc/inductor/aoti_runtime/interface.h"
#include "torch/csrc/inductor/aoti_runtime/utils.h"
#include "torch/csrc/inductor/aoti_torch/c/macros.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"

namespace torch_tpu::aot {

#if TT_TORCH_VERSION_GE(2, 12)  // Default AOTIModelContainerRunner() added
                                // in 2.12.

// AOTInductor-compatible runner implementation for TorchTPU ("tpu" device key).
//
// Loads serialized PJRT executables (or optionally recompiles embedded
// StableHLO bytecode when configured with `recompile_from_stablehlo`), manages
// a single shared constant/parameter/buffer bank on TPU HBM across all shape
// buckets, and executes without any Python interpreter or generated model.so
// dependency.
//
// Multi-bucket packages eagerly load all bucket executables during construction
// so runtime shape routing incurs no lazy compilation or load latency, trading
// higher upfront memory/load time for predictable serving latency.
//
// For SPMD collective packages, callers across all participating ranks must
// invoke `run()` in identical order and select the same shape bucket on each
// step (matching PyTorch c10d semantics); concurrent `run()` calls or divergent
// bucket selection across ranks on collective packages are unsupported.
class AOTIModelContainerRunnerTpu final
    : public torch::inductor::AOTIModelContainerRunner {
 public:
  AOTIModelContainerRunnerTpu(const std::string& model_so_path,
                              size_t num_models, const std::string& device_str,
                              const std::string& bin_dir,
                              bool run_single_threaded);

  ~AOTIModelContainerRunnerTpu() override;

  AOTIModelContainerRunnerTpu(const AOTIModelContainerRunnerTpu&) = delete;
  AOTIModelContainerRunnerTpu& operator=(const AOTIModelContainerRunnerTpu&) =
      delete;

 protected:
  std::vector<at::Tensor> run_impl(std::vector<AtenTensorHandle>& input_handles,
                                   void* stream_handle) override;

 private:
  enum class ConstantBufferTarget {
    kActive,
    kInactive,
  };

  enum class FullUpdateValidation {
    kSkip,
    kRequired,
  };

  enum class ConstantOwnership {
    kRunnerOwned,
    kUserManaged,
  };

  enum class HostTransferPolicy {
    kTpuOnly,
    kAllowH2dCopy,
  };

  struct StagedConstant {
    size_t index;
    at::Tensor tensor;  // UNINITIALIZED_TENSOR_OK
  };

  struct CarriedOverConstant {
    size_t index;
    at::Tensor tensor;  // UNINITIALIZED_TENSOR_OK
    ConstantOwnership ownership = ConstantOwnership::kRunnerOwned;
  };

  struct LoadedBucket;
  void Init(size_t num_models, const std::string& device_str,
            const std::string& bin_dir, bool run_single_threaded);
  SharedLoadedExecutableWithMetadata InitSingleExecutable(
      std::string_view base_dir, const ShapeBucketSpec& spec,
      const RuntimeCompatibilityInfo& live_compat,
      const absl::Status& base_compat_status,
      absl::flat_hash_map<int64_t, int64_t>& local_to_compiled_rank_out);
  LoadedBucket InitBucket(
      const ShapeBucketSpec& spec, std::string_view base_dir,
      const RuntimeCompatibilityInfo& live_compat,
      const absl::Status& base_compat_status,
      absl::flat_hash_map<int64_t, int64_t>& local_to_compiled_rank_out);
  void InitializeConstantBuffers();
  void LoadRankWeightShardIfConfigured(
      std::string_view base_dir, int64_t live_num_devices,
      const absl::flat_hash_map<int64_t, int64_t>& local_to_compiled_rank);
  std::vector<at::Tensor> RunImpl(std::vector<AtenTensorHandle>& input_handles);
  void ValidateSingleBucketInputs(
      absl::Span<const at::Tensor> user_inputs) const;
  size_t ResolveShapeBucketIndex(
      absl::Span<const at::Tensor> user_inputs) const;
  std::vector<at::Tensor> PrepareUserInputs(
      absl::Span<const at::Tensor> user_inputs) const;
  std::vector<at::Tensor> SnapshotActiveConstants();
  std::vector<at::Tensor> ExecuteWithOptionalRngState(
      const ShapeBucketSpec& bucket_spec,
      const SharedLoadedExecutableWithMetadata& executable,
      absl::Span<const at::Tensor> constants_snapshot,
      absl::Span<const at::Tensor> prepared_inputs);
  void ApplyOutputMutations(const ShapeBucketSpec& bucket_spec,
                            absl::Span<const at::Tensor> outputs,
                            absl::Span<at::Tensor> user_inputs);
  void RegisterCallbacks();

  static AOTIModelContainerRunnerTpu* FromHandle(
      AOTInductorModelContainerHandle handle);

  static AOTIRuntimeError GetNumOutputsCallback(
      AOTInductorModelContainerHandle handle, size_t* ret_num_outputs);
  static AOTIRuntimeError GetNumConstantsCallback(
      AOTInductorModelContainerHandle handle, size_t* num_constants);
  static AOTIRuntimeError GetConstantNameCallback(
      AOTInductorModelContainerHandle handle, size_t idx, const char** name);
  static AOTIRuntimeError GetConstantOriginalFqnCallback(
      AOTInductorModelContainerHandle handle, size_t idx,
      const char** original_fqn);
  static AOTIRuntimeError GetConstantDtypeCallback(
      AOTInductorModelContainerHandle handle, size_t idx, int32_t* dtype);
  static AOTIRuntimeError ExtractConstantsMapCallback(
      AOTInductorModelContainerHandle handle,
      AOTInductorConstantMapHandle constant_map_handle, bool use_inactive);
  static AOTIRuntimeError UpdateUserManagedConstantBufferCallback(
      AOTInductorModelContainerHandle handle,
      AOTInductorConstantMapHandle constant_map_handle, bool use_inactive,
      bool validate_full_update);
  static AOTIRuntimeError UpdateConstantBufferCallback(
      AOTInductorModelContainerHandle handle,
      AOTInductorConstantMapHandle constant_map_handle, bool use_inactive,
      bool validate_full_update);
  static AOTIRuntimeError UpdateConstantBufferFromCpuCallback(
      AOTInductorModelContainerHandle handle,
      AOTInductorConstantMapHandle constant_map_handle, bool use_inactive,
      bool validate_full_update);
  static AOTIRuntimeError UpdateInactiveConstantBufferCallback(
      AOTInductorModelContainerHandle handle,
      AOTInductorConstantMapHandle constant_map_handle);
  static AOTIRuntimeError RunConstFoldCallback(
      AOTInductorModelContainerHandle handle, bool use_inactive,
      AOTInductorStreamHandle stream_handle,
      AOTIProxyExecutorHandle proxy_executor_handle);
  static AOTIRuntimeError SwapConstantBufferCallback(
      AOTInductorModelContainerHandle handle);
  static AOTIRuntimeError FreeInactiveConstantBufferCallback(
      AOTInductorModelContainerHandle handle);
  static AOTIRuntimeError GetCallSpecCallback(
      AOTInductorModelContainerHandle handle, const char** in_spec,
      const char** out_spec);
  static AOTIRuntimeError GetConstantsBlobSizeCallback(
      AOTInductorModelContainerHandle handle, uint64_t* ret_size);
  static AOTIRuntimeError DidCallLoadConstantsCallback(
      AOTInductorModelContainerHandle handle, bool* did_call_load_constants);
  static AOTIRuntimeError UpdateConstantsFromBlobCallback(
      AOTInductorModelContainerHandle handle, const uint8_t* weight_blob_ptr);
  static AOTIRuntimeError GetLastErrorCallback(const char** error_msg);

  absl::Status UpdateConstantsFromBlobImpl(const uint8_t* weight_blob_ptr);
  absl::StatusOr<at::Tensor> PrepareConstantTensor(
      const ConstantSpec& spec, const at::Tensor& src,
      ConstantOwnership ownership, HostTransferPolicy transfer_policy) const;
  absl::Status StageConstantsFromMap(
      const torch::inductor::TensorConstantMap& const_map,
      ConstantOwnership ownership, HostTransferPolicy transfer_policy,
      std::vector<StagedConstant>& staged, std::vector<bool>& seen) const;
  absl::Status ValidateResultingBankLocked(ConstantBufferTarget target,
                                           const std::vector<bool>& seen) const
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(exec_mutex_, constants_mutex_);
  void CollectInactiveCarryOverAndEmptyUnderExecLock(
      ConstantBufferTarget target, const std::vector<bool>& seen,
      std::vector<CarriedOverConstant>& carried_over,
      std::vector<StagedConstant>& synthesized_empty)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(exec_mutex_);
  void CommitStagedConstantsUnderExecLock(
      ConstantBufferTarget target, ConstantOwnership ownership,
      std::vector<CarriedOverConstant>& carried_over,
      std::vector<StagedConstant>& synthesized_empty,
      std::vector<StagedConstant>& staged)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(exec_mutex_);
  absl::Status UpdateConstantsImpl(
      const torch::inductor::TensorConstantMap& const_map,
      ConstantBufferTarget target, FullUpdateValidation validation,
      ConstantOwnership ownership, HostTransferPolicy transfer_policy);
  absl::Status SwapConstantBufferImpl();
  absl::Status FreeInactiveConstantBufferImpl();
  absl::Status ExtractConstantsMapImpl(
      torch::inductor::TensorConstantMap* out_map, ConstantBufferTarget target);

  c10::DeviceIndex device_index_ = 0;
  TpuAotManifest manifest_;
  std::vector<LoadedBucket> buckets_;
  absl::flat_hash_map<Dimensions, size_t> shape_bucket_index_;

  absl::flat_hash_map<std::string, size_t> name_to_constant_idx_;

  absl::Mutex exec_mutex_ ABSL_ACQUIRED_BEFORE(constants_mutex_);
  absl::Mutex constants_mutex_;
  std::vector<at::Tensor> active_constants_ ABSL_GUARDED_BY(constants_mutex_);
  std::vector<bool> user_managed_flags_ ABSL_GUARDED_BY(constants_mutex_);
  std::vector<at::Tensor> inactive_constants_ ABSL_GUARDED_BY(constants_mutex_);
  std::vector<bool> inactive_user_managed_flags_
      ABSL_GUARDED_BY(constants_mutex_);
  std::vector<bool> inactive_staged_flags_ ABSL_GUARDED_BY(constants_mutex_);
  bool did_load_constants_ ABSL_GUARDED_BY(constants_mutex_) = false;

  // Per-thread constant snapshots owned by the runner so extracted raw
  // `at::Tensor*` handles remain valid until upstream
  // `AOTIModelContainerRunner::extract_constants_map` copies them after the
  // C callback returns.
  //
  // Retention bound: because the upstream C ABI has no post-copy release
  // callback, each distinct thread that calls `extract_constants_map` retains
  // at most one snapshot (its most recent extracted generation) even after the
  // caller drops the returned map and calls `free_inactive_constant_buffer()`,
  // until that thread extracts again, exits, or the runner is destroyed.
  // Long-lived servers should confine `extract_constants_map` calls to a
  // bounded set of management threads to bound retired HBM generations.
  struct SnapshotRegistry {
    absl::Mutex mutex;
    absl::flat_hash_map<std::thread::id,
                        std::unique_ptr<std::vector<at::Tensor>>>
        snapshots ABSL_GUARDED_BY(mutex);
  };
  std::shared_ptr<SnapshotRegistry> snapshot_registry_ =
      std::make_shared<SnapshotRegistry>();
};

#endif  // TT_TORCH_VERSION_GE(2, 12)

// Factory registered under the "tpu" AOTIModelRunnerRegistry key.
std::unique_ptr<torch::inductor::AOTIModelContainerRunner>
CreateAOTIModelContainerRunnerTpu(const std::string& model_so_path,
                                  size_t num_models,
                                  const std::string& device_str,
                                  const std::string& bin_dir,
                                  bool run_single_threaded);

// Test-only RAII override for the PJRT runtime/executable ABI query boundary
// inside `VerifyLoadedExecutableAbi`, allowing tests to supply real
// deserializable `.pjrt` fixtures while injecting ABI availability or
// incompatibility outcomes.
class ScopedPjRtAbiBoundaryOverrideForTesting {
 public:
  using RuntimeAbiFn = std::function<  // STD_FUNCTION_OK=copyable under mutex.
      absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>>(
          const xla::PjRtClient&)>;
  using ExecutableAbiFn = std::function<  // STD_FUNCTION_OK=copyable.
      absl::StatusOr<std::unique_ptr<xla::PjRtExecutableAbiVersion>>(
          const xla::PjRtLoadedExecutable&)>;

  ScopedPjRtAbiBoundaryOverrideForTesting(RuntimeAbiFn runtime_abi_fn,
                                          ExecutableAbiFn executable_abi_fn);
  ~ScopedPjRtAbiBoundaryOverrideForTesting();

  ScopedPjRtAbiBoundaryOverrideForTesting(
      const ScopedPjRtAbiBoundaryOverrideForTesting&) = delete;
  ScopedPjRtAbiBoundaryOverrideForTesting& operator=(
      const ScopedPjRtAbiBoundaryOverrideForTesting&) = delete;

 private:
  RuntimeAbiFn prev_runtime_abi_fn_;
  ExecutableAbiFn prev_executable_abi_fn_;
};

}  // namespace torch_tpu::aot

#endif  // TORCH_TPU_CSRC_AOT_RUNNER_H_
