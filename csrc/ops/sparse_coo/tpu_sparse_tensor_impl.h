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

#ifndef TORCH_TPU_CSRC_OPS_SPARSE_COO_TPU_SPARSE_TENSOR_IMPL_H_
#define TORCH_TPU_CSRC_OPS_SPARSE_COO_TPU_SPARSE_TENSOR_IMPL_H_

#include "ATen/SparseTensorImpl.h"
#include "absl/log/absl_check.h"
#include "c10/core/Device.h"
#include "c10/core/DispatchKey.h"
#include "c10/core/DispatchKeySet.h"
#include "c10/util/typeid.h"

namespace torch_tpu {

// ANY_OP_IMPL_FILENAME_OK=Shared sparse COO TensorImpl helper used by
// sparse_coo and copy_from.

// Construct base SparseTensorImpl on SparseCPU so its placeholder {1, 0} / {0}
// buffers allocate on host instead of wasting TPU buffers before
// set_indices_and_values_unsafe replaces them. SparseTensorImpl only exposes
// that 2-arg constructor, so remap the backend and autocast keys on the
// base-computed key_set_ afterwards to preserve TensorImpl invariants
// (c10/core/TensorImpl.cpp:163-192) for autograd, ADInplaceOrView, and
// InferenceMode.
class TpuSparseTensorImpl final : public at::SparseTensorImpl {
 public:
  TpuSparseTensorImpl(const caffe2::TypeMeta data_type,
                      const c10::Device device)
      : at::SparseTensorImpl(at::DispatchKeySet(c10::DispatchKey::SparseCPU),
                             data_type) {
    ABSL_CHECK(device.is_cpu() || device.is_privateuseone())  // CRASH_OK
        << "Expected a CPU or TPU device, got " << device
        << ". This is a TorchTPU bug.";
    if (device.is_privateuseone()) {
      key_set_ = (key_set_ - c10::getAutocastRelatedKeySetFromBackend(
                                 c10::BackendComponent::CPUBit))
                     .remove_backend(c10::BackendComponent::CPUBit) |
                 c10::DispatchKeySet(c10::BackendComponent::PrivateUse1Bit) |
                 c10::getAutocastRelatedKeySetFromBackend(
                     c10::BackendComponent::PrivateUse1Bit);
    }
    device_opt_ = device;
  }
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_SPARSE_COO_TPU_SPARSE_TENSOR_IMPL_H_
