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

// ANY_OP_IMPL_FILENAME_OK=Internal view reconstruction helper used by C++ AOT
// output reconstruction.

#include "csrc/ops/view_decomposition/force_strides.h"

#include <cstdint>
#include <utility>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/TensorImpl.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/ops/view_decomposition/contiguous_to_view.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

absl::StatusOr<at::Tensor> ForceStrides(
    const at::Tensor& tensor, absl::Span<const int64_t> target_strides,
    const int64_t target_storage_offset) {
  TT_RET_CHECK(tensor.dim() == target_strides.size(), error::kInvalidArgument)
      << "expected target strides to have the same number of dimensions as "
      << "the tensor, got " << target_strides.size() << " vs "
      << tensor.ndimension();
  TT_RET_CHECK(target_storage_offset >= 0, error::kInvalidArgument)
      << "expected target_storage_offset to be >= 0, got "
      << target_storage_offset;
  for (const int64_t stride : target_strides) {
    TT_RET_CHECK(stride >= 0, error::kInvalidArgument)
        << "expected target_strides to be >= 0, got "
        << ToString(target_strides);
  }

  const at::IntArrayRef target_strides_ref(target_strides.data(),
                                           target_strides.size());
  if (tensor.strides() == target_strides_ref &&
      tensor.storage_offset() == target_storage_offset) {
    return tensor;
  }

  // Fast path: if the tensor is already contiguous with zero storage offset and
  // the target layout only differs in strides along size-1 dimensions (e.g.
  // shape (1, 32, 512) with stride (512, 512, 1)), every element maps to the
  // exact same physical memory address. Update TensorImpl stride metadata on a
  // shallow alias without allocating a new device buffer or launching a TPU
  // copy kernel via ContiguousToView.
  const bool is_fp4 = tensor.scalar_type() == at::ScalarType::Float4_e2m1fn_x2;
  bool fp4_packed_dim_preserved = !is_fp4;
  if (is_fp4) {
    const int64_t input_packed_dim =
        FindFp4PackedDim(tensor.sizes(), tensor.strides());
    const int64_t target_packed_dim =
        FindFp4PackedDim(tensor.sizes(), target_strides_ref);
    fp4_packed_dim_preserved =
        input_packed_dim >= 0 && input_packed_dim == target_packed_dim;
  }
  if (target_storage_offset == 0 && tensor.storage_offset() == 0 &&
      tensor.is_contiguous() && fp4_packed_dim_preserved &&
      IsPhysicallyContiguousLayout(tensor.sizes(), target_strides_ref,
                                   target_storage_offset)) {
    at::Tensor view = tensor.alias();
    view.unsafeGetTensorImpl()->set_sizes_and_strides(tensor.sizes(),
                                                      target_strides_ref, 0);
    return view;
  }

  TT_RET_CHECK(tensor.scalar_type() != at::ScalarType::Float4_e2m1fn_x2,
               error::kPythonNotImplementedError)
      << "non-contiguous or offset strided view reconstruction is not "
      << "supported for float4_e2m1fn_x2";

  TT_ASSIGN_OR_RETURN(DeviceBufferRef contiguous_buffer, GetBuffer(tensor));

  ScopedPythonContextCapturer capturer(OpName::kForceStrides);
  return ContiguousToView(std::move(contiguous_buffer), target_strides,
                          target_storage_offset);
}

}  // namespace torch_tpu
