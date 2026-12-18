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

#ifndef TORCH_TPU_CSRC_OPS_VIEW_DECOMPOSITION_FORCE_STRIDES_H_
#define TORCH_TPU_CSRC_OPS_VIEW_DECOMPOSITION_FORCE_STRIDES_H_
// ANY_OP_IMPL_FILENAME_OK=Internal view reconstruction helper used by C++ AOT
// output reconstruction.

#include <cstdint>

#include "ATen/core/TensorBody.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"

namespace torch_tpu {

// Returns a TPU tensor with the same values as `tensor` and the exact layout
// `(target_strides, target_storage_offset)`. Uses a zero-copy metadata alias
// when `tensor` is already physically contiguous in memory under the target
// layout, and falls back to `ContiguousToView` otherwise.
absl::StatusOr<at::Tensor> ForceStrides(
    const at::Tensor& tensor, absl::Span<const int64_t> target_strides,
    int64_t target_storage_offset);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_VIEW_DECOMPOSITION_FORCE_STRIDES_H_
