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

#ifndef TORCH_TPU_CSRC_OPS_COPY_FROM_CPU_TO_TPU_H_
#define TORCH_TPU_CSRC_OPS_COPY_FROM_CPU_TO_TPU_H_

#include <cstdint>
#include <optional>

#include "ATen/core/TensorBody.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/ops/copy_from/copy_common.h"
#include "xla/layout.h"

namespace torch_tpu {

// Resolves and validates the custom on-device `xla::Layout` for a CPU-to-TPU
// copy into `dest`, returning `std::nullopt` for the default device layout.
// Uses an active `LayoutContextState` when set (validating it against
// `src_dimensions`); otherwise, when `src_dtype == dest.scalar_type()`, returns
// `dest`'s current non-default layout without installing a graph capture
// placeholder.
absl::StatusOr<std::optional<xla::Layout>> ResolveCpuToTpuCustomLayout(
    const at::Tensor& dest, absl::Span<const int64_t> src_dimensions,
    c10::ScalarType src_dtype);

// Copies the value out of the source CPU tensor and assigns it to the
// destination TPU tensor.
absl::Status CopyCpuToTpu(const at::Tensor& src, const at::Tensor& dest,
                          TransferSyncMode transfer_sync_mode);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_COPY_FROM_CPU_TO_TPU_H_
