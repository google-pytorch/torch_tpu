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

#ifndef TORCH_TPU_CSRC_OPS_QUANTIZE_QUANTIZE_ATEN_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_QUANTIZE_QUANTIZE_ATEN_KERNELS_H_

#include <cstdint>
#include <optional>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "csrc/common/macro_utils.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

#if TT_TORCH_VERSION_GE(2, 16)
std::vector<at::Tensor> AtenQuantizeTensor(
    const at::Tensor& input, at::IntArrayRef dim, int64_t scaling_type,
    at::ScalarType qdata_dtype, int64_t scaling_algorithm, int64_t swizzle_type,
    bool scaling_type_use_square_block_size);

std::vector<at::Tensor> AtenQuantizeTensorWithPrecalculatedScale(
    const at::Tensor& input, at::IntArrayRef dim, int64_t scaling_type,
    at::ScalarType qdata_dtype, int64_t scaling_algorithm, int64_t swizzle_type,
    bool scaling_type_use_square_block_size,
    std::optional<at::TensorList> precalculated_scale);

std::vector<at::Tensor> AtenQuantizeTensorDual(
    const at::Tensor& input, at::IntArrayRef dim, int64_t scaling_type,
    at::ScalarType qdata_dtype, int64_t scaling_algorithm, int64_t swizzle_type,
    bool scaling_type_use_square_block_size);

std::vector<at::Tensor> AtenQuantizeTensorDualWithPrecalculatedScale(
    const at::Tensor& input, at::IntArrayRef dim, int64_t scaling_type,
    at::ScalarType qdata_dtype, int64_t scaling_algorithm, int64_t swizzle_type,
    bool scaling_type_use_square_block_size,
    std::optional<at::TensorList> precalculated_scale,
    std::optional<at::TensorList> precalculated_scale_reverse);
#endif

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_QUANTIZE_QUANTIZE_ATEN_KERNELS_H_
