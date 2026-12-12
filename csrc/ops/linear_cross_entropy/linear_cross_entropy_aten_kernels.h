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

#ifndef TORCH_TPU_CSRC_OPS_LINEAR_CROSS_ENTROPY_LINEAR_CROSS_ENTROPY_ATEN_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_LINEAR_CROSS_ENTROPY_LINEAR_CROSS_ENTROPY_ATEN_KERNELS_H_

#include <optional>
#include <string_view>
#include <tuple>

#include "ATen/core/ATen_fwd.h"
#include "c10/core/SymInt.h"
#include "csrc/common/macro_utils.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

#if TT_TORCH_VERSION_GE(2, 12)

// Implements `torch_nn::_linear_cross_entropy_batch_chunked` on PrivateUse1
// (scalar reduction "mean" / "sum") via a fused StableHLO chunked loop.
[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor>
TorchNnLinearCrossEntropyBatchChunked(
    const at::Tensor& input, const at::Tensor& linear_weight,
    const at::Tensor& target, const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, std::string_view reduction,
    c10::SymInt ignore_index, double label_smoothing,
    c10::SymInt batch_chunk_size, std::string_view acc_policy,
    at::ScalarType acc_dtype, bool allow_retain_graph, bool compute_input_grad,
    bool compute_linear_weight_grad, bool compute_linear_bias_grad);

// Implements `torch_nn::_linear_cross_entropy_batch_chunked_no_reduction` on
// PrivateUse1 (per-sample loss forward pass).
[[nodiscard]] at::Tensor TorchNnLinearCrossEntropyBatchChunkedNoReduction(
    const at::Tensor& input, const at::Tensor& linear_weight,
    const at::Tensor& target, const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, c10::SymInt ignore_index,
    c10::SymInt batch_chunk_size, std::string_view acc_policy,
    at::ScalarType acc_dtype);

// AutogradPrivateUse1 entry point for
// `torch_nn::_linear_cross_entropy_batch_chunked_no_reduction`, routing
// backward to `tpu::_linear_cross_entropy_batch_chunked_no_reduction_backward`.
[[nodiscard]] at::Tensor
TorchNnLinearCrossEntropyBatchChunkedNoReductionAutograd(
    const at::Tensor& input, const at::Tensor& linear_weight,
    const at::Tensor& target, const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, c10::SymInt ignore_index,
    c10::SymInt batch_chunk_size, std::string_view acc_policy,
    at::ScalarType acc_dtype);

// Implements `tpu::_linear_cross_entropy_batch_chunked_no_reduction_backward`
// on PrivateUse1.
[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor>
TpuLinearCrossEntropyBatchChunkedNoReductionBackward(
    const at::Tensor& grad_output, const at::Tensor& input,
    const at::Tensor& linear_weight, const at::Tensor& target,
    const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, c10::SymInt ignore_index,
    c10::SymInt batch_chunk_size, std::string_view acc_policy,
    at::ScalarType acc_dtype, bool compute_input_grad,
    bool compute_linear_weight_grad, bool compute_linear_bias_grad);

// Meta kernel for
// `tpu::_linear_cross_entropy_batch_chunked_no_reduction_backward`.
[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor>
MetaTpuLinearCrossEntropyBatchChunkedNoReductionBackward(
    const at::Tensor& grad_output, const at::Tensor& input,
    const at::Tensor& linear_weight, const at::Tensor& target,
    const std::optional<at::Tensor>& linear_bias,
    const std::optional<at::Tensor>& weight, c10::SymInt ignore_index,
    c10::SymInt batch_chunk_size, std::string_view acc_policy,
    at::ScalarType acc_dtype, bool compute_input_grad,
    bool compute_linear_weight_grad, bool compute_linear_bias_grad);

#endif  // TT_TORCH_VERSION_GE(2, 12)

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_LINEAR_CROSS_ENTROPY_LINEAR_CROSS_ENTROPY_ATEN_KERNELS_H_
