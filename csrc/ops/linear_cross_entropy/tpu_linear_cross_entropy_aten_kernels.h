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

#ifndef TORCH_TPU_CSRC_OPS_LINEAR_CROSS_ENTROPY_TPU_LINEAR_CROSS_ENTROPY_ATEN_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_LINEAR_CROSS_ENTROPY_TPU_LINEAR_CROSS_ENTROPY_ATEN_KERNELS_H_

#include <optional>
#include <tuple>

#include "ATen/core/ATen_fwd.h"
#include "c10/core/SymInt.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

// Implements `tpu::_linear_cross_entropy` on PrivateUse1 via a fused
// batch-chunked StableHLO loop (Post-Cap temperature ordering), returning
// per-token `(loss, entropy, lse)`.
[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor>
TpuLinearCrossEntropy(const at::Tensor& input, const at::Tensor& weight,
                      const at::Tensor& target,
                      const std::optional<at::Tensor>& bias, double temperature,
                      std::optional<double> logit_softcap,
                      c10::SymInt ignore_index, bool return_entropy,
                      bool return_lse, c10::SymInt chunk_size,
                      at::ScalarType acc_dtype);

// AutogradPrivateUse1 entry point for `tpu::_linear_cross_entropy`.
[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor>
TpuLinearCrossEntropyAutograd(const at::Tensor& input, const at::Tensor& weight,
                              const at::Tensor& target,
                              const std::optional<at::Tensor>& bias,
                              double temperature,
                              std::optional<double> logit_softcap,
                              c10::SymInt ignore_index, bool return_entropy,
                              bool return_lse, c10::SymInt chunk_size,
                              at::ScalarType acc_dtype);

// Meta kernel for `tpu::_linear_cross_entropy`.
[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor>
MetaTpuLinearCrossEntropy(const at::Tensor& input, const at::Tensor& weight,
                          const at::Tensor& target,
                          const std::optional<at::Tensor>& bias,
                          double temperature,
                          std::optional<double> logit_softcap,
                          c10::SymInt ignore_index, bool return_entropy,
                          bool return_lse, c10::SymInt chunk_size,
                          at::ScalarType acc_dtype);

// Implements `tpu::_linear_cross_entropy_backward` on PrivateUse1.
[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor>
TpuLinearCrossEntropyBackward(const std::optional<at::Tensor>& grad_loss,
                              const std::optional<at::Tensor>& grad_entropy,
                              const std::optional<at::Tensor>& grad_lse,
                              const at::Tensor& input, const at::Tensor& weight,
                              const at::Tensor& target,
                              const std::optional<at::Tensor>& bias,
                              double temperature,
                              std::optional<double> logit_softcap,
                              c10::SymInt ignore_index, c10::SymInt chunk_size,
                              at::ScalarType acc_dtype, bool compute_input_grad,
                              bool compute_weight_grad, bool compute_bias_grad);

// Meta kernel for `tpu::_linear_cross_entropy_backward`.
[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor>
MetaTpuLinearCrossEntropyBackward(
    const std::optional<at::Tensor>& grad_loss,
    const std::optional<at::Tensor>& grad_entropy,
    const std::optional<at::Tensor>& grad_lse, const at::Tensor& input,
    const at::Tensor& weight, const at::Tensor& target,
    const std::optional<at::Tensor>& bias, double temperature,
    std::optional<double> logit_softcap, c10::SymInt ignore_index,
    c10::SymInt chunk_size, at::ScalarType acc_dtype, bool compute_input_grad,
    bool compute_weight_grad, bool compute_bias_grad);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_LINEAR_CROSS_ENTROPY_TPU_LINEAR_CROSS_ENTROPY_ATEN_KERNELS_H_
