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

#ifndef TORCH_TPU_CSRC_OPS_LOGADDEXP_LOGADDEXP_ATEN_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_LOGADDEXP_LOGADDEXP_ATEN_KERNELS_H_

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"

namespace torch_tpu {

// aten::logaddexp.out: log(exp(self) + exp(other)). The functional
// aten::logaddexp is a CompositeExplicitAutograd op that calls this.
at::Tensor& AtenLogaddexpOut(const at::Tensor& self, const at::Tensor& other,
                             at::Tensor& out);

// aten::logaddexp2.out: log2(2^self + 2^other). The functional
// aten::logaddexp2 is a CompositeExplicitAutograd op that calls this.
at::Tensor& AtenLogaddexp2Out(const at::Tensor& self, const at::Tensor& other,
                              at::Tensor& out);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_LOGADDEXP_LOGADDEXP_ATEN_KERNELS_H_
