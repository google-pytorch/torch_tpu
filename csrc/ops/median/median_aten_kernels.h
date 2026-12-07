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

#ifndef TORCH_TPU_CSRC_OPS_MEDIAN_MEDIAN_ATEN_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_MEDIAN_MEDIAN_ATEN_KERNELS_H_

#include <cstdint>
#include <tuple>

#include "ATen/core/ATen_fwd.h"

namespace torch_tpu {

// ATen kernel for:
//   - aten::median(Tensor self) -> Tensor
[[nodiscard]] at::Tensor AtenMedian(const at::Tensor& self);

// ATen kernel for:
//   - aten::median.dim_values(Tensor self, int dim, bool keepdim=False, *,
//       Tensor(a!) values, Tensor(b!) indices)
//       -> (Tensor(a!) values, Tensor(b!) indices)
std::tuple<at::Tensor&, at::Tensor&> AtenMedianDimValues(const at::Tensor& self,
                                                         int64_t dim,
                                                         bool keepdim,
                                                         at::Tensor& values,
                                                         at::Tensor& indices);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_MEDIAN_MEDIAN_ATEN_KERNELS_H_
