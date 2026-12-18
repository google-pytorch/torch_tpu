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

#ifndef TORCH_TPU_CSRC_OPS_REDUCTIONS_NANSUM_ATEN_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_REDUCTIONS_NANSUM_ATEN_KERNELS_H_

#include <cstdint>
#include <optional>

#include "ATen/core/TensorBody.h"
#include "c10/util/OptionalArrayRef.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

// aten::nansum: sum that treats NaN as zero.
at::Tensor AtenNansum(const at::Tensor& self,
                      c10::OptionalArrayRef<int64_t> dim, bool keep_dim,
                      std::optional<c10::ScalarType> dtype);

// aten::nansum.out
at::Tensor& AtenNansumOut(const at::Tensor& self,
                          c10::OptionalArrayRef<int64_t> dim, bool keep_dim,
                          std::optional<c10::ScalarType> dtype,
                          at::Tensor& out);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_REDUCTIONS_NANSUM_ATEN_KERNELS_H_
