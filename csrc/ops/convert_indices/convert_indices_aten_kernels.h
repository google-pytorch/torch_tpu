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

#ifndef TORCH_TPU_CSRC_OPS_CONVERT_INDICES_CONVERT_INDICES_ATEN_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_CONVERT_INDICES_CONVERT_INDICES_ATEN_KERNELS_H_

#include <cstdint>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"

namespace torch_tpu {

at::Tensor& AtenConvertIndicesFromCooToCsrOut(const at::Tensor& self,
                                              int64_t size, bool out_int32,
                                              at::Tensor& out);

at::Tensor& AtenConvertIndicesFromCsrToCooOut(const at::Tensor& crow_indices,
                                              const at::Tensor& col_indices,
                                              bool out_int32, bool transpose,
                                              at::Tensor& out);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_CONVERT_INDICES_CONVERT_INDICES_ATEN_KERNELS_H_
