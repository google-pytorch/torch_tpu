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

#include "ATen/core/dispatch/Dispatcher.h"
#include "ATen/core/stack.h"
#include "csrc/common/macro_utils.h"

namespace torch_tpu {

#if TT_TORCH_VERSION_GE(2, 16)
// Boxed PrivateUse1 kernels for `aten::_quantize_tensor` and
// `aten::_quantize_tensor_dual`. pytorch/pytorch#208182 appended
// `Tensor[]? precalculated_scale` (and `precalculated_scale_reverse` for dual)
// to the schemas, so a build or runtime may expose 7, 8 or 9 arguments. A boxed
// kernel carries no C++ signature, so PyTorch does not check it against the
// schema during static initialization and the same TorchTPU binary (including
// an OSS wheel glue built against older headers) works with every variant.
// TPU only implements MXFP8, which has no outer scales, so a non-None
// `precalculated_scale*` argument is rejected after the dtype, format, axis
// and swizzle checks, in the same order as upstream's validation.
// TODO(b/599494065): Switch back to unboxed kernels once every supported
// PyTorch pin includes pytorch/pytorch#208182.
void AtenQuantizeTensorBoxed(const c10::OperatorHandle& op,
                             torch::jit::Stack* stack);
void AtenQuantizeTensorDualBoxed(const c10::OperatorHandle& op,
                                 torch::jit::Stack* stack);
#endif

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_QUANTIZE_QUANTIZE_ATEN_KERNELS_H_
