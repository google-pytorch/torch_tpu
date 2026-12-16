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

#ifndef TORCH_TPU_CSRC_EXPERIMENTAL_PRECOMPILED_KERNELS_UNIQUE_H_
#define TORCH_TPU_CSRC_EXPERIMENTAL_PRECOMPILED_KERNELS_UNIQUE_H_

#include <vector>

#include "csrc/common/unbounded_dynamic_kernel_registry.h"

namespace torch_tpu {

// Returns the registrations of the unbounded dynamic Kiln kernels for the
// `OpName::kUniqueValuesFromSorted` and `OpName::kUniqueCountsFromSorted`
// graphs with int32, float32, bfloat16, float16, int16, int8, uint8 and bool
// inputs, which compute the value and the length of each run of equal values
// in the sorted input. Floats are equal if they compare equal on TPU: -0.0
// equals +0.0, NaN equals nothing, and float32 and bfloat16 subnormals equal
// zero, while float16 subnormals don't. There is one kernel per graph and input
// dtype for each of XLA's default 1-D input tiles B_in: {1024, 512, 256, 128}
// for 32-bit dtypes, {1024, 512, 256} for 16-bit ones and {1024, 512} for 8-bit
// ones (bool included).
//
// Buffer contract:
// - Input: T[N] of dtype T, sorted in ascending order, in XLA's default 1-D
//   layout: {0:T(B_in)} for 32-bit T, and {0:T(B_in)(128)(P,1)} for 16-bit
//   (P = 2) and 8-bit (P = 4) T, which packs P 128-element rows to a word.
//   1 <= N <= INT32_MAX - 1024. The caller guarantees N >= 1 (`Unique2`
//   returns early for empty inputs), hence U >= 1.
// - Output: T[U] values or S64[U] counts in XLA's default 1-D layout for U,
//   with tile B_out, 1 <= U <= N. It is executed via a donated
//   S32[R,128]{1,0:T(1,128)} view and bitcast back. For values,
//   R = ceil(U/B_out) * (B_out/128) / P, with P = 1 for 32-bit T: each row
//   packs P 128-element rows of values. For counts, R is twice
//   ceil(U/B_out) * (B_out/128): the low words fill rows [0, R/2) and the high
//   words rows [R/2, R).
[[nodiscard]] std::vector<KernelBuilderRegistration>
GetUniqueUnboundedDynamicKernels();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EXPERIMENTAL_PRECOMPILED_KERNELS_UNIQUE_H_
