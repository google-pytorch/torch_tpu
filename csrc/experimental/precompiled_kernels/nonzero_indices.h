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

#ifndef TORCH_TPU_CSRC_EXPERIMENTAL_PRECOMPILED_KERNELS_NONZERO_INDICES_H_
#define TORCH_TPU_CSRC_EXPERIMENTAL_PRECOMPILED_KERNELS_NONZERO_INDICES_H_

#include <vector>

#include "csrc/common/unbounded_dynamic_kernel_registry.h"

namespace torch_tpu {

// Returns the Mosaic nonzero indices kernels, each 1-D to 8-D, for
// registration with `LegacyUnboundedDynamicKernelRegistry`: F32, U8, PRED
// (torch.bool), S32, U32, BF16, F16, S16, U16, then S8. Each is keyed under the
// extentless key of the graphs it serves: nonzero graphs with an input of its
// dtype and rank. The predicate excludes only zeros and negative zeros,
// matching torch.nonzero, except that BF16 subnormals are zero too, as in the
// TPU computation that counts K.
//
// Buffer contracts (all payloads have no dynamic-metadata prefix). The input is
// the only buffer the caller supplies; `Execute` allocates the destination
// itself as the S32[R,128]{1,0:T(1,128)} view the Mosaic kernel was compiled
// against, donates it, and bitcasts the result back to the logical output. The
// detour exists only because Mosaic does not support S64 memrefs; callers never
// see it.
//
// Compatibility (`CompilationCache` excludes bounded-dynamic tensors before
// querying `is_compatible`; checked by `is_compatible` for all ranks): every
// input dimension is in [1, INT32_MAX - 1023], the leading-dimension product
// (for rank >= 3) is at most INT32_MAX, and 1 <= K <= INT32_MAX.
//
// - 2-D kernel: run through `Execute` with the F32[M,N] input and the logical
//   output shape S64[K,2], its executable returns the (row, column) coordinates
//   of the input's nonzero elements, ordered by row, then column.
//   - Input: F32[M,N]{1,0:T(8,128)}.
//   - Output: S64[K,2]{0,1:T(2,128)}, through the view with
//     R = 4 * ceil(K/128); rows [0, R/2) hold interleaved row/col low words,
//     [R/2, R) hold zeroed high words. If K <= 2, XLA's default layout is
//     S64[K,2]{1,0:T(K,128)} instead, through the view with R = 2 * K: rows
//     [0, K) hold one (row, col) pair each in their first two lanes.
// - 1-D kernel: run through `Execute` with the F32[N] input and the logical
//   output shape S64[K,1], its executable returns the indices of the input's
//   nonzero elements in increasing order.
//   - Input: F32[N]{0:T(B)}, one kernel per B in {1024, 512, 256, 128}. XLA's
//     default B is N rounded up to a power of two in [128, 1024].
//   - Output: S64[K,1]{0,1:T(1,128)}, through the view with
//     R = 2 * ceil(K/128); rows [0, R/2) hold the low words, [R/2, R) hold
//     zeroed high words. If K == 1, XLA's default layout is
//     S64[1,1]{1,0:T(1,128)} instead, with the same bytes.
// - N-D kernels, one per rank D in [3, 8]: as the 2-D kernel, with coordinates
//   in row-major order.
//   - Input: F32[...,M,N]{D-1,...,0:T(8,128)}. XLA defaults to another layout
//     if that pads less, e.g. to {2,0,1:T(4,128)} for F32[3,5,5].
//   - Output: S64[K,D]{0,1:T(P,128)}, P = D rounded up to a power of two,
//     through the view with R = 2 * P * ceil(K/128); rows [0, R/2) hold P rows
//     per 128 nonzeros, one per coordinate and then tile padding, [R/2, R)
//     hold zeroed high words. If K <= P, XLA's default layout is
//     S64[K,D]{1,0:T(B,128)} instead, B = K rounded up to a power of two,
//     through the view with R = 2 * B: rows [0, K) hold one coordinate tuple
//     each in their first D lanes.
// - S32 and U32 kernels: as the F32 ones, with S32 or U32 inputs.
// - 16-bit kernels (BF16, F16, S16, U16): as the F32 ones, with inputs in their
//   default layouts, which pack two rows (of 128 elements for rank one) to a
//   word: T[N]{0:T(B)(128)(2,1)} with B in {1024, 512, 256}, XLA's default
//   being N rounded up to a power of two in [256, 1024], and
//   T[...,M,N]{D-1,...,0:T(8,128)(2,1)}. XLA defaults to another layout if that
//   pads less.
// - 8-bit kernels (U8, PRED, S8): as the F32 ones, with
//   inputs in their default layouts, which pack four rows (of 128 elements for
//   rank one) to a word: T[N]{0:T(B)(128)(4,1)} with B in {1024, 512}, XLA's
//   default being 512 if N <= 512, and T[...,M,N]{D-1,...,0:T(8,128)(4,1)}. XLA
//   defaults to another layout if that pads less, e.g. to {1,0:T(32,128)(4,1)}
//   if M is a multiple of 32.
//
// Mosaic kernels are built for F32, S32, U16 and U8; other dtypes reuse one of
// the same width via a layout-preserving HLO bitcast (e.g. U32 to S32, or PRED
// or S8 to U8) and only differ in the bits that make an element nonzero.
// Dtypes that require an unbounded dynamic HLO bitcast are gated on libtpu >=
// 0.0.54.dev20261125 (or in-tree builds).
std::vector<LegacyUnboundedDynamicKernelRegistration>
GetNonzeroUnboundedDynamicKernels();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_EXPERIMENTAL_PRECOMPILED_KERNELS_NONZERO_INDICES_H_
