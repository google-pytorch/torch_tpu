/*
 * Copyright 2025 Google LLC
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

#ifndef TORCH_TPU_CSRC_COMMON_UTILS_H_
#define TORCH_TPU_CSRC_COMMON_UTILS_H_

// Generic utilities for torch_tpu.

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/algorithm/container.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "c10/util/ArrayRef.h"
#include "c10/util/DimVector.h"
#include "csrc/common/dimension_types.h"
#include "llvm/ADT/ArrayRef.h"

// 1 if this is a Google-internal version of torch_tpu. Otherwise 0.
#ifndef TT_IS_INTERNAL_TORCH_TPU
#define TT_IS_INTERNAL_TORCH_TPU 0
#endif

namespace torch_tpu {

// always_false_v<T> is always false.
//
// This is useful for static_assert(always_false_v<T>, ...) to trigger the
// compiler to generate an error message about type T.
template <typename T>
inline constexpr bool always_false_v = false;

// Returns a copy of the array of integers.
[[nodiscard]] inline SmallInt64Vector CopyIntVector(at::IntArrayRef ints) {
  return SmallInt64Vector(ints.begin(), ints.end());
}
[[nodiscard]] inline SmallInt64Vector CopyIntVector(
    const c10::DimVector& ints) {
  return SmallInt64Vector(ints.begin(), ints.end());
}
[[nodiscard]] inline SmallInt64Vector CopyIntVector(
    absl::Span<const int64_t> ints) {
  return SmallInt64Vector(ints.begin(), ints.end());
}
[[nodiscard]] inline SmallInt64Vector CopyIntVector(
    llvm::ArrayRef<int64_t> ints) {
  return SmallInt64Vector(ints.begin(), ints.end());
}
[[nodiscard]] inline SmallInt64Vector CopyIntVector(
    const std::vector<int64_t>& ints  // INT_VEC_OK
) {
  return SmallInt64Vector(ints.begin(), ints.end());
}

// Log a very long string as multiple lines. This is to work around ABSL_LOG's
// limitation on a maximum line length.
void LogLines(std::string_view s);

// Format percentage.
std::string PercAsStr(uint64_t num, uint64_t den);

// Filter indices [0, until] using the given `predicate`.
template <typename Predicate>
Indices FilterIndices(size_t until, const Predicate& predicate) {
  Indices indices(until, 0);

  absl::c_iota(indices, 0);
  // Move indices where `predicate(i)` is `true`, first.
  auto filtered_indices_end = absl::c_stable_partition(indices, predicate);
  // Remove all indices after the last `true` index.
  indices.erase(filtered_indices_end, indices.end());

  return indices;
}

// Does the given tensor have a trivial and standard layout in memory.
bool TensorHasTrivialLayout(const at::Tensor& tensor);

// Returns whether the tensor layout matches standard row-major contiguous
// strides with zero storage offset.
[[nodiscard]] bool IsStandardContiguousLayout(absl::Span<const int64_t> shape,
                                              absl::Span<const int64_t> stride,
                                              int64_t storage_offset);

// Returns whether `storage_offset` is zero and every element of a tensor with
// the given layout maps to the same memory offset as in the standard contiguous
// layout of `shape`, i.e. the strides differ at most along size-1 dimensions
// (or `shape` has no elements).
[[nodiscard]] bool IsPhysicallyContiguousLayout(
    absl::Span<const int64_t> shape, absl::Span<const int64_t> stride,
    int64_t storage_offset);

// Returns the packed (stride-1) dimension index for a `float4_e2m1fn_x2`
// tensor layout, or -1 if no valid packed dimension exists.
[[nodiscard]] int64_t FindFp4PackedDim(absl::Span<const int64_t> sizes,
                                       absl::Span<const int64_t> strides);

// Returns whether a tensor of `dtype` and `shape` with source layout
// (`src_stride`, `src_storage_offset`) can be reinterpreted as having
// (`dst_stride`, `dst_storage_offset`) via metadata-only stride updates (no
// data copy or buffer allocation). Both layouts must be physically contiguous
// with zero storage offset, and for `float4_e2m1fn_x2` the packed (stride-1)
// dimension must be valid and unchanged.
[[nodiscard]] bool CanRestrideMetadataOnly(at::ScalarType dtype,
                                           absl::Span<const int64_t> shape,
                                           absl::Span<const int64_t> src_stride,
                                           int64_t src_storage_offset,
                                           absl::Span<const int64_t> dst_stride,
                                           int64_t dst_storage_offset);

// Same as `CanRestrideMetadataOnly` when the source tensor has the standard
// row-major contiguous layout with zero storage offset (e.g. a freshly
// allocated PJRT output buffer).
[[nodiscard]] bool CanRestrideContiguousMetadataOnly(
    at::ScalarType dtype, absl::Span<const int64_t> shape,
    absl::Span<const int64_t> dst_stride, int64_t dst_storage_offset);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_UTILS_H_
