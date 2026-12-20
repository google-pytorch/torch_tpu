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

#include "csrc/common/utils.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <string_view>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/log/absl_log.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_split.h"
#include "absl/types/span.h"
#include "csrc/common/dimension_types.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

// To prevent the log system from truncating the log messages, each
// message shouldn't exceed this number of bytes.
constexpr int kMaxLogMessageSize = 14000;

void LogLines(std::string_view s) {
  // For readability, we split the string to chunks of up to kMaxLogMessageSize
  // bytes and log each chunk separately. This is better than logging line by
  // line because it reduces the number of log message prefixes.
  const std::string_view delimiter = "\n";
  const auto lines = absl::StrSplit(s, delimiter);
  std::string chunk;
  for (const auto& line : lines) {
    if (chunk.size() + delimiter.size() + line.size() >= kMaxLogMessageSize) {
      if (!chunk.empty()) {
        ABSL_LOG(INFO) << chunk;
        chunk.clear();
      }
    }
    if (line.size() > kMaxLogMessageSize) {
      ABSL_LOG(INFO) << line;
      continue;
    }
    absl::StrAppend(&chunk, delimiter, line);
  }
  if (!chunk.empty()) {
    ABSL_LOG(INFO) << chunk;
  }
}

std::string PercAsStr(uint64_t num, uint64_t den) {
  if (den == 0) {
    return "NA";
  }
  auto k = num * 1000 / den;
  return absl::StrCat(k / 10, ".", k % 10, "%");
}

bool TensorHasTrivialLayout(const at::Tensor& tensor) {
  return tensor.is_contiguous() &&
         tensor.sym_storage_offset().expect_int() == 0 &&
         tensor.sym_numel().expect_int() > 0;
}

bool IsStandardContiguousLayout(const absl::Span<const int64_t> shape,
                                const absl::Span<const int64_t> stride,
                                const int64_t storage_offset) {
  if (storage_offset != 0 || shape.size() != stride.size()) {
    return false;
  }
  int64_t expected_stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    if (shape[i] < 0 || stride[i] != expected_stride) {
      return false;
    }
    if (i > 0) {
      const int64_t dim = std::max<int64_t>(shape[i], 1);
      if (dim > 1 &&
          expected_stride > std::numeric_limits<int64_t>::max() / dim) {
        return false;
      }
      expected_stride *= dim;
    }
  }
  return true;
}

bool IsPhysicallyContiguousLayout(const absl::Span<const int64_t> shape,
                                  const absl::Span<const int64_t> stride,
                                  const int64_t storage_offset) {
  if (storage_offset != 0 || shape.size() != stride.size()) {
    return false;
  }
  if (std::any_of(shape.begin(), shape.end(),
                  [](int64_t dim) { return dim < 0; })) {
    return false;
  }
  if (std::any_of(stride.begin(), stride.end(),
                  [](int64_t s) { return s < 0; })) {
    return false;
  }
  if (std::any_of(shape.begin(), shape.end(),
                  [](int64_t dim) { return dim == 0; })) {
    return true;
  }
  int64_t expected_stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    if (shape[i] > 1 && stride[i] != expected_stride) {
      return false;
    }
    if (i > 0) {
      const int64_t dim = shape[i];
      if (dim > 1 &&
          expected_stride > std::numeric_limits<int64_t>::max() / dim) {
        return false;
      }
      expected_stride *= dim;
    }
  }
  return true;
}

int64_t FindFp4PackedDim(const absl::Span<const int64_t> sizes,
                         const absl::Span<const int64_t> strides) {
  const int64_t rank = static_cast<int64_t>(sizes.size());
  if (rank == 0 || strides.size() != sizes.size()) {
    return -1;
  }
  if (strides[rank - 1] != 1) {
    for (int64_t d = 0; d < rank - 1; ++d) {
      if (strides[d] == 1 && sizes[d] > 1) {
        return d;
      }
    }
    return -1;
  }
  if (sizes[rank - 1] == 1) {
    return rank - 1;
  }
  for (int64_t d = 0; d < rank - 1; ++d) {
    if (sizes[d] == 1 && strides[d] == 1) {
      return d;
    }
  }
  return rank - 1;
}

bool CanRestrideMetadataOnly(const at::ScalarType dtype,
                             const absl::Span<const int64_t> shape,
                             const absl::Span<const int64_t> src_stride,
                             const int64_t src_storage_offset,
                             const absl::Span<const int64_t> dst_stride,
                             const int64_t dst_storage_offset) {
  if (!IsPhysicallyContiguousLayout(shape, src_stride, src_storage_offset) ||
      !IsPhysicallyContiguousLayout(shape, dst_stride, dst_storage_offset)) {
    return false;
  }
  if (dtype == at::ScalarType::Float4_e2m1fn_x2) {
    const int64_t src_packed_dim = FindFp4PackedDim(shape, src_stride);
    const int64_t dst_packed_dim = FindFp4PackedDim(shape, dst_stride);
    return src_packed_dim >= 0 && src_packed_dim == dst_packed_dim;
  }
  return true;
}

bool CanRestrideContiguousMetadataOnly(
    const at::ScalarType dtype, const absl::Span<const int64_t> shape,
    const absl::Span<const int64_t> dst_stride,
    const int64_t dst_storage_offset) {
  if (!IsPhysicallyContiguousLayout(shape, dst_stride, dst_storage_offset)) {
    return false;
  }
  if (dtype != at::ScalarType::Float4_e2m1fn_x2) {
    return true;
  }
  Dimensions contiguous_strides(shape.size(), 1);
  int64_t expected_stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    contiguous_strides[i] = expected_stride;
    if (i > 0) {
      const int64_t dim = std::max<int64_t>(shape[i], 1);
      if (dim > 1 &&
          expected_stride > std::numeric_limits<int64_t>::max() / dim) {
        return false;
      }
      expected_stride *= dim;
    }
  }
  return CanRestrideMetadataOnly(dtype, shape, contiguous_strides,
                                 /*src_storage_offset=*/0, dst_stride,
                                 dst_storage_offset);
}

}  // namespace torch_tpu
