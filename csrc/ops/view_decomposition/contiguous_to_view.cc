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

#include "csrc/ops/view_decomposition/contiguous_to_view.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/log/absl_log.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/DispatchKey.h"
#include "c10/core/DispatchKeySet.h"
#include "c10/core/ScalarTypeToTypeMeta.h"
#include "c10/core/TensorImpl.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/view_decomposition/decomposition.h"
#include "csrc/ops/view_decomposition/strided_layout.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

namespace {

// Wraps `base_buffer` in an `at::Tensor` with explicit PyTorch sizes, strides,
// and storage offset without assuming packing along the last dimension.
at::Tensor MakeTensorWithLayout(DeviceBufferRef base_buffer,
                                absl::Span<const int64_t> sizes,
                                absl::Span<const int64_t> strides,
                                const int64_t storage_offset) {
  const at::ScalarType dtype =
      ConvertTo<at::ScalarType>(base_buffer.element_type());
  at::Tensor tensor(c10::make_intrusive<c10::TensorImpl>(
      MakeStorage(std::move(base_buffer)),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1),
      c10::scalarTypeToTypeMeta(dtype)));
  tensor.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides,
                                                      storage_offset);
  return tensor;
}

// Helper struct to sort dimensions by stride while preserving the original
// index and size of each dimension.
struct IndexedStridedDim {
  int64_t index;
  int64_t size;
  int64_t stride;
};

// Identifies which dimensions (axes) of a tensor are overlapping, given its
// dimensions and the target strides.
//
// Returns a list of unique indices (0 <= index < dimensions.size()), ordered
// with the dimensions having the smallest strides first.
//
// If dimensions/target_strides imply a non-overlapping view (or a simple
// broadcast), then this will return an empty list.
//
// Precondition: dimensions.size() == target_strides.size() (unchecked).
Indices GetOverlappingAxes(absl::Span<const int64_t> dimensions,
                           absl::Span<const int64_t> target_strides) {
  // Sort the dimensions in descending order of stride (row-major), preserving
  // the original index of each dimension.
  std::vector<IndexedStridedDim> indexed_strided_dims;
  indexed_strided_dims.reserve(dimensions.size());
  for (int64_t index = 0; index < dimensions.size(); ++index) {
    indexed_strided_dims.push_back({.index = index,
                                    .size = dimensions[index],
                                    .stride = target_strides[index]});
  }
  std::sort(indexed_strided_dims.begin(), indexed_strided_dims.end(),
            [](const IndexedStridedDim& lhs, const IndexedStridedDim& rhs) {
              return lhs.stride > rhs.stride;
            });

  // Return value.
  Indices overlapping_indices;

  // If the maximum index to the right of a dimension is greater than or equal
  // to the stride of that dimension, then the dimension is overlapping.
  int64_t max_right_index = 0;

  // Iterate from the back of the sorted list (smallest stride) to the front
  // (largest stride).
  for (auto it = indexed_strided_dims.rbegin();
       it != indexed_strided_dims.rend(); ++it) {
    const auto& indexed_dim = *it;
    // Trivial dimensions are not overlapping, and do not increase the max right
    // index, because (1 - 1) * stride == (size - 1) * 0 == 0.
    if (indexed_dim.size == 1 || indexed_dim.stride == 0) continue;

    if (indexed_dim.stride <= max_right_index) {
      // This dimension is overlapping. It will be sliced to one element at
      // a time, so we don't count it towards the right index.
      overlapping_indices.push_back(indexed_dim.index);
    } else {
      // This dimension is not overlapping. It will be sliced to its full
      // size on each iteration.
      max_right_index += (indexed_dim.size - 1) * indexed_dim.stride;
    }
  }
  if (!overlapping_indices.empty()) {
    ABSL_VLOG(1) << "[ContiguousToView] Found overlapping axes "
                 << ToString(overlapping_indices) << " for dimensions "
                 << ToString(dimensions) << " and target strides "
                 << ToString(target_strides);
  }
  return overlapping_indices;
}

// Returns the shape of the largest non-overlapping window that can be read from
// a contiguous tensor of shape `dimensions`, and written to a tensor with the
// given `target_strides`, factoring in the already-identified
// `overlapping_axes`.
//
// This requires slicing all broadcasted and overlapping dimensions to 1 to
// ensure that no two elements in a window refer to the same element in a view
// tensor with target strides.
Dimensions GetNonOverlappingWindowShape(
    absl::Span<const int64_t> dimensions,
    absl::Span<const int64_t> target_strides, const Indices& overlapping_axes) {
  // Initialize assuming we slice to the entire base shape.
  Dimensions non_overlapping_window_shape = CopyIntVector(dimensions);
  // Slice away any broadcasted dimensions.
  for (int64_t i = 0; i < dimensions.size(); ++i) {
    if (target_strides[i] == 0) {
      non_overlapping_window_shape[i] = 1;
    }
  }
  // Slice away any overlapping dimensions.
  for (const int64_t axis : overlapping_axes) {
    non_overlapping_window_shape[axis] = 1;
  }
  ABSL_VLOG(2) << "[ContiguousToView] Non-overlapping window shape: "
               << ToString(non_overlapping_window_shape) << " for dimensions "
               << ToString(dimensions) << " and target strides "
               << ToString(target_strides);
  return non_overlapping_window_shape;
}

// One window of data that needs to be written to the output tensor.
struct NonOverlappingWindow {
  // The logical values that will be written into the output tensor.
  DeviceBufferRef window_value;
  // The storage offset in the output tensor to write this window to.
  // This also requires knowing the `target_strides` used to compute this
  // window.
  int64_t write_storage_offset;
};

// Returns the full set of non-overlapping windows that can be read from the
// `contiguous_buffer`, and written to a buffer with the given
// `unpacked_strides` and `unpacked_storage_offset`, so that the final tensor
// will have the same logical values as `contiguous_buffer`.
//
// WARNING: Each window is internally non-overlapping, allowing for a
// non-ambiguous write, but 2 different windows may write to the same output
// element. It is expected that all locations in `contiguous_buffer` which are
// overlapping have the same value; if they do not, the result will have a
// "last write wins" behavior.
//
// Precondition: contiguous_buffer.dimensions().size() ==
//               unpacked_strides.size().
absl::StatusOr<std::vector<NonOverlappingWindow>> GetNonOverlappingWindows(
    DeviceBufferRef contiguous_buffer,
    absl::Span<const int64_t> unpacked_strides,
    const int64_t unpacked_storage_offset) {
  const Dimensions unpacked_dims =
      CopyIntVector(contiguous_buffer.dimensions());
  const mlir::ElementType element_type = contiguous_buffer.element_type();
  const Indices overlapping_axes =
      GetOverlappingAxes(unpacked_dims, unpacked_strides);
  const Dimensions non_overlapping_window_shape = GetNonOverlappingWindowShape(
      unpacked_dims, unpacked_strides, overlapping_axes);

  if (overlapping_axes.empty() &&
      non_overlapping_window_shape == unpacked_dims) {
    // Fast path for non-overlapping, non-broadcast views (e.g., transposes and
    // slices): pass the contiguous buffer directly without synthesizing a
    // redundant view op.
    return std::vector<NonOverlappingWindow>{
        {.window_value = std::move(contiguous_buffer),
         .write_storage_offset = unpacked_storage_offset}};
  }

  const Strides read_strides =
      GetStrides(MakeContiguousBaseLayout(unpacked_dims));

  // Keep `contiguous_buffer` pinned across multi-window reads so a
  // `kDeferAndFuse` loop-detection graph break on an earlier window cannot
  // flush it as an unmaterialized `kUsed` intermediate before later windows
  // read it.
  std::optional<PinnedDeviceBufferRef> pin;
  if (!overlapping_axes.empty()) {
    pin.emplace(contiguous_buffer);
  }

  // Iterate over all unique combinations of overlapping element indices.
  std::vector<NonOverlappingWindow> non_overlapping_windows;
  Indices overlapping_elements(overlapping_axes.size(), 0);
  while (true) {
    ABSL_VLOG(3) << "Indexing with " << ToString(overlapping_elements)
                 << " for overlapping axes " << ToString(overlapping_axes);
    int64_t read_storage_offset = 0;
    int64_t write_storage_offset = unpacked_storage_offset;
    for (size_t i = 0; i < overlapping_axes.size(); ++i) {
      const int64_t axis = overlapping_axes[i];
      read_storage_offset += read_strides[axis] * overlapping_elements[i];
      write_storage_offset += unpacked_strides[axis] * overlapping_elements[i];
    }
    const TpuLayout window_layout{
        .sizes = non_overlapping_window_shape,
        .strides = read_strides,
        .storage_offset = read_storage_offset,
        .element_type = element_type,
    };
    ABSL_VLOG(3) << "Reading from window of shape "
                 << ToString(window_layout.sizes) << ", strides "
                 << ToString(window_layout.strides) << ", at offset "
                 << read_storage_offset;
    TT_ASSIGN_OR_RETURN(DeviceBufferRef window_value,
                        CreateViewDeviceBufferRef(
                            contiguous_buffer, window_layout,
                            /*view_is_conj=*/false, DonateBase::kDoNotDonate));
    non_overlapping_windows.push_back(
        NonOverlappingWindow{.window_value = std::move(window_value),
                             .write_storage_offset = write_storage_offset});

    // Advance to the next set of overlapping elements.
    bool done = true;
    for (size_t i = 0; i < overlapping_axes.size(); ++i) {
      const int64_t axis = overlapping_axes[i];
      if (++overlapping_elements[i] < unpacked_dims[axis]) {
        done = false;
        break;
      }
      overlapping_elements[i] = 0;
    }
    if (done) break;
  }
  ABSL_VLOG(1) << "Found " << non_overlapping_windows.size()
               << " non-overlapping windows";
  return non_overlapping_windows;
}

// Repeatedly writes the values of each non-overlapping window into
// `base_buffer`, returning the updated base buffer.
absl::StatusOr<DeviceBufferRef> WriteWindowsToBuffer(
    DeviceBufferRef base_buffer, absl::Span<const int64_t> unpacked_strides,
    std::vector<NonOverlappingWindow> non_overlapping_windows) {
  const mlir::ElementType element_type = base_buffer.element_type();
  for (auto& window : non_overlapping_windows) {
    const TpuLayout write_layout{
        .sizes = CopyIntVector(window.window_value.dimensions()),
        .strides = CopyIntVector(unpacked_strides),
        .storage_offset = window.write_storage_offset,
        .element_type = element_type,
    };
    ABSL_VLOG(3) << "Writing into window of shape "
                 << ToString(write_layout.sizes) << ", strides "
                 << ToString(write_layout.strides) << ", at offset "
                 << write_layout.storage_offset;
    TT_ASSIGN_OR_RETURN(
        base_buffer,
        CreateInverseViewDeviceBufferRef(
            std::move(base_buffer), std::move(window.window_value),
            write_layout, /*view_is_conj=*/false, /*donate_base=*/false));
  }
  return base_buffer;
}

}  // namespace

absl::StatusOr<at::Tensor> ContiguousToView(
    DeviceBufferRef contiguous_buffer, absl::Span<const int64_t> target_strides,
    const int64_t target_storage_offset,
    const std::optional<int64_t> packed_dim) {
  // Check argument validity.
  TT_RET_CHECK(contiguous_buffer.dimensions().size() == target_strides.size(),
               error::kInvalidArgument)
      << "must specify the same number of strides as dimensions in the tensor";
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Callers pass storage_offset from a
                 // validated at::Tensor
      target_storage_offset >= 0, error::kInvalidArgument)
      << "expected target_storage_offset to be >= 0, "
         "got "
      << target_storage_offset;

  const mlir::ElementType element_type = contiguous_buffer.element_type();
  const int64_t packing_factor = TorchPackingFactor(element_type);
  const Dimensions unpacked_dims =
      CopyIntVector(contiguous_buffer.dimensions());
  Dimensions packed_dims = unpacked_dims;
  Strides unpacked_strides = CopyIntVector(target_strides);
  int64_t unpacked_storage_offset = target_storage_offset;

  if (packing_factor > 1) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Callers pass packed_dim from a
                   // validated TpuLayout for packed sub-byte tensors
        packed_dim.has_value() && *packed_dim >= 0 &&
            *packed_dim < static_cast<int64_t>(unpacked_dims.size()) &&
            unpacked_dims[*packed_dim] % packing_factor == 0 &&
            target_strides[*packed_dim] == 1,
        error::kInvalidArgument)
        << "expected valid stride-1 packed_dim for packed dtype "
        << ToString(element_type) << ", got " << ToString(packed_dim);

    const int64_t dim = *packed_dim;
    packed_dims[dim] /= packing_factor;
    for (int64_t& stride : unpacked_strides) {
      TT_ASSIGN_OR_RETURN(stride, SafeMultiply(stride, packing_factor));
    }
    unpacked_strides[dim] = 1;
    TT_ASSIGN_OR_RETURN(unpacked_storage_offset,
                        SafeMultiply(unpacked_storage_offset, packing_factor));
  }

  if (contiguous_buffer.num_elements() == 0) {
    if (packing_factor > 1 && unpacked_dims.back() % packing_factor != 0) {
      TT_ASSIGN_OR_RETURN(contiguous_buffer,
                          CreateZeroSizeDeviceBufferRef({0}, element_type));
    }
    return MakeTensorWithLayout(std::move(contiguous_buffer), packed_dims,
                                target_strides, target_storage_offset);
  }

  if (unpacked_storage_offset == 0 &&
      GetStrides(MakeContiguousBaseLayout(unpacked_dims)) == unpacked_strides) {
    ABSL_VLOG(2) << "[ContiguousToView] Buffer is already contiguous, no op";
    // The target view is a contiguous base. Lift directly into output tensor.
    return MakeTensorWithLayout(std::move(contiguous_buffer), packed_dims,
                                target_strides, target_storage_offset);
  }

  // Create an empty contiguous base buffer to serve as the new storage.
  StridedLayout target_view_layout{
      .storage_offset = unpacked_storage_offset,
  };
  for (size_t i = 0; i < unpacked_dims.size(); ++i) {
    target_view_layout.strided_dims.push_back(
        {.size = unpacked_dims[i], .stride = unpacked_strides[i]});
  }
  TT_ASSIGN_OR_RETURN(Dimensions target_contiguous_base_shape,
                      GetContiguousBaseShape(target_view_layout));
  if (packing_factor > 1 &&
      target_contiguous_base_shape.back() % packing_factor != 0) {
    TT_ASSIGN_OR_RETURN(const int64_t total_elements,
                        NumElements(target_contiguous_base_shape));
    target_contiguous_base_shape = {total_elements};
  }
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef output_base_buffer,
      CreateEmptyDeviceBufferRef(target_contiguous_base_shape, element_type));

  // Get the non-overlapping windows to write to the output buffer.
  // If the output tensor is non-overlapping, or only has simple broadcasts,
  // there will only be one window.
  TT_ASSIGN_OR_RETURN(
      std::vector<NonOverlappingWindow> non_overlapping_windows,
      GetNonOverlappingWindows(std::move(contiguous_buffer), unpacked_strides,
                               unpacked_storage_offset));

  // Write the non-overlapping windows to the output base buffer.
  TT_ASSIGN_OR_RETURN(
      output_base_buffer,
      WriteWindowsToBuffer(std::move(output_base_buffer), unpacked_strides,
                           std::move(non_overlapping_windows)));

  at::Tensor output_tensor =
      MakeTensorWithLayout(std::move(output_base_buffer), packed_dims,
                           target_strides, target_storage_offset);
  ABSL_VLOG(1) << "[ContiguousToView] Successfully created view of shape "
               << ToString(output_tensor.sizes()) << ", strides "
               << ToString(output_tensor.strides()) << ", at offset "
               << output_tensor.storage_offset();
  return output_tensor;
}

}  // namespace torch_tpu
