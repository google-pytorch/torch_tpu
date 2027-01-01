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

#include "csrc/common/layout_utils.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/algorithm/container.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/pjrt/pjrt_state.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "torch/headeronly/core/ScalarType.h"
#include "xla/layout.h"
#include "xla/util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

int64_t FindFp4PackedDim(const at::Tensor& tensor) {
  const int64_t rank = tensor.dim();
  if (rank == 0) {
    return -1;
  }
  if (tensor.stride(rank - 1) != 1) {
    for (int64_t d = 0; d < rank - 1; ++d) {
      if (tensor.stride(d) == 1 && tensor.size(d) > 1) {
        return d;
      }
    }
    return -1;
  }
  if (tensor.size(rank - 1) == 1) {
    return rank - 1;
  }
  for (int64_t d = 0; d < rank - 1; ++d) {
    if (tensor.size(d) == 1 && tensor.stride(d) == 1) {
      return d;
    }
  }
  return rank - 1;
}

// Applies any overrides from `shape.layout()` onto `layout`.
void ApplyCustomLayout(const Shape& shape, xla::Layout& layout) {
  if (!shape.layout().has_value()) {
    return;
  }
  const CustomLayout& custom_layout = *shape.layout();
  if (!custom_layout.minor_to_major.empty()) {
    *layout.mutable_minor_to_major() =
        xla::DimensionVector(custom_layout.minor_to_major.begin(),
                             custom_layout.minor_to_major.end());
  }
  // Dynamic on-device buffers have physical tiling determined by their upper
  // bounds rather than their runtime logical dimensions, so static custom
  // tiles do not apply.
  if (!shape.on_device_shape_is_dynamic() && !custom_layout.tiles.empty()) {
    layout.clear_tiles();
    for (const Indices& tile_dims : custom_layout.tiles) {
      layout.mutable_tiles()->emplace_back(tile_dims);
    }
  }
  if (custom_layout.element_size_in_bits != 0 &&
      custom_layout.element_size_in_bits !=
          XlaEquivalentBitwidth(shape.dtype())) {
    layout.set_element_size_in_bits(custom_layout.element_size_in_bits);
  }
}

}  // namespace

absl::StatusOr<TpuLayout> ResolveTpuLayout(const at::Tensor& tensor) {
  const auto scalar_type = tensor.scalar_type();
  TT_ASSIGN_OR_RETURN(const auto dtype,
                      ConvertTo<mlir::ElementType>(scalar_type));

  Dimensions sizes = CopyIntVector(tensor.sizes());
  Strides strides = CopyIntVector(tensor.strides());
  int64_t offset = tensor.storage_offset();

  if (scalar_type == at::kFloat4_e2m1fn_x2) {
    // FP4 values are packed 2-per-byte in PyTorch storage (represented by the
    // float4_e2m1fn_x2 dtype). For StableHLO, we need to expose the layout
    // in terms of individual unpacked FP4 elements.
    //
    // 1. Double the size of the packed (stride-1) dimension because each
    //    packed element contains 2 FP4 values.
    // 2. Double the strides of all other dimensions to maintain correct
    //    element offsets now that the packed dimension size has doubled.
    // 3. Double the storage offset to convert it from packed element offset
    //    to unpacked element offset.
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=PyTorch core rejects 0D FP4 tensors
                   // generally on all devices.
        !sizes.empty(), error::kInvalidArgument)
        << "expected float4_e2m1fn_x2 tensors to be at least 1D, "
           "got 0D";
    const int64_t packed_dim = FindFp4PackedDim(tensor);
    TT_RET_CHECK(packed_dim >= 0, error::kInvalidArgument)
        << "expected packed dimension to be contiguous (stride 1) for "
           "float4_e2m1fn_x2 view, got strides "
        << ToString(strides);
    TT_ASSIGN_OR_RETURN(sizes[packed_dim], SafeMultiply(sizes[packed_dim], 2));
    for (size_t i = 0; i < strides.size(); ++i) {
      if (static_cast<int64_t>(i) != packed_dim) {
        TT_ASSIGN_OR_RETURN(strides[i], SafeMultiply(strides[i], 2));
      }
    }
    TT_ASSIGN_OR_RETURN(offset, SafeMultiply(offset, 2));
    return TpuLayout{std::move(sizes), std::move(strides), offset, dtype,
                     packed_dim};
  }
  return TpuLayout{std::move(sizes), std::move(strides), offset, dtype};
}

absl::StatusOr<int64_t> UnpackedContractingSize(const at::Tensor& tensor,
                                                const int64_t dim) {
  if (tensor.scalar_type() == at::kFloat4_e2m1fn_x2) {
    return SafeMultiply(tensor.size(dim), int64_t{2});
  }
  return tensor.size(dim);
}

absl::Status ValidateFp4KPacked(const at::Tensor& tensor,
                                const std::string_view name,
                                const int64_t k_dim,
                                const EmptyFp4Policy empty_policy) {
  if (tensor.scalar_type() != at::kFloat4_e2m1fn_x2 ||
      (empty_policy == EmptyFp4Policy::kAllow && tensor.numel() == 0)) {
    return absl::OkStatus();
  }
  TT_ASSIGN_OR_RETURN(const TpuLayout layout, ResolveTpuLayout(tensor));
  TT_ASSIGN_OR_RETURN(const int64_t wrapped_k_dim,
                      SafeWrapDim(k_dim, tensor.dim()));
  Dimensions expected_unpacked = CopyIntVector(tensor.sizes());
  TT_ASSIGN_OR_RETURN(
      expected_unpacked[wrapped_k_dim],
      SafeMultiply(expected_unpacked[wrapped_k_dim], int64_t{2}));
  TT_RET_CHECK(layout.sizes == expected_unpacked, error::kInvalidArgument)
      << "expected float4_e2m1fn_x2 " << name
      << " to be packed along contraction dimension " << wrapped_k_dim
      << " (unpacked shape " << ToString(expected_unpacked) << "), got "
      << ToString(layout.sizes);
  return absl::OkStatus();
}

absl::Status ValidateFp4OutputShape(const at::ScalarType target_scalar_type,
                                    const int64_t n) {
  if (target_scalar_type == at::kFloat4_e2m1fn_x2) {
    TT_RET_CHECK(n % 2 == 0, error::kInvalidArgument)
        << "expected even column size for float4_e2m1fn_x2 output, got " << n;
  }
  return absl::OkStatus();
}

absl::StatusOr<std::vector<xla::Layout>> ResolveXlaLayouts(
    absl::Span<const Shape> shapes) {
  if (shapes.empty()) {
    return std::vector<xla::Layout>{};
  }
  std::vector<xla::Layout> layouts;
  layouts.reserve(shapes.size());
  for (const Shape& shape : shapes) {
    TT_ASSIGN_OR_RETURN(
        xla::Layout layout,
        WrapXlaError(PjrtBackend::GetInstance().GetDefaultLayout(
                         ConvertTo<xla::PrimitiveType>(shape.dtype()),
                         shape.dimensions()),
                     /*context=*/"failed to get default layout"));
    ApplyCustomLayout(shape, layout);
    layouts.push_back(std::move(layout));
  }
  return layouts;
}

absl::StatusOr<std::optional<CustomLayout>>
ExtractCustomLayoutIfDifferentFromDefault(const Shape& shape) {
  if (!shape.layout().has_value()) {
    return std::nullopt;
  }
  TT_ASSIGN_OR_RETURN(
      const xla::Layout default_layout,
      WrapXlaError(
          PjrtBackend::GetInstance().GetDefaultLayout(
              ConvertTo<xla::PrimitiveType>(shape.dtype()), shape.dimensions()),
          /*context=*/"failed to get default layout"));
  xla::Layout resolved_layout = default_layout;
  ApplyCustomLayout(shape, resolved_layout);
  if (resolved_layout == default_layout) {
    return std::nullopt;
  }
  ABSL_VLOG(3) << "[ExtractCustomLayoutIfDifferentFromDefault] Layout "
               << resolved_layout.ToString()
               << " differs from PjRT default layout "
               << default_layout.ToString() << " for shape ("
               << ToString(shape.dimensions()) << ")";
  CustomLayout result = *shape.layout();
  if (shape.on_device_shape_is_dynamic()) {
    // Dynamic on-device buffers (e.g. outputs of compiled models with bounded
    // dynamism) have physical tiling determined by their upper bounds rather
    // than their runtime logical dimensions. Propagate minor_to_major but omit
    // tiling so downstream eager kernels do not force static tile padding onto
    // the dynamic buffer.
    result.tiles.clear();
  }
  return result;
}

absl::Status ValidateLayoutTilingAndElementSize(const xla::Layout& layout,
                                                const int64_t rank) {
  // Each tile level splits its tiled dimensions into (outer, inner), expanding
  // the tiled rank; 0D scalars are left-padded to rank 1 for tiling in XLA.
  int64_t tiled_rank = std::max<int64_t>(rank, 1);
  for (const xla::Tile& tile : layout.tiles()) {
    const absl::Span<const int64_t> tile_dims = tile.dimensions();
    const int64_t tile_rank = static_cast<int64_t>(tile_dims.size());
    TT_RET_CHECK(tile_rank >= 1 && tile_rank <= tiled_rank,
                 error::kInvalidArgument)
        << "expected tile of the TpuLayout to have "
        << (tiled_rank == 1
                ? "1 dimension"
                : absl::StrCat("between 1 and ", tiled_rank, " dimensions"))
        << ", got tile " << ToString(tile_dims);
    for (const int64_t tile_dim : tile_dims) {
      TT_RET_CHECK(tile_dim > 0 || tile_dim == xla::Tile::kCombineDimension ||
                       tile_dim == xla::Tile::kMatchDimension,
                   error::kInvalidArgument)
          << "expected tile dimensions of the TpuLayout to be > 0, got tile "
          << ToString(tile_dims);
    }
    tiled_rank += tile_rank;
  }
  TT_RET_CHECK(layout.element_size_in_bits() >= 0, error::kInvalidArgument)
      << "expected element_size_in_bits of the TpuLayout to be >= 0, got "
      << layout.element_size_in_bits();
  return absl::OkStatus();
}

bool IsPhysicallyContiguousLayout(const at::IntArrayRef shape,
                                  const at::IntArrayRef stride,
                                  const int64_t storage_offset) {
  if (storage_offset != 0 || shape.size() != stride.size()) {
    return false;
  }
  if (absl::c_linear_search(shape, 0)) {
    return true;
  }
  int64_t expected_stride = 1;
  for (int i = static_cast<int>(shape.size()) - 1; i >= 0; --i) {
    if (shape[i] > 1 && stride[i] != expected_stride) {
      return false;
    }
    expected_stride *= std::max<int64_t>(shape[i], 1);
  }
  return true;
}

}  // namespace torch_tpu
