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

#include "csrc/common/shape.h"

#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "absl/status/statusor.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/utils.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/layout.h"
#include "xla/shape.h"

namespace torch_tpu {

CustomLayout ToCustomLayout(const xla::Layout& xla_layout) {
  CustomLayout layout;
  layout.minor_to_major = CopyIntVector(xla_layout.minor_to_major());
  // Preserve layout tiles so downstream consumers have complete on-device
  // layout information.
  for (const xla::Tile& tile : xla_layout.tiles()) {
    layout.tiles.push_back(CopyIntVector(tile.dimensions()));
  }
  layout.element_size_in_bits = xla_layout.element_size_in_bits();
  return layout;
}

absl::StatusOr<Shape> MakeShape(const xla::Shape& xla_shape) {
  TT_ASSIGN_OR_RETURN(mlir::ElementType result_dtype,
                      ConvertTo<mlir::ElementType>(xla_shape.element_type()));
  Shape shape(CopyIntVector(xla_shape.dimensions()), result_dtype);
  if (xla_shape.has_layout()) {
    CustomLayout layout = ToCustomLayout(xla_shape.layout());
    layout.element_size_in_bits = XlaEquivalentBitwidth(result_dtype);
    shape.set_layout(std::move(layout));
  }
  return shape;
}

xla::Layout ToXlaLayout(const CustomLayout& layout) {
  std::vector<xla::Tile> tiles;
  tiles.reserve(layout.tiles.size());
  for (const Indices& tile_indices : layout.tiles) {
    tiles.push_back(xla::Tile(tile_indices));
  }
  return xla::Layout(layout.minor_to_major, tiles, layout.element_size_in_bits);
}

std::string ToString(const Shape& s) {
  std::ostringstream os;
  for (auto d : s.dimensions()) {
    os << d << "x";
  }
  os << ToString(s.dtype());
  if (!s.dynamic_dimensions().empty()) {
    os << "[";
    for (auto d : s.dynamic_dimensions()) {
      os << d.dimension << ":" << d.lower_bound << ":" << d.upper_bound << ",";
    }
    os << "]";
  }
  return os.str();
}

}  // namespace torch_tpu
