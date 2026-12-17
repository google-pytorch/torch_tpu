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

#include "csrc/internal/mosaic/kiln/core/ref.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <variant>

#include "absl/log/absl_check.h"
#include "csrc/internal/mosaic/kiln/core/context.h"
#include "csrc/internal/mosaic/kiln/core/dtype.h"
#include "csrc/internal/mosaic/kiln/core/index_arg.h"
#include "csrc/internal/mosaic/kiln/core/mlir_utils.h"
#include "csrc/internal/mosaic/kiln/core/scalar.h"
#include "csrc/internal/mosaic/kiln/core/shape.h"
#include "csrc/internal/mosaic/kiln/core/specs.h"
#include "csrc/internal/mosaic/kiln/core/tile.h"
#include "csrc/internal/mosaic/kiln/core/value_handle.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Casting.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/Dialect/Vector/IR/VectorOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/ValueRange.h"
#include "xla/mosaic/dialect/tpu/tpu_dialect.h"

namespace torch_tpu::kiln {
namespace {

namespace arith = mlir::arith;
namespace memref = mlir::memref;
namespace tpu = mlir::tpu;
namespace vector = mlir::vector;

llvm::SmallVector<mlir::Value> ZeroIndices(mlir::ImplicitLocOpBuilder& b,
                                           int64_t rank) {
  mlir::Value zero = arith::ConstantOp::create(b, b.getIndexAttr(0));
  return llvm::SmallVector<mlir::Value>(rank, zero);
}

int64_t ResolveSliceDimSize(const internal::DimDesc& spec, int64_t source_dim) {
  if (spec.kind == internal::DimDesc::Kind::kAll) {
    return source_dim;
  }
  if (spec.size.IsInt()) {
    ABSL_CHECK_NE(spec.size.AsInt(), kDynamic)  // CRASH_OK
        << "Slice size cannot be kDynamic; pass a runtime Scalar size or use "
           "all";
  }
  internal::ValidateI32IndexArg(spec.size, internal::IndexBounds::kPositive,
                                "Slice size");
  if (!spec.size.IsInt()) {
    return kDynamic;
  }
  const int64_t sz = spec.size.AsInt();
  if (source_dim != kDynamic) {
    ABSL_CHECK_LE(sz, source_dim)  // CRASH_OK
        << "Slice size must be less than or equal to the dimension size";
  }
  return sz;
}

void ValidateSliceDimOffset(const internal::DimDesc& spec, int64_t source_dim,
                            int64_t slice_size) {
  internal::ValidateI32IndexArg(
      spec.offset, internal::IndexBounds::kNonNegative, "Slice offset");
  if (!spec.offset.IsInt()) {
    return;
  }
  if (source_dim != kDynamic && slice_size != kDynamic) {
    ABSL_CHECK_LE(spec.offset.AsInt(), source_dim - slice_size)  // CRASH_OK
        << "Slice offset + size must not exceed dimension size";
  }
}

bool IsIdentitySliceDim(const internal::DimDesc& spec, int64_t source_dim,
                        int64_t slice_size) {
  if (!spec.offset.IsInt() || spec.offset.AsInt() != 0) {
    return false;
  }
  return spec.kind == internal::DimDesc::Kind::kAll ||
         (slice_size != kDynamic && slice_size == source_dim);
}

mlir::Value EmitMemRefSlice(mlir::ImplicitLocOpBuilder& b, mlir::Value source,
                            llvm::ArrayRef<internal::DimDesc> dims,
                            llvm::ArrayRef<int64_t> sliced_shape) {
  auto base_type = llvm::cast<mlir::MemRefType>(source.getType());
  const int64_t rank = sliced_shape.size();
  llvm::SmallVector<mlir::Value, 4> base_indices;
  base_indices.reserve(rank);
  llvm::SmallVector<mlir::Value> dynamic_sizes;
  for (int64_t d = 0; d < rank; ++d) {
    const internal::DimDesc spec =
        d < dims.size() ? dims[d] : internal::DimDesc::From(all);
    base_indices.push_back(internal::unwrap(spec.offset.ToScalar().ToI32()));
    if (sliced_shape[d] != kDynamic) {
      continue;
    }
    if (spec.kind == internal::DimDesc::Kind::kAll) {
      mlir::Value dim_idx = memref::DimOp::create(b, source, d);
      dynamic_sizes.push_back(
          arith::IndexCastOp::create(b, b.getI32Type(), dim_idx));
    } else {
      dynamic_sizes.push_back(internal::unwrap(spec.size.ToScalar().ToI32()));
    }
  }
  auto sliced_type =
      mlir::MemRefType::get(sliced_shape, base_type.getElementType(), nullptr,
                            base_type.getMemorySpace());
  return tpu::MemRefSliceOp::create(b, sliced_type, source, base_indices,
                                    dynamic_sizes);
}

struct ExpandedDims {
  llvm::SmallVector<int64_t, 4> shape_dims;
  llvm::SmallVector<mlir::OpFoldResult, 4> ofrs;
  bool has_dynamic = false;
  int64_t static_product = 1;
};

ExpandedDims ParseExpandedDims(mlir::ImplicitLocOpBuilder& b,
                               llvm::ArrayRef<IndexArg> dims) {
  ExpandedDims parsed;
  parsed.shape_dims.reserve(dims.size());
  parsed.ofrs.reserve(dims.size());
  for (const IndexArg& dim : dims) {
    if (dim.IsInt()) {
      ABSL_CHECK_NE(dim.AsInt(), kDynamic)  // CRASH_OK
          << "Pass a runtime Scalar for dynamic dims in Expand()";
      internal::ValidateI32IndexArg(dim, internal::IndexBounds::kPositive,
                                    "Expand dim");
      parsed.shape_dims.push_back(dim.AsInt());
      parsed.ofrs.push_back(b.getIndexAttr(dim.AsInt()));
      if (!parsed.has_dynamic) {
        parsed.static_product *= dim.AsInt();
      }
      continue;
    }
    parsed.has_dynamic = true;
    parsed.shape_dims.push_back(kDynamic);
    mlir::Value size_i32 = internal::ToValidatedI32Value(
        dim, internal::IndexBounds::kPositive, "Expand dim");
    parsed.ofrs.push_back(
        arith::IndexCastOp::create(b, b.getIndexType(), size_i32).getResult());
  }
  return parsed;
}

}  // namespace

Tile Load(VmemRef src) {
  ABSL_CHECK(src.HasStaticShape())  // CRASH_OK
      << "Load() requires a Ref with a static shape";
  mlir::ImplicitLocOpBuilder& b = internal::CurrentBuilder();
  return internal::wrap<Tile>(
      vector::LoadOp::create(b, internal::ToMlirVectorType(src.shape()),
                             internal::unwrap(src), ZeroIndices(b, src.rank())),
      src.dtype());
}

Tile Load(VmemRef src, llvm::ArrayRef<IndexArg> offsets,
          llvm::ArrayRef<int64_t> sizes) {
  ABSL_CHECK(src.HasStaticShape())  // CRASH_OK
      << "Load() requires a Ref with a static shape";
  const int64_t rank = src.rank();
  ABSL_CHECK_EQ(static_cast<int64_t>(offsets.size()), rank)  // CRASH_OK
      << "Load() requires one offset per ref dimension";
  ABSL_CHECK_EQ(static_cast<int64_t>(sizes.size()), rank)  // CRASH_OK
      << "Load() requires one size per ref dimension";

  mlir::ImplicitLocOpBuilder& b = internal::CurrentBuilder();
  const llvm::ArrayRef<int64_t> src_dims = src.dims();
  llvm::SmallVector<mlir::Value, 4> indices;
  indices.reserve(rank);
  for (int64_t d = 0; d < rank; ++d) {
    ABSL_CHECK_GT(sizes[d], 0)  // CRASH_OK
        << "Load() size must be positive";
    ABSL_CHECK_LE(sizes[d], src_dims[d])  // CRASH_OK
        << "Load() size must not exceed dimension size";
    internal::ValidateI32IndexArg(
        offsets[d], internal::IndexBounds::kNonNegative, "Load offset");
    if (offsets[d].IsInt()) {
      ABSL_CHECK_LE(offsets[d].AsInt(), src_dims[d] - sizes[d])  // CRASH_OK
          << "Load() offset + size must not exceed dimension size";
    }
    indices.push_back(internal::ToIndex(b, offsets[d]));
  }
  return internal::wrap<Tile>(
      vector::LoadOp::create(
          b, internal::ToMlirVectorType(Shape(sizes, src.dtype())),
          internal::unwrap(src), indices),
      src.dtype());
}

Scalar Load(SmemRef src) {
  ABSL_CHECK_EQ(src.rank(), 0)  // CRASH_OK
      << "Load() of a Scalar requires a 0-D ref";
  return internal::wrap<Scalar>(
      memref::LoadOp::create(internal::CurrentBuilder(), internal::unwrap(src),
                             mlir::ValueRange{}),
      src.dtype());
}

void Store(VmemRef dst, Tile value, const StoreOptions& options) {
  ABSL_CHECK(dst.HasStaticShape())  // CRASH_OK
      << "Store() of a Tile requires a Ref with a static shape";
  Tile converted = value.AsType(dst.dtype());
  Tile shaped = converted.ToShape(dst.dims());
  mlir::Value mask_value;
  if (options.mask.has_value()) {
    ABSL_CHECK(options.mask->dtype().IsBool())  // CRASH_OK
        << "Masked Store() requires an i1 mask tile";
    Tile shaped_mask = options.mask->ToShape(dst.dims());
    mask_value = internal::unwrap(shaped_mask);
  }

  mlir::ImplicitLocOpBuilder& b = internal::CurrentBuilder();
  tpu::VectorStoreOp::create(b, internal::unwrap(shaped), internal::unwrap(dst),
                             ZeroIndices(b, dst.rank()), mask_value,
                             /*add=*/false);
}

void Store(SmemRef dst, Scalar value) {
  ABSL_CHECK_EQ(dst.rank(), 0)  // CRASH_OK
      << "Store() of a Scalar requires a 0-D ref";
  memref::StoreOp::create(internal::CurrentBuilder(),
                          internal::unwrap(value.AsType(dst.dtype())),
                          internal::unwrap(dst), mlir::ValueRange{});
}

namespace internal {

RefBase::RefBase(ValueHandle handle, DType dtype)
    : handle_(handle), dtype_(dtype) {
  ABSL_CHECK(  // CRASH_OK
      llvm::isa<mlir::MemRefType>(handle.value().getType()))
      << "Ref must be a memref value";
  CheckElementType(handle, dtype, "Ref");
}

RefBase::RefBase(ValueHandle handle, DType dtype, MemorySpace expected_space)
    : RefBase(handle, dtype) {
  ABSL_CHECK(memory_space() == expected_space)  // CRASH_OK
      << "Ref is in " << memory_space() << " but its type requires "
      << expected_space;
}

llvm::ArrayRef<int64_t> RefBase::dims() const {
  return MemRefTypeOf(*this).getShape();
}

MemorySpace RefBase::memory_space() const {
  auto space = llvm::dyn_cast_or_null<tpu::MemorySpaceAttr>(
      MemRefTypeOf(*this).getMemorySpace());
  ABSL_CHECK(space != nullptr)  // CRASH_OK
      << "Ref is missing a TPU memory space attribute";
  switch (space.getValue()) {
    case tpu::MemorySpace::kVmem:
      return MemorySpace::kVmem;
    case tpu::MemorySpace::kSmem:
      return MemorySpace::kSmem;
    case tpu::MemorySpace::kHbm:
      return MemorySpace::kHbm;
    default:
      ABSL_CHECK(false)  // CRASH_OK
          << "Unsupported TPU memory space in Kiln Ref";
      return MemorySpace::kVmem;
  }
}

int64_t RefBase::rank() const { return MemRefTypeOf(*this).getRank(); }

bool RefBase::HasStaticShape() const {
  return MemRefTypeOf(*this).hasStaticShape();
}

bool RefBase::IsDynamicDim(int64_t axis) const {
  ABSL_CHECK_GE(axis, 0) << "Dimension axis must be non-negative";  // CRASH_OK
  ABSL_CHECK_LT(axis, rank())                                       // CRASH_OK
      << "Dimension axis " << axis << " out of bounds for rank " << rank();
  return MemRefTypeOf(*this).isDynamicDim(axis);
}

Scalar RefBase::Dim(int64_t axis) const {
  if (!IsDynamicDim(axis)) {
    return I32(dims()[axis]);
  }
  mlir::ImplicitLocOpBuilder& b = CurrentBuilder();
  mlir::Value dim_idx = memref::DimOp::create(b, unwrap(*this), axis);
  return wrap<Scalar>(arith::IndexCastOp::create(b, b.getI32Type(), dim_idx),
                      i32);
}

ValueHandle RefBase::AtImpl(llvm::ArrayRef<Indexer> indexers) const {
  llvm::SmallVector<DimDesc, 4> dims;
  for (const Indexer& indexer : indexers) {
    dims.push_back(
        std::visit([](const auto& v) { return DimDesc::From(v); }, indexer));
  }
  return SliceMemRefImpl(handle(), dims);
}

ValueHandle RefBase::BitcastImpl(DType dtype) const {
  for (const DType checked_dtype : {dtype_, dtype}) {
    ABSL_CHECK(!checked_dtype.IsBool() &&  // CRASH_OK
               checked_dtype.GetIntOrFloatBitWidth() <= 32u)
        << "Bitcast() does not support bool (i1) or 64-bit element types";
  }
  const mlir::MemRefType type = MemRefTypeOf(*this);
  llvm::SmallVector<int64_t> shape(type.getShape());
  const int64_t bits = dtype_.GetIntOrFloatBitWidth();
  const int64_t new_bits = dtype.GetIntOrFloatBitWidth();
  if (bits != new_bits) {
    ABSL_CHECK_GE(rank(), 2)  // CRASH_OK
        << "Bitcast() to another bitwidth requires a ref of rank 2 or more";
    const int64_t axis = rank() - 2;
    ABSL_CHECK(!IsDynamicDim(axis))  // CRASH_OK
        << "Bitcast() to another bitwidth requires a static second-minor "
           "dimension";
    ABSL_CHECK_EQ(shape[axis] * bits % new_bits, 0)  // CRASH_OK
        << "Bitcast() requires the second-minor dimension to hold a whole "
           "number of "
        << dtype.ToString() << " rows";
    shape[axis] = shape[axis] * bits / new_bits;
  }
  return ValueHandle(tpu::MemRefBitcastOp::create(
      CurrentBuilder(),
      mlir::MemRefType::get(shape, ToMlirType(dtype), nullptr,
                            type.getMemorySpace()),
      unwrap(*this)));
}

ValueHandle RefBase::CollapseImpl(int64_t start_dim, int64_t end_dim) const {
  const mlir::MemRefType base_type = MemRefTypeOf(*this);
  const llvm::ArrayRef<int64_t> src_shape = base_type.getShape();
  const int64_t src_rank = src_shape.size();
  ABSL_CHECK_GE(start_dim, 0)  // CRASH_OK
      << "Collapse() start_dim must be non-negative";
  ABSL_CHECK_LT(start_dim, end_dim)  // CRASH_OK
      << "Collapse() requires start_dim < end_dim (got [" << start_dim << ", "
      << end_dim << "))";
  ABSL_CHECK_LE(end_dim, src_rank)  // CRASH_OK
      << "Collapse() end_dim " << end_dim << " out of bounds for rank "
      << src_rank;
  if (end_dim - start_dim == 1) {
    return handle_;
  }

  int64_t collapsed_dim = 1;
  mlir::ReassociationIndices collapsed_group;
  collapsed_group.reserve(end_dim - start_dim);
  for (int64_t d = start_dim; d < end_dim; ++d) {
    collapsed_group.push_back(d);
    if (mlir::ShapedType::isDynamic(src_shape[d])) {
      collapsed_dim = kDynamic;
    } else if (!mlir::ShapedType::isDynamic(collapsed_dim)) {
      collapsed_dim *= src_shape[d];
    }
  }

  const int64_t result_rank = src_rank - (end_dim - start_dim) + 1;
  llvm::SmallVector<int64_t, 4> result_shape;
  result_shape.reserve(result_rank);
  llvm::SmallVector<mlir::ReassociationIndices, 4> reassociation;
  reassociation.reserve(result_rank);
  for (int64_t d = 0; d < start_dim; ++d) {
    result_shape.push_back(src_shape[d]);
    reassociation.push_back({d});
  }
  result_shape.push_back(collapsed_dim);
  reassociation.push_back(std::move(collapsed_group));
  for (int64_t d = end_dim; d < src_rank; ++d) {
    result_shape.push_back(src_shape[d]);
    reassociation.push_back({d});
  }

  const mlir::MemRefType result_type =
      mlir::MemRefType::get(result_shape, base_type.getElementType(), nullptr,
                            base_type.getMemorySpace());
  return ValueHandle(
      memref::CollapseShapeOp::create(CurrentBuilder(), result_type,
                                      handle_.value(), reassociation)
          .getResult());
}

ValueHandle RefBase::ExpandImpl(int64_t axis,
                                llvm::ArrayRef<IndexArg> dims) const {
  const mlir::MemRefType base_type = MemRefTypeOf(*this);
  const llvm::ArrayRef<int64_t> src_shape = base_type.getShape();
  const int64_t src_rank = src_shape.size();
  ABSL_CHECK_GE(axis, 0)  // CRASH_OK
      << "Expand() axis must be non-negative";
  ABSL_CHECK_LT(axis, src_rank)  // CRASH_OK
      << "Expand() axis " << axis << " out of bounds for rank " << src_rank;
  ABSL_CHECK(!dims.empty())  // CRASH_OK
      << "Expand() requires at least one dimension";

  mlir::ImplicitLocOpBuilder& b = CurrentBuilder();
  const ExpandedDims expanded = ParseExpandedDims(b, dims);

  const bool src_is_dynamic = mlir::ShapedType::isDynamic(src_shape[axis]);
  if (!src_is_dynamic && !expanded.has_dynamic) {
    ABSL_CHECK_EQ(expanded.static_product, src_shape[axis])  // CRASH_OK
        << "Expand() product of dims (" << expanded.static_product
        << ") must equal dimension " << axis << " size (" << src_shape[axis]
        << ")";
  }

  mlir::Value current = handle_.value();
  // `memref.expand_shape` requires the collapsed source dim to be dynamic iff
  // at least one expanded dim in its group is dynamic.
  if (src_is_dynamic != expanded.has_dynamic) {
    llvm::SmallVector<int64_t, 4> cast_shape(src_shape.begin(),
                                             src_shape.end());
    cast_shape[axis] =
        expanded.has_dynamic ? kDynamic : expanded.static_product;
    const mlir::MemRefType cast_type =
        mlir::MemRefType::get(cast_shape, base_type.getElementType(), nullptr,
                              base_type.getMemorySpace());
    current = memref::CastOp::create(b, cast_type, current);
  }
  if (dims.size() == 1 && !expanded.has_dynamic) {
    return ValueHandle(current);
  }

  const int64_t expanded_rank = static_cast<int64_t>(dims.size());
  const int64_t result_rank = src_rank - 1 + expanded_rank;
  llvm::SmallVector<int64_t, 4> result_shape;
  result_shape.reserve(result_rank);
  llvm::SmallVector<mlir::OpFoldResult, 4> output_shape;
  output_shape.reserve(result_rank);
  llvm::SmallVector<mlir::ReassociationIndices, 4> reassociation;
  reassociation.reserve(src_rank);

  int64_t dst_dim = 0;
  for (int64_t d = 0; d < axis; ++d) {
    reassociation.push_back({dst_dim++});
    result_shape.push_back(src_shape[d]);
    output_shape.push_back(memref::getMixedSize(b, b.getLoc(), current, d));
  }
  mlir::ReassociationIndices expanded_group;
  expanded_group.reserve(expanded_rank);
  for (int64_t k = 0; k < expanded_rank; ++k) {
    expanded_group.push_back(dst_dim++);
    result_shape.push_back(expanded.shape_dims[k]);
    output_shape.push_back(expanded.ofrs[k]);
  }
  reassociation.push_back(std::move(expanded_group));
  for (int64_t d = axis + 1; d < src_rank; ++d) {
    reassociation.push_back({dst_dim++});
    result_shape.push_back(src_shape[d]);
    output_shape.push_back(memref::getMixedSize(b, b.getLoc(), current, d));
  }

  const mlir::MemRefType result_type =
      mlir::MemRefType::get(result_shape, base_type.getElementType(), nullptr,
                            base_type.getMemorySpace());
  return ValueHandle(memref::ExpandShapeOp::create(b, result_type, current,
                                                   reassociation, output_shape)
                         .getResult());
}

ValueHandle SliceMemRefImpl(ValueHandle base, llvm::ArrayRef<DimDesc> dims) {
  mlir::ImplicitLocOpBuilder& b = CurrentBuilder();
  mlir::Value current = base.value();
  auto base_type = llvm::cast<mlir::MemRefType>(current.getType());
  llvm::ArrayRef<int64_t> source_shape = base_type.getShape();
  const int64_t rank = source_shape.size();
  ABSL_CHECK_LE(static_cast<int64_t>(dims.size()), rank)  // CRASH_OK
      << "Too many slice indices for rank " << rank;

  llvm::SmallVector<int64_t> sliced_shape;
  llvm::SmallVector<int64_t> squeezed_shape;
  bool is_identity_slice = true;
  for (int64_t d = 0; d < rank; ++d) {
    const DimDesc spec = d < dims.size() ? dims[d] : DimDesc::From(all);
    const int64_t sz = ResolveSliceDimSize(spec, source_shape[d]);
    ValidateSliceDimOffset(spec, source_shape[d], sz);
    is_identity_slice &= IsIdentitySliceDim(spec, source_shape[d], sz);
    sliced_shape.push_back(sz);
    if (spec.kind != DimDesc::Kind::kCollapsed) {
      squeezed_shape.push_back(sz);
    }
  }

  if (!is_identity_slice) {
    current = EmitMemRefSlice(b, current, dims, sliced_shape);
  }

  if (squeezed_shape.size() < sliced_shape.size()) {
    auto squeezed_type =
        mlir::MemRefType::get(squeezed_shape, base_type.getElementType(),
                              nullptr, base_type.getMemorySpace());
    current = tpu::MemRefSqueezeOp::create(b, squeezed_type, current);
  }

  return ValueHandle(current);
}

}  // namespace internal

}  // namespace torch_tpu::kiln
