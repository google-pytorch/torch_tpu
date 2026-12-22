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

#include "csrc/common/to_string.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/ivalue_inl.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_format.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "csrc/common/const_tensor.h"
#include "csrc/common/macro_utils.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/Types.h"
#include "torch/csrc/distributed/c10d/Types.hpp"
#include "torch/headeronly/core/Layout.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

// Appends "<key>=<value>" to `fields` unless `value` is an error.
template <typename T>
static void AppendFieldIfOk(std::vector<std::string>& fields,
                            const std::string_view key,
                            const absl::StatusOr<T>& value) {
  if (value.ok()) {
    fields.push_back(absl::StrCat(key, "=", ToString(*value)));
  }
}

std::string ToString(const c10d::AllgatherOptions& options) {
  return absl::StrCat("{asyncOp=", options.asyncOp, "}");
}

std::string ToString(const c10d::BroadcastOptions& options) {
  return absl::StrCat("{rootRank=", options.rootRank,
                      ", rootTensor=", options.rootTensor,
                      ", asyncOp=", options.asyncOp, "}");
}

std::string ToString(const c10d::ScatterOptions& options) {
  return absl::StrCat("{rootRank=", options.rootRank,
                      ", asyncOp=", options.asyncOp, "}");
}

std::string ToString(const c10d::GatherOptions& options) {
  return absl::StrCat("{rootRank=", options.rootRank,
                      ", asyncOp=", options.asyncOp, "}");
}

std::string ToString(const c10d::ReduceScatterOptions& options) {
  return absl::StrCat("{reduceOp=", ToString(options.reduceOp),
                      ", asyncOp=", options.asyncOp, "}");
}

std::string ToString(const c10d::AllToAllOptions& options) {
  return absl::StrCat("{asyncOp=", options.asyncOp, "}");
}

std::string ToString(const c10d::BarrierOptions& options) {
  return absl::StrCat("{device_ids=[", absl::StrJoin(options.device_ids, ", "),
                      "], asyncOp=", options.asyncOp, "}");
}

std::string ToString(c10d::ReduceOp::RedOpType reduce_op_type) {
  switch (reduce_op_type) {
    // go/keep-sorted start
    case c10d::ReduceOp::AVG:
      return "avg";
    case c10d::ReduceOp::BAND:
      return "band";
    case c10d::ReduceOp::BOR:
      return "bor";
    case c10d::ReduceOp::BXOR:
      return "bxor";
    case c10d::ReduceOp::MAX:
      return "max";
    case c10d::ReduceOp::MIN:
      return "min";
    case c10d::ReduceOp::PREMUL_SUM:
      return "premul_sum";
    case c10d::ReduceOp::PRODUCT:
      return "product";
    case c10d::ReduceOp::SUM:
      return "sum";
    case c10d::ReduceOp::UNUSED:
      return "unused";
      // default case not needed, since the switch is exhaustive.
      // go/keep-sorted end
  };
  return absl::StrFormat("enum%d", reduce_op_type);
}

std::string ToString(const ConstTensor& tensor, const std::string_view name) {
  const std::string prefix = name.empty() ? "" : absl::StrCat(name, ": ");
  if (!tensor.defined()) {
    return absl::StrCat(prefix, "undefined");
  }
  // Fields that the tensor doesn't have, e.g. the sizes of a nested tensor, are
  // omitted.
  std::vector<std::string> fields;
  if (tensor.is_nested()) {
    fields.push_back("is_nested=1");
  }
  AppendFieldIfOk(fields, "shape", tensor.sym_sizes());
  const c10::Layout layout = tensor.layout();
  if (layout == c10::kStrided) {
    AppendFieldIfOk(fields, "strides", tensor.sym_strides());
  } else {
    fields.push_back(absl::StrCat("layout=", ToString(layout)));
  }
  fields.push_back(absl::StrCat("numel=", ToString(tensor.sym_numel())));
  fields.push_back(absl::StrCat("dtype=", ToString(tensor.scalar_type())));
  if (const std::optional<c10::Device> device = tensor.device()) {
    fields.push_back(absl::StrCat("device=", ToString(*device)));
  }
  if (tensor.is_sparse() || tensor.is_sparse_compressed()) {
    AppendFieldIfOk(fields, "sparse_dim", tensor.sparse_dim());
    AppendFieldIfOk(fields, "dense_dim", tensor.dense_dim());
    AppendFieldIfOk(fields, "nnz", tensor.sym_nnz());
  }
  if (const std::optional<bool> is_contiguous = tensor.maybe_is_contiguous()) {
    fields.push_back(absl::StrCat("is_contiguous=", *is_contiguous));
  }
  fields.push_back(absl::StrCat("is_cpu=", tensor.is_cpu()));
  fields.push_back(absl::StrCat("is_cuda=", tensor.is_cuda()));
  fields.push_back(absl::StrCat("is_meta=", tensor.is_meta()));
  fields.push_back(absl::StrCat("has_storage=", tensor.has_storage()));
  if (tensor.has_storage()) {
    fields.push_back(
        absl::StrCat("storage_offset=", ToString(tensor.sym_storage_offset())));
  }
  return absl::StrCat(prefix, absl::StrJoin(fields, ", "));
}

std::string ToString(const at::Scalar& scalar, const std::string_view name) {
  std::string result;
  if (!name.empty()) {
    absl::StrAppend(&result, name, ": ");
  }
  if (scalar.isFloatingPoint()) {
    absl::StrAppend(&result, scalar.toDouble());
  } else if (scalar.isIntegral(/*include_bool=*/false)) {
    if (scalar.type() == at::ScalarType::UInt64) {
      absl::StrAppend(&result, scalar.toUInt64());
    } else {
      absl::StrAppend(&result, scalar.toLong());
    }
  } else if (scalar.isBoolean()) {
    absl::StrAppend(&result, scalar.toBool() ? "true" : "false");
  } else if (scalar.isComplex()) {
    absl::StrAppend(&result, ToString(scalar.toComplexDouble()));
  } else {
    absl::StrAppend(&result, "(type: ", static_cast<int32_t>(scalar.type()),
                    ", value: ?)");
  }
  return result;
}

std::string ToString(const c10::IValue& value) {
  if (value.isString()) {
    return value.toStringRef();
  }
  if (value.isTensor()) {
    return ToString(value.toTensor());
  }
  if (value.isInt()) {
    return absl::StrCat(value.toInt());
  }
  if (value.isBool()) {
    return std::string(ToString(value.toBool()));
  }
  if (value.isDouble()) {
    return absl::StrCat(value.toDouble());
  }
  return absl::StrCat("<IValue:", value.type()->str(), ">");
}

std::string_view ToString(const at::ScalarType scalar_type) {
  // See https://docs.pytorch.org/docs/stable/tensor_attributes.html#torch-dtype
  // for the list of supported PyTorch dtype names. When there are aliases (e.g.
  // complex64 -> cfloat), we prefer the name with the explicit width (e.g.
  // complex64).
  switch (scalar_type) {
    // Unsigned ints.
    case at::ScalarType::UInt1:
      return "uint1";
    case at::ScalarType::UInt2:
      return "uint2";
    case at::ScalarType::UInt3:
      return "uint3";
    case at::ScalarType::UInt4:
      return "uint4";
    case at::ScalarType::UInt5:
      return "uint5";
    case at::ScalarType::UInt6:
      return "uint6";
    case at::ScalarType::UInt7:
      return "uint7";
    case at::ScalarType::Byte:
      return "uint8";
    case at::ScalarType::UInt16:
      return "uint16";
    case at::ScalarType::UInt32:
      return "uint32";
    case at::ScalarType::UInt64:
      return "uint64";
    // Signed ints.
    case at::ScalarType::Int1:
      return "int1";
    case at::ScalarType::Int2:
      return "int2";
    case at::ScalarType::Int3:
      return "int3";
    case at::ScalarType::Int4:
      return "int4";
    case at::ScalarType::Int5:
      return "int5";
    case at::ScalarType::Int6:
      return "int6";
    case at::ScalarType::Int7:
      return "int7";
    case at::ScalarType::Char:
      return "int8";
    case at::ScalarType::Short:
      return "int16";
    case at::ScalarType::Int:
      return "int32";
    case at::ScalarType::Long:
      return "int64";
    // Quantized signed ints.
    case at::ScalarType::QInt8:
      return "qint8";
    case at::ScalarType::QInt32:
      return "qint32";
    // Quantized unsigned ints.
    case at::ScalarType::QUInt2x4:
      return "quint2x4";
    case at::ScalarType::QUInt4x2:
      return "quint4x2";
    case at::ScalarType::QUInt8:
      return "quint8";
    // Uninterpreted bits.
    case at::ScalarType::Bits1x8:
      return "bits1x8";
    case at::ScalarType::Bits2x4:
      return "bits2x4";
    case at::ScalarType::Bits4x2:
      return "bits4x2";
    case at::ScalarType::Bits8:
      return "bits8";
    case at::ScalarType::Bits16:
      return "bits16";
    // Floating points.
    case at::ScalarType::Half:
      return "float16";
    case at::ScalarType::BFloat16:
      return "bfloat16";
    case at::ScalarType::Float:
      return "float32";
    case at::ScalarType::Double:
      return "float64";
    // Complex types.
    case at::ScalarType::ComplexFloat:
      return "complex64";
    case at::ScalarType::ComplexDouble:
      return "complex128";
    case at::ScalarType::ComplexHalf:
      return "complex32";
// BComplex32 is not in the released 2.13.0 (its headers report 2.13 but do
// not define it); it lands in 2.14.
#if TT_TORCH_VERSION_GE(2, 14)
    case at::ScalarType::BComplex32:
      return "bcomplex32";
#endif
    // Boolean.
    case at::ScalarType::Bool:
      return "bool";
    // FP8 types: https://docs.pytorch.org/docs/stable/tensor_attributes.html
    case at::ScalarType::Float8_e4m3fn:
      return "float8_e4m3fn";
    case at::ScalarType::Float8_e5m2:
      return "float8_e5m2";
    case at::ScalarType::Float8_e4m3fnuz:
      return "float8_e4m3fnuz";
    case at::ScalarType::Float8_e5m2fnuz:
      return "float8_e5m2fnuz";
    case at::ScalarType::Float8_e8m0fnu:
      return "float8_e8m0fnu";
#if TT_TORCH_VERSION_GE(2, 16)
    case at::ScalarType::Float8_e5m3fnu:
      return "float8_e5m3fnu";
#endif
    case at::ScalarType::Float4_e2m1fn_x2:
      return "float4_e2m1fn_x2";
#if TT_TORCH_VERSION_GE(2, 17)
    case at::ScalarType::Float6_e2m3fn_x4:
      return "float6_e2m3fn_x4";
#endif
    // These cases are listed for completeness but should never be reached.
    case at::ScalarType::Undefined:
      return "<undefined>";
    case at::ScalarType::NumOptions:
      return "<num_options>";
      // Deliberately omitting the default case. We want the compiler to
      // force us to handle all cases explicitly.
  }
}

std::string ToString(const mlir::Type type) {
  std::string str;
  llvm::raw_string_ostream os(str);
  os << type;
  return str;
}

std::string MlirShapeToString(const absl::Span<const int64_t> shape) {
  return absl::StrCat("[",
                      absl::StrJoin(shape, ", ",
                                    [](std::string* out, const int64_t dim) {
                                      if (mlir::ShapedType::isDynamic(dim)) {
                                        absl::StrAppend(out, "dyn");
                                      } else {
                                        absl::StrAppend(out, dim);
                                      }
                                    }),
                      "]");
}

}  // namespace torch_tpu
