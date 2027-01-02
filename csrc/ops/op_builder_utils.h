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

#ifndef TORCH_TPU_CSRC_OPS_OP_BUILDER_UTILS_H_
#define TORCH_TPU_CSRC_OPS_OP_BUILDER_UTILS_H_

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "ATen/ExpandUtils.h"
#include "ATen/core/ATen_fwd.h"
#include "absl/base/nullability.h"
#include "absl/functional/any_invocable.h"
#include "absl/log/absl_check.h"
#include "absl/log/log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/util/ArrayRef.h"  // IWYU pragma: keep for at::IntArrayRef
#include "c10/util/Exception.h"
#include "c10/util/Optional.h"
#include "csrc/common/dimension_types.h"  // IWYU pragma: export
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/fixed_size_span.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/ops/python_context.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/ChloBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"
#include "torch/csrc/distributed/c10d/Types.hpp"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

namespace internal {

// Extracts the dimensions from a Tensor or IntArrayRef.
[[nodiscard]] inline at::IntArrayRef GetDims(const at::Tensor& tensor) {
  return tensor.sizes();
}
[[nodiscard]] inline at::IntArrayRef GetDims(const at::Scalar& scalar) {
  return at::IntArrayRef{};
}
[[nodiscard]] inline at::IntArrayRef GetDims(const at::IntArrayRef dims) {
  return dims;
}

// Implements InferSize() for a variable number (>= 2) of arguments.

// The base case:
template <typename Dims1, typename Dims2>
absl::StatusOr<Dimensions> InferSizeImpl(const Dims1& a, const Dims2& b) {
  const at::IntArrayRef dims_a = GetDims(a);
  const at::IntArrayRef dims_b = GetDims(b);
  try {
    return CopyIntVector(at::infer_size(dims_a, dims_b));  // AT_INFER_SIZE_OK
  } catch (const ::c10::Error& e) {
    // at::infer_size() just threw e, whose what() always includes a C++
    // backtrace. We don't want that, as we are already adding the C++
    // backtrace (if requested by the user) when we eventually turn this Status
    // error into a Python exception. Therefore we use
    // what_without_backtrace() via WrapPyTorchError().
    return WrapPyTorchError(
        e, error::kInvalidArgument,
        /* context= */
        absl::StrCat("could not infer broadcast shape for shapes ",
                     ToString(dims_a), " and ", ToString(dims_b)));
  }
}

// The recursive case:
template <typename Dims1, typename Dims2, typename Dims3, typename... Dims>
absl::StatusOr<Dimensions> InferSizeImpl(const Dims1& a, const Dims2& b,
                                         const Dims3& c, const Dims&... rest) {
  TT_ASSIGN_OR_RETURN(const Dimensions first_two, InferSizeImpl(a, b));
  return InferSizeImpl(first_two, c, rest...);
}

}  // namespace internal

// Computes a mutually broadcastable shape for by applying Numpy's broadcasting
// rules to the input dimensions. See
// https://numpy.org/devdocs//user/basics.broadcasting.html#broadcastable-arrays.
//
// InferSize() takes a variable number (>= 2) of arguments. Each argument must
// be a container of int64_t values (it can be a view type like ArrayRef or
// absl::Span) or an at::Tensor.
template <typename... Dims>
absl::StatusOr<Dimensions> InferSize(const Dims&... dims) {
  return internal::InferSizeImpl(dims...);
}

// Sentinel value for the number of inputs/outputs when it is not known at
// compile time.
inline constexpr int kDynamicSize = -1;

namespace internal {

// Traits for defining MlirOpResults.

template <int kNumOutputs>
struct MlirOpResultsTraits {
  static_assert(kNumOutputs >= 1, "An op must produce at least one output.");
  using type = std::array<mlir::MlirOp, kNumOutputs>;
};

template <>
struct MlirOpResultsTraits<1> {
  // No need for an std::array if there's only one output.
  using type = mlir::MlirOp;
};

template <>
struct MlirOpResultsTraits<kDynamicSize> {
  using type = mlir::SmallVector<mlir::MlirOp>;
};

}  // namespace internal

// Result type of an MLIR op builder for the given number of outputs. If
// kNumOutputs is kDynamicSize, the type is DynamicMlirOpResults,
// which can hold an arbitrary number of mlir::MlirOps. If it's 1, the type is
// MlirOp. Otherwise, the result type is an std::array<mlir::MlirOp,
// kNumOutputs>.
template <int kNumOutputs>
using MlirOpResults = internal::MlirOpResultsTraits<kNumOutputs>::type;

// Result type of an MLIR op builder for an arbitrary number of outputs.
// Used for ops whose number of outputs is not known at C++ compile time.
using DynamicMlirOpResults = MlirOpResults<kDynamicSize>;

// Gets the tensor type of the input op. Crashes if the input is not a tensor.
mlir::RankedTensorType GetTensorTypeOrDie(const mlir::MlirOp& input);

// Gets the element type if ranked type, otherwise returns self.
mlir::Type GetElementTypeOrSelf(mlir::Type type);
mlir::Type GetElementTypeOrSelf(mlir::MlirOp type);

// Convert from absl::Span to mlir::ArrayRef for interop with MLIR builder
// methods.
template <typename T>
[[nodiscard]] mlir::ArrayRef<T> AsArrayRef(absl::Span<const T> span) {
  return {span.begin(), span.end()};
}

// DebugStringOptions for enabling/disabling debug info in the debug string.
// With DebugInfo enabled the MLIR will print with all available file-line-col
// location information, this may be verbose.
enum class DebugStringOptions {
  kEnableDebugInfo,
  kDisableDebugInfo,
};

// Returns the dimensions of the value with bounded information if present.
mlir::stablehlo::Dimensions GetDimensions(mlir::Value value);

// Returns the dimensions of the input op with bounded information if present.
mlir::stablehlo::Dimensions GetDimensions(mlir::MlirOp input);

// Returns the static shape of `dims`, with its bounded dynamic dimensions at
// their upper bounds.
Dimensions GetStaticShape(const mlir::stablehlo::Dimensions& dims);

// Returns the static shape of the input op. For bounded dynamic dimensions, the
// upper bound is returned.
Dimensions GetStaticShape(mlir::MlirOp input);

// An operand made static at its upper bounds.
struct StaticAtBounds {
  mlir::MlirOp op;
  // Runtime size of each bounded dimension, nullopt for static dimensions.
  std::vector<std::optional<mlir::MlirOp>> runtime_sizes;
};

// Validates that every bounded dynamic dimension of `op` has an upper bound
// that fits in `int32_t`. Helpers such as `MakeStaticAtBounds` and
// `BuildMaybeSlice` encode upper bounds as `i32` constants.
absl::Status ValidateDynamicBoundsFitInt32(mlir::MlirOp op);

// Makes `input` static at its upper bounds, keeping the runtime sizes of its
// bounded dimensions.
StaticAtBounds MakeStaticAtBounds(mlir::MlirOp input);

// Restores bounded dynamic dimension sizes on `operand` for each non-nullopt
// entry in `runtime_sizes`.
mlir::MlirOp RestoreDynamicDimSizes(
    mlir::MlirOp operand,
    absl::Span<const std::optional<mlir::MlirOp>> runtime_sizes);

// Sets `dim` of `operand` to `get_dimension_size(source_dim) / divisor` when
// `source_dim` is bounded dynamic; returns `operand` unchanged when
// `source_dim` is static. `divisor` must be positive, `source_dim.size` must
// be divisible by `divisor`, and `operand`'s static upper bound along `dim`
// must equal `source_dim.size / divisor`.
mlir::MlirOp SetDividedDynamicDimSize(
    mlir::MlirOp operand, int64_t dim,
    const mlir::stablehlo::DimensionInfo& source_dim, int32_t divisor);

// Slices `input` with static `start_indices`, `limit_indices`, and `strides`,
// preserving bounded dynamism. When `input` has a static shape, calls
// `mlir::stablehlo::Slice` directly; otherwise runs `Slice` at static upper
// bounds and restores bounded dimension sizes from `out_runtime_sizes`.
mlir::MlirOp Slice(
    mlir::MlirOp input, absl::Span<const int64_t> start_indices,
    absl::Span<const int64_t> limit_indices, absl::Span<const int64_t> strides,
    absl::Span<const std::optional<mlir::MlirOp>> out_runtime_sizes);

// Slices `input` at runtime `start_indices` with static `slice_sizes` directly
// via `mlir::stablehlo::DynamicSlice` (without lifting `input` to static upper
// bounds), restoring bounded dynamic dimension sizes for dimensions where the
// full upper bound (> 1) is retained. Dimensions sliced to size 1 (or smaller
// than their upper bound) are left static, matching XLA's DynamicSlice
// dimension inference (note XLA rejects partial slices of size > 1 on bounded
// dimensions).
mlir::MlirOp DynamicSlice(mlir::MlirOp input,
                          absl::Span<const mlir::MlirOp> start_indices,
                          absl::Span<const int64_t> slice_sizes);

// Replaces elements of static `input` at indices >= `runtime_sizes[dim]`
// with `fill_value` across every non-nullopt dimension in `runtime_sizes`.
// `fill_value` may be a scalar tensor or match the shape of `input`.
mlir::MlirOp FillPastRuntimeSizes(
    mlir::MlirOp input, mlir::MlirOp fill_value,
    absl::Span<const std::optional<mlir::MlirOp>> runtime_sizes);

// Returns an I64 scalar start index along `dim` of `operand`.
//
// When `raw_index < 0` and `dim` of `operand` is bounded dynamic, computes
// `max(get_dimension_size(operand, dim) + raw_index, 0)` so negative indices
// resolve against the runtime dimension size rather than the upper bound.
// Otherwise returns a scalar constant with `wrapped_index`.
mlir::MlirOp ResolveDynamicIndex(mlir::MlirOp operand, int64_t dim,
                                 int64_t raw_index, int64_t wrapped_index);

// Slices `operand` along any dimension where its static upper bound exceeds
// `target`'s static upper bound, preserving runtime sizes on dimensions where
// `target` is bounded dynamic and dropping bounds where `target` is static.
//
// Returns `operand` unchanged when every dimension's upper bound is already
// `<= target`'s upper bound.
mlir::MlirOp ClampToTargetBounds(mlir::MlirOp operand, mlir::MlirOp target);

// Computes a deterministic 64-bit fingerprint of `module` for compilation
// cache keys without materializing a full MLIR string on the heap.
//
// Includes `module`'s `dlti` attribute, discardable module attributes, and all
// body operations with full dense constants (never elided), while ignoring
// `loc(...)` debug info and `ModuleOp`'s `sym_name` / `sym_visibility`
// (`Traversal::BuildMlirModule` sets `sym_name` from the Python call site).
// The fingerprint does not depend on MLIR's command-line printer options.
//
// Note: Top-level printing does not serialize external `dialect_resources`
// blobs; TorchTPU currently emits no `dense_resource` attributes.
[[nodiscard]] FingerprintType FingerprintModuleForCacheKey(
    mlir::ModuleOp module);

// Returns the bytecode of the module.
absl::StatusOr<std::string> SerializeBytecode(mlir::ModuleOp module);

// Returns the portable artifact (serialized Versioned StableHLO) of the module.
absl::StatusOr<std::string> SerializePortableArtifact(mlir::ModuleOp module);

// Returns a debugstring of the current operation or module
[[nodiscard]] std::string DebugString(
    mlir::Operation* absl_nonnull op,
    DebugStringOptions opts = DebugStringOptions::kEnableDebugInfo);

[[nodiscard]] inline bool IsBooleanType(mlir::RankedTensorType tensor_type) {
  // Booleans are 1-bit integers.
  return tensor_type.getElementType().isInteger(1);
}

[[nodiscard]] inline bool IsUnsignedType(mlir::RankedTensorType tensor_type) {
  return tensor_type.getElementType().isUnsignedInteger();
}

[[nodiscard]] inline bool IsFloatType(mlir::RankedTensorType tensor_type) {
  return tensor_type.getElementType().isFloat();
}

[[nodiscard]] inline bool IsComplexType(mlir::RankedTensorType tensor_type) {
  auto complex_type =
      mlir::dyn_cast<mlir::ComplexType>(tensor_type.getElementType());
  return complex_type != nullptr;
}

// Returns the element type of the input op. Requires that the input op is a
// tensor.
absl::StatusOr<mlir::ElementType> GetElementType(mlir::MlirOp op);
mlir::ElementType GetElementTypeOrDie(mlir::MlirOp op);

// Shorthand for `ToElementType -> getElementType`.
absl::StatusOr<mlir::Type> GetMlirType(mlir::MLIRContext& ctx,
                                       mlir::ElementType element_type);

// Temporary helper to ensure that the min finite value matches the
// corresponding XLA type.
// TODO(bbahl): Replace this with GetMinFiniteValueAttr
absl::StatusOr<mlir::DenseElementsAttr> GetVerifiedMinFiniteValue(
    mlir::MlirBuilder& builder, mlir::RankedTensorType constant_tensor_type);

// Returns an attribute for the minimum finite value for a given type, or null
// if the type is not supported. To start a max reduction, use
// GetMaxReductionIdentityAttr instead.
[[nodiscard]] mlir::Attribute GetMinFiniteValueAttr(mlir::Type element_type,
                                                    mlir::OpBuilder& builder);

// Returns an attribute for the maximum finite value for a given type, or null
// if the type is not supported. To start a min reduction, use
// GetMinReductionIdentityAttr instead.
[[nodiscard]] mlir::Attribute GetMaxFiniteValueAttr(mlir::Type element_type,
                                                    mlir::OpBuilder& builder);

// Returns the identity (initial value) of a max reduction over `element_type`:
// -inf for floating-point types that have infinities, and the minimum finite
// value otherwise, as in PyTorch. A max over only -inf then yields -inf.
// Returns null if the type is not supported.
[[nodiscard]] mlir::Attribute GetMaxReductionIdentityAttr(
    mlir::Type element_type, mlir::OpBuilder& builder);

// Returns the identity (initial value) of a min reduction over `element_type`:
// +inf for floating-point types that have infinities, and the maximum finite
// value otherwise, as in PyTorch. A min over only +inf then yields +inf.
// Returns null if the type is not supported.
[[nodiscard]] mlir::Attribute GetMinReductionIdentityAttr(
    mlir::Type element_type, mlir::OpBuilder& builder);

// Returns the maximum representable finite value for a given floating-point
// type as a double. Asserts (ABSL_CHECK) that the type is a floating-point
// type.
[[nodiscard]] double GetMaxFiniteDouble(mlir::Type element_type);

// Returns the minimum representable finite value for a given floating-point
// type as a double. Asserts (ABSL_CHECK) that the type is a floating-point
// type.
[[nodiscard]] double GetMinFiniteDouble(mlir::Type element_type);

// Returns a tensor of shape `shape` with zero elements and the given element
// type. The `shape` must contain at least one dimension of size 0 to produce
// a tensor with 0 elements, otherwise an error is returned. If no shape is
// provided, a 1-dimensional tensor with 0 elements is returned. All dimensions
// in shape must be non-negative.
absl::StatusOr<mlir::MlirOp> MakeZeroSizedTensor(
    mlir::MlirBuilder& builder, mlir::Type element_type,
    mlir::ArrayRef<int64_t> shape = {0});

// Returns a tensor of shape `shape` with zero elements and the given element
// type. The `shape` must contain at least one dimension of size 0 to produce
// a tensor with 0 elements, otherwise an error is returned. If no shape is
// provided, a 1-dimensional tensor with 0 elements is returned. All dimensions
// in shape must be non-negative.
absl::StatusOr<mlir::MlirOp> MakeZeroSizedTensor(
    mlir::MlirBuilder& builder, mlir::ElementType element_type,
    mlir::ArrayRef<int64_t> shape = {0});

// PyTorch Specific constant builders.
// Consider making a separate `literal_utils.h` file if these get more complex.
// Be careful when using this function without specifying an mlir::ElementType,
// as at::Scalar reports its type in the highest precision necessary to hold
// their value category, which might not be what you want.
absl::StatusOr<mlir::MlirOp> MakeConstant(
    mlir::MlirBuilder& builder, const at::Scalar& value,
    c10::optional<mlir::ElementType> element_type_opt = std::nullopt,
    mlir::ArrayRef<int64_t> shape = {});
inline absl::StatusOr<mlir::MlirOp> MakeConstant(
    mlir::MlirBuilder& builder, const at::Scalar& value,
    mlir::ElementType element_type, mlir::ArrayRef<int64_t> shape = {}) {
  return MakeConstant(builder, value, c10::make_optional(element_type), shape);
}

// Creates a constant with the tensor shape and element type.
//
// Prefer `MakeScalarConstant` and `MakeConstantLike` over this method which
// fully support static and bounded programs.
template <typename T>
[[nodiscard]] mlir::MlirOp MakeConstant(mlir::MlirBuilder& builder, T value,
                                        mlir::RankedTensorType tensor_type) {
  return mlir::stablehlo::Constant(builder, makeConstant(value, tensor_type));
}

// Creates a constant with the given shape and element type.
//
// Prefer `MakeScalarConstant` and `MakeConstantLike` over this method which
// fully support static and bounded programs.
template <typename T>
[[nodiscard]] mlir::MlirOp MakeConstant(mlir::MlirBuilder& builder, T value,
                                        mlir::Type element_type,
                                        mlir::ArrayRef<int64_t> shape) {
  auto& ctx = builder.getContext();
  auto const_type = mlir::makeTensorType(ctx, shape, element_type);
  return mlir::stablehlo::Constant(builder,
                                   mlir::makeConstant(value, const_type));
}

// Creates a constant with the given shape and element type.
template <typename T>
[[deprecated(
    "Prefer MakeScalarConstant if shape is empty, or MakeConstantLike "
    "otherwise. These functions fully support static and bounded programs.")]]
[[nodiscard]] mlir::MlirOp
MakeConstant(mlir::MlirBuilder& builder, T value,
             mlir::ElementType element_type, mlir::ArrayRef<int64_t> shape) {
  auto& ctx = builder.getContext();
  auto const_type = mlir::makeTensorType(ctx, shape, element_type);
  return mlir::stablehlo::Constant(builder,
                                   mlir::makeConstant(value, const_type));
}

// Creates a constant with a scalar shape of the given element type.
//
// Prefer this method over `MakeConstant` since the intent more clear and
// scalars are supported in programs with bounded dynamism.
template <typename T>
[[nodiscard]] mlir::MlirOp MakeScalarConstant(mlir::MlirBuilder& builder,
                                              T value,
                                              mlir::Type element_type) {
  auto& ctx = builder.getContext();
  auto const_type = mlir::makeTensorType(ctx, {}, element_type);
  return mlir::stablehlo::Constant(builder,
                                   mlir::makeConstant(value, const_type));
}

template <typename T>
[[nodiscard]] mlir::MlirOp MakeScalarConstant(mlir::MlirBuilder& builder,
                                              T value,
                                              mlir::ElementType element_type) {
  auto& ctx = builder.getContext();
  auto const_type = mlir::makeTensorType(ctx, {}, element_type);
  return mlir::stablehlo::Constant(builder,
                                   mlir::makeConstant(value, const_type));
}

// Creates a constant with the same shape as the input tensor.
//
// If the input tensor has a static shape, the constant is created with the
// same shape.
//
// If the input is bounded dynamic, the input value is created with the padded
// shape of the input tensor then sliced to match the bounded dynamic runtime
// shape of the input tensor.
template <typename T>
[[nodiscard]] mlir::MlirOp MakeConstantLike(
    mlir::MlirOp input, T val, std::optional<mlir::Type> element_type) {
  mlir::MlirBuilder& builder = input.getBuilder();
  auto input_type = GetTensorTypeOrDie(input);
  if (element_type.has_value()) {
    input_type = input_type.clone(GetElementTypeOrSelf(element_type.value()));
  }
  if (input_type.hasStaticShape()) {
    return MakeConstant(builder, val, input_type);
  }

  // Handle bounded dynamism - make scalar constant and use broadcast APIs
  // Make scalar type with no bounds, avoid `clone` since that preserves the
  // bounds, which are invalid since this uses a scalar shape.
  auto scalar_type = mlir::makeTensorType(builder.getContext(), {},
                                          input_type.getElementType());
  auto scalar_elements_attr = mlir::makeConstant(val, scalar_type);
  return mlir::chlo::ConstantLike(input, scalar_elements_attr);
}

template <typename T>
[[nodiscard]] mlir::MlirOp MakeConstantLike(
    mlir::MlirOp input, T val,
    std::optional<mlir::ElementType> element_type = std::nullopt) {
  if (element_type.has_value()) {
    mlir::Type element_type_mlir =
        mlir::getElementType(input.getContext(), element_type.value());
    return MakeConstantLike(input, val, element_type_mlir);
  } else {
    return MakeConstantLike(input, val, std::optional<mlir::Type>());
  }
}

// Returns a constant with the same shape as the input tensor.
//
// If the input tensor has a static shape, the constant is created with the
// same shape.
//
// If the input is bounded dynamic, creates a chlo.constant_like op which
// handles proper padding and slicing to match the bounded dynamic runtime
// shape of the input tensor.
absl::StatusOr<mlir::MlirOp> MakeConstantLike(mlir::MlirOp input,
                                              const at::Scalar& value);

// Returns an i1 mask of the elements that are not zero.
//
// Complex inputs are nonzero iff either the real or imaginary part is nonzero
// (delegated recursively so complex64 inherits the f32 subnormal handling).
//
// For f32 the test is done on the bit pattern (sign bit cleared, so -0.0 stays
// zero) because TPU float comparators flush subnormals to zero, unlike CPU and
// CUDA.
//
// For bf16, TPU flushes subnormals to zero before any op runs (b/562066667),
// while host constant folding does not. Testing only the exponent bits
// (`0x7F80` on the i16 bitcast) keeps host constant folding, TPU execution,
// and the precompiled nonzero kernel consistent on bf16 subnormals and -0.0.
//
// Every other type uses a plain compare, which is already correct: TPU widens
// f16 to f32 on entry, and f16 subnormals are normal f32 values.
mlir::MlirOp GetNonzeroMask(mlir::MlirOp input);

struct RngBitGeneratorResults {
  mlir::MlirOp output_state;
  mlir::MlirOp output;
};

// Generates random bits with static or bounded dynamic shapes.
//
// If output_type has a static shape, generates bits directly via
// stablehlo.rng_bit_generator.
// If output_type has a bounded dynamic shape, generates bits using the static
// upper-bound shape and dynamically slices bounded dimensions to runtime
// logical sizes using shape_reference.
//
// Parameters:
//   rng_input_state: Initial state tensor for the RNG.
//   output_type: RankedTensorType specifying the desired output shape and
//                integer element type.
//   rng_alg: RngAlgorithmAttr (e.g. DEFAULT or PHILOX).
//   shape_reference: Required for dynamic shapes; reference tensor from which
//                    runtime dimension sizes are extracted.
RngBitGeneratorResults RngBitGeneratorLike(
    mlir::MlirOp rng_input_state, mlir::RankedTensorType output_type,
    mlir::stablehlo::RngAlgorithmAttr rng_alg,
    std::optional<mlir::MlirOp> shape_reference = std::nullopt);

// Builds a stablehlo.convolution that also supports bounded dynamic dimensions.
// Takes the same arguments as mlir::stablehlo::Convolution, plus optional
// result_dims.
//
// If lhs, rhs and result_dims have no bounded dynamic dimensions, emits
// stablehlo.convolution with result_type (or the static shape of result_dims if
// given).
//
// Otherwise, only the element type of result_type is used. XLA rejects bounded
// dynamic spatial dimensions on convolutions, so the convolution runs on the
// static upper-bound shapes of lhs and rhs. Every bounded dimension of lhs and
// rhs except the lhs batch dimension has its elements past the runtime size
// zeroed so that they act like zero padding. If result_dims is given, its
// static shape must equal the shape that stablehlo.convolution infers at the
// upper bounds of lhs and rhs, and its bounded dimensions bound the result;
// otherwise, the result shape and its bounded dimensions are inferred from lhs
// and the convolution windows.
//
// Returns a kPythonNotImplementedError if:
// - the lhs batch dimension is bounded dynamic and batch_group_count is not 1,
// - only one of the lhs feature dimension and the rhs input feature dimension
//   is bounded dynamic, or both are bounded dynamic with feature_group_count
//   not 1 or different upper bounds,
// - the rhs output feature dimension is bounded dynamic,
// - a rhs spatial dimension is bounded dynamic and result_dims is not given, or
// - the static shape of result_dims differs from the result shape inferred at
//   the upper bounds of lhs and rhs (e.g. for a bounded dynamic result feature
//   dimension).
absl::StatusOr<mlir::MlirOp> ConvolutionLike(
    mlir::RankedTensorType result_type, mlir::MlirOp lhs, mlir::MlirOp rhs,
    mlir::stablehlo::ConvDimensionNumbersAttr dimension_numbers,
    int64_t feature_group_count, int64_t batch_group_count,
    mlir::DenseI64ArrayAttr window_strides, mlir::DenseIntElementsAttr padding,
    mlir::DenseI64ArrayAttr lhs_dilation, mlir::DenseI64ArrayAttr rhs_dilation,
    mlir::DenseBoolArrayAttr window_reversal, mlir::ArrayAttr precision_config,
    const std::optional<mlir::stablehlo::Dimensions>& result_dims =
        std::nullopt);

// Builds a stablehlo.clamp that also supports bounded dynamic dimensions.
// Takes the same arguments as mlir::stablehlo::Clamp.
//
// If operand has a static shape, emits stablehlo.clamp. Otherwise, min and max
// must have the type of operand, and this emits the equivalent
// stablehlo.maximum and stablehlo.minimum, because stablehlo.clamp infers a
// result type without the bounds of operand.
mlir::MlirOp ClampLike(mlir::MlirOp min, mlir::MlirOp operand,
                       mlir::MlirOp max);

// Returns an mlir::MlirOp representing the number of elements in the input
// tensor with the given element type, only counting the dimensions specified.
// If dims is empty, all dimensions are counted.
//
// If static returns a constant.
// If bounded dynamic, creates a computation to calculate the num elements:
//   i.e. `stablehlo.mul(get_dim_size, cst_dim_size))`
//
mlir::MlirOp GetNumElements(mlir::MlirOp input, mlir::Type element_type,
                            mlir::ArrayRef<int64_t> dims = {});

// Returns the current ModuleOp a builder is operating in.
mlir::ModuleOp GetModuleOp(mlir::MlirBuilder& builder);

absl::StatusOr<mlir::MlirOp> BroadcastIfNeeded(mlir::MlirOp input,
                                               absl::Span<const int64_t> shape);

// Returns a broadcasted version of the input tensor to the target shape.
//
// If the target shape is bounded, input is broadcasted to the padded shape and
// also made bounded.
// If the target shape is unbounded, input is broadcasted to the target shape
// without any bounds.
//
// If broadcast_dimensions is non-empty, broadcasting maps input dimensions
// accordingly instead of NumPy-style broadcasting.
absl::StatusOr<mlir::MlirOp> BroadcastIfNeeded(
    mlir::MlirOp input, mlir::stablehlo::Dimensions shape,
    absl::Span<const int64_t> broadcast_dimensions = {});

// Broadcasts input to target shape, returning an error if the shapes are
// incompatible.
//
// If broadcast_dimensions is non-empty, broadcasting maps input dimensions
// accordingly instead of NumPy-style broadcasting.
absl::StatusOr<mlir::MlirOp> BroadcastIfNeeded(
    mlir::MlirOp input, mlir::MlirOp target,
    absl::Span<const int64_t> broadcast_dimensions = {});

// Generates an Iota tensor with the same shape as the reference op,
// filled with sequential integers along iota_dimension.
//
// Supports both static and dynamic shapes. If reference_op contains bounded
// dynamic dimensions, all dynamic bounds and dimension sizes are propagated
// to the output tensor.
//
// If element_type is null, the element type of the reference op is
// used.
absl::StatusOr<mlir::MlirOp> Iota(mlir::MlirOp reference_op,
                                  int64_t iota_dimension,
                                  mlir::Type element_type = nullptr);

// Reshapes `input` to `output_dims`, handling both static and bounded dynamic
// shapes. Uses `stablehlo.dynamic_reshape` when `output_dims` has multiple
// bounded dynamic dimensions, or when `output_dims` has a single bounded
// dimension and either `input` has a degenerate bounded dimension of upper
// bound 1, `output_dims` does not preserve a single bounded input dimension's
// upper bound and leading-dimension product, or either shape has a size-0
// dimension; uses `stablehlo.reshape` otherwise (including when `output_dims`
// has no bounded dimensions, in which case `stablehlo.reshape` preserves the
// input's dynamic dimension in XLA because `ExportXlaOp` drops MLIR dynamic
// flags — it does not strip dynamism like `MakeStaticAtBounds`). When
// `output_sizes` is provided, it supplies the runtime size of each output
// dimension as an i32 scalar; otherwise runtime sizes are derived from
// `output_dims` (requiring bounded entries to have a valid `boundOp` and
// `boundOpDim >= 0`, as returned by `GetDimensions`).
[[nodiscard]] mlir::MlirOp Reshape(
    mlir::MlirOp input, const mlir::stablehlo::Dimensions& output_dims,
    absl::Span<const mlir::MlirOp> output_sizes = {});

// Unsqueezes the input tensor by inserting a dimension of size 1 at the
// given dimension.
absl::StatusOr<mlir::MlirOp> Unsqueeze(mlir::MlirOp input, int64_t dim);
// Squeezes the input tensor by removing dimensions of size 1.
absl::StatusOr<mlir::MlirOp> Squeeze(mlir::MlirOp input,
                                     absl::Span<const int64_t> dims);

// Flattens the input tensor to a single dimension.
// Supports bounded dynamic flatten.
mlir::MlirOp Flatten(mlir::MlirOp input);

// Applies Numpy's broadcasting rules, if needed. See
// https://numpy.org/devdocs//user/basics.broadcasting.html#broadcastable-arrays

// Applies Numpy's broadcasting rules to a dynamic span of ops, if needed.
absl::StatusOr<std::vector<mlir::MlirOp>> ApplyBroadcastIfNeeded(
    absl::Span<const mlir::MlirOp> ops);

// This overload takes a fixed number of inputs as an std::array, and returns
// the same number of outputs.
template <int kNumInputs>
absl::StatusOr<std::array<mlir::MlirOp, kNumInputs>> ApplyBroadcastIfNeeded(
    std::array<mlir::MlirOp, kNumInputs> ops) {
  static_assert(kNumInputs > 0, "ApplyBroadcastIfNeeded requires >= 1 input");
  TT_ASSIGN_OR_RETURN(std::vector<mlir::MlirOp> broadcasted,
                      ApplyBroadcastIfNeeded(absl::MakeConstSpan(ops)));
  for (int i = 0; i < kNumInputs; ++i) {
    ops[i] = broadcasted[i];
  }
  return std::move(ops);
}

// This overload takes a variable number (>= 2) of inputs, where each input is
// a mlir::MlirOp.
template <typename Op1, typename Op2, typename... Ops>
absl::StatusOr<std::array<mlir::MlirOp, 2 + sizeof...(Ops)>>
ApplyBroadcastIfNeeded(Op1 op1, Op2 op2, Ops... ops) {
  return ApplyBroadcastIfNeeded<2 + sizeof...(Ops)>(
      std::array<mlir::MlirOp, 2 + sizeof...(Ops)>{op1, op2, ops...});
}

absl::StatusOr<mlir::MlirOp> Broadcast(mlir::MlirOp input,
                                       absl::Span<const int64_t> output_dims,
                                       absl::Span<const int64_t> bcast_dims);

// Result structure for `ConvertIfIntegers` containing the two operands after
// conditionally promoting integer types to a target floating-point type.
struct ConvertedOps {
  // The first operand after applying type conversion (if it was an
  // integer/bool).
  mlir::MlirOp op1;
  // The second operand after applying type conversion (if it was an
  // integer/bool).
  mlir::MlirOp op2;
};

// Conditionally converts the element types of two input tensors to the
// provided element type.
//
// Checks for each input is an integer or boolean type. If so, converts it to
// the default PyTorch dtype. This function is typically used to handle
// operations like division, where integer inputs are promoted to floating-point
// in PyTorch to produce floating-point results.
absl::StatusOr<ConvertedOps> ConvertIfIntegers(mlir::MlirOp op1,
                                               mlir::MlirOp op2,
                                               mlir::ElementType target_dtype);

// Conditionally converts the element type of an input tensor to the
// provided element type.
//
// Conversion only happens if the input tensor has an integer or boolean
// element type. If the input tensor is already a floating-point type,
// no conversion is performed.
absl::StatusOr<mlir::MlirOp> ConvertIfInteger(mlir::MlirOp op,
                                              mlir::ElementType target_dtype);

// Converts an operand to `target_type`. Unlike
// `mlir::stablehlo::ConvertElementType`:
// - When converting a non-complex operand to a complex target type
//   (`COMPLEXF32` or `COMPLEXF64`), casts the input to the real component type
//   and constructs the complex value explicitly with a zero imaginary
//   component, avoiding direct `Convert(f64 -> c128)` instructions that fail in
//   `XPrecisionRewriter`.
// - When converting a complex operand to `PRED`, returns `GetNonzeroMask(op)`
//   so elements with non-zero imaginary part evaluate to true.
// - When converting a complex operand to another non-complex target type,
//   extracts `stablehlo::Real(op)` first before converting to `target_type`.
absl::StatusOr<mlir::MlirOp> ComplexSafeConvertElementType(
    mlir::MlirOp op, mlir::ElementType target_type);

// Aliases for op builders with varying numbers of inputs.

// The most general op builder, with zero or more inputs and one or more
// results.
using MlirOpBuilder = absl::AnyInvocable<absl::StatusOr<DynamicMlirOpResults>(
    mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> inputs) const>;

namespace internal {

// Traits for defining NAryMlirOpBuilder.

// The primary template is for the case of kArity >= 2.
template <int kArity, int kNumOutputs>
struct NAryMlirOpBuilderTraits {
  using type = absl::AnyInvocable<absl::StatusOr<MlirOpResults<kNumOutputs>>(
      // No need for an MlirBuilder parameter, as any input MlirOp can provide
      // one.
      FixedSizeSpan<mlir::MlirOp, kArity> inputs) const>;
};

template <int kNumOutputs>
struct NAryMlirOpBuilderTraits<0, kNumOutputs> {
  using type = absl::AnyInvocable<absl::StatusOr<MlirOpResults<kNumOutputs>>(
      // Need a builder parameter as there's no input MlirOp to get one from.
      mlir::MlirBuilder& builder) const>;
};

template <int kNumOutputs>
struct NAryMlirOpBuilderTraits<1, kNumOutputs> {
  using type = absl::AnyInvocable<absl::StatusOr<MlirOpResults<kNumOutputs>>(
      // No need for an MlirBuilder parameter, as the input MlirOp can provide
      // one.
      //
      // Since there's only one input, it's more convenient to pass it as a
      // plain MlirOp instead of a FixedSizeSpan<const MlirOp, 1>.
      mlir::MlirOp input) const>;
};

template <int kNumOutputs>
struct NAryMlirOpBuilderTraits<kDynamicSize, kNumOutputs> {
  using type = absl::AnyInvocable<absl::StatusOr<MlirOpResults<kNumOutputs>>(
      absl::Span<mlir::MlirOp> inputs,
      // Need a builder parameter in case the inputs are empty.
      mlir::MlirBuilder& builder) const>;
};

}  // namespace internal

// An op builder whose number of inputs (the arity) is known at compile time.
// kNumOutputs can be specified if known at compile time, which will enable
// compile-time checking of the number of outputs. If the number of outputs is
// not known at compile time, use kDynamicSize for the kNumOutputs
// template parameter.
template <int kArity, int kNumOutputs = 1>
using NAryMlirOpBuilder =
    internal::NAryMlirOpBuilderTraits<kArity, kNumOutputs>::type;

// Converts an NAryMlirOpBuilder to an MlirOpBuilder, checking that the number
// of inputs is correct at runtime.
template <int kArity, int kNumOutputs>
[[nodiscard]] MlirOpBuilder ToMlirOpBuilder(
    NAryMlirOpBuilder<kArity, kNumOutputs> op_builder) {
  return [op_builder = std::move(op_builder)](mlir::MlirBuilder& builder,
                                              absl::Span<mlir::MlirOp> inputs)
             -> absl::StatusOr<DynamicMlirOpResults> {
    std::optional<MlirOpResults<kNumOutputs>> outputs;
    if constexpr (kArity == kDynamicSize) {
      TT_ASSIGN_OR_RETURN(outputs, op_builder(inputs, builder));
    } else {
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=op_dispatcher.h guarantees
                     // inputs.size() == kArity
          inputs.size() == kArity, error::kInternal)
          << "expected " << kArity << " inputs, got " << inputs.size();
      if constexpr (kArity == 0) {
        TT_ASSIGN_OR_RETURN(outputs, op_builder(builder));
      } else if constexpr (kArity == 1) {
        TT_ASSIGN_OR_RETURN(outputs, op_builder(inputs[0]));
      } else {
        TT_ASSIGN_OR_RETURN(
            outputs, op_builder(FixedSizeSpan<mlir::MlirOp, kArity>(inputs)));
      }
    }
    // The type of op_builder guarantees that outputs has the correct number of
    // elements. The following check is just for catching bugs in the torch_tpu
    // implementation.
    if constexpr (kNumOutputs == 1) {
      return {{*outputs}};  // `outputs` is a single MlirOp.
    } else {
      if constexpr (kNumOutputs != kDynamicSize) {
        ABSL_CHECK_EQ(outputs->size(), kNumOutputs)  // CRASH_OK
            << "expected " << kNumOutputs << " outputs, got "
            << outputs->size();
      }
      return DynamicMlirOpResults(outputs->begin(), outputs->end());
    }
  };
}

// An op builder with zero inputs and one result, for example torch.ones().
using MlirNullaryOpBuilder = absl::AnyInvocable<absl::StatusOr<mlir::MlirOp>(
    mlir::MlirBuilder& builder) const>;

// An op builder with one input and one result, for example torch.abs().
using MlirUnaryOpBuilder =
    absl::AnyInvocable<absl::StatusOr<mlir::MlirOp>(mlir::MlirOp input) const>;

// An op builder with two inputs and one result, for example torch.add().
using MlirBinaryOpBuilder = absl::AnyInvocable<absl::StatusOr<mlir::MlirOp>(
    mlir::MlirOp input1, mlir::MlirOp input2) const>;

// An op builder with three inputs and one result.
using MlirTernaryOpBuilder = absl::AnyInvocable<absl::StatusOr<mlir::MlirOp>(
    mlir::MlirOp, mlir::MlirOp, mlir::MlirOp) const>;

// Builder function for an MLIR-based computation. This is an MlirOpBuilder
// which has been wrapped into a module with a @main function.
using MlirComputationBuilder =
    absl::AnyInvocable<absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>>(
        mlir::MLIRContext& mlir_context) const>;

// Converts an op that returns a tuple of outputs into a vector of outputs.
template <size_t kNumOps>
absl::StatusOr<DynamicMlirOpResults> ToResultVector(
    absl::StatusOr<std::array<mlir::MlirOp, kNumOps>> results) {
  TT_ASSIGN_OR_RETURN(auto results_value, results);
  DynamicMlirOpResults results_vec{results_value.begin(), results_value.end()};
  return results_vec;
}

// Converts a single-output op return value into a vector of outputs,
// or passes an input error unmodified.
absl::StatusOr<DynamicMlirOpResults> ToResultVector(
    absl::StatusOr<mlir::MlirOp> results);

// Computes the NumPy-broadcasted shape of `lhs_dims` and `rhs_dims`,
// preserving bounded dynamic dimension metadata.
absl::StatusOr<mlir::stablehlo::Dimensions> InferBroadcastDimensions(
    absl::Span<const mlir::stablehlo::DimensionInfo> lhs_dims,
    absl::Span<const mlir::stablehlo::DimensionInfo> rhs_dims);

// Describes how a trailing dimension of a batched matrix op's output relates to
// the input matrix's row (`M`, dim `rank - 2`) and column (`N`, dim `rank - 1`)
// dimensions.
enum class MatrixDimKind {
  // Static dimension unchanged from `static_builder`'s output.
  kStatic,
  // Matches the input's row dimension `M` (`rank - 2`).
  kRows,
  // Matches the input's column dimension `N` (`rank - 1`).
  kCols,
  // Matches `min(M, N)`.
  kMinRowsCols,
};

// Controls whether a batched matrix op's output inherits the input's leading
// batch dimensions.
enum class MatrixBatchMode {
  // Prepends the input's batch dimensions (`0..rank-3`) before `trailing_dims`.
  kInheritInputBatch,
  // Omits input batch dimensions, e.g. for fixed-shape outputs such as
  // `mode == "r"`'s `{0}` `Q` tensor.
  kNoBatchDims,
};

// Describes the output shape structure of a batched matrix op passed to
// `RunBatchedMatrixOpAtStaticBounds`. The output rank is
// `(batch_mode == kInheritInputBatch ? input_batch_rank : 0) +
// trailing_dims.size()`, with each trailing dimension restored according to
// its `MatrixDimKind`.
struct MatrixOutputSpec {
  llvm::SmallVector<MatrixDimKind, 2> trailing_dims;
  MatrixBatchMode batch_mode = MatrixBatchMode::kInheritInputBatch;
};

// Runs `static_builder` on `input` (of shape `(B..., M, N)`) made static at its
// upper bounds with out-of-bounds elements zeroed, then restores bounded
// dynamic batch and matrix dimension sizes on each output according to
// `output_specs`. If `input` already has a static shape, calls `static_builder`
// directly.
absl::StatusOr<DynamicMlirOpResults> RunBatchedMatrixOpAtStaticBounds(
    mlir::MlirOp input, absl::Span<const MatrixOutputSpec> output_specs,
    NAryMlirOpBuilder<1, kDynamicSize> static_builder);

template <int kNumOutputs>
absl::StatusOr<MlirOpResults<kNumOutputs>> RunBatchedMatrixOpAtStaticBounds(
    mlir::MlirOp input,
    const std::array<MatrixOutputSpec, kNumOutputs>& output_specs,
    NAryMlirOpBuilder<1, kNumOutputs> static_builder) {
  TT_ASSIGN_OR_RETURN(
      DynamicMlirOpResults dyn_results,
      RunBatchedMatrixOpAtStaticBounds(
          input, output_specs,
          [static_builder =
               std::move(static_builder)](mlir::MlirOp static_input)
              -> absl::StatusOr<DynamicMlirOpResults> {
            TT_ASSIGN_OR_RETURN(MlirOpResults<kNumOutputs> results,
                                static_builder(static_input));
            if constexpr (kNumOutputs == 1) {
              return DynamicMlirOpResults{results};
            } else {
              return DynamicMlirOpResults(results.begin(), results.end());
            }
          }));
  ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
      static_cast<int64_t>(dyn_results.size()), kNumOutputs)
      << "Expected " << kNumOutputs << " outputs, got " << dyn_results.size()
      << ". This is a TorchTPU bug.";
  if constexpr (kNumOutputs == 1) {
    return dyn_results[0];
  } else {
    std::array<mlir::MlirOp, kNumOutputs> out;
    for (int i = 0; i < kNumOutputs; ++i) {
      out[i] = dyn_results[i];
    }
    return out;
  }
}

// Builds a module name from the current Python stack frame.
// In most cases this frame is the one that triggered a materialization.
//
// The module name is of the form "tt_jit_file_L#C#_func_opname" where `file` is
// the filename without extension or path, `L#C#` is the line and column number
// of the current stack frame (the one that triggered the materialization in
// most cases) i.e. L2C4, `func` is the function name of the current stack
// frame, and `opname` is the name of the torch_tpu operation that triggered
// compiled.
//
// Module names are preserved throughout compilation which will help with
// identifying the source of a compiled module in debugging and dumping
// workflows. Note that if `torch_tpu_internal_mlir_tracebacks` is disabled,
// the file-line-column-function info will be elided and the module name will
// just be the op name that triggered the materialization, resulting with a name
// of `tt_jit` with an op_call_chain if available.
std::string BuildModuleNameFromPyContext(
    mlir::MLIRContext& mlir_context,
    const PythonContext* absl_nullable python_context);

// Given a module name with a `main` function, annotates the donated inputs,
// adds buffer donation annotations to the main function.
void AnnotateBufferDonations(mlir::ModuleOp module,
                             mlir::ArrayRef<int64_t> donated_inputs);

// Casts a given op to the expected type if necessary, preserving the values.
// Returns an error if PyTorch doesn't support casting the PyTorch type
// corresponding to the op's MLIR type to the PyTorch type corresponding to
// `expected_output_type`.
absl::StatusOr<mlir::MlirOp> CastIfNeeded(
    mlir::MlirOp op, mlir::ElementType expected_output_type);

// Generates the body of a reduce operation for a given reduce type.
absl::Status BuildReduceBody(mlir::RegionBuilder& rb, mlir::Type element_type,
                             c10d::ReduceOp::RedOpType reduce_op_type);

// Creates a fill value used to represent "uninitialized memory".
// The operations for torch.empty() and torch.resize_() are expected to create
// memory that has uninitialized values. There is no way to represent
// uninitialized value in MLIR; instead, we follow the convention of
// torch.utils.deterministic.fill_uninitialized_memory, which is to use
// std::numeric_limits<scalar_t>::quiet_NaN() for float types (or maximum finite
// value for finite-only float formats without NaN) and
// std::numeric_limits<scalar_t>::max() for integers and boolean types.
mlir::MlirOp BuildFillUninitialized(mlir::MlirBuilder& builder,
                                    mlir::ElementType tensor_element_type,
                                    absl::Span<const int64_t> shape = {});

// Allocates an uninitialized tensor buffer via StableHLO's `AllocateBuffer`
// custom call, omitting explicit element initialization when a loop buffer
// will be completely overwritten, and returns an empty constant for
// zero-element static shapes (avoiding an unnecessary custom call and allowing
// MLIR to fold empty loops).
//
// Reserve this for non-linear loop write patterns that XLA:TPU's
// `WhileInitializerRemoval` pass does not optimize automatically (reverse
// scans, chunked RNN/LCE loops, and forward/backward CTC recurrences); keep
// simple `0..N-1` step-1 forward loops zero-initialized so XLA manages buffer
// lifetimes cleanly.
//
// Caller invariant and trade-offs: reading any element not yet written in the
// loop is undefined behavior, and `AllocateBuffer` is marked
// non-rematerializable in `HloRematerialization`, so large multi-layer
// compiled loops should verify peak HBM impact.
//
// Requires `tensor_type` to be non-null, statically shaped, and have no
// encoding (`tensor_type.getEncoding() == nullptr`). Unlike
// `BuildFillUninitialized` (which materializes deterministic fill values for
// `torch.empty()`), reading uninitialized elements from this buffer is
// undefined behavior. `has_side_effect` is false so unused buffers can be
// DCE'd; `GuardZeroOperandCustomCallsPass` prevents MLIR CSE from merging
// distinct allocations.
[[nodiscard]] mlir::MlirOp MakeUninitializedBuffer(
    mlir::MlirBuilder& builder, mlir::RankedTensorType tensor_type);

// Slice if left_pad or right_pad is negative to truncate the tensor in the
// dimension specified, otherwise return op.
//
// Supports bounded dynamic dimensions. If the dimension specified is bounded,
// the truncation applies to its upper bound and to its runtime size (clamped
// at 0), so the elements kept are those of `op` within its runtime size.
absl::StatusOr<mlir::MlirOp> BuildMaybeSlice(mlir::MlirOp op, int64_t dimension,
                                             int64_t left_pad,
                                             int64_t right_pad);

// Rolls `input` by `shifts[i]` along `dims[i]` for each `i`, like `torch.roll`.
// `shifts` and `dims` have the same length, and `dims` are in [0, rank). Empty
// `dims` leave `input` unchanged, unlike `torch.roll`, which then flattens.
//
// Supports bounded dynamic dimensions. A bounded dimension rolls within its
// runtime size, and every bounded dimension keeps its runtime size.
absl::StatusOr<mlir::MlirOp> Roll(mlir::MlirOp input,
                                  absl::Span<const int64_t> shifts,
                                  absl::Span<const int64_t> dims);

// Returns a vector containing all dimensions of the given MlirOp.
Dimensions GetAllDimensions(mlir::MlirOp op);

// Returns the batching dimensions for a tensor of rank `rank` excluding `dim`.
Dimensions GetBatchDimensions(int64_t rank, int64_t dim);

// Slices batch dimensions of `self` (dimensions other than `dim`) to match the
// corresponding dimension sizes of `index_type` if `self` is larger.
mlir::MlirOp SliceBatchDimensions(mlir::MlirOp self, int64_t dim,
                                  const mlir::RankedTensorType& index_type);

// Converts the data type of given float op to the given type if it has a lower
// precision. If given op is not a float op, it is returned unmodified.
absl::StatusOr<mlir::MlirOp> PromoteFloatDtype(
    mlir::MlirOp op, mlir::ElementType min_precision = mlir::ElementType::F32);

// Computes the number of 128-bit Philox steps consumed by generating
// `num_elements` values of width `bit_width` bits.
absl::StatusOr<uint64_t> ComputePhiloxStepCount(int64_t num_elements,
                                                int64_t bit_width);

// Builds an MLIR op that increments the Philox RNG state offset (element 1 of
// the `UI64[2]` state tensor) by `step_offset`.
[[nodiscard]] mlir::MlirOp BuildRngStepOffsetShlo(mlir::MlirOp state,
                                                  uint64_t step_offset);

////
// Reshape Utilities

// The type of reshape operation, currently only handling reshapes that can be
// represented abstractly, either as a collapse, expand or transpose-like
// reshape.
//
// Currently only affine reshapes are supported, meaning that the input and
// output shapes must be contiguous:
//  - Collapse: [AxBxC] -> [A*BxC]
//  - Flatten: [AxBxC] -> [A*B*C] (special case of collapse, full collapse)
//  - Expand:   [A*B] -> [AxB]
//  - TransposeLike: [Ax1xBx1] -> [1xAx1xB] or [AxBx1xC] -> [Ax1x1xBxC]
//                   (size-1 dims can be added, removed, or moved around)
//
// This list may expand as support is added for other reshape types, such as:
//   - [AxB] -> [AxB] no-op
//   - [AxB] -> [AxBx1] unsqueeze
//   - [AxBx1] -> [AxB] squeeze
//   - [Ax1] -> [1xA] transpose
//   - [AxB] -> [BxA] dim-flipping
//   - [AxBxC] -> [BxA*C] non-affine collapses
enum class ReshapeType {
  kCollapse,
  kFlatten,
  kExpand,
  kTransposeLike,
  kUnknown,
};

// Helper struct to hold reshape reassociation information.
// See ReshapeFromStaticDimensions for more details on reassociation storage.
// See ReshapeType for more details on supported reshape types.
//
// Examples:
// - Squeeze{[4,1]->[4]}: [0,1]->{0}
// - Unsqueeze{[4,2]->[4,1,2]}: [0,1]->{0}{-1}{1}
// - Flatten{[4,4]->[16]}: []->{} // empty map, no reassociation needed.
// - Collapse{[2,2,4]->[4,4]}: [0,1,2]->{0,1},{2}
// - Expand{[4,4]->[2,2,4]}: [0,1]->{0},{0},{1}

struct ReshapeReassociation {
  ReshapeType type;
  llvm::SmallVector<mlir::ReassociationIndices> reassociation;
};

// String representation of the reshape reassociation.
std::string ReassociationToString(const ReshapeReassociation& reassociation);

// Returns the reassociation indices for the given input and output shapes.
// See ReshapeFromStaticDimensions for more details on reassociation storage.
// See ReshapeType for more details on supported reshape types.
absl::StatusOr<ReshapeReassociation> GetReshapeReassociation(
    const Dimensions& static_shape_before,
    const Dimensions& static_shape_after);

// Reshapes `op` according to the transition from `static_shape_before` to
// `static_shape_after`.
//
// For static `op`, reshapes directly to `static_shape_after` and ignores
// `static_shape_before`.
//
// For bounded dynamic `op` (one or more bounded dimensions), uses
// `static_shape_before` (same rank as `op`) and `static_shape_after` to infer
// the dimension mapping and propagate upper bounds from `op` to the output.
// Supported transitions (others return `error::kInvalidArgument`):
//   - Full flatten to rank 1 (e.g., `[a, b, c] -> [a*b*c]`).
//   - Adding, removing, or moving size-1 dims while preserving non-1 dim order
//     (e.g., `[1, a, b, 1] -> [a, 1, 1, b]`, `[a, b, 1, c] -> [a, 1, 1, b,
//     c]`).
//   - Contiguous collapse or expand (e.g., `[a, b, c] -> [a*b, c]`,
//     `[a, b*c] -> [a, b, c]`), provided each expanded bounded dim maps to a
//     single output dim or a group with exactly one non-unit (`!= 1`) dim.
absl::StatusOr<mlir::MlirOp> ReshapeFromStaticDimensions(
    mlir::MlirOp op, const Dimensions& static_shape_before,
    const Dimensions& static_shape_after);

// Reshapes the input op to `static_shape_after` (static sizes, or upper bounds
// for bounded dynamic dimensions). Equivalent to ReshapeFromStaticDimensions
// with `static_shape_before` set to GetStaticShape(op), with the same
// constraints for bounded dynamic inputs. Returns `op` unchanged if its static
// shape already equals `static_shape_after`.
absl::StatusOr<mlir::MlirOp> ReshapeToStaticDimensions(
    mlir::MlirOp op, const Dimensions& static_shape_after);

// Output element width for `MaskAndNarrowIndicesI64`.
enum class IndexBitWidth {
  kKeepI64,
  kNarrowToI32,
};

// Returns a boolean mask indicating which signless `i64` elements in
// `indices_i64` lie in `[0, upper_bound_i64)`, where `upper_bound_i64` is a 0-D
// signless `i64` scalar. Supports both static and bounded-dynamic
// `indices_i64` shapes.
absl::StatusOr<mlir::MlirOp> BuildInRangeMaskI64(mlir::MlirOp indices_i64,
                                                 mlir::MlirOp upper_bound_i64);

// Replaces signless `i64` elements in `indices_i64` where `valid_mask` is false
// with `invalid_sentinel` (e.g. `-1`). `valid_mask` must be a 0-D signless `i1`
// scalar or match `indices_i64`'s shape and encoding. When `output_width ==
// IndexBitWidth::kNarrowToI32`, narrows to `i32` (requires `invalid_sentinel`
// to fit in `int32_t`, and callers must guarantee valid values fit in
// `int32_t`, e.g., by masking to `[0, upper_bound_i64)` with
// `upper_bound_i64 <= INT32_MAX + 1`).
absl::StatusOr<mlir::MlirOp> MaskAndNarrowIndicesI64(
    mlir::MlirOp indices_i64, mlir::MlirOp valid_mask, int64_t invalid_sentinel,
    IndexBitWidth output_width);

// Range-checks signless `indices_i64` in `[0, upper_bound_i64)`, replaces
// out-of-range elements with `invalid_sentinel`, and narrows to `i32` so
// out-of-range 64-bit indices cannot wrap modulo 2^32 onto valid indices.
// Requires `invalid_sentinel` to fit in `int32_t` and callers to ensure
// `upper_bound_i64 <= INT32_MAX + 1` so valid indices fit in `int32_t`.
absl::StatusOr<mlir::MlirOp> GuardAndNarrowIndicesI64(
    mlir::MlirOp indices_i64, mlir::MlirOp upper_bound_i64,
    int64_t invalid_sentinel);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_OP_BUILDER_UTILS_H_
