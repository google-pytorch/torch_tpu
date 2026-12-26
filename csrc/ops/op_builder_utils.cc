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

#include "csrc/ops/op_builder_utils.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "absl/algorithm/container.h"
#include "absl/base/nullability.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/log/absl_vlog_is_on.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/types/span.h"
#include "c10/core/Scalar.h"  // IWYU pragma: keep for c10::Scalar
#include "c10/core/ScalarType.h"
#include "c10/util/Optional.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/mlir_error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/ops/python_context.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/SmallVectorExtras.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Bytecode/BytecodeWriter.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/AsmState.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/DebugStringHelper.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/WalkResult.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/dialect/Version.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/ChloBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"
#include "torch/csrc/distributed/c10d/Types.hpp"
#include "torch/headeronly/core/ScalarType.h"
#include "torch/headeronly/util/complex.h"
#include "tsl/platform/fingerprint.h"
#include "tsl/platform/path.h"
#include "xla/mlir/utils/error_util.h"
#include "xla/pjrt/mlir_to_hlo.h"

namespace torch_tpu {

namespace stablehlo = mlir::stablehlo;

namespace {

// Streaming raw_ostream that computes a deterministic 64-bit fingerprint over
// fixed-size blocks so the result is independent of write chunking and avoids
// materializing a full MLIR string on the heap.
class FingerprintOstream final : public llvm::raw_ostream {
 public:
  FingerprintOstream() { SetUnbuffered(); }

  [[nodiscard]] FingerprintType Finish() const {
    FingerprintType fp = fp_;
    if (buf_len_ > 0) {
      fp = FingerprintCat(
          fp,
          tsl::Fingerprint64(
              std::string_view(buf_.data(), buf_.size()).substr(0, buf_len_)));
    }
    return FingerprintCat(fp, total_bytes_);
  }

 private:
  void write_impl(const char* ptr, size_t size) override {
    total_bytes_ += size;
    while (size > 0) {
      const size_t copy_len = std::min(size, buf_.size() - buf_len_);
      std::memcpy(buf_.data() + buf_len_, ptr, copy_len);
      buf_len_ += copy_len;
      ptr += copy_len;
      size -= copy_len;
      if (buf_len_ == buf_.size()) {
        fp_ = FingerprintCat(fp_, tsl::Fingerprint64(std::string_view(
                                      buf_.data(), buf_.size())));
        buf_len_ = 0;
      }
    }
  }

  uint64_t current_pos() const override { return total_bytes_; }

  std::array<char, 4096> buf_;
  size_t buf_len_ = 0;
  uint64_t total_bytes_ = 0;
  FingerprintType fp_ = 0;
};

template <typename T>
std::complex<T> ToStdComplex(const c10::complex<T>& complex_value) {
  return std::complex<T>(complex_value.real(), complex_value.imag());
}

[[nodiscard]] std::string FormatTensorForError(
    const mlir::RankedTensorType type, const stablehlo::Dimensions& dims) {
  return absl::StrCat("a ", FormatElementTypeForError(type.getElementType()),
                      " tensor with shape ", ToString(GetStaticShape(dims)));
}

// Formats a broadcast failure context for `ops`, listing operand shapes when
// all operands are ranked tensors and at least one is non-scalar.
[[nodiscard]] std::string FormatBroadcastFailure(
    const absl::Span<const mlir::MlirOp> ops) {
  bool has_non_scalar = false;
  for (const mlir::MlirOp& op : ops) {
    const auto ranked_tensor_type =
        mlir::dyn_cast<mlir::RankedTensorType>(op.getType());
    if (!ranked_tensor_type) {
      return "failed to broadcast tensors";
    }
    if (!ranked_tensor_type.getShape().empty()) {
      has_non_scalar = true;
    }
  }
  if (!has_non_scalar) {
    return "failed to broadcast tensors";
  }

  return absl::StrCat(
      "failed to broadcast tensors with shapes ",
      SequenceToReadableStr(ops, [](const mlir::MlirOp& op) {
        return MlirShapeToString(
            mlir::cast<mlir::RankedTensorType>(op.getType()).getShape());
      }));
}

// Given a potential filename, extract the filename without extension and path.
// For example, given "/path/to/file.py", returns "file".
//
// Parsing is optional, if no `/` is present will skip, if no `.` is present
// will skip: i.e. `file.py -> file` and /path/file -> file`.
std::string GetBasename(std::string_view filename) {
  // Parse fullpath
  filename = tsl::io::Basename({filename.data(), filename.size()});

  // Parse extension - TSL tools don't support optional extension parsing.
  const auto ext_dot = filename.rfind('.');
  if (ext_dot != std::string_view::npos) {
    filename = filename.substr(0, ext_dot);
  }
  return std::string(filename);
}

// Returns the size of `size` elements with `dilation - 1` holes inserted
// between consecutive elements. Matches the StableHLO shape inference.
int64_t DilatedSize(const int64_t size, const int64_t dilation) {
  return size == 0 ? 0 : (size - 1) * dilation + 1;
}

// Window of a convolution spatial dimension.
struct ConvolutionWindow {
  int64_t lhs_dilation;
  // Sum of the low and high padding.
  int64_t padding;
  // Kernel size after rhs dilation.
  int64_t window_size;
  int64_t stride;
};

// Returns the convolution result size for an lhs size. Matches the StableHLO
// shape inference.
int64_t ConvolutionResultSize(const ConvolutionWindow& window,
                              const int64_t size) {
  const int64_t padded_size =
      DilatedSize(size, window.lhs_dilation) + window.padding;
  return padded_size <= 0 || window.window_size > padded_size
             ? 0
             : (padded_size - window.window_size) / window.stride + 1;
}

// In-graph version of the above for the runtime size of a bounded dimension,
// given as a scalar integer tensor.
mlir::MlirOp ConvolutionResultSize(const ConvolutionWindow& window,
                                   mlir::MlirOp size) {
  mlir::MlirBuilder& builder = size.getBuilder();
  const mlir::Type type = GetElementTypeOrSelf(size);
  auto constant = [&](const int64_t value) {  // REF_CAPTURE_OK=called locally
    return MakeScalarConstant(builder, value, type);
  };
  if (window.lhs_dilation != 1) {
    // (size - 1) * lhs_dilation + 1, clamped at 0 to keep empty sizes empty.
    mlir::MlirOp one = constant(1);
    mlir::MlirOp dilation = constant(window.lhs_dilation);
    mlir::MlirOp zero = constant(0);
    size = stablehlo::Subtract(size, one);
    size = stablehlo::Mul(size, dilation);
    size = stablehlo::Add(size, one);
    size = stablehlo::Max(size, zero);
  }
  // (size + padding - window_size) / stride + 1, with the numerator clamped at
  // -stride to get 0 when no window fits.
  mlir::MlirOp offset = constant(window.padding - window.window_size);
  mlir::MlirOp min_numerator = constant(-window.stride);
  mlir::MlirOp stride = constant(window.stride);
  mlir::MlirOp numerator = stablehlo::Add(size, offset);
  numerator = stablehlo::Max(numerator, min_numerator);
  numerator = stablehlo::Add(numerator, stride);
  return stablehlo::Div(numerator, stride);
}

// Returns whether `dims` has any bounded dynamic dimension.
bool HasBoundedDimension(const std::optional<stablehlo::Dimensions>& dims) {
  return dims.has_value() &&
         absl::c_any_of(*dims, [](const stablehlo::DimensionInfo& dim) {
           return dim.boundOp.has_value();
         });
}

// Bounds the dimensions of the static `input` that have a boundOp in `dims`.
mlir::MlirOp BoundFromDimensions(mlir::MlirOp input,
                                 const stablehlo::Dimensions& dims) {
  for (int64_t dim = 0; dim < static_cast<int64_t>(dims.size()); ++dim) {
    if (!dims[dim].boundOp.has_value()) continue;
    mlir::MlirOp bound_op(input.getBuilder(), *dims[dim].boundOp);
    mlir::MlirOp size =
        stablehlo::GetDimensionSize(bound_op, dims[dim].boundOpDim);
    input = stablehlo::SetDimensionSize(input, size, dim);
  }
  return input;
}

// Zeroes the elements of the static `input` past the runtime sizes in
// `runtime_sizes`, skipping dimensions without a runtime size and
// `unzeroed_dim`.
mlir::MlirOp ZeroPastRuntimeSizes(
    mlir::MlirOp input,
    const std::vector<std::optional<mlir::MlirOp>>& runtime_sizes,
    const std::optional<int64_t> unzeroed_dim = std::nullopt) {
  std::vector<std::optional<mlir::MlirOp>> mask_sizes = runtime_sizes;
  if (unzeroed_dim.has_value() && *unzeroed_dim >= 0 &&
      *unzeroed_dim < static_cast<int64_t>(mask_sizes.size())) {
    mask_sizes[*unzeroed_dim] = std::nullopt;
  }
  bool has_value = false;
  for (const std::optional<mlir::MlirOp> size : mask_sizes) {
    if (size.has_value()) {
      has_value = true;
      break;
    }
  }
  if (!has_value) {
    return input;
  }
  return FillPastRuntimeSizes(input, MakeConstantLike(input, 0), mask_sizes);
}

// Returns the windows of the convolution spatial dimensions. Absent window
// attributes mean no stride, padding or dilation.
llvm::SmallVector<ConvolutionWindow> GetConvolutionWindows(
    const stablehlo::ConvDimensionNumbersAttr dimension_numbers,
    const stablehlo::Dimensions& rhs_dims,
    const mlir::DenseI64ArrayAttr window_strides,
    const mlir::DenseIntElementsAttr padding,
    const mlir::DenseI64ArrayAttr lhs_dilation,
    const mlir::DenseI64ArrayAttr rhs_dilation) {
  const mlir::ArrayRef<int64_t> kernel_spatial_dims =
      dimension_numbers.getKernelSpatialDimensions();
  const int64_t num_spatial_dims = kernel_spatial_dims.size();
  auto get_or_one = [](const mlir::DenseI64ArrayAttr attr,
                       const int64_t i) -> int64_t {
    return attr ? attr.asArrayRef()[i] : 1;
  };
  const llvm::SmallVector<int64_t> padding_values =
      padding ? llvm::to_vector(padding.getValues<int64_t>())
              : llvm::SmallVector<int64_t>(2 * num_spatial_dims, 0);
  llvm::SmallVector<ConvolutionWindow> windows;
  windows.reserve(num_spatial_dims);
  for (int64_t i = 0; i < num_spatial_dims; ++i) {
    windows.push_back(ConvolutionWindow{
        .lhs_dilation = get_or_one(lhs_dilation, i),
        .padding = padding_values[2 * i] + padding_values[2 * i + 1],
        .window_size = DilatedSize(rhs_dims[kernel_spatial_dims[i]].size,
                                   get_or_one(rhs_dilation, i)),
        .stride = get_or_one(window_strides, i),
    });
  }
  return windows;
}

// Infers the static result shape of a convolution at the upper bounds of `lhs`
// and `rhs`, like the StableHLO shape inference.
Dimensions InferStaticConvolutionResultShape(
    const stablehlo::ConvDimensionNumbersAttr dimension_numbers,
    const stablehlo::Dimensions& lhs_dims,
    const stablehlo::Dimensions& rhs_dims, const int64_t batch_group_count,
    const mlir::ArrayRef<ConvolutionWindow> windows) {
  const mlir::ArrayRef<int64_t> input_spatial_dims =
      dimension_numbers.getInputSpatialDimensions();
  const mlir::ArrayRef<int64_t> output_spatial_dims =
      dimension_numbers.getOutputSpatialDimensions();
  Dimensions result_shape(lhs_dims.size());
  result_shape[dimension_numbers.getOutputBatchDimension()] =
      lhs_dims[dimension_numbers.getInputBatchDimension()].size /
      batch_group_count;
  result_shape[dimension_numbers.getOutputFeatureDimension()] =
      rhs_dims[dimension_numbers.getKernelOutputFeatureDimension()].size;
  for (int64_t i = 0; i < static_cast<int64_t>(windows.size()); ++i) {
    result_shape[output_spatial_dims[i]] =
        ConvolutionResultSize(windows[i], lhs_dims[input_spatial_dims[i]].size);
  }
  return result_shape;
}

// Bounds the dimensions of the static convolution `result` that depend on the
// bounded lhs dimensions with the given runtime sizes.
mlir::MlirOp BoundConvolutionResult(
    mlir::MlirOp result,
    const stablehlo::ConvDimensionNumbersAttr dimension_numbers,
    const mlir::ArrayRef<ConvolutionWindow> windows,
    const std::vector<std::optional<mlir::MlirOp>>& runtime_sizes) {
  std::optional<mlir::MlirOp> batch_size =
      runtime_sizes[dimension_numbers.getInputBatchDimension()];
  if (batch_size.has_value()) {
    result = stablehlo::SetDimensionSize(
        result, *batch_size, dimension_numbers.getOutputBatchDimension());
  }
  const mlir::ArrayRef<int64_t> input_spatial_dims =
      dimension_numbers.getInputSpatialDimensions();
  const mlir::ArrayRef<int64_t> output_spatial_dims =
      dimension_numbers.getOutputSpatialDimensions();
  for (int64_t i = 0; i < static_cast<int64_t>(windows.size()); ++i) {
    const std::optional<mlir::MlirOp>& size =
        runtime_sizes[input_spatial_dims[i]];
    if (!size.has_value()) continue;
    mlir::MlirOp result_size = ConvolutionResultSize(windows[i], *size);
    result = stablehlo::SetDimensionSize(result, result_size,
                                         output_spatial_dims[i]);
  }
  return result;
}

// Suffix of the error messages about unsupported bounded dynamic dimensions.
constexpr std::string_view kSupportedBounds =
    "; only the batch and spatial dimensions of the input (and of grad_output "
    "in convolution_backward) may be bounded dynamic";

// Returns a kPythonNotImplementedError if the bounded dynamic dimensions of
// the convolution operands are not supported by ConvolutionLike, see its
// documentation. The operand types are only used in the error messages.
absl::Status ValidateConvolutionBounds(
    const mlir::RankedTensorType lhs_type,
    const stablehlo::Dimensions& lhs_dims,
    const mlir::RankedTensorType rhs_type,
    const stablehlo::Dimensions& rhs_dims,
    const stablehlo::ConvDimensionNumbersAttr dimension_numbers,
    const int64_t feature_group_count, const int64_t batch_group_count,
    const bool has_result_dims) {
  auto is_bounded = [](const stablehlo::Dimensions& dims, const int64_t dim) {
    return dims[dim].boundOp.has_value();
  };

  const int64_t lhs_batch_dim = dimension_numbers.getInputBatchDimension();
  TT_RET_CHECK(batch_group_count == 1 || !is_bounded(lhs_dims, lhs_batch_dim),
               error::kPythonNotImplementedError)
      << "expected a static size in dimension " << lhs_batch_dim
      << " of the lhs operand of a convolution with batch_group_count "
      << batch_group_count << ", got lhs type " << mlir::debugString(lhs_type)
      << kSupportedBounds;

  const int64_t lhs_feature_dim = dimension_numbers.getInputFeatureDimension();
  const int64_t rhs_feature_dim =
      dimension_numbers.getKernelInputFeatureDimension();
  const bool lhs_feature_bounded = is_bounded(lhs_dims, lhs_feature_dim);
  TT_RET_CHECK(lhs_feature_bounded == is_bounded(rhs_dims, rhs_feature_dim),
               error::kPythonNotImplementedError)
      << "expected the contracted feature dimensions of a convolution to be "
         "both static or both bounded dynamic, got dimension "
      << lhs_feature_dim << " of the lhs operand of type "
      << mlir::debugString(lhs_type) << " and dimension " << rhs_feature_dim
      << " of the rhs operand of type " << mlir::debugString(rhs_type)
      << kSupportedBounds;
  const int64_t lhs_feature_bound = lhs_dims[lhs_feature_dim].size;
  const int64_t rhs_feature_bound = rhs_dims[rhs_feature_dim].size;
  TT_RET_CHECK(!lhs_feature_bounded || (feature_group_count == 1 &&
                                        lhs_feature_bound == rhs_feature_bound),
               error::kPythonNotImplementedError)
      << "expected the bounded dynamic contracted feature dimensions of a "
         "convolution to have equal upper bounds and feature_group_count 1, "
         "got upper bound "
      << lhs_feature_bound << " in dimension " << lhs_feature_dim
      << " of the lhs operand of type " << mlir::debugString(lhs_type)
      << ", upper bound " << rhs_feature_bound << " in dimension "
      << rhs_feature_dim << " of the rhs operand of type "
      << mlir::debugString(rhs_type) << " and feature_group_count "
      << feature_group_count << kSupportedBounds;

  const int64_t rhs_output_feature_dim =
      dimension_numbers.getKernelOutputFeatureDimension();
  TT_RET_CHECK(!is_bounded(rhs_dims, rhs_output_feature_dim),
               error::kPythonNotImplementedError)
      << "expected a static size in the output feature dimension "
      << rhs_output_feature_dim
      << " of the rhs operand of a convolution, got "
         "rhs type "
      << mlir::debugString(rhs_type) << kSupportedBounds;

  if (has_result_dims) return absl::OkStatus();
  for (const int64_t dim : dimension_numbers.getKernelSpatialDimensions()) {
    TT_RET_CHECK(!is_bounded(rhs_dims, dim), error::kPythonNotImplementedError)
        << "expected static spatial dimensions of the rhs operand of a "
           "convolution, got a bounded dynamic size in dimension "
        << dim << " of the rhs operand of type " << mlir::debugString(rhs_type)
        << kSupportedBounds;
  }
  return absl::OkStatus();
}

}  // namespace

mlir::stablehlo::Dimensions GetDimensions(mlir::Value value) {
  mlir::FailureOr<mlir::stablehlo::Dimensions> output_dims_or_fail =
      mlir::stablehlo::getDimensions(value);
  ABSL_CHECK(  // CRASH_OK: Internal invariant.
      mlir::succeeded(output_dims_or_fail));
  return std::move(*output_dims_or_fail);
}

mlir::stablehlo::Dimensions GetDimensions(mlir::MlirOp input) {
  return GetDimensions(input.getValue());
}

Dimensions GetStaticShape(const mlir::stablehlo::Dimensions& dims) {
  Dimensions shape;
  shape.reserve(dims.size());
  for (const mlir::stablehlo::DimensionInfo& dim : dims) {
    shape.push_back(dim.size);
  }
  return shape;
}

Dimensions GetStaticShape(mlir::MlirOp input) {
  return GetStaticShape(GetDimensions(input));
}

absl::Status ValidateDynamicBoundsFitInt32(mlir::MlirOp op) {
  const mlir::RankedTensorType type = GetTensorTypeOrDie(op);
  const Dimensions static_shape = GetStaticShape(op);
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    if (type.isDynamicDim(dim)) {
      TT_RET_CHECK(static_shape[dim] <= std::numeric_limits<int32_t>::max(),
                   error::kInvalidArgument)
          << "bounded dynamic dimension " << dim << " upper bound "
          << static_shape[dim] << " exceeds int32 maximum";
    }
  }
  return absl::OkStatus();
}

StaticAtBounds MakeStaticAtBounds(mlir::MlirOp input) {
  const mlir::RankedTensorType type = GetTensorTypeOrDie(input);
  const stablehlo::Dimensions dims = GetDimensions(input);
  const mlir::Type i32_type = input.getBuilder().getOpBuilder().getI32Type();
  StaticAtBounds result{
      .op = input,
      .runtime_sizes = std::vector<std::optional<mlir::MlirOp>>(type.getRank()),
  };
  for (int64_t dim = 0; dim < type.getRank(); ++dim) {
    if (!type.isDynamicDim(dim)) {
      continue;
    }
    result.runtime_sizes[dim] = stablehlo::GetDimensionSize(input, dim);
    mlir::MlirOp bound =
        MakeScalarConstant(input.getBuilder(), dims[dim].size, i32_type);
    result.op = stablehlo::SetDimensionSize(result.op, bound, dim);
  }
  return result;
}

mlir::MlirOp RestoreDynamicDimSizes(
    mlir::MlirOp operand,
    absl::Span<const std::optional<mlir::MlirOp>> runtime_sizes) {
  ABSL_CHECK_EQ(  // CRASH_OK
      static_cast<int64_t>(runtime_sizes.size()),
      GetTensorTypeOrDie(operand).getRank())
      << "Expected runtime_sizes to match operand rank. This is a TorchTPU "
         "bug.";
  for (int64_t dim = 0; dim < static_cast<int64_t>(runtime_sizes.size());
       ++dim) {
    if (runtime_sizes[dim].has_value()) {
      mlir::MlirOp size = *runtime_sizes[dim];
      operand = mlir::stablehlo::SetDimensionSize(operand, size, dim);
    }
  }
  return operand;
}

mlir::MlirOp SetDividedDynamicDimSize(
    mlir::MlirOp operand, const int64_t dim,
    const mlir::stablehlo::DimensionInfo& source_dim, const int32_t divisor) {
  ABSL_CHECK_GT(divisor, 0)  // CRASH_OK=internal invariant.
      << "Expected positive divisor, got " << divisor
      << ". This is a TorchTPU bug.";
  const Dimensions operand_shape = GetStaticShape(operand);
  ABSL_CHECK_GE(dim, 0)  // CRASH_OK=internal invariant.
      << "Expected non-negative dim, got " << dim
      << ". This is a TorchTPU bug.";
  ABSL_CHECK_LT(  // CRASH_OK=internal invariant.
      dim, static_cast<int64_t>(operand_shape.size()))
      << "Expected dim < operand rank " << operand_shape.size() << ", got "
      << dim << ". This is a TorchTPU bug.";
  ABSL_CHECK_EQ(source_dim.size % divisor, 0)  // CRASH_OK=internal invariant.
      << "Expected source_dim size " << source_dim.size
      << " to be divisible by " << divisor << ". This is a TorchTPU bug.";
  ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
      operand_shape[dim], source_dim.size / divisor)
      << "Expected operand dim " << dim << " bound " << operand_shape[dim]
      << " to equal " << (source_dim.size / divisor)
      << ". This is a TorchTPU bug.";
  if (!source_dim.boundOp.has_value()) {
    return operand;
  }
  mlir::MlirBuilder& builder = operand.getBuilder();
  mlir::MlirOp bound_op(builder, *source_dim.boundOp);
  mlir::MlirOp source_size =
      mlir::stablehlo::GetDimensionSize(bound_op, source_dim.boundOpDim);
  mlir::MlirOp divisor_op =
      MakeScalarConstant(builder, divisor, mlir::ElementType::I32);
  mlir::MlirOp divided_size = mlir::stablehlo::Div(source_size, divisor_op);
  return mlir::stablehlo::SetDimensionSize(operand, divided_size, dim);
}

mlir::MlirOp Slice(
    mlir::MlirOp input, absl::Span<const int64_t> start_indices,
    absl::Span<const int64_t> limit_indices, absl::Span<const int64_t> strides,
    absl::Span<const std::optional<mlir::MlirOp>> out_runtime_sizes) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  ABSL_CHECK_EQ(  // CRASH_OK
      static_cast<int64_t>(out_runtime_sizes.size()), input_type.getRank())
      << "Expected out_runtime_sizes to match input rank. This is a TorchTPU "
         "bug.";
  const llvm::ArrayRef<int64_t> starts(start_indices.data(),
                                       start_indices.size());
  const llvm::ArrayRef<int64_t> limits(limit_indices.data(),
                                       limit_indices.size());
  const llvm::ArrayRef<int64_t> slice_strides(strides.data(), strides.size());
  if (input_type.hasStaticShape()) {
    return mlir::stablehlo::Slice(input, starts, limits, slice_strides);
  }
  StaticAtBounds static_input = MakeStaticAtBounds(input);
  mlir::MlirOp sliced =
      mlir::stablehlo::Slice(static_input.op, starts, limits, slice_strides);
  return RestoreDynamicDimSizes(sliced, out_runtime_sizes);
}

mlir::MlirOp DynamicSlice(mlir::MlirOp input,
                          absl::Span<const mlir::MlirOp> start_indices,
                          absl::Span<const int64_t> slice_sizes) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
      static_cast<int64_t>(start_indices.size()), input_type.getRank())
      << "Expected start_indices to match input rank. This is a TorchTPU bug.";
  ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
      static_cast<int64_t>(slice_sizes.size()), input_type.getRank())
      << "Expected slice_sizes to match input rank. This is a TorchTPU bug.";
  const llvm::ArrayRef<mlir::MlirOp> starts(start_indices.data(),
                                            start_indices.size());
  const llvm::ArrayRef<int64_t> sizes(slice_sizes.data(), slice_sizes.size());
  mlir::MlirOp sliced = mlir::stablehlo::DynamicSlice(input, starts, sizes);
  if (input_type.hasStaticShape()) {
    return sliced;
  }
  stablehlo::Dimensions dims = GetDimensions(input);
  for (int64_t dim = 0; dim < input_type.getRank(); ++dim) {
    if (slice_sizes[dim] == 1 || slice_sizes[dim] != dims[dim].size) {
      dims[dim].boundOp = std::nullopt;
    }
  }
  return BoundFromDimensions(sliced, dims);
}

mlir::MlirOp FillPastRuntimeSizes(
    mlir::MlirOp input, mlir::MlirOp fill_value,
    absl::Span<const std::optional<mlir::MlirOp>> runtime_sizes) {
  ABSL_CHECK_EQ(  // CRASH_OK
      static_cast<int64_t>(runtime_sizes.size()),
      GetTensorTypeOrDie(input).getRank())
      << "Expected runtime_sizes to match input rank. This is a TorchTPU "
         "bug.";
  std::optional<mlir::MlirOp> in_bounds;
  for (int64_t dim = 0; dim < static_cast<int64_t>(runtime_sizes.size());
       ++dim) {
    if (!runtime_sizes[dim].has_value()) {
      continue;
    }
    mlir::MlirOp runtime_size = *runtime_sizes[dim];
    mlir::MlirOp index =
        mlir::stablehlo::IotaLike(input, dim, mlir::ElementType::I32);
    mlir::MlirOp size =
        mlir::stablehlo::BroadcastInDim(GetTensorTypeOrDie(index), runtime_size,
                                        /*broadcast_dimensions=*/{});
    mlir::MlirOp dim_in_bounds = mlir::stablehlo::Compare(
        index, size, mlir::stablehlo::ComparisonDirection::LT);
    in_bounds = in_bounds.has_value()
                    ? mlir::stablehlo::And(*in_bounds, dim_in_bounds)
                    : dim_in_bounds;
  }
  if (!in_bounds.has_value()) {
    return input;
  }
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const mlir::RankedTensorType fill_type = GetTensorTypeOrDie(fill_value);
  ABSL_CHECK(  // CRASH_OK
      fill_type.getRank() == 0 || fill_type.getShape() == input_type.getShape())
      << "Expected fill_value to be a scalar or match input shape. This is a "
         "TorchTPU bug.";
  mlir::MlirOp fill_tensor = fill_value;
  if (fill_type.getShape() != input_type.getShape()) {
    fill_tensor = mlir::stablehlo::BroadcastInDim(input_type, fill_value,
                                                  /*broadcast_dimensions=*/{});
  }
  return mlir::stablehlo::Select(*in_bounds, input, fill_tensor);
}

mlir::MlirOp ResolveDynamicIndex(mlir::MlirOp operand, int64_t dim,
                                 int64_t raw_index, int64_t wrapped_index) {
  mlir::MlirBuilder& builder = operand.getBuilder();
  const mlir::RankedTensorType type = GetTensorTypeOrDie(operand);
  if (raw_index >= 0 || !type.isDynamicDim(dim)) {
    return MakeScalarConstant(builder, wrapped_index, mlir::ElementType::I64);
  }
  mlir::MlirOp dim_size = mlir::stablehlo::ConvertElementType(
      mlir::stablehlo::GetDimensionSize(operand, dim), mlir::ElementType::I64);
  mlir::MlirOp offset =
      MakeScalarConstant(builder, raw_index, mlir::ElementType::I64);
  mlir::MlirOp zero = MakeScalarConstant(builder, 0, mlir::ElementType::I64);
  mlir::MlirOp shifted = mlir::stablehlo::Add(dim_size, offset);
  return mlir::stablehlo::Max(shifted, zero);
}

mlir::MlirOp ClampToTargetBounds(mlir::MlirOp operand, mlir::MlirOp target) {
  const mlir::RankedTensorType target_type = GetTensorTypeOrDie(target);
  const Dimensions operand_static = GetStaticShape(operand);
  const Dimensions target_static = GetStaticShape(target);
  ABSL_CHECK_EQ(operand_static.size(), target_static.size())  // CRASH_OK
      << "Expected operand and target to have the same rank. This is a "
         "TorchTPU bug.";

  bool needs_clamp = false;
  Dimensions limit_indices = operand_static;
  for (size_t i = 0; i < operand_static.size(); ++i) {
    if (operand_static[i] > target_static[i]) {
      limit_indices[i] = target_static[i];
      needs_clamp = true;
    }
  }
  if (!needs_clamp) {
    return operand;
  }

  StaticAtBounds static_operand = MakeStaticAtBounds(operand);
  const Dimensions starts(operand_static.size(), 0);
  const Dimensions strides(operand_static.size(), 1);
  mlir::MlirOp sliced =
      mlir::stablehlo::Slice(static_operand.op, starts, limit_indices, strides);
  for (size_t i = 0; i < operand_static.size(); ++i) {
    if (operand_static[i] > target_static[i] && !target_type.isDynamicDim(i)) {
      static_operand.runtime_sizes[i] = std::nullopt;
    }
  }
  return RestoreDynamicDimSizes(sliced, static_operand.runtime_sizes);
}

std::string DebugString(mlir::Operation* absl_nonnull op,
                        DebugStringOptions opts) {
  std::string result;
  llvm::raw_string_ostream stream(result);
  bool enable_debug_info =
      opts == DebugStringOptions::kEnableDebugInfo ? true : false;
  op->print(stream, mlir::OpPrintingFlags().enableDebugInfo(enable_debug_info));
  return result;
}

FingerprintType FingerprintModuleForCacheKey(mlir::ModuleOp module) {
  FingerprintOstream os;
  // `OpPrintingFlags()` applies MLIR's `llvm::cl` printer options once
  // `mlir::registerAsmPrinterCLOptions()` has run, so pin every flag that
  // changes the printed text: eliding constants or skipping regions would make
  // distinct modules collide, and the others would make keys depend on
  // locations or process-wide flags. `printLargeElementsAttrWithHex()` keeps
  // MLIR's default hex threshold, and `assumeVerified(false)` keeps printing
  // modules that fail verification in generic form.
  mlir::OpPrintingFlags flags;
  flags.elideLargeElementsAttrs(std::numeric_limits<int64_t>::max())
      .printLargeElementsAttrWithHex()
      .enableDebugInfo(false)
      .printGenericOpForm(false)
      .skipRegions(false)
      .assumeVerified(false)
      .printValueUsers(false)
      .printUniqueSSAIDs(false)
      .printNameLocAsPrefix(false)
      .alwaysUseAliases(false);
  mlir::AsmState state(module, flags);
  os << "module";
  if (const mlir::Attribute dlti = module.getDltiAttr()) {
    os << " <{dlti = ";
    dlti.print(os, state);
    os << "}>";
  }
  const mlir::DictionaryAttr discardable_attrs =
      module->getDiscardableAttrDictionary();
  if (!discardable_attrs.empty()) {
    os << " attributes ";
    discardable_attrs.print(os, state);
  }
  os << " {\n";
  for (mlir::Operation& op : module.getBody()->getOperations()) {
    op.print(os, state);
    os << '\n';
  }
  os << "}\n";
  return os.Finish();
}

absl::StatusOr<std::string> SerializeBytecode(mlir::ModuleOp module) {
  std::string bytecode_str;
  llvm::raw_string_ostream os(bytecode_str);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=In-memory bytecode serialization on a
                 // valid MLIR module cannot fail
      mlir::succeeded(mlir::writeBytecodeToFile(module, os)), error::kInternal)
      << "Failed to serialize MLIR module to bytecode.";
  return bytecode_str;
}

absl::StatusOr<std::string> SerializePortableArtifact(mlir::ModuleOp module) {
  std::string portable_artifact_str;
  llvm::raw_string_ostream os(portable_artifact_str);
  // TODO(hyeontaek): Migrate this call to supply a Shardy target version once
  // the new XLA API that accepts `sdy_version` is available for use by
  // torch_tpu.
  TT_ASSIGN_OR_RETURN(
      const std::string serialized,
      xla::SerializeUsingVersionedStablehlo(
          module,
          mlir::vhlo::Version::fromCompatibilityRequirement(
              mlir::vhlo::Version::CompatibilityRequirement::WEEK_12)
              .toString(),
          /*inplace=*/false,
          /*allow_mixed_serialization=*/true),
      _.SetPrepend() << "failed to serialize MLIR module to StableHLO: ");
  return serialized;
}

mlir::RankedTensorType GetTensorTypeOrDie(const mlir::MlirOp& input) {
  auto ranked_tensor = mlir::dyn_cast<mlir::RankedTensorType>(input.getType());
  ABSL_CHECK(ranked_tensor)  // CRASH_OK
      << ", where the input is " << debugString(input.getValue())
      << ". This is a torch_tpu bug as it should only call " << __func__
      << " with an input that is a tensor.";
  return ranked_tensor;
}

mlir::Type GetElementTypeOrSelf(mlir::Type type) {
  if (auto ranked = mlir::dyn_cast_or_null<mlir::RankedTensorType>(type)) {
    return ranked.getElementType();
  }
  return type;
}

mlir::Type GetElementTypeOrSelf(mlir::MlirOp type) {
  return GetElementTypeOrSelf(type.getType());
}

absl::StatusOr<mlir::ElementType> GetElementType(mlir::MlirOp op) {
  const mlir::RankedTensorType tensor_type = GetTensorTypeOrDie(op);
  return ConvertTo<mlir::ElementType>(tensor_type.getElementType());
}

mlir::ElementType GetElementTypeOrDie(mlir::MlirOp op) {
  auto elem_type = GetElementType(op);
  ABSL_CHECK(elem_type.ok())  // CRASH_OK
      << ", where the input is " << debugString(op.getValue())
      << ". This is a torch_tpu bug as it should only call " << __func__
      << " with an input that is a tensor.";
  return *elem_type;
}

absl::StatusOr<mlir::Type> GetMlirType(mlir::MLIRContext& ctx,
                                       const mlir::ElementType element_type) {
  ABSL_VLOG(1) << "[GetMlirType] element_type: " << ToString(element_type);
  return mlir::getElementType(ctx, element_type);
}

// REMOVE STATUS RESULT ONCE TESTED
// Using mlir::APFloat libraries to determine min finite value for a given type.
// Adding a comparison to the corresponding XLA type to ensure that the value
// matches. Once we are confident, we don't need this XLA redundancy check.
absl::StatusOr<mlir::DenseElementsAttr> GetVerifiedMinFiniteValue(
    mlir::MlirBuilder& builder, mlir::RankedTensorType constant_tensor_type) {
  mlir::FloatType dtype_float =
      mlir::dyn_cast<mlir::FloatType>(constant_tensor_type.getElementType());
  TT_RET_CHECK(dtype_float, error::kInvalidArgument)
      << "expected floating-point input dtype, got "
      << FormatElementTypeForError(constant_tensor_type.getElementType());

  mlir::APFloat min_finite_value = mlir::APFloat::getLargest(
      dtype_float.getFloatSemantics(), /*negative=*/true);

  // Return dense element attr for constants
  return mlir::makeConstant(min_finite_value, constant_tensor_type);
}

mlir::Attribute GetMinFiniteValueAttr(mlir::Type element_type,
                                      mlir::OpBuilder& builder) {
  // Check for mlir::FloatType
  if (auto float_type = mlir::dyn_cast<mlir::FloatType>(element_type)) {
    llvm::APFloat min_value = llvm::APFloat::getLargest(
        float_type.getFloatSemantics(), /*Negative=*/true);
    return builder.getFloatAttr(float_type, min_value);
  }

  // Check for IntegerType
  if (auto int_type = mlir::dyn_cast<mlir::IntegerType>(element_type)) {
    // Boolean type is signless 1-bit integer which is different from unsigned
    // 1-bit integer and needs to be handled separately.
    if (int_type.isUnsigned() || int_type.getWidth() == 1) {
      return builder.getIntegerAttr(
          int_type, llvm::APInt::getMinValue(int_type.getWidth()));
    }
    llvm::APInt signed_min_value =
        llvm::APInt::getSignedMinValue(int_type.getWidth());
    return builder.getIntegerAttr(int_type, signed_min_value);
  }
  // Return null if the type is not supported
  return nullptr;
}

mlir::Attribute GetMaxFiniteValueAttr(mlir::Type element_type,
                                      mlir::OpBuilder& builder) {
  // Check for mlir::FloatType
  if (auto float_type = mlir::dyn_cast<mlir::FloatType>(element_type)) {
    llvm::APFloat max_value = llvm::APFloat::getLargest(
        float_type.getFloatSemantics(), /*Negative=*/false);
    return builder.getFloatAttr(float_type, max_value);
  }

  // Check for IntegerType
  if (auto int_type = mlir::dyn_cast<mlir::IntegerType>(element_type)) {
    // Boolean type is signless 1-bit integer which is different from unsigned
    // 1-bit integer and needs to be handled separately.
    if (int_type.isUnsigned() || int_type.getWidth() == 1) {
      return builder.getIntegerAttr(
          int_type, llvm::APInt::getMaxValue(int_type.getWidth()));
    }
    llvm::APInt signed_max_value =
        llvm::APInt::getSignedMaxValue(int_type.getWidth());
    return builder.getIntegerAttr(int_type, signed_max_value);
  }
  // Return null if the type is not supported
  return nullptr;
}

mlir::Attribute GetMaxReductionIdentityAttr(mlir::Type element_type,
                                            mlir::OpBuilder& builder) {
  if (auto float_type = mlir::dyn_cast<mlir::FloatType>(element_type);
      float_type &&
      llvm::APFloat::semanticsHasInf(float_type.getFloatSemantics())) {
    return builder.getFloatAttr(
        float_type, llvm::APFloat::getInf(float_type.getFloatSemantics(),
                                          /*Negative=*/true));
  }
  return GetMinFiniteValueAttr(element_type, builder);
}

mlir::Attribute GetMinReductionIdentityAttr(mlir::Type element_type,
                                            mlir::OpBuilder& builder) {
  if (auto float_type = mlir::dyn_cast<mlir::FloatType>(element_type);
      float_type &&
      llvm::APFloat::semanticsHasInf(float_type.getFloatSemantics())) {
    return builder.getFloatAttr(
        float_type, llvm::APFloat::getInf(float_type.getFloatSemantics(),
                                          /*Negative=*/false));
  }
  return GetMaxFiniteValueAttr(element_type, builder);
}

double GetMaxFiniteDouble(mlir::Type element_type) {
  auto float_type = mlir::dyn_cast<mlir::FloatType>(element_type);
  ABSL_CHECK(float_type)  // CRASH_OK
      << "expected a floating-point type, got " << ToString(element_type);
  return llvm::APFloat::getLargest(float_type.getFloatSemantics(),
                                   /*Negative=*/false)
      .convertToDouble();
}

double GetMinFiniteDouble(mlir::Type element_type) {
  return -GetMaxFiniteDouble(element_type);
}

absl::StatusOr<mlir::MlirOp> MakeZeroSizedTensor(
    mlir::MlirBuilder& builder, mlir::Type element_type,
    mlir::ArrayRef<int64_t> shape) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Callers pass {0} or shapes with
                 // output_num_elements == 0
      absl::c_linear_search(shape, 0), error::kInvalidArgument)
      << "Shape must contain at least one dimension "
         "of size 0 to be "
         "zero-sized.";
  auto& ctx = builder.getContext();
  auto tensor_type = mlir::makeTensorType(ctx, shape, element_type);
  return mlir::stablehlo::Constant(
      builder, mlir::makeConstant(mlir::ArrayRef<int64_t>{}, tensor_type));
}

absl::StatusOr<mlir::MlirOp> MakeZeroSizedTensor(
    mlir::MlirBuilder& builder, mlir::ElementType element_type,
    mlir::ArrayRef<int64_t> shape) {
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Callers pass {0} or shapes with
                 // output_num_elements == 0
      absl::c_linear_search(shape, 0), error::kInvalidArgument)
      << "Shape must contain at least one dimension "
         "of size 0 to be "
         "zero-sized.";
  auto& ctx = builder.getContext();
  auto tensor_type = mlir::makeTensorType(ctx, shape, element_type);
  return mlir::stablehlo::Constant(
      builder, mlir::makeConstant(mlir::ArrayRef<int64_t>{}, tensor_type));
}

namespace {

template <typename T>
mlir::DenseElementsAttr MakeConstantAttr(mlir::MLIRContext& ctx, const T value,
                                         mlir::ArrayRef<int64_t> shape,
                                         const mlir::ElementType element_type) {
  return mlir::makeConstant(value,
                            mlir::makeTensorType(ctx, shape, element_type));
}

absl::StatusOr<mlir::DenseElementsAttr> MakeConstantAttr(
    mlir::MLIRContext& ctx, const at::Scalar& scalar_value,
    mlir::ArrayRef<int64_t> shape,
    c10::optional<mlir::ElementType> element_type_opt = std::nullopt) {
  const c10::ScalarType scalar_value_type = scalar_value.type();
  mlir::ElementType element_type;
  if (element_type_opt.has_value()) {
    element_type = *element_type_opt;
  } else {
    // We have to be careful using the result of scalar_value.type() here, since
    // it for example casts all complex types to ComplexDouble
    // (i.e. complex<double>).
    TT_ASSIGN_OR_RETURN(element_type,
                        ConvertTo<mlir::ElementType>(scalar_value_type));
  }
  switch (element_type) {
    // Unsigned ints.
    case mlir::ElementType::UI8:
      return MakeConstantAttr(ctx, scalar_value.toByte(), shape, element_type);
    case mlir::ElementType::UI16:
      return MakeConstantAttr(ctx, scalar_value.toUInt16(), shape,
                              element_type);
    case mlir::ElementType::UI32:
      return MakeConstantAttr(ctx, scalar_value.toUInt32(), shape,
                              element_type);
    case mlir::ElementType::UI64:
      return MakeConstantAttr(ctx, scalar_value.toUInt64(), shape,
                              element_type);
    // Signed ints.
    case mlir::ElementType::I8:
      return MakeConstantAttr(ctx, scalar_value.toChar(), shape, element_type);
    case mlir::ElementType::I16:
      return MakeConstantAttr(ctx, scalar_value.toShort(), shape, element_type);
    case mlir::ElementType::I32:
      return MakeConstantAttr(ctx, scalar_value.toInt(), shape, element_type);
    case mlir::ElementType::I64:
      return MakeConstantAttr(ctx, scalar_value.toLong(), shape, element_type);
    // Floats.
    case mlir::ElementType::BF16:
      return MakeConstantAttr(ctx, scalar_value.toBFloat16(), shape,
                              element_type);
    case mlir::ElementType::F16:
      return MakeConstantAttr(ctx, scalar_value.toHalf(), shape, element_type);
    case mlir::ElementType::F32:
      return MakeConstantAttr(ctx, scalar_value.toFloat(), shape, element_type);
    case mlir::ElementType::F64:
      return MakeConstantAttr(ctx, scalar_value.toDouble(), shape,
                              element_type);
    // Complex types.
    case mlir::ElementType::COMPLEXF32:
      return MakeConstantAttr(ctx, ToStdComplex(scalar_value.toComplexFloat()),
                              shape, element_type);
    case mlir::ElementType::COMPLEXF64:
      return MakeConstantAttr(ctx, ToStdComplex(scalar_value.toComplexDouble()),
                              shape, element_type);
      // Boolean.
    case mlir::ElementType::PRED:
      return MakeConstantAttr(ctx, scalar_value.toBool(), shape, element_type);
      // Deliberately no default case to catch new cases at compile time.
    // The following cases are not supported.
    // go/keep-sorted start
    case mlir::ElementType::F4E2M1FN:
    case mlir::ElementType::F6E2M3FN:
    case mlir::ElementType::F6E3M2FN:
    case mlir::ElementType::F8E3M4:
    case mlir::ElementType::F8E4M3:
    case mlir::ElementType::F8E4M3B11FNUZ:
    case mlir::ElementType::F8E4M3FN:
    case mlir::ElementType::F8E4M3FNUZ:
    case mlir::ElementType::F8E5M2:
    case mlir::ElementType::F8E5M2FNUZ:
    case mlir::ElementType::F8E5M3FNU:
    case mlir::ElementType::F8E8M0FNU:
    case mlir::ElementType::I2:
    case mlir::ElementType::I4:
    case mlir::ElementType::UI2:
    case mlir::ElementType::UI4:
      // go/keep-sorted end
      break;
  }
  return TT_ERROR(error::kInvalidArgument)
         << "unsupported scalar constant dtype "
         << FormatElementTypeForError(element_type);
}

}  // namespace

absl::StatusOr<mlir::MlirOp> MakeConstant(
    mlir::MlirBuilder& builder, const at::Scalar& value,
    c10::optional<mlir::ElementType> element_type_opt,
    mlir::ArrayRef<int64_t> shape) {
  TT_ASSIGN_OR_RETURN(
      mlir::DenseElementsAttr attr,
      MakeConstantAttr(builder.getContext(), value, shape, element_type_opt));
  return mlir::stablehlo::Constant(builder, std::move(attr));
}

absl::StatusOr<mlir::MlirOp> MakeConstantLike(mlir::MlirOp input,
                                              const at::Scalar& value) {
  mlir::MlirBuilder& builder = input.getBuilder();
  auto input_type = GetTensorTypeOrDie(input);
  TT_ASSIGN_OR_RETURN(
      const auto element_type,
      ConvertTo<mlir::ElementType>(input_type.getElementType()));

  if (input_type.hasStaticShape()) {
    return MakeConstant(builder, value, element_type, input_type.getShape());
  }

  // Handle bounded dynamism - make scalar constant and use broadcast APIs
  TT_ASSIGN_OR_RETURN(
      mlir::DenseElementsAttr attr,
      MakeConstantAttr(builder.getContext(), value, mlir::ArrayRef<int64_t>{},
                       c10::make_optional(element_type)));
  return mlir::chlo::ConstantLike(input, attr);
}

mlir::MlirOp GetNonzeroMask(mlir::MlirOp input) {
  mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  if (IsBooleanType(input_type)) {
    return input;
  }
  if (IsComplexType(input_type)) {
    mlir::MlirOp real_nz = GetNonzeroMask(mlir::stablehlo::Real(input));
    mlir::MlirOp imag_nz = GetNonzeroMask(mlir::stablehlo::Imag(input));
    return mlir::stablehlo::Or(real_nz, imag_nz);
  }

  // Decompose complex into real/imag so complex64 inherits the f32 bitcast
  // subnormal handling below.
  if (IsComplexType(input_type)) {
    mlir::MlirOp real_nonzero = GetNonzeroMask(mlir::stablehlo::Real(input));
    mlir::MlirOp imag_nonzero = GetNonzeroMask(mlir::stablehlo::Imag(input));
    return mlir::stablehlo::Or(real_nonzero, imag_nonzero);
  }

  // Test the bits instead: the float comparator would flush subnormals to
  // zero. Clearing the sign bit keeps -0.0 zero.
  if (input_type.getElementType().isF32()) {
    mlir::Type i32_type = input.getBuilder().getOpBuilder().getI32Type();
    mlir::MlirOp input_bits =
        mlir::stablehlo::BitcastConvert(input_type.clone(i32_type), input);
    mlir::MlirOp sign_bit_mask = MakeConstantLike(input_bits, 0x7FFF'FFFF);
    mlir::MlirOp magnitude = mlir::stablehlo::And(input_bits, sign_bit_mask);
    mlir::MlirOp zero_bits = MakeConstantLike(magnitude, 0);
    return mlir::stablehlo::Compare(magnitude, zero_bits,
                                    mlir::stablehlo::ComparisonDirection::NE);
  }

  // TPU flushes bf16 subnormals to zero on entry, while host constant folding
  // does not. Check only the exponent bits so both paths and the precompiled
  // nonzero kernel agree on bf16 subnormals and -0.0.
  if (input_type.getElementType().isBF16()) {
    mlir::Type i16_type = input.getBuilder().getOpBuilder().getI16Type();
    mlir::MlirOp input_bits =
        mlir::stablehlo::BitcastConvert(input_type.clone(i16_type), input);
    mlir::MlirOp exponent_mask = MakeConstantLike(input_bits, 0x7F80);
    mlir::MlirOp exponent = mlir::stablehlo::And(input_bits, exponent_mask);
    mlir::MlirOp zero_bits = MakeConstantLike(exponent, 0);
    return mlir::stablehlo::Compare(exponent, zero_bits,
                                    mlir::stablehlo::ComparisonDirection::NE);
  }

  mlir::MlirOp zero = MakeConstantLike(input, 0);
  return mlir::stablehlo::Compare(input, zero,
                                  mlir::stablehlo::ComparisonDirection::NE);
}

RngBitGeneratorResults RngBitGeneratorLike(
    mlir::MlirOp rng_input_state, mlir::RankedTensorType output_type,
    mlir::stablehlo::RngAlgorithmAttr rng_alg,
    std::optional<mlir::MlirOp> shape_reference) {
  auto& builder = rng_input_state.getBuilder();
  auto& op_builder = builder.getOpBuilder();
  const mlir::RankedTensorType rng_input_state_type =
      GetTensorTypeOrDie(rng_input_state);

  if (output_type.hasStaticShape()) {
    auto rng_bits_op = mlir::stablehlo::RngBitGeneratorOp::create(
        op_builder, rng_input_state.getValue().getLoc(), rng_input_state_type,
        output_type, rng_alg, rng_input_state.getValue());
    return {mlir::MlirOp(builder, rng_bits_op.getOutputState()),
            mlir::MlirOp(builder, rng_bits_op.getOutput())};
  }

  // Bounded dynamic shape case.
  // stablehlo.rng_bit_generator requires a statically shaped tensor result.
  // We generate random bits using the static upper-bound shape, and slice
  // bounded dimensions to runtime sizes via SetDimensionSize.
  ABSL_CHECK(shape_reference.has_value())  // CRASH_OK=internal invariant.
      << "shape_reference is required for dynamic output_type in "
         "RngBitGeneratorLike";

  mlir::stablehlo::Dimensions dims = GetDimensions(*shape_reference);
  ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
      output_type.getRank(), static_cast<int64_t>(dims.size()))
      << "rank mismatch between output_type (" << output_type.getRank()
      << ") and shape_reference (" << dims.size() << ")";

  mlir::RankedTensorType static_rng_bits_type = mlir::RankedTensorType::get(
      GetStaticShape(dims), output_type.getElementType());

  auto rng_bits_op = mlir::stablehlo::RngBitGeneratorOp::create(
      op_builder, rng_input_state.getValue().getLoc(), rng_input_state_type,
      static_rng_bits_type, rng_alg, rng_input_state.getValue());

  mlir::MlirOp rng_output_state =
      mlir::MlirOp(builder, rng_bits_op.getOutputState());
  mlir::MlirOp current_op = mlir::MlirOp(builder, rng_bits_op.getOutput());
  return {rng_output_state, BoundFromDimensions(current_op, dims)};
}

absl::StatusOr<mlir::MlirOp> ConvolutionLike(
    const mlir::RankedTensorType result_type, mlir::MlirOp lhs,
    mlir::MlirOp rhs,
    const stablehlo::ConvDimensionNumbersAttr dimension_numbers,
    const int64_t feature_group_count, const int64_t batch_group_count,
    const mlir::DenseI64ArrayAttr window_strides,
    const mlir::DenseIntElementsAttr padding,
    const mlir::DenseI64ArrayAttr lhs_dilation,
    const mlir::DenseI64ArrayAttr rhs_dilation,
    const mlir::DenseBoolArrayAttr window_reversal,
    const mlir::ArrayAttr precision_config,
    const std::optional<stablehlo::Dimensions>& result_dims) {
  const mlir::RankedTensorType lhs_type = GetTensorTypeOrDie(lhs);
  const mlir::RankedTensorType rhs_type = GetTensorTypeOrDie(rhs);
  if (result_dims.has_value()) {
    ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
        static_cast<int64_t>(result_dims->size()), lhs_type.getRank());
  }
  if (lhs_type.hasStaticShape() && rhs_type.hasStaticShape() &&
      !HasBoundedDimension(result_dims)) {
    const mlir::RankedTensorType static_result_type =
        result_dims.has_value()
            ? mlir::RankedTensorType::get(GetStaticShape(*result_dims),
                                          result_type.getElementType())
            : result_type;
    return stablehlo::Convolution(
        static_result_type, lhs, rhs, dimension_numbers, feature_group_count,
        batch_group_count, window_strides, padding, lhs_dilation, rhs_dilation,
        window_reversal, precision_config);
  }

  const stablehlo::Dimensions lhs_dims = GetDimensions(lhs);
  const stablehlo::Dimensions rhs_dims = GetDimensions(rhs);
  TT_RETURN_IF_ERROR(ValidateConvolutionBounds(
      lhs_type, lhs_dims, rhs_type, rhs_dims, dimension_numbers,
      feature_group_count, batch_group_count, result_dims.has_value()));

  // XLA rejects bounded dynamic spatial dimensions on convolutions, so run the
  // convolution on lhs and rhs made static at their upper bounds. The elements
  // past the runtime sizes of the bounded dimensions are undefined, so zero
  // them to act like zero padding. The lhs batch dimension needs no zeroing,
  // as each result batch element only reads the same lhs batch element.
  const StaticAtBounds static_lhs = MakeStaticAtBounds(lhs);
  const StaticAtBounds static_rhs = MakeStaticAtBounds(rhs);
  mlir::MlirOp zeroed_lhs = ZeroPastRuntimeSizes(
      static_lhs.op, static_lhs.runtime_sizes,
      /*unzeroed_dim=*/dimension_numbers.getInputBatchDimension());
  mlir::MlirOp zeroed_rhs =
      ZeroPastRuntimeSizes(static_rhs.op, static_rhs.runtime_sizes);

  const llvm::SmallVector<ConvolutionWindow> windows =
      GetConvolutionWindows(dimension_numbers, rhs_dims, window_strides,
                            padding, lhs_dilation, rhs_dilation);
  const Dimensions result_shape = InferStaticConvolutionResultShape(
      dimension_numbers, lhs_dims, rhs_dims, batch_group_count, windows);
  if (result_dims.has_value()) {
    // Mismatches come from bounded dynamic operand dimensions that the result
    // doesn't follow, like a bounded input channel dimension in
    // convolution_backward, as the callers derive the padding from the same
    // spatial bounds.
    TT_RET_CHECK(GetStaticShape(*result_dims) == result_shape,
                 error::kPythonNotImplementedError)
        << "expected the convolution result shape inferred at the upper bounds "
           "of the lhs operand of "
        << FormatTensorForError(lhs_type, lhs_dims)
        << " and the rhs operand of "
        << FormatTensorForError(rhs_type, rhs_dims) << " to be "
        << ToString(GetStaticShape(*result_dims)) << ", got "
        << ToString(result_shape) << kSupportedBounds;
  }

  mlir::MlirOp result = stablehlo::Convolution(
      mlir::RankedTensorType::get(result_shape, result_type.getElementType()),
      zeroed_lhs, zeroed_rhs, dimension_numbers, feature_group_count,
      batch_group_count, window_strides, padding, lhs_dilation, rhs_dilation,
      window_reversal, precision_config);
  if (result_dims.has_value()) {
    return BoundFromDimensions(result, *result_dims);
  }
  return BoundConvolutionResult(result, dimension_numbers, windows,
                                static_lhs.runtime_sizes);
}

absl::StatusOr<stablehlo::Dimensions> InferBroadcastDimensions(
    const absl::Span<const stablehlo::DimensionInfo> lhs_dims,
    const absl::Span<const stablehlo::DimensionInfo> rhs_dims) {
  const size_t result_rank = std::max(lhs_dims.size(), rhs_dims.size());
  stablehlo::Dimensions result(result_rank);
  for (size_t i = 1; i <= result_rank; ++i) {
    const stablehlo::DimensionInfo dim_a =
        i <= lhs_dims.size() ? lhs_dims[lhs_dims.size() - i]
                             : stablehlo::DimensionInfo{.size = 1};
    const stablehlo::DimensionInfo dim_b =
        i <= rhs_dims.size() ? rhs_dims[rhs_dims.size() - i]
                             : stablehlo::DimensionInfo{.size = 1};
    const size_t res_idx = result_rank - i;
    if (!dim_a.boundOp.has_value() && dim_a.size == 1) {
      result[res_idx] = dim_b;
      continue;
    }
    if (!dim_b.boundOp.has_value() && dim_b.size == 1) {
      result[res_idx] = dim_a;
      continue;
    }
    TT_RET_CHECK(dim_a.size == dim_b.size, error::kInvalidArgument)
        << "expected compatible shapes for broadcasting, got " << dim_a.size
        << " and " << dim_b.size;
    TT_RET_CHECK(dim_a.boundOp.has_value() == dim_b.boundOp.has_value(),
                 error::kInvalidArgument)
        << "cannot mix bounded and static dimensions in broadcast at output "
           "dimension "
        << res_idx << ": lhs dimension " << (lhs_dims.size() - i) << " is "
        << (dim_a.boundOp.has_value() ? "bounded" : "static") << " (size "
        << dim_a.size << ") and rhs dimension " << (rhs_dims.size() - i)
        << " is " << (dim_b.boundOp.has_value() ? "bounded" : "static")
        << " (size " << dim_b.size << ")";
    result[res_idx] = dim_a;
  }
  return result;
}

absl::StatusOr<mlir::MlirOp> BroadcastIfNeeded(
    mlir::MlirOp input, absl::Span<const int64_t> shape) {
  ABSL_VLOG(1) << "[BroadcastIfNeeded] input: " << input.ToString()
               << " shape: " << ToString(shape);
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  // TODO(b/460206467): Update all broadcast APIs to support dynamic shapes.
  ABSL_CHECK(  // CRASH_OK: Pending feature work, API needs refactor.
      input_type.getNumDynamicDims() == 0)
      << "Input shape must be static to use static `BroadcastIfNeeded` API.";
  auto input_shape = input_type.getShape();
  if (input_shape == AsArrayRef(shape)) {
    return input;
  }
  TT_RET_CHECK(input_shape.size() <= shape.size(), error::kInvalidArgument)
      << "expected input rank <= target rank (" << shape.size() << "), got "
      << input_shape.size();
  size_t rank_diff = shape.size() - input_shape.size();
  Dimensions bcast_dims;
  bcast_dims.reserve(input_shape.size());
  for (size_t i = 0; i < input_shape.size(); ++i) {
    TT_RET_CHECK(input_shape[i] == 1 || input_shape[i] == shape[i + rank_diff],
                 error::kInvalidArgument)
        << "cannot broadcast input shape "
        << ToString(absl::MakeSpan(input_shape)) << " to target shape "
        << ToString(shape);
    bcast_dims.push_back(i + rank_diff);
  }
  mlir::RankedTensorType output_type = input_type.clone(AsArrayRef(shape));
  return stablehlo::BroadcastInDim(output_type, input, bcast_dims);
}

absl::StatusOr<mlir::MlirOp> BroadcastIfNeeded(
    mlir::MlirOp input, mlir::stablehlo::Dimensions shape,
    absl::Span<const int64_t> broadcast_dimensions) {
  mlir::BaseScopedDiagnosticHandler diag_handler(input.getValue().getContext());
  mlir::FailureOr<mlir::Value> broadcasted_value_or_fail;
  if (!broadcast_dimensions.empty()) {
    broadcasted_value_or_fail = mlir::stablehlo::broadcastIfNeeded(
        input.getBuilder().getOpBuilder(), input.getValue(), shape,
        AsArrayRef(broadcast_dimensions));
  } else {
    broadcasted_value_or_fail = mlir::stablehlo::numpyBroadcastIfNeeded(
        input.getBuilder().getOpBuilder(), input.getValue(), shape);
  }
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Callers validate shapes before
                 // BroadcastIfNeeded
      mlir::succeeded(broadcasted_value_or_fail), error::kInvalidArgument)
      << ConsumeMlirDiagnostics(diag_handler,
                                /* context= */ "failed to broadcast tensor");
  return mlir::MlirOp(input.getBuilder(), *broadcasted_value_or_fail);
}

absl::StatusOr<mlir::MlirOp> BroadcastIfNeeded(
    mlir::MlirOp input, mlir::MlirOp target,
    absl::Span<const int64_t> broadcast_dimensions) {
  mlir::BaseScopedDiagnosticHandler diag_handler(
      target.getValue().getContext());
  mlir::stablehlo::Dimensions target_dims = GetDimensions(target);

  mlir::FailureOr<mlir::Value> broadcasted_value_or_fail;
  if (!broadcast_dimensions.empty()) {
    broadcasted_value_or_fail = mlir::stablehlo::broadcastIfNeeded(
        input.getBuilder().getOpBuilder(), input.getValue(), target_dims,
        AsArrayRef(broadcast_dimensions));
  } else {
    broadcasted_value_or_fail = mlir::stablehlo::numpyBroadcastIfNeeded(
        input.getBuilder().getOpBuilder(), input.getValue(), target_dims);
  }

  TT_RET_CHECK(mlir::succeeded(broadcasted_value_or_fail),
               error::kInvalidArgument)
      << ConsumeMlirDiagnostics(diag_handler,
                                /* context= */ "failed to broadcast tensor");
  return mlir::MlirOp(input.getBuilder(), *broadcasted_value_or_fail);
}

absl::StatusOr<std::vector<mlir::MlirOp>> ApplyBroadcastIfNeeded(
    absl::Span<const mlir::MlirOp> ops) {
  if (ops.empty()) {
    return std::vector<mlir::MlirOp>{};
  }
  if (ABSL_VLOG_IS_ON(3)) {
    ABSL_VLOG(3) << "[ApplyBroadcastIfNeeded] Broadcasting ops:" << '\n';
    for (const mlir::MlirOp& op : ops) {
      ABSL_VLOG(3) << "  " << mlir::debugString(op.getType()) << " from op "
                   << op.ToString() << '\n';
    }
  }

  mlir::SmallVector<mlir::Value> values = llvm::map_to_vector(
      ops, [](const mlir::MlirOp& op) { return op.getValue(); });
  mlir::BaseScopedDiagnosticHandler diag_handler(values[0].getContext());
  mlir::MlirOp first_op = ops[0];
  auto broadcasted_values_or_fail = mlir::stablehlo::numpyBroadcastIfNeeded(
      first_op.getBuilder().getOpBuilder(), values);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Callers validate broadcastable shapes
                 // before ApplyBroadcastIfNeeded
      mlir::succeeded(broadcasted_values_or_fail), error::kInvalidArgument)
      << ConsumeMlirDiagnostics(diag_handler,
                                /* context= */ FormatBroadcastFailure(ops));
  mlir::SmallVector<mlir::Value> broadcasted_values =
      std::move(*broadcasted_values_or_fail);
  std::vector<mlir::MlirOp> result;
  result.reserve(ops.size());
  for (size_t i = 0; i < ops.size(); ++i) {
    mlir::MlirOp op = ops[i];
    result.emplace_back(op.getBuilder(), broadcasted_values[i]);
  }
  return result;
}

absl::StatusOr<mlir::MlirOp> Broadcast(mlir::MlirOp input,
                                       absl::Span<const int64_t> output_dims,
                                       absl::Span<const int64_t> bcast_dims) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  ABSL_VLOG(3) << "[Broadcast] input_type: " << mlir::debugString(input_type)
               << " output_dims: " << ToString(output_dims)
               << " bcast_dims: " << ToString(bcast_dims);

  const int64_t input_rank = input_type.getRank();
  const int64_t output_rank = output_dims.size();

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Callers validate input_rank <=
                 // output_rank before calling Broadcast
      input_rank <= output_rank, error::kInvalidArgument)
      << "input rank " << input_rank << " must not be more than output rank "
      << output_rank << " for broadcast of input "
      << mlir::debugString(input_type) << " to output shape "
      << ToString(output_dims);

  if (input_type.hasStaticShape()) {
    auto output_type = input_type.clone(AsArrayRef(output_dims));
    return mlir::stablehlo::BroadcastInDim(output_type, input, bcast_dims);
  }

  //
  // Handle bounded dynamism on input.
  //
  // Bound is only propagated to the corresponding broadcast dimension.
  // For example, if input is [8, 10 (<=100), 128] with dim=1 being bounded and
  // we broadcast to output shape [1, 8, 2, 10, 128] with
  // broadcast_dims=[1, 3, 4], then bound is propagated to the dim=3 of the
  // output shape making it [1, 8, 2, 10 (<=100), 128].
  //
  // CAVEAT: Note that, the bound may not be correctly set on the input.
  // For example:
  // x = torch.randn(8, 1, 10, 128) where x.shape[2] is bounded to 100.
  // y = x.expand(x.shape[0], x.shape[2], x.shape[2], x.shape[3])
  // Ideally, the bound should be set on both the dim=1 and dim=2 of the tensor
  // y. However, the bound is set only on dim=2 of the tensor y, as in eager
  // mode there is no way to determine if x.shape[2] is bounded or not.
  // The view decomposition logic determines the view sequence to go from
  // [8, 1, 10 (<=100), 128] to [8, 10, 10, 128] where dim=1 is the replicated
  // dimension and dim=2 is the broadcasted dimension of the output making
  // it [8, 10, 10 (<=100), 128].
  //

  stablehlo::Dimensions broadcast_shape(output_dims.size());
  for (int i = 0; i < output_dims.size(); ++i) {
    // Initialize broadcast shape to output shape.
    broadcast_shape[i] = {.size = output_dims[i]};
  }
  stablehlo::Dimensions input_dims = GetDimensions(input);
  for (int i = 0; i < input_dims.size(); ++i) {
    if (input_dims[i].boundOp.has_value()) {
      // Broadcast to padded size for bounded dimension.
      const int64_t broadcast_dim = bcast_dims[i];
      broadcast_shape[broadcast_dim] = {.size = input_dims[i].size};
    }
  }

  mlir::RankedTensorType broadcast_shape_type =
      getRankedTensorType(broadcast_shape, input_type.getElementType());
  ABSL_VLOG(3) << "[Broadcast] bcastType: "
               << mlir::debugString(broadcast_shape_type);

  mlir::MlirOp broadcasted_op =
      mlir::stablehlo::BroadcastInDim(broadcast_shape_type, input, bcast_dims);
  const mlir::RankedTensorType broadcasted_op_type =
      GetTensorTypeOrDie(broadcasted_op);
  ABSL_VLOG(3) << "[Broadcast] broadcasted_op_type: "
               << mlir::debugString(broadcasted_op_type);

  for (size_t i = 0; i < input_dims.size(); ++i) {
    if (input_dims[i].boundOp.has_value()) {
      mlir::MlirOp boundOp =
          mlir::MlirOp(input.getBuilder(), *input_dims[i].boundOp);
      auto dimSize =
          stablehlo::GetDimensionSize(boundOp, input_dims[i].boundOpDim);
      const int64_t broadcast_dim = bcast_dims[i];
      broadcasted_op =
          stablehlo::SetDimensionSize(broadcasted_op, dimSize, broadcast_dim);
    }
  }

  const mlir::RankedTensorType broadcasted_op_updated_type =
      GetTensorTypeOrDie(broadcasted_op);
  ABSL_VLOG(3) << "[Broadcast] broadcasted_op_updated_type: "
               << mlir::debugString(broadcasted_op_updated_type);

  return broadcasted_op;
}

absl::StatusOr<ConvertedOps> ConvertIfIntegers(mlir::MlirOp op1,
                                               mlir::MlirOp op2,
                                               mlir::ElementType target_dtype) {
  ABSL_VLOG(1) << "[ConvertIfIntegers] op1: " << op1.ToString()
               << "\nop2: " << op2.ToString();

  const mlir::RankedTensorType op1_type = GetTensorTypeOrDie(op1);
  const mlir::RankedTensorType op2_type = GetTensorTypeOrDie(op2);
  if (op1_type.getElementType().isInteger()) {
    op1 = stablehlo::ConvertElementType(op1, target_dtype);
  }
  if (op2_type.getElementType().isInteger()) {
    op2 = stablehlo::ConvertElementType(op2, target_dtype);
  }
  return ConvertedOps{.op1 = op1, .op2 = op2};
}

absl::StatusOr<mlir::MlirOp> ConvertIfInteger(mlir::MlirOp op,
                                              mlir::ElementType target_dtype) {
  ABSL_VLOG(1) << "[ConvertIfInteger] op: " << op.ToString();
  const mlir::RankedTensorType op_type = GetTensorTypeOrDie(op);
  if (op_type.getElementType().isInteger()) {
    return stablehlo::ConvertElementType(op, target_dtype);
  }
  return op;
}

absl::StatusOr<mlir::MlirOp> ComplexSafeConvertElementType(
    mlir::MlirOp op, mlir::ElementType target_type) {
  const mlir::RankedTensorType tensor_type = GetTensorTypeOrDie(op);
  TT_ASSIGN_OR_RETURN(
      const mlir::ElementType current_type,
      ConvertTo<mlir::ElementType>(tensor_type.getElementType()));
  if (current_type == target_type) {
    return op;
  }
  const bool current_is_complex =
      current_type == mlir::ElementType::COMPLEXF32 ||
      current_type == mlir::ElementType::COMPLEXF64;
  if (target_type == mlir::ElementType::COMPLEXF32 ||
      target_type == mlir::ElementType::COMPLEXF64) {
    const mlir::ElementType component_type = RealComponentOf(target_type);
    if (current_is_complex) {
      mlir::MlirOp real = mlir::stablehlo::Real(op);
      mlir::MlirOp imag = mlir::stablehlo::Imag(op);
      real = mlir::stablehlo::ConvertElementType(real, component_type);
      imag = mlir::stablehlo::ConvertElementType(imag, component_type);
      return mlir::stablehlo::Complex(real, imag);
    }
    mlir::MlirOp real = mlir::stablehlo::ConvertElementType(op, component_type);
    mlir::MlirOp zero = MakeConstantLike(real, 0.0);
    return mlir::stablehlo::Complex(real, zero);
  }
  if (current_is_complex) {
    if (target_type == mlir::ElementType::PRED) {
      return GetNonzeroMask(op);
    }
    mlir::MlirOp real = mlir::stablehlo::Real(op);
    return mlir::stablehlo::ConvertElementType(real, target_type);
  }
  return mlir::stablehlo::ConvertElementType(op, target_type);
}

absl::StatusOr<mlir::MlirOp> Iota(mlir::MlirOp reference_op,
                                  int64_t iota_dimension,
                                  mlir::Type element_type) {
  const mlir::RankedTensorType reference_type =
      GetTensorTypeOrDie(reference_op);
  const int64_t rank = reference_type.getRank();
  const int64_t requested_dimension = iota_dimension;
  // Support negative indexing.
  if (iota_dimension < 0) {
    iota_dimension += rank;
  }
  if (iota_dimension < 0 || iota_dimension >= rank) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=Callers pass constant dimensions
               error::kInvalidArgument)
           << "iota_dimension " << requested_dimension
           << " out of bounds for rank " << rank;
  }

  if (element_type == nullptr) {
    element_type = reference_type.getElementType();
  }

  if (reference_type.hasStaticShape()) {
    mlir::RankedTensorType iota_type = mlir::RankedTensorType::get(
        reference_type.getShape(), element_type, reference_type.getEncoding());
    return mlir::stablehlo::Iota(reference_op.getBuilder(), iota_type,
                                 iota_dimension);
  }

  mlir::stablehlo::Dimensions input_dims = GetDimensions(reference_op);
  mlir::RankedTensorType static_iota_type =
      mlir::RankedTensorType::get(GetStaticShape(reference_op), element_type);

  mlir::MlirOp iota_op = mlir::stablehlo::Iota(
      reference_op.getBuilder(), static_iota_type, iota_dimension);

  for (size_t i = 0; i < input_dims.size(); ++i) {
    if (input_dims[i].boundOp.has_value()) {
      mlir::MlirOp bound_op =
          mlir::MlirOp(reference_op.getBuilder(), *input_dims[i].boundOp);
      mlir::MlirOp dim_size =
          stablehlo::GetDimensionSize(bound_op, input_dims[i].boundOpDim);
      iota_op = stablehlo::SetDimensionSize(iota_op, dim_size, i);
    }
  }
  return iota_op;
}

absl::StatusOr<DynamicMlirOpResults> ToResultVector(
    absl::StatusOr<mlir::MlirOp> results) {
  TT_ASSIGN_OR_RETURN(auto results_value, results);
  return DynamicMlirOpResults{results_value};
}

namespace {

bool HasMinRowsColsSpec(const absl::Span<const MatrixOutputSpec> output_specs) {
  return absl::c_any_of(output_specs, [](const MatrixOutputSpec& spec) {
    return absl::c_linear_search(spec.trailing_dims,
                                 MatrixDimKind::kMinRowsCols);
  });
}

std::optional<mlir::MlirOp> BuildMinRowsColsRuntimeSize(
    mlir::MlirBuilder& builder, const int64_t m_bound, const int64_t n_bound,
    const std::optional<mlir::MlirOp>& m_runtime,
    const std::optional<mlir::MlirOp>& n_runtime) {
  // Bounded dims always have lower bound >= 2 (DeviceBufferList::MarkDynamic).
  // If min(m_bound, n_bound) < 2, the smaller dim is statically 0 or 1 so
  // min(M, N) is constant; keeping it static also avoids marking a size-1 dim
  // dynamic, which would fail PropagateBoundedDynamism.
  if ((!m_runtime.has_value() && !n_runtime.has_value()) ||
      std::min(m_bound, n_bound) < 2) {
    return std::nullopt;
  }
  if (!n_runtime.has_value() && m_bound <= n_bound) {
    return m_runtime;
  }
  if (!m_runtime.has_value() && n_bound <= m_bound) {
    return n_runtime;
  }
  mlir::MlirOp m_op =
      m_runtime.has_value()
          ? *m_runtime
          : MakeScalarConstant(builder, m_bound, mlir::ElementType::I32);
  mlir::MlirOp n_op =
      n_runtime.has_value()
          ? *n_runtime
          : MakeScalarConstant(builder, n_bound, mlir::ElementType::I32);
  return stablehlo::Min(m_op, n_op);
}

int64_t ExpectedBatchedMatrixOutputRank(const MatrixOutputSpec& spec,
                                        const int64_t batch_rank) {
  const int64_t expected_batch_rank =
      spec.batch_mode == MatrixBatchMode::kInheritInputBatch ? batch_rank : 0;
  return expected_batch_rank + static_cast<int64_t>(spec.trailing_dims.size());
}

void CheckBatchedMatrixOutputRank(mlir::MlirOp output,
                                  const size_t output_index,
                                  const MatrixOutputSpec& spec,
                                  const int64_t batch_rank) {
  ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
      GetTensorTypeOrDie(output).getRank(),
      ExpectedBatchedMatrixOutputRank(spec, batch_rank))
      << "Output " << output_index << " rank mismatch. This is a TorchTPU bug.";
}

mlir::MlirOp RestoreBatchedMatrixOutput(
    mlir::MlirOp output, const size_t output_index,
    const MatrixOutputSpec& spec, const int64_t batch_rank,
    const absl::Span<const std::optional<mlir::MlirOp>> input_runtime_sizes,
    const std::optional<mlir::MlirOp>& m_runtime,
    const std::optional<mlir::MlirOp>& n_runtime,
    const std::optional<mlir::MlirOp>& min_mn_runtime) {
  CheckBatchedMatrixOutputRank(output, output_index, spec, batch_rank);
  const int64_t expected_batch_rank =
      spec.batch_mode == MatrixBatchMode::kInheritInputBatch ? batch_rank : 0;
  const int64_t out_rank = ExpectedBatchedMatrixOutputRank(spec, batch_rank);

  std::vector<std::optional<mlir::MlirOp>> out_runtime_sizes(out_rank);
  for (int64_t d = 0; d < expected_batch_rank; ++d) {
    out_runtime_sizes[d] = input_runtime_sizes[d];
  }
  for (int64_t t = 0; t < static_cast<int64_t>(spec.trailing_dims.size());
       ++t) {
    const int64_t out_dim = expected_batch_rank + t;
    switch (spec.trailing_dims[t]) {
      case MatrixDimKind::kStatic:
        break;
      case MatrixDimKind::kRows:
        out_runtime_sizes[out_dim] = m_runtime;
        break;
      case MatrixDimKind::kCols:
        out_runtime_sizes[out_dim] = n_runtime;
        break;
      case MatrixDimKind::kMinRowsCols:
        out_runtime_sizes[out_dim] = min_mn_runtime;
        break;
    }
  }
  return RestoreDynamicDimSizes(output, out_runtime_sizes);
}

}  // namespace

absl::StatusOr<DynamicMlirOpResults> RunBatchedMatrixOpAtStaticBounds(
    mlir::MlirOp input, const absl::Span<const MatrixOutputSpec> output_specs,
    NAryMlirOpBuilder<1, kDynamicSize> static_builder) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const int64_t input_rank = input_type.getRank();
  ABSL_CHECK_GE(input_rank, 2)  // CRASH_OK=internal invariant.
      << "Expected batched matrix input rank >= 2, got " << input_rank
      << ". This is a TorchTPU bug.";

  const int64_t batch_rank = input_rank - 2;
  if (input_type.hasStaticShape()) {
    TT_ASSIGN_OR_RETURN(DynamicMlirOpResults results,
                        std::move(static_builder)(input));
    ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
        results.size(), output_specs.size())
        << "Expected " << output_specs.size() << " outputs, got "
        << results.size() << ". This is a TorchTPU bug.";
    for (size_t i = 0; i < results.size(); ++i) {
      CheckBatchedMatrixOutputRank(results[i], i, output_specs[i], batch_rank);
    }
    return results;
  }

  TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(input));
  const StaticAtBounds static_input = MakeStaticAtBounds(input);
  const mlir::RankedTensorType static_in_type =
      GetTensorTypeOrDie(static_input.op);
  const int64_t m_bound = static_in_type.getDimSize(input_rank - 2);
  const int64_t n_bound = static_in_type.getDimSize(input_rank - 1);
  const std::optional<mlir::MlirOp>& m_runtime =
      static_input.runtime_sizes[input_rank - 2];
  const std::optional<mlir::MlirOp>& n_runtime =
      static_input.runtime_sizes[input_rank - 1];

  mlir::MlirOp zeroed_input =
      ZeroPastRuntimeSizes(static_input.op, static_input.runtime_sizes);
  TT_ASSIGN_OR_RETURN(DynamicMlirOpResults results,
                      std::move(static_builder)(zeroed_input));
  ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
      results.size(), output_specs.size())
      << "Expected " << output_specs.size() << " outputs, got "
      << results.size() << ". This is a TorchTPU bug.";

  const std::optional<mlir::MlirOp> min_mn_runtime =
      HasMinRowsColsSpec(output_specs)
          ? BuildMinRowsColsRuntimeSize(input.getBuilder(), m_bound, n_bound,
                                        m_runtime, n_runtime)
          : std::nullopt;

  for (size_t i = 0; i < results.size(); ++i) {
    results[i] = RestoreBatchedMatrixOutput(
        results[i], i, output_specs[i], batch_rank, static_input.runtime_sizes,
        m_runtime, n_runtime, min_mn_runtime);
  }
  return results;
}

std::string BuildModuleNameFromPyContext(
    mlir::MLIRContext& mlir_context,
    const PythonContext* absl_nullable python_context) {
  std::string module_name;
  llvm::raw_string_ostream os(module_name);
  os << "tt_jit";
  if (!python_context) {
    return module_name;
  }

  os << "_";
  mlir::Location location = MakeMlirLocation(mlir_context, *python_context);

  // Traverse the location from the current frame up through callee frames
  // until we hit a viable user frame of the form
  //   NameLoc(funcname, FileLineColLoc(filename, line, col));
  // See `torch_tpu::MakeMlirLocation` for more details on this format.
  auto result = location->walk(
      [&]  // REF_CAPTURE_OK=called synchronously
      (mlir::Location child_loc) -> mlir::WalkResult {
        ABSL_VLOG(1) << "[BuildModuleNameFromPyContext] childLoc: "
                     << mlir::debugString(child_loc);
        auto name_loc = mlir::dyn_cast<mlir::NameLoc>(child_loc);
        if (!name_loc) return mlir::WalkResult::advance();
        auto file_line_col_loc =
            mlir::dyn_cast<mlir::FileLineColRange>(name_loc.getChildLoc());
        if (!file_line_col_loc) return mlir::WalkResult::advance();

        const mlir::StringRef func_name = name_loc.getName();
        const mlir::StringRef filename = file_line_col_loc.getFilename();
        const std::string basename =
            GetBasename({filename.data(), filename.size()});

        // Build module name of form `file_L#C#_func`
        os << basename << "_";
        os << "L" << file_line_col_loc.getStartLine();
        os << "C" << file_line_col_loc.getStartColumn();
        os << "_" << func_name;
        return mlir::WalkResult::interrupt();
      });

  // Append the op call chain that caused the materialization
  if (result.wasInterrupted()) {
    os << "_";
  }
  llvm::interleave(python_context->op_call_chain(), os, "_");
  return module_name;
}

void AnnotateBufferDonations(mlir::ModuleOp module,
                             mlir::ArrayRef<int64_t> donated_inputs) {
  // Nothing donated, skip.
  if (donated_inputs.empty()) return;

  mlir::func::FuncOp main = module.lookupSymbol<mlir::func::FuncOp>("main");
  ABSL_CHECK(main)  // CRASH_OK: Should never call API on a malformed module.
      << "MLIR module does not contain a main function for buffer donation.";

  mlir::Builder builder(main.getContext());
  for (int64_t input_idx : donated_inputs) {
    ABSL_CHECK(  // CRASH_OK: Only an infra bug could cause a bad donation idx
        input_idx >= 0 && input_idx < main.getNumArguments())
        << "donated_input " << input_idx << " is out of range [0, "
        << main.getNumArguments() << ")";
    main.setArgAttr(input_idx, "jax.buffer_donor", builder.getBoolAttr(true));
  }
}

absl::StatusOr<mlir::MlirOp> CastIfNeeded(
    mlir::MlirOp op, mlir::ElementType expected_output_type) {
  const mlir::RankedTensorType current_type = GetTensorTypeOrDie(op);

  TT_ASSIGN_OR_RETURN(
      const mlir::ElementType actual_element_type,
      ConvertTo<mlir::ElementType>(current_type.getElementType()));
  const auto expected_scalar_type =
      ConvertTo<at::ScalarType>(expected_output_type);
  const auto actual_scalar_type =
      ConvertTo<at::ScalarType>(actual_element_type);
  TT_RET_CHECK(at::canCast(actual_scalar_type, expected_scalar_type),
               error::kInvalidArgument)
      << "result type " << ToString(actual_scalar_type)
      << " can't be cast to the desired output type "
      << ToString(expected_scalar_type);
  if (actual_element_type != expected_output_type) {
    ABSL_VLOG(3) << "[CastIfNeeded]: Casting needed. "
                 << "current element type: " << ToString(actual_element_type)
                 << ", expected output type: "
                 << ToString(expected_output_type);
    return ComplexSafeConvertElementType(op, expected_output_type);
  }
  ABSL_VLOG(3) << "[CastIfNeeded]: No casting needed. "
               << "Current and expected types are the same: "
               << ToString(actual_element_type);
  return op;
}

absl::Status BuildReduceBody(mlir::RegionBuilder& rb, mlir::Type element_type,
                             c10d::ReduceOp::RedOpType reduce_op_type) {
  switch (reduce_op_type) {
    case c10d::ReduceOp::SUM:
      mlir::stablehlo::buildReduceBody<mlir::stablehlo::AddOp>(
          element_type, rb.getRegion(), rb.getOpBuilder());
      break;
    case c10d::ReduceOp::PRODUCT:
      mlir::stablehlo::buildReduceBody<mlir::stablehlo::MulOp>(
          element_type, rb.getRegion(), rb.getOpBuilder());
      break;
    case c10d::ReduceOp::MIN:
      mlir::stablehlo::buildReduceBody<mlir::stablehlo::MinOp>(
          element_type, rb.getRegion(), rb.getOpBuilder());
      break;
    case c10d::ReduceOp::MAX:
      mlir::stablehlo::buildReduceBody<mlir::stablehlo::MaxOp>(
          element_type, rb.getRegion(), rb.getOpBuilder());
      break;
    case c10d::ReduceOp::BAND:
      mlir::stablehlo::buildReduceBody<mlir::stablehlo::AndOp>(
          element_type, rb.getRegion(), rb.getOpBuilder());
      break;
    case c10d::ReduceOp::BOR:
      mlir::stablehlo::buildReduceBody<mlir::stablehlo::OrOp>(
          element_type, rb.getRegion(), rb.getOpBuilder());
      break;
    case c10d::ReduceOp::BXOR:
      mlir::stablehlo::buildReduceBody<mlir::stablehlo::XorOp>(
          element_type, rb.getRegion(), rb.getOpBuilder());
      break;
    case c10d::ReduceOp::AVG:
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=allreduce.cc converts AVG to SUM
                        // before calling BuildReduceBody
                 error::kInvalidArgument)
             << "BuildReduceBody: 'avg' reduction should be handled using "
                "'sum'";
    case c10d::ReduceOp::PREMUL_SUM:
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=ProcessGroupTpu rejects
                        // PREMUL_SUM before BuildReduceBody
                 error::kInvalidArgument)
             << "BuildReduceBody: 'premul_sum' reduction is not supported";
    case c10d::ReduceOp::UNUSED:
      return TT_ERROR(  // ERROR_COV_INFEASIBLE=ProcessGroupTpu rejects UNUSED
                        // before BuildReduceBody
                 error::kInvalidArgument)
             << "BuildReduceBody: 'unused' is not a valid reduction type";
      // default case not needed, since the switch is exhaustive.
  }
  return absl::OkStatus();
}

mlir::MlirOp BuildFillUninitialized(mlir::MlirBuilder& builder,
                                    mlir::ElementType tensor_element_type,
                                    absl::Span<const int64_t> shape) {
  switch (tensor_element_type) {
    case mlir::ElementType::PRED:
      return MakeConstant(builder, std::numeric_limits<bool>::max(),
                          tensor_element_type, shape);
    case mlir::ElementType::I2:
      return MakeConstant(builder, 1, tensor_element_type, shape);
    case mlir::ElementType::I4:
      return MakeConstant(builder, 7, tensor_element_type, shape);
    case mlir::ElementType::I8:
      return MakeConstant(builder, std::numeric_limits<int8_t>::max(),
                          tensor_element_type, shape);
    case mlir::ElementType::I16:
      return MakeConstant(builder, std::numeric_limits<int16_t>::max(),
                          tensor_element_type, shape);
    case mlir::ElementType::I32:
      return MakeConstant(builder, std::numeric_limits<int32_t>::max(),
                          tensor_element_type, shape);
    case mlir::ElementType::I64:
      return MakeConstant(builder, std::numeric_limits<int64_t>::max(),
                          tensor_element_type, shape);
    case mlir::ElementType::UI2:
      return MakeConstant(builder, 3, tensor_element_type, shape);
    case mlir::ElementType::UI4:
      return MakeConstant(builder, 15, tensor_element_type, shape);
    case mlir::ElementType::UI8:
      return MakeConstant(builder, std::numeric_limits<uint8_t>::max(),
                          tensor_element_type, shape);
    case mlir::ElementType::UI16:
      return MakeConstant(builder, std::numeric_limits<uint16_t>::max(),
                          tensor_element_type, shape);
    case mlir::ElementType::UI32:
      return MakeConstant(builder, std::numeric_limits<uint32_t>::max(),
                          tensor_element_type, shape);
    case mlir::ElementType::UI64:
      return MakeConstant(builder, std::numeric_limits<uint64_t>::max(),
                          tensor_element_type, shape);
    case mlir::ElementType::F4E2M1FN:
    case mlir::ElementType::F6E2M3FN:
    case mlir::ElementType::F6E3M2FN:
      // OCP MX 4-bit and 6-bit float formats have no NaN or Inf encoding, so
      // fill with their maximum finite value like integer types above.
      return MakeConstant(builder,
                          GetMaxFiniteDouble(mlir::getElementType(
                              builder.getContext(), tensor_element_type)),
                          tensor_element_type, shape);
    case mlir::ElementType::BF16:
    case mlir::ElementType::F16:
    case mlir::ElementType::F32:
    case mlir::ElementType::F8E3M4:
    case mlir::ElementType::F8E4M3:
    case mlir::ElementType::F8E4M3FN:
    case mlir::ElementType::F8E4M3FNUZ:
    case mlir::ElementType::F8E4M3B11FNUZ:
    case mlir::ElementType::F8E5M2:
    case mlir::ElementType::F8E5M2FNUZ:
    case mlir::ElementType::F8E5M3FNU:
    case mlir::ElementType::F8E8M0FNU:
    case mlir::ElementType::COMPLEXF32:
      return MakeConstant(builder, std::numeric_limits<float>::quiet_NaN(),
                          tensor_element_type, shape);
    case mlir::ElementType::F64:
    case mlir::ElementType::COMPLEXF64:
      return MakeConstant(builder, std::numeric_limits<double>::quiet_NaN(),
                          tensor_element_type, shape);
      // Default case deliberately omitted to ensure compile-time errors if new
      // element types are not handled.
  }
}

mlir::MlirOp MakeUninitializedBuffer(mlir::MlirBuilder& builder,
                                     const mlir::RankedTensorType tensor_type) {
  ABSL_CHECK(tensor_type != nullptr)  // CRASH_OK=Internal invariant.
      << "Expected non-null tensor_type. This is a TorchTPU bug.";
  ABSL_CHECK(tensor_type.hasStaticShape())  // CRASH_OK=Internal invariant.
      << "Expected statically shaped tensor_type for AllocateBuffer. This is a "
         "TorchTPU bug.";
  ABSL_CHECK(tensor_type.getEncoding() ==  // CRASH_OK=Internal invariant.
             nullptr)
      << "Expected unencoded tensor_type for AllocateBuffer. This is a "
         "TorchTPU bug.";
  if (absl::c_linear_search(tensor_type.getShape(), 0)) {
    return mlir::stablehlo::Constant(
        builder, mlir::makeConstant(mlir::ArrayRef<int64_t>{}, tensor_type));
  }
  return mlir::stablehlo::CustomCall(builder, mlir::TypeRange{tensor_type},
                                     /*inputs=*/{}, "AllocateBuffer")[0];
}

mlir::MlirOp ClampLike(mlir::MlirOp min, mlir::MlirOp operand,
                       mlir::MlirOp max) {
  if (GetTensorTypeOrDie(operand).hasStaticShape()) {
    return stablehlo::Clamp(min, operand, max);
  }
  // Same semantics as stablehlo.clamp: min(max(operand, min), max).
  mlir::MlirOp lower_clamped = stablehlo::Max(operand, min);
  return stablehlo::Min(lower_clamped, max);
}

mlir::MlirOp GetNumElements(mlir::MlirOp input, mlir::Type element_type,
                            mlir::ArrayRef<int64_t> dims) {
  // Set `dims` to all dimensions if not specified.
  mlir::RankedTensorType type = GetTensorTypeOrDie(input);
  mlir::SmallVector<int64_t> all_dims(type.getRank());
  if (dims.empty()) {
    std::iota(all_dims.begin(), all_dims.end(), 0);
    dims = all_dims;
  }

  // Count all static dimensions, keep track if dynamic dim is queried.
  bool found_dynamic = false;
  auto shape = type.getShape();
  int64_t num_elements = 1;
  for (int64_t dim : dims) {
    bool is_dynamic = mlir::ShapedType::isDynamic(shape[dim]);
    found_dynamic |= is_dynamic;
    if (!is_dynamic) {
      num_elements *= shape[dim];
    }
  }

  // Static case - emit constant.
  mlir::MlirOp num_elements_op =
      MakeScalarConstant(input.getBuilder(), num_elements, element_type);
  if (!found_dynamic) {
    return num_elements_op;
  }

  // Bounded dynamic case - multiply static dim count by dynamic dims.
  for (int64_t dim : dims) {
    if (mlir::ShapedType::isDynamic(shape[dim])) {
      mlir::MlirOp dim_size = mlir::stablehlo::GetDimensionSize(input, dim);
      mlir::MlirOp dim_size_cast =
          mlir::stablehlo::ConvertElementType(dim_size, element_type);
      num_elements_op = mlir::stablehlo::Mul(num_elements_op, dim_size_cast);
    }
  }
  return num_elements_op;
}

mlir::ModuleOp GetModuleOp(mlir::MlirBuilder& builder) {
  mlir::Operation* parent = builder.getOpBuilder().getBlock()->getParentOp();
  // The insertion block may belong to the module itself rather than to a
  // function nested in it. getParentOfType starts at the op above the one it
  // is called on, so it never returns that op -- here it would return null.
  // Check the parent op itself first.
  if (auto module = mlir::dyn_cast<mlir::ModuleOp>(parent)) return module;
  return parent->getParentOfType<mlir::ModuleOp>();
}

namespace {

[[nodiscard]] bool IsBounded(const stablehlo::DimensionInfo& dim) {
  return dim.boundOp.has_value();
}

[[nodiscard]] bool NeedsDynamicReshape(
    mlir::MlirOp input, const stablehlo::Dimensions& output_dims) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  if (input_type.hasStaticShape()) {
    return false;
  }

  // stablehlo.reshape restricts its result to at most one bounded dimension,
  // and XLA's HLO reshape shape inference rejects non-outer degenerate bounded
  // dimensions and cannot reliably infer splits/merges (or shapes with size-0
  // dims, which CommonFactors merges across). Keep stablehlo.reshape for a
  // single bounded dim only when it keeps its upper bound and prefix product
  // with no size-0 dims.
  const int64_t num_bounded_dims = absl::c_count_if(output_dims, IsBounded);
  if (num_bounded_dims != 1) {
    return num_bounded_dims > 1;
  }
  const stablehlo::Dimensions input_dims = GetDimensions(input);
  if (absl::c_count_if(input_dims, IsBounded) != 1) {
    return true;
  }
  const auto in_it = absl::c_find_if(input_dims, IsBounded);
  const auto out_it = absl::c_find_if(output_dims, IsBounded);
  if (in_it->size == 1 || in_it->size != out_it->size) {
    return true;
  }
  const Dimensions input_shape = GetStaticShape(input);
  const Dimensions output_shape = GetStaticShape(output_dims);
  if (absl::c_linear_search(input_shape, 0) ||
      absl::c_linear_search(output_shape, 0)) {
    return true;
  }
  const absl::StatusOr<int64_t> in_prefix = NumElements(
      absl::MakeConstSpan(input_shape).first(in_it - input_dims.begin()));
  const absl::StatusOr<int64_t> out_prefix = NumElements(
      absl::MakeConstSpan(output_shape).first(out_it - output_dims.begin()));
  return !in_prefix.ok() || !out_prefix.ok() || *in_prefix != *out_prefix;
}

// Returns the runtime size of each dimension in `dims` as an i32 scalar: the
// size of its `boundOp` at `boundOpDim` (which must be set) if bounded, or a
// constant `size` if static.
std::vector<mlir::MlirOp> GetRuntimeSizes(
    mlir::MlirBuilder& builder, const mlir::stablehlo::Dimensions& dims) {
  const mlir::Type i32_type = builder.getOpBuilder().getI32Type();
  std::vector<mlir::MlirOp> sizes;
  sizes.reserve(dims.size());
  for (const mlir::stablehlo::DimensionInfo& dim : dims) {
    if (!dim.boundOp.has_value()) {
      sizes.push_back(MakeScalarConstant(builder, dim.size, i32_type));
      continue;
    }
    ABSL_CHECK_GE(  // CRASH_OK=bounded dims need a boundOpDim.
        dim.boundOpDim, 0);
    mlir::MlirOp bound_op(builder, *dim.boundOp);
    sizes.push_back(
        mlir::stablehlo::GetDimensionSize(bound_op, dim.boundOpDim));
  }
  return sizes;
}

// Reshapes `op` to `output_dims` with `stablehlo.dynamic_reshape` using the
// provided i32 scalar `output_sizes`.
mlir::MlirOp DynamicReshapeWithRuntimeSizes(
    mlir::MlirOp op, const mlir::stablehlo::Dimensions& output_dims,
    absl::Span<const mlir::MlirOp> output_sizes) {
  ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
      output_dims.size(), output_sizes.size());
  // A rank-0 result has no bounded dimension, and Concatenate needs at least
  // one input.
  ABSL_CHECK(  // CRASH_OK=internal invariant.
      !output_dims.empty())
      << "DynamicReshapeWithRuntimeSizes requires a result of rank at least 1";
  std::vector<mlir::MlirOp> shape_parts;
  shape_parts.reserve(output_sizes.size());
  for (mlir::MlirOp size : output_sizes) {
    shape_parts.push_back(mlir::stablehlo::Reshape(size, {1}));
  }
  mlir::MlirOp output_shape =
      mlir::stablehlo::Concatenate(op.getBuilder(), shape_parts, /*dim=*/0);
  mlir::RankedTensorType result_type = mlir::stablehlo::getRankedTensorType(
      output_dims, GetTensorTypeOrDie(op).getElementType());
  return mlir::stablehlo::DynamicReshape(result_type, op, output_shape);
}

}  // namespace

mlir::MlirOp Reshape(mlir::MlirOp input,
                     const mlir::stablehlo::Dimensions& output_dims,
                     absl::Span<const mlir::MlirOp> output_sizes) {
  if (!output_sizes.empty()) {
    ABSL_CHECK_EQ(  // CRASH_OK=internal invariant.
        output_dims.size(), output_sizes.size());
  }
  if (NeedsDynamicReshape(input, output_dims)) {
    if (output_sizes.empty()) {
      return DynamicReshapeWithRuntimeSizes(
          input, output_dims, GetRuntimeSizes(input.getBuilder(), output_dims));
    }
    return DynamicReshapeWithRuntimeSizes(input, output_dims, output_sizes);
  }
  const mlir::RankedTensorType result_type = stablehlo::getRankedTensorType(
      output_dims, GetTensorTypeOrDie(input).getElementType());
  return stablehlo::Reshape(result_type, input);
}

absl::StatusOr<mlir::MlirOp> Unsqueeze(mlir::MlirOp input, int64_t dim) {
  // Get input dimensions
  auto type = GetTensorTypeOrDie(input);
  mlir::stablehlo::Dimensions output_dims = GetDimensions(input);

  // Insert a new dimension at the given position.
  int64_t rank = type.getRank();
  TT_ASSIGN_OR_RETURN(dim, SafeWrapDim(dim, rank + 1));
  output_dims.insert(output_dims.begin() + dim, {1});

  return Reshape(input, output_dims);
}

absl::StatusOr<mlir::MlirOp> Squeeze(mlir::MlirOp input,
                                     absl::Span<const int64_t> dims) {
  auto type = GetTensorTypeOrDie(input);
  auto input_shape = type.getShape();
  int64_t rank = type.getRank();
  std::vector<bool> dim_squeezed(rank, false);
  bool will_squeeze = false;
  for (int64_t dim : dims) {
    int64_t d = dim < 0 ? dim + rank : dim;
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Current usages are guaranteed to be
                   // within range.
        d >= 0 && d < rank, error::kInvalidArgument)
        << "invalid dimension, expected to be within [-" << rank << ", " << rank
        << "), got " << dim << " for tensor with " << rank << " dimensions";
    if (input_shape[d] == 1) {
      dim_squeezed[d] = true;
      will_squeeze = true;
    }
  }

  if (!will_squeeze) {
    return input;
  }

  mlir::stablehlo::Dimensions input_dims = GetDimensions(input);
  mlir::stablehlo::Dimensions output_dims;
  for (int64_t i = 0; i < rank; ++i) {
    if (!dim_squeezed[i]) {
      output_dims.push_back(input_dims[i]);
    }
  }

  return Reshape(input, output_dims);
}

mlir::MlirOp Flatten(mlir::MlirOp input) {
  auto type = GetTensorTypeOrDie(input);
  if (type.hasStaticShape()) {
    return mlir::stablehlo::Reshape(input, {type.getNumElements()});
  }
  // Calculate the new upper bound by multiplying static extents
  // i.e. [1,2,<=10] -> [<=20]
  mlir::stablehlo::Dimensions dims = GetDimensions(input);
  int64_t new_bound = llvm::accumulate(
      dims, int64_t{1}, [](int64_t a, const mlir::stablehlo::DimensionInfo& b) {
        return a * b.size;
      });
  mlir::stablehlo::DimensionInfo new_dim{.size = new_bound,
                                         .boundOp = input.getValue()};
  mlir::RankedTensorType new_type =
      stablehlo::getRankedTensorType({new_dim}, type.getElementType());
  // Reshape seems to work for dynamic flatten, if any bugs pop up we can flip
  // this to use dynamic_reshape instead.
  return stablehlo::Reshape(new_type, input);
}

// Slice if left_pad or right_pad is negative to truncate the vector,
// otherwise return op.
absl::StatusOr<mlir::MlirOp> BuildMaybeSlice(mlir::MlirOp op, int64_t dimension,
                                             int64_t left_pad,
                                             int64_t right_pad) {
  if (left_pad >= 0 && right_pad >= 0) {
    return op;
  }

  TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(op));

  // Slice at the upper bounds of bounded dynamic dimensions. This is a no-op
  // for static shapes.
  StaticAtBounds static_op = MakeStaticAtBounds(op);
  Dimensions input_shape = GetStaticShape(static_op.op);

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Current usages are guaranteed to be
                 // within range.
      dimension < input_shape.size(), error::kInvalidArgument)
      << "dimension " << dimension << " is out of range [0, "
      << input_shape.size() << ")";

  // Left and right dimensions for slicing (a vector of 0s and of max vals)
  // and a vector of stride 1.
  auto left_dim = Dimensions(input_shape.size(), 0);
  auto right_dim = input_shape;
  if (left_pad < 0) {
    left_dim[dimension] -= left_pad;
  }
  if (right_pad < 0) {
    right_dim[dimension] = input_shape[dimension] + right_pad;
  }
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Current usages are guaranteed to be
                 // within range.
      left_dim[dimension] <= right_dim[dimension], error::kInvalidArgument)
      << "padding values for dimension " << dimension
      << " exceeds tensor size.";
  auto strides = Dimensions(input_shape.size(), 1);

  mlir::MlirOp sliced =
      mlir::stablehlo::Slice(static_op.op, left_dim, right_dim, strides);

  // A bounded `dimension` keeps the elements of `op` from `left_dim` up to its
  // runtime size minus the right truncation, so its runtime size shrinks by
  // the total truncation (clamped at 0). No element past the runtime size of
  // `op` is read within the new runtime size.
  if (std::optional<mlir::MlirOp>& size = static_op.runtime_sizes[dimension];
      size.has_value()) {
    const int64_t truncation =
        left_dim[dimension] + input_shape[dimension] - right_dim[dimension];
    const mlir::Type size_type = GetElementTypeOrSelf(*size);
    mlir::MlirOp truncation_op =
        MakeScalarConstant(op.getBuilder(), truncation, size_type);
    mlir::MlirOp shrunk = stablehlo::Subtract(*size, truncation_op);
    mlir::MlirOp zero = MakeScalarConstant(op.getBuilder(), 0, size_type);
    size = stablehlo::Max(shrunk, zero);
  }
  return RestoreDynamicDimSizes(sliced, static_op.runtime_sizes);
}

namespace {

// Rolls `input` by `shift` along `dim`, a bounded dynamic dimension made static
// at its upper bound, within its runtime size `runtime_size`. Elements past
// the runtime size are unspecified.
[[nodiscard]] mlir::MlirOp RollBoundedDimension(mlir::MlirOp input,
                                                const int64_t dim,
                                                const int64_t shift,
                                                mlir::MlirOp runtime_size) {
  mlir::MlirBuilder& builder = input.getBuilder();
  // (shift % size + size) % size in 64 bits, as `shift` may not fit in 32. A
  // runtime size of 0 counts as 1 to avoid a remainder by 0, since there is
  // nothing to roll.
  mlir::MlirOp size_i64 =
      stablehlo::ConvertElementType(runtime_size, mlir::ElementType::I64);
  mlir::MlirOp one = MakeScalarConstant(builder, 1, mlir::ElementType::I64);
  mlir::MlirOp size = stablehlo::Max(size_i64, one);
  mlir::MlirOp shift_op =
      MakeScalarConstant(builder, shift, mlir::ElementType::I64);
  mlir::MlirOp normalized_shift = stablehlo::Rem(shift_op, size);
  normalized_shift = stablehlo::Add(normalized_shift, size);
  normalized_shift = stablehlo::Rem(normalized_shift, size);
  mlir::MlirOp normalized_shift_i32 =
      stablehlo::ConvertElementType(normalized_shift, mlir::ElementType::I32);
  mlir::MlirOp split_point =
      stablehlo::Subtract(runtime_size, normalized_shift_i32);

  // Write a second copy of `input` right after its first `runtime_size`
  // elements, then take the window that starts at the split point:
  //   [ a_0 ... a_m | b_0 ... b_k | a_0 ... a_m | b_0 ... b_k | ... ]
  //                 ^             ^
  //           split_point    runtime_size
  mlir::MlirOp doubled = stablehlo::Concatenate(builder, {input, input}, dim);
  llvm::SmallVector<mlir::MlirOp> start_indices(
      GetTensorTypeOrDie(input).getRank(),
      MakeScalarConstant(builder, 0, mlir::ElementType::I32));
  start_indices[dim] = runtime_size;
  doubled = stablehlo::DynamicUpdateSlice(doubled, input, start_indices);
  start_indices[dim] = split_point;
  return stablehlo::DynamicSlice(doubled, start_indices, GetStaticShape(input));
}

}  // namespace

absl::StatusOr<mlir::MlirOp> Roll(mlir::MlirOp input,
                                  const absl::Span<const int64_t> shifts,
                                  const absl::Span<const int64_t> dims) {
  TT_RETURN_IF_ERROR(ValidateDynamicBoundsFitInt32(input));

  // Roll at the upper bounds: slices give static results, and the split point
  // of a bounded dimension depends on its runtime size.
  const StaticAtBounds static_input = MakeStaticAtBounds(input);
  const Dimensions shape = GetStaticShape(static_input.op);
  const Strides strides(shape.size(), 1);
  mlir::MlirBuilder& builder = input.getBuilder();
  mlir::MlirOp result = static_input.op;

  // Apply a 1-D roll to each dimension.
  for (size_t i = 0; i < dims.size(); ++i) {
    const int64_t dim = dims[i];
    if (const std::optional<mlir::MlirOp>& runtime_size =
            static_input.runtime_sizes[dim];
        runtime_size.has_value()) {
      result = RollBoundedDimension(result, dim, shifts[i], *runtime_size);
      continue;
    }
    const int64_t dim_size = shape[dim];
    if (dim_size == 0) continue;
    const int64_t normalized_shift =
        (shifts[i] % dim_size + dim_size) % dim_size;
    if (normalized_shift == 0) continue;

    // For this particular dimension, we want:
    //   [ a_0 ... a_n | b_0 ... b_n ] -> [ b_0 ... b_n | a_0 ... a_n ]
    //                 ^
    //             split_point
    const int64_t split_point = dim_size - normalized_shift;
    const Indices a_start(shape.size(), 0);
    Indices a_end = shape;
    a_end[dim] = split_point;
    Indices b_start(shape.size(), 0);
    b_start[dim] = split_point;

    mlir::MlirOp a = stablehlo::Slice(result, a_start, a_end, strides);
    mlir::MlirOp b = stablehlo::Slice(result, b_start, shape, strides);
    result = stablehlo::Concatenate(builder, {b, a}, dim);
  }
  return RestoreDynamicDimSizes(result, static_input.runtime_sizes);
}

Dimensions GetAllDimensions(mlir::MlirOp op) {
  Dimensions dims(GetTensorTypeOrDie(op).getRank());
  absl::c_iota(dims, 0);
  return dims;
}

Dimensions GetBatchDimensions(int64_t rank, int64_t dim) {
  Dimensions batching_dims;
  if (rank > 1) {
    batching_dims.reserve(rank - 1);
  }
  for (int64_t i = 0; i < rank; ++i) {
    if (i == dim) continue;
    batching_dims.push_back(i);
  }
  return batching_dims;
}

mlir::MlirOp SliceBatchDimensions(mlir::MlirOp self, int64_t dim,
                                  const mlir::RankedTensorType& index_type) {
  const mlir::RankedTensorType self_type = GetTensorTypeOrDie(self);
  const int64_t rank = self_type.getRank();
  bool needs_slice = false;
  Indices slice_limits = CopyIntVector(self_type.getShape());
  for (int64_t d = 0; d < rank; ++d) {
    if (d != dim && self_type.getDimSize(d) > index_type.getDimSize(d)) {
      slice_limits[d] = index_type.getDimSize(d);
      needs_slice = true;
    }
  }

  if (!needs_slice) {
    return self;
  }

  const Indices start_indices(rank, 0);
  const Indices strides(rank, 1);
  return mlir::stablehlo::Slice(self, start_indices, slice_limits, strides);
}

absl::StatusOr<mlir::MlirOp> PromoteFloatDtype(
    mlir::MlirOp op, mlir::ElementType min_precision) {
  mlir::RankedTensorType op_type = GetTensorTypeOrDie(op);
  mlir::Type min_type = mlir::getElementType(op.getContext(), min_precision);
  if (!IsFloatType(op_type)) {
    return op;
  }
  if (!min_type.isFloat()) {
    return TT_ERROR(  // ERROR_COV_INFEASIBLE=All callers pass default F32
                      // min_precision
               error::kInvalidArgument)
           << "min_precision must be a float type, got "
           << mlir::debugString(min_type);
  }
  if (op_type.getElementTypeBitWidth() >= min_type.getIntOrFloatBitWidth()) {
    return op;
  }
  return CastIfNeeded(op, min_precision);
}

absl::StatusOr<uint64_t> ComputePhiloxStepCount(const int64_t num_elements,
                                                const int64_t bit_width) {
  ABSL_CHECK_GE(num_elements, 0)  // CRASH_OK
      << "Expected num_elements >= 0. This is a TorchTPU bug.";
  ABSL_CHECK_GE(bit_width, 0)  // CRASH_OK
      << "Expected bit_width >= 0. This is a TorchTPU bug.";

  // Do the computation as unsigned numbers to match CUDA behavior.
  const uint64_t num_elements_u64 = static_cast<uint64_t>(num_elements);
  const uint64_t bit_width_u64 = static_cast<uint64_t>(bit_width);

  // Note that num_bits = num_elements * bit_width.
  // Each Philox step consumes 128 bits of randomness and increments the offset
  // by 1.
  TT_ASSIGN_OR_RETURN(const uint64_t num_bits_u64,
                      SafeMultiply(num_elements_u64, bit_width_u64));
  // Ceiling division by 128 without overflowing `num_bits_u64 + 127` near
  // `UINT64_MAX`.
  return num_bits_u64 / 128u + (num_bits_u64 % 128u != 0 ? 1u : 0u);
}

mlir::MlirOp BuildRngStepOffsetShlo(mlir::MlirOp state,
                                    const uint64_t step_offset) {
  auto& builder = state.getBuilder();
  const mlir::RankedTensorType tensor_ui64_type =
      mlir::makeTensorType(builder.getContext(), {2}, mlir::ElementType::UI64);
  const mlir::DenseElementsAttr value_attr = mlir::DenseElementsAttr::get(
      tensor_ui64_type, llvm::ArrayRef<uint64_t>({0, step_offset}));
  mlir::MlirOp increment_tensor =
      mlir::stablehlo::Constant(builder, value_attr);

  // output_state[0] = initial_state[0] + 0
  // output_state[1] = initial_state[1] + step_offset
  return mlir::stablehlo::Add(state, increment_tensor);
}

//////
// Reshape Utilities

namespace {
std::string ReshapeTypeToString(ReshapeType type) {
  switch (type) {
    case ReshapeType::kCollapse:
      return "collapse";
    case ReshapeType::kFlatten:
      return "flatten";
    case ReshapeType::kExpand:
      return "expand";
    case ReshapeType::kTransposeLike:
      return "transpose_like";
    case ReshapeType::kUnknown:
      return "unknown";
  }
}

// Returns a debug string for shape transitions of form: `from [1,2] to [3,4]`.
std::string ShapeTransitionToString(absl::Span<const int64_t> shape_before,
                                    absl::Span<const int64_t> shape_after) {
  return absl::StrCat("from ", ToString(shape_before), " to ",
                      ToString(shape_after));
}

std::optional<llvm::SmallVector<mlir::ReassociationIndices>>
GetReassociationIndicesForReshape(const Dimensions& static_shape_before,
                                  const Dimensions& static_shape_after) {
  if (static_shape_before.size() > static_shape_after.size())
    return mlir::getReassociationIndicesForCollapse(static_shape_before,
                                                    static_shape_after);
  if (static_shape_before.size() < static_shape_after.size())
    return mlir::getReassociationIndicesForCollapse(static_shape_after,
                                                    static_shape_before);
  return std::nullopt;
}

absl::Status HandleCollapseReshape(
    mlir::MlirOp op, const ReshapeReassociation& reassociation,
    const mlir::stablehlo::Dimensions& op_dims,
    const Dimensions& static_shape_after,
    mlir::SmallVector<mlir::stablehlo::DimensionInfo>& output_dims) {
  // Collapse: reassociation[output_idx] gives {input_idx, ...}
  // Ex: [1, 2, 3, 4] -> [1, 2, 12]
  // reassociation[outputIdx = 0] = inputIdx 0
  // reassociation[outputIdx = 1] = inputIdx 1
  // reassociation[outputIdx = 2] = inputIdx 2, 3
  for (int64_t outputIdx = 0; outputIdx < reassociation.reassociation.size();
       ++outputIdx) {
    const auto& group = reassociation.reassociation[outputIdx];
    bool contains_dynamic_input = false;
    for (int64_t inputIdx : group) {
      if (op_dims[inputIdx].boundOp.has_value()) {
        contains_dynamic_input = true;
        break;
      }
    }
    if (!contains_dynamic_input) continue;

    const int64_t output_group_bounded_size =
        std::accumulate(group.begin(), group.end(), 1L,
                        [&]  // REF_CAPTURE_OK=called synchronously
                        (int64_t acc, int64_t inputIdx) {
                          return acc * op_dims[inputIdx].size;
                        });
    int64_t output_bound_dim = outputIdx;
    int64_t output_dyn_bound = output_group_bounded_size;

    ABSL_CHECK(  // CRASH_OK=should not happen, would imply a bug in the code
        static_shape_after[output_bound_dim] <= output_dyn_bound)
        << "output static shape at bound dim " << output_bound_dim
        << " for output shape [" << absl::StrJoin(static_shape_after, ",")
        << "] is greater than the inferred bound of " << output_dyn_bound;

    output_dims[output_bound_dim] = {.size = output_dyn_bound,
                                     .boundOp = op.getValue()};

    ABSL_VLOG(3) << "[HandleCollapseReshape] outputIdx: " << outputIdx
                 << " output_dyn_bound: " << output_dyn_bound;
  }
  return absl::OkStatus();
}

absl::Status HandleExpandReshape(
    mlir::MlirOp op, const ReshapeReassociation& reassociation,
    const mlir::stablehlo::Dimensions& op_dims,
    const Dimensions& static_shape_before, const Dimensions& static_shape_after,
    mlir::SmallVector<mlir::stablehlo::DimensionInfo>& output_dims) {
  // Expansion: reassociation[input_idx] gives {output_idx, ...}
  // Ex: [1, 2, 12] -> [1, 2, 3, 4]
  // reassociation[inputIdx = 0] = outputIdx 0
  // reassociation[inputIdx = 1] = outputIdx 1
  // reassociation[inputIdx = 2] = outputIdx 2, 3
  for (int64_t inputIdx = 0; inputIdx < op_dims.size(); ++inputIdx) {
    if (!op_dims[inputIdx].boundOp.has_value()) continue;

    ABSL_CHECK(  // CRASH_OK=would imply a bug in
                 // getReassociationIndicesForReshape
        inputIdx < reassociation.reassociation.size())
        << "invalid reassociation map, input bound dim " << inputIdx
        << " is out of bounds for reassociation "
        << ShapeTransitionToString(static_shape_before, static_shape_after);
    const auto& outputGroup = (reassociation.reassociation)[inputIdx];
    int64_t output_bound_dim = -1;
    int64_t output_dyn_bound = -1;

    if (outputGroup.size() == 1) {
      output_bound_dim = outputGroup[0];
      output_dyn_bound =
          op_dims[inputIdx].size;  // Bound is directly transferred
    } else {
      Dimensions non_one_output_dims;
      absl::c_copy_if(outputGroup, std::back_inserter(non_one_output_dims),
                      [&](int64_t dim) {  // REF_CAPTURE_OK=called synchronously
                        return static_shape_after[dim] != 1;
                      });
      if (non_one_output_dims.size() == 1) {
        output_bound_dim = non_one_output_dims[0];
        output_dyn_bound =
            op_dims[inputIdx].size;  // Bound is directly transferred
      } else {
        const std::string_view reason =
            non_one_output_dims.empty()
                ? " maps only to unit output dimensions "
                : " splits into multiple non-unit output dimensions ";
        const absl::Span<const int64_t> ambiguous_dims =
            non_one_output_dims.empty()
                ? absl::MakeConstSpan(outputGroup)
                : absl::MakeConstSpan(non_one_output_dims);
        return TT_ERROR(error::kInvalidArgument)
               << "cannot infer which output dimension should be bounded "
                  "dynamic when reshaping from "
               << ToString(static_shape_before) << " to "
               << ToString(static_shape_after) << ": bounded input dimension "
               << inputIdx << reason << ToString(ambiguous_dims);
      }
    }
    ABSL_CHECK(  // CRASH_OK=should not happen, would imply a bug in the code
        static_shape_after[output_bound_dim] <= output_dyn_bound)
        << "output static shape at bound dim " << output_bound_dim
        << " for output shape [" << absl::StrJoin(static_shape_after, ",")
        << "] is greater than the inferred bound of " << output_dyn_bound;
    output_dims[output_bound_dim] = {.size = output_dyn_bound,
                                     .boundOp = op.getValue(),
                                     .boundOpDim = inputIdx};
    ABSL_VLOG(3) << "[HandleExpandReshape] output_bound_dim: "
                 << output_bound_dim
                 << " output_dyn_bound: " << op_dims[inputIdx].size;
  }
  return absl::OkStatus();
}

Dimensions GetCoreShape(const Dimensions& shape) {
  Dimensions core_shape;
  for (int64_t i = 0; i < shape.size(); ++i) {
    if (shape[i] != 1) {
      core_shape.push_back(shape[i]);
    }
  }
  return core_shape;
}

absl::Status HandleTransposeLikeReshape(
    mlir::MlirOp op, const mlir::stablehlo::Dimensions& op_dims,
    const Dimensions& shape_before, const Dimensions& shape_after,
    mlir::SmallVector<mlir::stablehlo::DimensionInfo>& output_dims) {
  // Transpose-like: non-1 dimensions keep their relative order across
  // `shape_before` and `shape_after`, while size-1 dimensions may be added,
  // removed, or moved. We map non-1 dimensions to transfer bounds.
  const int rank_before = shape_before.size();
  const int rank_after = shape_after.size();

  for (int i = 0, j = 0; i < rank_before || j < rank_after; ++i, ++j) {
    // Find the next non-one dimension in both input and output shapes.
    while (i < rank_before && shape_before[i] == 1) {
      TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=MarkDynamic requires
                     // lower_bound >= 2, so public Python APIs cannot
                     // mark a size-1 dimension as bounded dynamic.
          !op_dims[i].boundOp.has_value(), error::kInternal)
          << "bounded input dimension " << i
          << " has static size 1 when reshaping "
          << ShapeTransitionToString(shape_before, shape_after)
          << "; this is a TorchTPU bug";
      ++i;
    }
    while (j < rank_after && shape_after[j] == 1) {
      ++j;
    }

    // If we've reached the end of either shape, we must have also reached
    // the end of the other shape for a valid transpose-like reshape.
    if (i == rank_before || j == rank_after) {
      ABSL_CHECK(  // CRASH_OK=invalid transpose-like reshape
          i == rank_before && j == rank_after)
          << "mismatched non-one dimensions for transpose-like reshape "
          << ShapeTransitionToString(shape_before, shape_after);
      return absl::OkStatus();
    }

    // The non-one dimensions must have the same size for a valid transpose-like
    // reshape.
    ABSL_CHECK(  // CRASH_OK=invalid transpose-like reshape
        shape_before[i] == shape_after[j])
        << "mismatched non-one dimensions for transpose-like reshape "
        << ShapeTransitionToString(shape_before, shape_after);

    // Transfer bounded dynamism from input to output.
    if (op_dims[i].boundOp.has_value()) {
      output_dims[j] = {
          .size = op_dims[i].size, .boundOp = op.getValue(), .boundOpDim = i};
    }
  }

  return absl::OkStatus();
}

// Returns the runtime size, as an i32 scalar, of each result dimension of the
// reshape of `input` to `output_dims` with reassociation `reassociation`. A
// bounded result dimension has the runtime size of its `boundOpDim` of `input`,
// or (for collapse) the product of the runtime sizes of its input group.
std::vector<mlir::MlirOp> GetReshapeOutputRuntimeSizes(
    mlir::MlirOp input, const ReshapeReassociation& reassociation,
    const mlir::stablehlo::Dimensions& output_dims) {
  mlir::MlirBuilder& builder = input.getBuilder();
  const mlir::Type i32_type = builder.getOpBuilder().getI32Type();
  std::vector<mlir::MlirOp> sizes;
  sizes.reserve(output_dims.size());
  for (int64_t j = 0; j < static_cast<int64_t>(output_dims.size()); ++j) {
    const mlir::stablehlo::DimensionInfo& dim = output_dims[j];
    if (!dim.boundOp.has_value()) {
      sizes.push_back(MakeScalarConstant(builder, dim.size, i32_type));
    } else if (dim.boundOpDim >= 0) {
      sizes.push_back(mlir::stablehlo::GetDimensionSize(input, dim.boundOpDim));
    } else {
      // Only collapse leaves boundOpDim unset: multiply the merged input dims.
      ABSL_DCHECK(reassociation.type == ReshapeType::kCollapse);
      sizes.push_back(
          GetNumElements(input, i32_type, reassociation.reassociation[j]));
    }
  }
  return sizes;
}

}  // namespace

// Returns a string representation of the reassociation indices for debugging.
std::string ReassociationToString(const ReshapeReassociation& reassociation) {
  ReshapeType type = reassociation.type;
  std::string result = ReshapeTypeToString(type);
  if (reassociation.reassociation.empty()) {
    return result;
  }
  // Collapse{[2,2,4]->[4,4]}: [0,1,2] -> {0,1}, {2}
  // Expand{[4,4]->[2,2,4]}: [0,1] -> {0}, {0}, {1}
  return absl::StrCat(
      result,
      absl::StrJoin(
          reassociation.reassociation, ",",
          [](std::string* out, const mlir::ReassociationIndices& group) {
            absl::StrAppend(out, "{", absl::StrJoin(group, ","), "}");
          }));
}

// Determines the reshape type for the given input and output shapes.
// Basic function for now, but room to grow into other reshape types.
ReshapeType GetReshapeType(const Dimensions& static_shape_before,
                           const Dimensions& static_shape_after) {
  if (static_shape_before.size() == static_shape_after.size() &&
      GetCoreShape(static_shape_before) == GetCoreShape(static_shape_after)) {
    return ReshapeType::kTransposeLike;
  }
  if (static_shape_after.size() > static_shape_before.size()) {
    return ReshapeType::kExpand;
  }
  if (static_shape_after.size() == 1) {
    return ReshapeType::kFlatten;
  }
  return ReshapeType::kCollapse;
}

// Returns the reassociation indices for the given input and output shapes.
// See ReshapeFromStaticDimensions for more details on reassociation storage.
// See ReshapeType for more details on supported reshape types.
absl::StatusOr<ReshapeReassociation> GetReshapeReassociation(
    const Dimensions& static_shape_before,
    const Dimensions& static_shape_after) {
  ReshapeType reshape_type =
      GetReshapeType(static_shape_before, static_shape_after);
  if (reshape_type == ReshapeType::kFlatten ||
      reshape_type == ReshapeType::kTransposeLike) {
    // No need to reassociation for flattening or transpose-like reshapes.
    return ReshapeReassociation{reshape_type, {}};
  }

  // Below is a restriction of the MLIR getReassociationIndicesForReshape
  TT_RET_CHECK(static_shape_before.size() != static_shape_after.size(),
               error::kInvalidArgument)
      << "reshape reassociation not supported for same sized reshapes: "
      << ShapeTransitionToString(static_shape_before, static_shape_after);

  // Determine the reassociation indices from the static shapes.
  // This is used to determine the output dimension that needs to be bounded
  // and the bound value.
  auto reassociation = GetReassociationIndicesForReshape(static_shape_before,
                                                         static_shape_after);
  if (!reassociation.has_value() &&
      GetCoreShape(static_shape_before) == GetCoreShape(static_shape_after)) {
    // Moving size-1 dimensions across non-1 dimensions while changing rank
    // cannot be represented as a contiguous collapse/expand, but leaves the
    // non-1 core shape unchanged.
    return ReshapeReassociation{ReshapeType::kTransposeLike, {}};
  }

  TT_RET_CHECK(reassociation.has_value(), error::kInvalidArgument)
      << "unable to determine reassociation indices "
      << ShapeTransitionToString(static_shape_before, static_shape_after);
  return ReshapeReassociation{reshape_type, std::move(reassociation.value())};
}

absl::StatusOr<mlir::MlirOp> ReshapeFromStaticDimensions(
    mlir::MlirOp op, const Dimensions& static_shape_before,
    const Dimensions& static_shape_after) {
  auto type = GetTensorTypeOrDie(op);

  ABSL_VLOG(3) << "[ReshapeFromStaticDimensions] op: "
               << mlir::debugString(type) << " "
               << ShapeTransitionToString(static_shape_before,
                                          static_shape_after);

  // If the input shape is static, we can directly call the stablehlo::Reshape
  // function.
  if (type.hasStaticShape()) {
    return mlir::stablehlo::Reshape(op, static_shape_after);
  }

  ABSL_CHECK(  // CRASH_OK=input op rank must match static shape
      static_shape_before.size() == type.getRank())
      << "input op and static shape before should have the same rank, got "
      << type.getRank() << " for op " << mlir::debugString(type) << " and "
      << static_shape_before.size()
      << " for static_shape_before: " << ToString(static_shape_before);

  // Determine the reassociation indices from the static shapes.
  // This is used to determine the output dimension that needs to be bounded
  // and the bound value.
  TT_ASSIGN_OR_RETURN(
      ReshapeReassociation reassociation,
      GetReshapeReassociation(static_shape_before, static_shape_after));

  // Special case for when reshape fully flattens the input
  if (reassociation.type == ReshapeType::kFlatten) {
    ABSL_VLOG(3) << "[ReshapeFromStaticDimensions] Flattening op: "
                 << mlir::debugString(type);
    return Flatten(op);
  }
  ABSL_VLOG(3) << "[ReshapeFromStaticDimensions] "
               << ReassociationToString(reassociation);

  mlir::stablehlo::Dimensions op_dims = GetDimensions(op);

  mlir::SmallVector<mlir::stablehlo::DimensionInfo> output_dims(
      static_shape_after.size());
  for (int64_t i = 0; i < static_shape_after.size(); ++i) {
    output_dims[i] = {.size = static_shape_after[i]};
  }
  if (reassociation.type == ReshapeType::kCollapse) {
    TT_RETURN_IF_ERROR(HandleCollapseReshape(op, reassociation, op_dims,
                                             static_shape_after, output_dims));
  } else if (reassociation.type == ReshapeType::kExpand) {
    TT_RETURN_IF_ERROR(HandleExpandReshape(op, reassociation, op_dims,
                                           static_shape_before,
                                           static_shape_after, output_dims));
  } else if (reassociation.type == ReshapeType::kTransposeLike) {
    TT_RETURN_IF_ERROR(HandleTransposeLikeReshape(
        op, op_dims, static_shape_before, static_shape_after, output_dims));
  }

  // Compute explicit runtime sizes only when dynamic_reshape is required, to
  // avoid emitting unused size ops for static or single-bounded reshapes.
  if (NeedsDynamicReshape(op, output_dims)) {
    return Reshape(
        op, output_dims,
        GetReshapeOutputRuntimeSizes(op, reassociation, output_dims));
  }
  return Reshape(op, output_dims);
}

absl::StatusOr<mlir::MlirOp> ReshapeToStaticDimensions(
    mlir::MlirOp op, const Dimensions& static_shape_after) {
  const Dimensions static_shape_before = GetStaticShape(op);
  if (static_shape_before == static_shape_after) {
    return op;
  }
  return ReshapeFromStaticDimensions(op, static_shape_before,
                                     static_shape_after);
}

namespace {

// Emits pure StableHLO ops (avoiding `chlo.constant_like` so unlegalized unit
// tests and post-legalization passes can inspect/lower directly).
absl::StatusOr<mlir::MlirOp> MakeI64SplatLike(mlir::MlirOp like_i64,
                                              const int64_t value) {
  const mlir::RankedTensorType like_type = GetTensorTypeOrDie(like_i64);
  if (like_type.hasStaticShape()) {
    return MakeConstant(like_i64.getBuilder(), value, like_type);
  }
  mlir::MlirOp scalar =
      MakeScalarConstant(like_i64.getBuilder(), value, mlir::ElementType::I64);
  return BroadcastIfNeeded(scalar, like_i64, {});
}

}  // namespace

absl::StatusOr<mlir::MlirOp> BuildInRangeMaskI64(mlir::MlirOp indices_i64,
                                                 mlir::MlirOp upper_bound_i64) {
  const mlir::RankedTensorType indices_type = GetTensorTypeOrDie(indices_i64);
  ABSL_CHECK(  // CRASH_OK=Internal precondition: indices must be i64.
      indices_type.getElementType().isSignlessInteger(64))
      << "Expected indices_i64 to have signless i64 element type, got "
      << ToString(indices_type.getElementType()) << ". This is a TorchTPU bug.";
  const mlir::RankedTensorType upper_type = GetTensorTypeOrDie(upper_bound_i64);
  ABSL_CHECK(  // CRASH_OK=Internal precondition: upper_bound must be 0-D i64.
      upper_type.getRank() == 0 &&
      upper_type.getElementType().isSignlessInteger(64))
      << "Expected upper_bound_i64 to be a 0-D signless i64 scalar, got rank "
      << upper_type.getRank() << " and element type "
      << ToString(upper_type.getElementType()) << ". This is a TorchTPU bug.";

  TT_ASSIGN_OR_RETURN(mlir::MlirOp upper_bcast,
                      BroadcastIfNeeded(upper_bound_i64, indices_i64, {}));
  TT_ASSIGN_OR_RETURN(mlir::MlirOp zero_i64, MakeI64SplatLike(indices_i64, 0));
  mlir::MlirOp ge_zero = mlir::stablehlo::Compare(
      indices_i64, zero_i64, mlir::stablehlo::ComparisonDirection::GE);
  mlir::MlirOp lt_upper = mlir::stablehlo::Compare(
      indices_i64, upper_bcast, mlir::stablehlo::ComparisonDirection::LT);
  return mlir::stablehlo::And(ge_zero, lt_upper);
}

absl::StatusOr<mlir::MlirOp> MaskAndNarrowIndicesI64(
    mlir::MlirOp indices_i64, mlir::MlirOp valid_mask,
    const int64_t invalid_sentinel, const IndexBitWidth output_width) {
  const mlir::RankedTensorType indices_type = GetTensorTypeOrDie(indices_i64);
  ABSL_CHECK(  // CRASH_OK=Internal precondition: indices must be i64.
      indices_type.getElementType().isSignlessInteger(64))
      << "Expected indices_i64 to have signless i64 element type, got "
      << ToString(indices_type.getElementType()) << ". This is a TorchTPU bug.";
  const mlir::RankedTensorType mask_type = GetTensorTypeOrDie(valid_mask);
  ABSL_CHECK(  // CRASH_OK=Internal precondition: mask must be i1.
      mask_type.getElementType().isSignlessInteger(1))
      << "Expected valid_mask to have signless i1 element type, got "
      << ToString(mask_type.getElementType()) << ". This is a TorchTPU bug.";
  ABSL_CHECK(  // CRASH_OK=Internal precondition: mask must match indices shape.
      mask_type.getRank() == 0 ||
      (mask_type.getShape() == indices_type.getShape() &&
       mask_type.getEncoding() == indices_type.getEncoding()))
      << "Expected valid_mask to be scalar or match indices_i64 shape and "
      << "encoding. This is a TorchTPU bug.";
  if (output_width == IndexBitWidth::kNarrowToI32) {
    ABSL_CHECK(  // CRASH_OK=Internal precondition: sentinel must fit in i32.
        invalid_sentinel >= std::numeric_limits<int32_t>::min() &&
        invalid_sentinel <= std::numeric_limits<int32_t>::max())
        << "Expected invalid_sentinel to fit in int32_t when narrowing, got "
        << invalid_sentinel << ". This is a TorchTPU bug.";
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp sentinel_i64,
                      MakeI64SplatLike(indices_i64, invalid_sentinel));
  mlir::MlirOp safe_i64 =
      mlir::stablehlo::Select(valid_mask, indices_i64, sentinel_i64);
  switch (output_width) {
    case IndexBitWidth::kKeepI64:
      return safe_i64;
    case IndexBitWidth::kNarrowToI32:
      return CastIfNeeded(safe_i64, mlir::ElementType::I32);
  }
}

absl::StatusOr<mlir::MlirOp> GuardAndNarrowIndicesI64(
    mlir::MlirOp indices_i64, mlir::MlirOp upper_bound_i64,
    const int64_t invalid_sentinel) {
  TT_ASSIGN_OR_RETURN(mlir::MlirOp in_range,
                      BuildInRangeMaskI64(indices_i64, upper_bound_i64));
  return MaskAndNarrowIndicesI64(indices_i64, in_range, invalid_sentinel,
                                 IndexBitWidth::kNarrowToI32);
}

}  // namespace torch_tpu
