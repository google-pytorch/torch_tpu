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

#include "csrc/ops/quantize/quantize_aten_kernels.h"

#include "csrc/common/macro_utils.h"
#include "csrc/eager/device_buffer.h"
#include "torch/headeronly/core/ScalarType.h"

#if TT_TORCH_VERSION_GE(2, 16)

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/BlasBackend.h"
#include "ATen/ceil_div.h"
#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "ATen/core/dispatch/Dispatcher.h"
#include "ATen/core/ivalue.h"
#include "ATen/core/stack.h"
#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/common/utils.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/as_strided/as_strided_aten_kernels.h"
#include "csrc/ops/macros/kernel.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {
namespace {

constexpr int64_t kMxfp8BlockSize = 32;
constexpr int64_t kScalingAlgorithmMxfpE8m0Ru = 0;

enum class BlockShape { kRow1x32, kSquare32x32 };
enum class QuantizeMode { kSingle, kDual };

struct QuantizePlan {
  int64_t row_axis;
  int64_t quant_axis;
  at::blas::SwizzleType swizzle_type;
  BlockShape block_shape;
  Dimensions batch_shape;
  Indices perm;
  Indices inv_perm;
};

struct Mxfp8QuantizeOutputs {
  mlir::MlirOp qdata;
  mlir::MlirOp scale;
};

absl::StatusOr<int64_t> SwizzledScaleNumel(const int64_t outer_dim,
                                           const int64_t k_blocks) {
  const int64_t m_tiles = outer_dim == 0 ? 0 : (outer_dim - 1) / 128 + 1;
  const int64_t k_tiles = k_blocks == 0 ? 0 : (k_blocks - 1) / 4 + 1;
  TT_ASSIGN_OR_RETURN(const int64_t tiles, SafeMultiply(m_tiles, k_tiles));
  return SafeMultiply(tiles, int64_t{512});
}

[[nodiscard]] Indices InvertPermutation(const absl::Span<const int64_t> perm) {
  Indices inv_perm(perm.size());
  for (size_t i = 0; i < perm.size(); ++i) {
    inv_perm[perm[i]] = static_cast<int64_t>(i);
  }
  return inv_perm;
}

[[nodiscard]] Indices BatchPrefixedIndices(
    const int64_t nb, const absl::Span<const int64_t> tail) {
  Indices out(nb);
  std::iota(out.begin(), out.end(), 0);
  for (const int64_t offset : tail) {
    out.push_back(nb + offset);
  }
  return out;
}

absl::Status ValidateQuantizeModeAndSwizzle(
    const int64_t swizzle_type, const bool scaling_type_use_square_block_size,
    const QuantizeMode mode) {
  constexpr int64_t kNoSwizzle =
      static_cast<int64_t>(at::blas::SwizzleType::NO_SWIZZLE);
  constexpr int64_t kSwizzle32_4_4 =
      static_cast<int64_t>(at::blas::SwizzleType::SWIZZLE_32_4_4);
  const bool swizzle_ok =
      mode == QuantizeMode::kDual
          ? swizzle_type == kSwizzle32_4_4
          : (swizzle_type == kNoSwizzle || swizzle_type == kSwizzle32_4_4);
  TT_RET_CHECK(swizzle_ok, error::kInvalidArgument)
      << "expected swizzle_type to be "
      << (mode == QuantizeMode::kDual ? "SWIZZLE_32_4_4 (1)"
                                      : "NO_SWIZZLE (0) or SWIZZLE_32_4_4 (1)")
      << ", got " << swizzle_type;
  const bool square_ok =
      !scaling_type_use_square_block_size ||
      (mode == QuantizeMode::kSingle && swizzle_type == kSwizzle32_4_4);
  TT_RET_CHECK(square_ok, error::kInvalidArgument)
      << "expected scaling_type_use_square_block_size to be false"
      << (mode == QuantizeMode::kSingle
              ? " unless swizzle_type is SWIZZLE_32_4_4"
              : "")
      << ", got true with swizzle_type=" << swizzle_type;
  return absl::OkStatus();
}

struct QuantizeAxes {
  int64_t row_axis;
  int64_t quant_axis;
};

absl::StatusOr<QuantizeAxes> ValidateAndNormalizeQuantizeAxes(
    const int64_t ndim, const at::IntArrayRef dim) {
  TT_RET_CHECK(ndim >= 2, error::kInvalidArgument)
      << "expected input to be at least 2D, got " << ndim << "D";
  TT_RET_CHECK(dim.size() == 2, error::kInvalidArgument)
      << "expected dim to have 2 elements, got " << dim.size();

  const int64_t raw_d0 = dim[0];
  const int64_t raw_d1 = dim[1];
  TT_RET_CHECK(
      raw_d0 >= -ndim && raw_d0 < ndim && raw_d1 >= -ndim && raw_d1 < ndim,
      error::kInvalidArgument)
      << "expected dim elements to be in [" << -ndim << ", " << (ndim - 1)
      << "], got [" << raw_d0 << ", " << raw_d1 << "]";

  const int64_t row_axis = raw_d0 < 0 ? raw_d0 + ndim : raw_d0;
  const int64_t quant_axis = raw_d1 < 0 ? raw_d1 + ndim : raw_d1;
  TT_RET_CHECK(row_axis != quant_axis, error::kInvalidArgument)
      << "expected distinct dim axes, got [" << row_axis << ", " << quant_axis
      << "]";
  return QuantizeAxes{.row_axis = row_axis, .quant_axis = quant_axis};
}

[[nodiscard]] QuantizePlan PlanQuantizeLayout(
    const at::Tensor& input, const int64_t row_axis, const int64_t quant_axis,
    const int64_t swizzle_type, const bool scaling_type_use_square_block_size) {
  const int64_t ndim = input.dim();
  const at::IntArrayRef input_strides = input.strides();
  // Order batch axes by descending stride with stable tie-breaking to match
  // PyTorch's `sorted(range(ndim), key=lambda a: -input.stride(a))`.
  Indices batch_axes =
      FilterIndices(ndim, [row_axis, quant_axis](const int64_t axis) {
        return axis != row_axis && axis != quant_axis;
      });
  if (batch_axes.size() > 1) {
    absl::c_stable_sort(batch_axes,
                        [input_strides](const int64_t a, const int64_t b) {
                          return input_strides[a] > input_strides[b];
                        });
  }

  Dimensions batch_shape;
  Indices perm;
  batch_shape.reserve(batch_axes.size());
  perm.reserve(ndim);
  for (const int64_t axis : batch_axes) {
    batch_shape.push_back(input.size(axis));
    perm.push_back(axis);
  }
  perm.push_back(row_axis);
  perm.push_back(quant_axis);

  Indices inv_perm = InvertPermutation(perm);
  return QuantizePlan{
      .row_axis = row_axis,
      .quant_axis = quant_axis,
      .swizzle_type = static_cast<at::blas::SwizzleType>(swizzle_type),
      .block_shape = scaling_type_use_square_block_size
                         ? BlockShape::kSquare32x32
                         : BlockShape::kRow1x32,
      .batch_shape = std::move(batch_shape),
      .perm = std::move(perm),
      .inv_perm = std::move(inv_perm),
  };
}

absl::StatusOr<QuantizePlan> ValidateAndPlanQuantize(
    const at::Tensor& input, const at::IntArrayRef dim,
    const int64_t scaling_type, const at::ScalarType qdata_dtype,
    const int64_t scaling_algorithm, const int64_t swizzle_type,
    const bool scaling_type_use_square_block_size,
    const std::string_view precalculated_scale_arg, const QuantizeMode mode) {
  const at::ScalarType input_dtype = input.scalar_type();
  TT_RET_CHECK(input_dtype == at::kFloat || input_dtype == at::kHalf ||
                   input_dtype == at::kBFloat16,
               error::kInvalidArgument)
      << "expected input dtype to be " << ToString(at::kFloat) << ", "
      << ToString(at::kHalf) << ", or " << ToString(at::kBFloat16) << ", got "
      << ToString(input_dtype);

  constexpr int64_t kBlockWise1x32 =
      static_cast<int64_t>(at::blas::ScalingType::BlockWise1x32);
  TT_RET_CHECK(qdata_dtype == at::kFloat8_e4m3fn &&
                   scaling_type == kBlockWise1x32 &&
                   scaling_algorithm == kScalingAlgorithmMxfpE8m0Ru,
               error::kInvalidArgument)
      << "expected MXFP8 format (qdata_dtype=" << ToString(at::kFloat8_e4m3fn)
      << ", scaling_type=" << kBlockWise1x32
      << ", scaling_algorithm=" << kScalingAlgorithmMxfpE8m0Ru
      << "), got qdata_dtype=" << ToString(qdata_dtype)
      << ", scaling_type=" << scaling_type
      << ", scaling_algorithm=" << scaling_algorithm;

  TT_ASSIGN_OR_RETURN((auto [row_axis, quant_axis]),
                      ValidateAndNormalizeQuantizeAxes(input.dim(), dim));
  TT_RETURN_IF_ERROR(ValidateQuantizeModeAndSwizzle(
      swizzle_type, scaling_type_use_square_block_size, mode));
  // Only reachable through the post-#208182 schemas (see the header). A 2.16
  // build can still hit it when the OSS 2.16 wheel glue runs on a newer
  // PyTorch, but no 2.16 test can reach it.
  // TODO(b/599494065): Drop the branching once all pins include #208182.
#if TT_TORCH_VERSION_GE(2, 17)
  TT_RET_CHECK(precalculated_scale_arg.empty(), error::kInvalidArgument)
      << "expected " << precalculated_scale_arg
      << " to be None for MXFP quantization, got a list of tensors";
#else
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=only reachable with a post-#208182
                 // PyTorch runtime.
      precalculated_scale_arg.empty(), error::kInvalidArgument)
      << "expected " << precalculated_scale_arg
      << " to be None for MXFP quantization, got a list of tensors";
#endif  // TT_TORCH_VERSION_GE(2, 17)

  TT_RET_CHECK(input.size(quant_axis) % kMxfp8BlockSize == 0,
               error::kInvalidArgument)
      << "expected size of quantized dimension " << quant_axis
      << " to be divisible by " << kMxfp8BlockSize << ", got "
      << input.size(quant_axis);
  if (scaling_type_use_square_block_size || mode == QuantizeMode::kDual) {
    TT_RET_CHECK(input.size(row_axis) % kMxfp8BlockSize == 0,
                 error::kInvalidArgument)
        << "expected size of matrix dimension " << row_axis
        << " to be divisible by " << kMxfp8BlockSize << ", got "
        << input.size(row_axis);
  }

  return PlanQuantizeLayout(input, row_axis, quant_axis, swizzle_type,
                            scaling_type_use_square_block_size);
}

[[nodiscard]] Dimensions MakePermutedDims(
    const absl::Span<const int64_t> batch_shape, const int64_t outer_dim,
    const int64_t inner_dim) {
  Dimensions dims = CopyIntVector(batch_shape);
  dims.push_back(outer_dim);
  dims.push_back(inner_dim);
  return dims;
}

absl::StatusOr<at::Tensor> PermuteView(const at::Tensor& tensor,
                                       const absl::Span<const int64_t> perm) {
  if (absl::c_is_sorted(perm)) {
    return tensor;
  }
  Dimensions new_sizes;
  Strides new_strides;
  new_sizes.reserve(perm.size());
  new_strides.reserve(perm.size());
  for (const int64_t axis : perm) {
    new_sizes.push_back(tensor.size(axis));
    new_strides.push_back(tensor.stride(axis));
  }
  return AsStrided(tensor, new_sizes, new_strides, tensor.storage_offset());
}

[[nodiscard]] mlir::MlirOp BuildForwardSwizzle32_4_4Ui8(
    mlir::MlirOp scale_u8, const BlockShape block_shape) {
  mlir::MlirBuilder& builder = scale_u8.getBuilder();
  const mlir::RankedTensorType in_type = GetTensorTypeOrDie(scale_u8);
  const int64_t rank = in_type.getRank();
  const int64_t nb = rank - 2;
  const Dimensions batch_dims =
      CopyIntVector(in_type.getShape().take_front(nb));
  const int64_t m_in = in_type.getDimSize(nb);
  const int64_t k_in = in_type.getDimSize(nb + 1);
  const bool is_row = block_shape == BlockShape::kRow1x32;
  const int64_t m_tile = is_row ? 128 : 4;
  const int64_t m_blk = at::ceil_div(m_in, m_tile);
  const int64_t k_blk = at::ceil_div(k_in, int64_t{4});
  const int64_t m_pad = m_blk * m_tile;
  const int64_t k_pad = k_blk * 4;

  // For square mode, pad/transpose before broadcasting 32x along M so those
  // ops run on a 32x smaller tensor (algebraically identical since M % 32 ==
  // 0).
  mlir::MlirOp padded = scale_u8;
  if (m_pad > m_in || k_pad > k_in) {
    mlir::MlirOp zero_u8 =
        MakeScalarConstant(builder, uint8_t{0}, mlir::ElementType::UI8);
    const Dimensions zero_pad(rank, 0);
    Dimensions pad_high(rank, 0);
    pad_high[nb] = m_pad - m_in;
    pad_high[nb + 1] = k_pad - k_in;
    padded =
        mlir::stablehlo::Pad(scale_u8, zero_u8, zero_pad, pad_high, zero_pad);
  }

  mlir::MlirOp swizzled_u8;
  if (is_row) {
    Dimensions split_shape = batch_dims;
    split_shape.insert(split_shape.end(), {m_blk, 4, 32, k_blk, 4});
    mlir::MlirOp split = mlir::stablehlo::Reshape(padded, split_shape);
    swizzled_u8 = mlir::stablehlo::Transpose(
        split, BatchPrefixedIndices(nb, {0, 3, 2, 1, 4}));
  } else {
    Dimensions split_shape = batch_dims;
    split_shape.insert(split_shape.end(), {m_blk, 4, k_blk, 4});
    mlir::MlirOp split = mlir::stablehlo::Reshape(padded, split_shape);
    mlir::MlirOp transposed = mlir::stablehlo::Transpose(
        split, BatchPrefixedIndices(nb, {0, 2, 1, 3}));
    Dimensions bcast_shape = batch_dims;
    bcast_shape.insert(bcast_shape.end(), {m_blk, k_blk, 32, 4, 4});
    swizzled_u8 = mlir::stablehlo::BroadcastInDim(
        mlir::RankedTensorType::get(bcast_shape, in_type.getElementType()),
        transposed, BatchPrefixedIndices(nb, {0, 1, 3, 4}));
  }

  Dimensions flat_shape = batch_dims;
  flat_shape.insert(flat_shape.end(), {1, m_blk * k_blk * 512});
  return mlir::stablehlo::Reshape(swizzled_u8, flat_shape);
}

[[nodiscard]] mlir::MlirOp ExpandSquareRowsIfNeeded(
    mlir::MlirOp val, const BlockShape block_shape, const int64_t outer_dim) {
  if (block_shape == BlockShape::kRow1x32) {
    return val;
  }
  const mlir::RankedTensorType val_type = GetTensorTypeOrDie(val);
  const int64_t nb = val_type.getRank() - 2;
  const int64_t k_blocks = val_type.getDimSize(nb + 1);
  const Dimensions batch_dims =
      CopyIntVector(val_type.getShape().take_front(nb));

  Dimensions sq_bcast_shape = batch_dims;
  sq_bcast_shape.insert(sq_bcast_shape.end(), {outer_dim / kMxfp8BlockSize,
                                               kMxfp8BlockSize, k_blocks});
  mlir::MlirOp expanded = mlir::stablehlo::BroadcastInDim(
      mlir::RankedTensorType::get(sq_bcast_shape, val_type.getElementType()),
      val, BatchPrefixedIndices(nb, {0, 2}));

  Dimensions row_shape = batch_dims;
  row_shape.insert(row_shape.end(), {outer_dim, k_blocks});
  return mlir::stablehlo::Reshape(expanded, row_shape);
}

absl::StatusOr<mlir::MlirOp> ComputeBlockAmaxF32(mlir::MlirOp x_for_reduce,
                                                 const Dimensions& blk_shape,
                                                 const BlockShape block_shape,
                                                 const int64_t outer_dim,
                                                 const int64_t k_blocks) {
  mlir::MlirBuilder& builder = x_for_reduce.getBuilder();
  const mlir::RankedTensorType in_type = GetTensorTypeOrDie(x_for_reduce);
  const int64_t rank = in_type.getRank();
  const int64_t nb = rank - 2;
  const mlir::Type reduce_type = in_type.getElementType();

  // Always reduce the minor-most size-32 block axis first so XLA fuses
  // abs+reduce into a single pass without 4D padding spills.
  mlir::MlirOp x_blk = mlir::stablehlo::Reshape(x_for_reduce, blk_shape);
  mlir::MlirOp abs_blk = mlir::stablehlo::Abs(x_blk);
  mlir::MlirOp zero = MakeScalarConstant(builder, 0.0f, reduce_type);
  auto max_reduce_body = [reduce_type](mlir::RegionBuilder& rb) {
    mlir::stablehlo::buildReduceBody<mlir::stablehlo::MaxOp>(
        reduce_type, rb.getRegion(), rb.getOpBuilder());
  };
  mlir::MlirOp amax = mlir::stablehlo::Reduce(builder, abs_blk, zero,
                                              max_reduce_body, {rank})[0];

  if (block_shape == BlockShape::kSquare32x32) {
    // Second-stage reduction operates on the 32x smaller [M/32, 32, K/32]
    // tensor in VMEM; IEEE max on non-negative values is associative.
    Dimensions sq_shape = CopyIntVector(in_type.getShape().take_front(nb));
    sq_shape.insert(sq_shape.end(),
                    {outer_dim / kMxfp8BlockSize, kMxfp8BlockSize, k_blocks});
    mlir::MlirOp amax_sq = mlir::stablehlo::Reshape(amax, sq_shape);
    amax = mlir::stablehlo::Reduce(builder, amax_sq, zero, max_reduce_body,
                                   {nb + 1})[0];
  }
  return CastIfNeeded(amax, mlir::ElementType::F32);
}

absl::StatusOr<Mxfp8QuantizeOutputs> BuildMxfp8QuantizePass(
    mlir::MlirOp x_static, const at::blas::SwizzleType swizzle_type,
    const BlockShape block_shape, const mlir::ElementType orig_input_dtype) {
  mlir::MlirBuilder& builder = x_static.getBuilder();
  mlir::MLIRContext& ctx = builder.getContext();
  const mlir::RankedTensorType in_type = GetTensorTypeOrDie(x_static);
  const int64_t rank = in_type.getRank();
  const int64_t nb = rank - 2;
  const Dimensions shape = CopyIntVector(in_type.getShape());
  const int64_t outer_dim = shape[nb];
  const int64_t k_blocks = shape[nb + 1] / kMxfp8BlockSize;

  TT_ASSIGN_OR_RETURN(mlir::MlirOp x_f32,
                      CastIfNeeded(x_static, mlir::ElementType::F32));

  Dimensions blk_shape = CopyIntVector(in_type.getShape().take_front(nb));
  blk_shape.insert(blk_shape.end(), {outer_dim, k_blocks, kMxfp8BlockSize});
  Indices bcast_dims(rank);
  std::iota(bcast_dims.begin(), bcast_dims.end(), 0);

  // BF16 embeds losslessly in F32 and all BF16 subnormals (< 2^-126) are far
  // below the scale=0 ceiling (448 * 2^-127), so reducing in BF16 is bit-exact
  // while halving the intermediate footprint for large matrices.
  mlir::MlirOp x_for_reduce =
      orig_input_dtype == mlir::ElementType::BF16 ? x_static : x_f32;
  TT_ASSIGN_OR_RETURN(mlir::MlirOp amax,
                      ComputeBlockAmaxF32(x_for_reduce, blk_shape, block_shape,
                                          outer_dim, k_blocks));

  // Exponent-shifted RCEIL descale avoids TPU VPU subnormal FTZ for amax in
  // (448 * 2^-127, 448 * 2^-126): float32(512/448) = 0x3f924925 shares the
  // exact mantissa of float32(1/448) = 0x3b124925 with a +9 exponent shift.
  mlir::RankedTensorType amax_f32_type = GetTensorTypeOrDie(amax);
  const mlir::Type ui32_type =
      mlir::getElementType(ctx, mlir::ElementType::UI32);
  const mlir::RankedTensorType amax_u32_type = amax_f32_type.clone(ui32_type);

  mlir::MlirOp amax_bits = mlir::stablehlo::BitcastConvert(amax_u32_type, amax);
  mlir::MlirOp c0 = MakeConstantLike(amax_bits, uint32_t{0});
  mlir::MlirOp c1 = MakeConstantLike(amax_bits, uint32_t{1});
  mlir::MlirOp c9 = MakeConstantLike(amax_bits, uint32_t{9});
  mlir::MlirOp c16 = MakeConstantLike(amax_bits, uint32_t{16});
  mlir::MlirOp c23 = MakeConstantLike(amax_bits, uint32_t{23});
  mlir::MlirOp c254 = MakeConstantLike(amax_bits, uint32_t{254});
  mlir::MlirOp c255 = MakeConstantLike(amax_bits, uint32_t{255});
  mlir::MlirOp c_mant_mask = MakeConstantLike(amax_bits, uint32_t{0x7FFFFF});
  mlir::MlirOp c_sub_thresh = MakeConstantLike(amax_bits, uint32_t{0x04800001});
  mlir::MlirOp c_qnan = MakeConstantLike(amax_bits, uint32_t{0x7FC00000});

  mlir::MlirOp amax_shr = mlir::stablehlo::ShiftRightLogical(amax_bits, c23);
  mlir::MlirOp amax_exp = mlir::stablehlo::And(amax_shr, c255);
  mlir::MlirOp is_nan_inf = mlir::stablehlo::Compare(
      amax_exp, c255, mlir::stablehlo::ComparisonDirection::EQ);
  mlir::MlirOp is_small = mlir::stablehlo::Compare(
      amax_exp, c16, mlir::stablehlo::ComparisonDirection::LT);

  // Exact IEEE-754 float32 bits for 1/448 (0x3b124925) and 2^9/448
  // (0x3f924925).
  mlir::MlirOp inv_448_hi = MakeConstantLike(amax, 0x1.24924ap+0f);
  mlir::MlirOp inv_448_lo = MakeConstantLike(amax, 0x1.24924ap-9f);
  mlir::MlirOp inv_448 =
      mlir::stablehlo::Select(is_small, inv_448_hi, inv_448_lo);
  mlir::MlirOp sd = mlir::stablehlo::Mul(amax, inv_448);

  mlir::MlirOp sd_bits = mlir::stablehlo::BitcastConvert(amax_u32_type, sd);
  mlir::MlirOp sd_exp = mlir::stablehlo::ShiftRightLogical(sd_bits, c23);
  mlir::MlirOp sd_mant = mlir::stablehlo::And(sd_bits, c_mant_mask);
  mlir::MlirOp has_mant = mlir::stablehlo::Compare(
      sd_mant, c0, mlir::stablehlo::ComparisonDirection::NE);
  mlir::MlirOp round_up = mlir::stablehlo::Select(has_mant, c1, c0);

  mlir::MlirOp is_le_sub_thresh = mlir::stablehlo::Compare(
      sd_bits, c_sub_thresh, mlir::stablehlo::ComparisonDirection::LE);
  mlir::MlirOp small_exp = mlir::stablehlo::Subtract(sd_exp, c9);
  mlir::MlirOp small_rounded = mlir::stablehlo::Add(small_exp, round_up);
  mlir::MlirOp small_scale =
      mlir::stablehlo::Select(is_le_sub_thresh, c0, small_rounded);
  mlir::MlirOp normal_scale = mlir::stablehlo::Add(sd_exp, round_up);
  mlir::MlirOp finite_scale =
      mlir::stablehlo::Select(is_small, small_scale, normal_scale);
  mlir::MlirOp scale_u32 =
      mlir::stablehlo::Select(is_nan_inf, c255, finite_scale);

  // Direct reciprocal 2^(127 - scale_u32) = (254 - scale_u32) << 23 avoids
  // E8M0 -> F32 conversion; always normal for finite blocks (scale <= 247).
  mlir::MlirOp rcp_exp = mlir::stablehlo::Subtract(c254, scale_u32);
  mlir::MlirOp rcp_normal_bits = mlir::stablehlo::ShiftLeft(rcp_exp, c23);
  mlir::MlirOp rcp_bits =
      mlir::stablehlo::Select(is_nan_inf, c_qnan, rcp_normal_bits);
  mlir::MlirOp rcp_f32 =
      mlir::stablehlo::BitcastConvert(amax_f32_type, rcp_bits);

  mlir::MlirOp x_blk = mlir::stablehlo::Reshape(x_f32, blk_shape);
  mlir::RankedTensorType blk_f32_type = GetTensorTypeOrDie(x_blk);
  mlir::MlirOp rcp_expanded =
      ExpandSquareRowsIfNeeded(rcp_f32, block_shape, outer_dim);
  mlir::MlirOp rcp_bcast =
      mlir::stablehlo::BroadcastInDim(blk_f32_type, rcp_expanded, bcast_dims);

  mlir::MlirOp scaled = mlir::stablehlo::Mul(x_blk, rcp_bcast);
  if (orig_input_dtype == mlir::ElementType::F32) {
    // TPU VPU flushes FP32 subnormals to 0.0 on vmul.f32; scale subnormals via
    // exact integer mantissa conversion: (-1)^sign * float32(mant) * 2^(-22-s).
    mlir::MlirOp c104 = MakeConstantLike(amax_bits, uint32_t{104});
    mlir::MlirOp c105 = MakeConstantLike(amax_bits, uint32_t{105});
    mlir::MlirOp sub_in_range = mlir::stablehlo::Compare(
        scale_u32, c104, mlir::stablehlo::ComparisonDirection::LE);
    mlir::MlirOp sub_exp = mlir::stablehlo::Subtract(c105, scale_u32);
    mlir::MlirOp sub_exp_shifted = mlir::stablehlo::ShiftLeft(sub_exp, c23);
    mlir::MlirOp sub_exp_bits =
        mlir::stablehlo::Select(sub_in_range, sub_exp_shifted, c0);
    mlir::MlirOp sub_bits =
        mlir::stablehlo::Select(is_nan_inf, c_qnan, sub_exp_bits);
    mlir::MlirOp sub_factor_f32 =
        mlir::stablehlo::BitcastConvert(amax_f32_type, sub_bits);
    mlir::MlirOp sub_expanded =
        ExpandSquareRowsIfNeeded(sub_factor_f32, block_shape, outer_dim);
    mlir::MlirOp sub_factor_bcast =
        mlir::stablehlo::BroadcastInDim(blk_f32_type, sub_expanded, bcast_dims);

    const mlir::RankedTensorType blk_u32_type = blk_f32_type.clone(ui32_type);
    mlir::MlirOp x_bits = mlir::stablehlo::BitcastConvert(blk_u32_type, x_blk);
    mlir::MlirOp x_c0 = MakeConstantLike(x_bits, uint32_t{0});
    mlir::MlirOp x_c23 = MakeConstantLike(x_bits, uint32_t{23});
    mlir::MlirOp x_c255 = MakeConstantLike(x_bits, uint32_t{0xFF});
    mlir::MlirOp x_sign_mask = MakeConstantLike(x_bits, uint32_t{0x80000000});
    mlir::MlirOp x_mant_mask = MakeConstantLike(x_bits, uint32_t{0x7FFFFF});
    mlir::MlirOp x_sign = mlir::stablehlo::And(x_bits, x_sign_mask);
    mlir::MlirOp x_shr = mlir::stablehlo::ShiftRightLogical(x_bits, x_c23);
    mlir::MlirOp x_exp = mlir::stablehlo::And(x_shr, x_c255);
    mlir::MlirOp x_mant = mlir::stablehlo::And(x_bits, x_mant_mask);
    mlir::MlirOp is_zero_or_sub = mlir::stablehlo::Compare(
        x_exp, x_c0, mlir::stablehlo::ComparisonDirection::EQ);

    mlir::MlirOp x_mant_f32 =
        mlir::stablehlo::ConvertElementType(x_mant, mlir::ElementType::F32);
    mlir::MlirOp sub_mag = mlir::stablehlo::Mul(x_mant_f32, sub_factor_bcast);
    mlir::MlirOp sub_mag_bits =
        mlir::stablehlo::BitcastConvert(blk_u32_type, sub_mag);
    mlir::MlirOp sub_signed_bits = mlir::stablehlo::Or(sub_mag_bits, x_sign);
    mlir::MlirOp sub_signed =
        mlir::stablehlo::BitcastConvert(blk_f32_type, sub_signed_bits);
    scaled = mlir::stablehlo::Select(is_zero_or_sub, sub_signed, scaled);
  }

  mlir::MlirOp qdata_blk =
      mlir::stablehlo::ConvertElementType(scaled, mlir::ElementType::F8E4M3FN);
  mlir::MlirOp qdata = mlir::stablehlo::Reshape(qdata_blk, shape);

  // Perform optional SWIZZLE_32_4_4 in UI8 and bitcast to F8E8M0FNU last so
  // XLA never pads/moves a zeroless float type whose 0x00 byte is 2^-127.
  mlir::MlirOp scale_u8 =
      mlir::stablehlo::ConvertElementType(scale_u32, mlir::ElementType::UI8);
  if (swizzle_type == at::blas::SwizzleType::SWIZZLE_32_4_4) {
    scale_u8 = BuildForwardSwizzle32_4_4Ui8(scale_u8, block_shape);
  }
  const mlir::Type e8m0_type =
      mlir::getElementType(ctx, mlir::ElementType::F8E8M0FNU);
  mlir::RankedTensorType scale_u8_type = GetTensorTypeOrDie(scale_u8);
  mlir::MlirOp scale =
      mlir::stablehlo::BitcastConvert(scale_u8_type.clone(e8m0_type), scale_u8);
  return Mxfp8QuantizeOutputs{.qdata = qdata, .scale = scale};
}

absl::Status ValidateBoundedDynamicDims(
    const mlir::RankedTensorType input_type, const int64_t quant_axis,
    const at::blas::SwizzleType swizzle_type) {
  const int64_t nb = input_type.getRank() - 2;
  TT_RET_CHECK(!input_type.isDynamicDim(nb + 1),
               error::kPythonNotImplementedError)
      << "expected quantized dimension " << quant_axis
      << " to be static, got dynamic";
  // Both square (32x32) and dual modes require SWIZZLE_32_4_4, so this guard
  // also covers dynamic row_axis for square and dual quantization.
  if (swizzle_type == at::blas::SwizzleType::SWIZZLE_32_4_4) {
    TT_RET_CHECK(!input_type.isDynamicDim(nb),
                 error::kPythonNotImplementedError)
        << "expected swizzled scale tensor to have static matrix dimensions, "
           "got dynamic";
  }
  return absl::OkStatus();
}

absl::StatusOr<MlirOpResults<kDynamicSize>> BuildQuantizeMlir(
    mlir::MlirOp input_op, const int64_t quant_axis,
    const at::blas::SwizzleType swizzle_type, const BlockShape block_shape,
    const mlir::ElementType orig_input_dtype, const QuantizeMode mode) {
  TT_RETURN_IF_ERROR(ValidateBoundedDynamicDims(GetTensorTypeOrDie(input_op),
                                                quant_axis, swizzle_type));

  const MatrixDimKind row_kind =
      swizzle_type == at::blas::SwizzleType::SWIZZLE_32_4_4
          ? MatrixDimKind::kStatic
          : MatrixDimKind::kRows;
  std::vector<MatrixOutputSpec> output_specs = {
      {.trailing_dims = {row_kind, MatrixDimKind::kStatic}},
      {.trailing_dims = {row_kind, MatrixDimKind::kStatic}},
  };
  if (mode == QuantizeMode::kDual) {
    output_specs.push_back(
        {.trailing_dims = {MatrixDimKind::kStatic, MatrixDimKind::kStatic}});
    output_specs.push_back(
        {.trailing_dims = {MatrixDimKind::kStatic, MatrixDimKind::kStatic}});
  }

  return RunBatchedMatrixOpAtStaticBounds(
      input_op, output_specs,
      [swizzle_type, block_shape, orig_input_dtype, mode](
          mlir::MlirOp static_input) -> absl::StatusOr<DynamicMlirOpResults> {
        std::optional<Mxfp8QuantizeOutputs> pass1;
        if (mode == QuantizeMode::kDual) {
          // Emit Pass 1 (transposed axes) before Pass 0 so XLA can overlap Pass
          // 0's SparseCore input layout transpose behind Pass 1 in eager &
          // compiled runs.
          const int64_t rank = GetTensorTypeOrDie(static_input).getRank();
          Indices swap_last2(rank);
          std::iota(swap_last2.begin(), swap_last2.end(), 0);
          std::swap(swap_last2[rank - 2], swap_last2[rank - 1]);
          mlir::MlirOp x_t =
              mlir::stablehlo::Transpose(static_input, swap_last2);
          TT_ASSIGN_OR_RETURN(
              pass1, BuildMxfp8QuantizePass(x_t, swizzle_type, block_shape,
                                            orig_input_dtype));
        }
        TT_ASSIGN_OR_RETURN(
            Mxfp8QuantizeOutputs pass0,
            BuildMxfp8QuantizePass(static_input, swizzle_type, block_shape,
                                   orig_input_dtype));

        DynamicMlirOpResults results = {pass0.qdata, pass0.scale};
        if (pass1.has_value()) {
          results.push_back(pass1->qdata);
          results.push_back(pass1->scale);
        }
        return results;
      });
}

absl::StatusOr<std::vector<at::Tensor>> QuantizeTensorImpl(
    const at::Tensor& input, const at::IntArrayRef dim,
    const int64_t scaling_type, const at::ScalarType qdata_dtype,
    const int64_t scaling_algorithm, const int64_t swizzle_type,
    const bool scaling_type_use_square_block_size,
    const std::string_view precalculated_scale_arg, const QuantizeMode mode,
    OpParamCacheKeys param_keys) {
  TT_ASSIGN_OR_RETURN(
      const QuantizePlan plan,
      ValidateAndPlanQuantize(input, dim, scaling_type, qdata_dtype,
                              scaling_algorithm, swizzle_type,
                              scaling_type_use_square_block_size,
                              precalculated_scale_arg, mode));

  const int64_t m_dim = input.size(plan.row_axis);
  const int64_t k_dim = input.size(plan.quant_axis);
  const int64_t k_blocks = k_dim / kMxfp8BlockSize;
  const bool is_swizzled =
      plan.swizzle_type == at::blas::SwizzleType::SWIZZLE_32_4_4;
  int64_t s0_inner = k_blocks;
  if (is_swizzled) {
    TT_ASSIGN_OR_RETURN(s0_inner, SwizzledScaleNumel(m_dim, k_blocks));
  }

  std::vector<Dimensions> out_dims_storage = {
      MakePermutedDims(plan.batch_shape, m_dim, k_dim),
      MakePermutedDims(plan.batch_shape, is_swizzled ? 1 : m_dim, s0_inner),
  };
  std::vector<mlir::ElementType> out_dtypes = {mlir::ElementType::F8E4M3FN,
                                               mlir::ElementType::F8E8M0FNU};
  std::vector<at::ScalarType> out_at_dtypes = {at::kFloat8_e4m3fn,
                                               at::kFloat8_e8m0fnu};
  std::optional<Indices> inv_perm_1;
  std::vector<absl::Span<const int64_t>> out_inv_perms = {plan.inv_perm,
                                                          plan.inv_perm};

  if (mode == QuantizeMode::kDual) {
    Indices perm_1 = plan.perm;
    std::swap(perm_1[perm_1.size() - 2], perm_1[perm_1.size() - 1]);
    inv_perm_1 = InvertPermutation(perm_1);
    TT_ASSIGN_OR_RETURN(const int64_t s1_inner,
                        SwizzledScaleNumel(k_dim, m_dim / kMxfp8BlockSize));
    out_dims_storage.push_back(
        MakePermutedDims(plan.batch_shape, k_dim, m_dim));
    out_dims_storage.push_back(MakePermutedDims(plan.batch_shape, 1, s1_inner));
    out_dtypes.push_back(mlir::ElementType::F8E4M3FN);
    out_dtypes.push_back(mlir::ElementType::F8E8M0FNU);
    out_at_dtypes.push_back(at::kFloat8_e4m3fn);
    out_at_dtypes.push_back(at::kFloat8_e8m0fnu);
    out_inv_perms.push_back(*inv_perm_1);
    out_inv_perms.push_back(*inv_perm_1);
  }

  std::vector<at::Tensor> results;
  results.reserve(out_dims_storage.size());
  if (input.numel() == 0) {
    for (size_t i = 0; i < out_dims_storage.size(); ++i) {
      TT_ASSIGN_OR_RETURN(const at::Tensor empty,
                          MakeEmptyTensor(out_dims_storage[i], out_at_dtypes[i],
                                          input.device()));
      TT_ASSIGN_OR_RETURN(at::Tensor viewed,
                          PermuteView(empty, out_inv_perms[i]));
      results.push_back(std::move(viewed));
    }
    return results;
  }

  TT_ASSIGN_OR_RETURN(const mlir::ElementType orig_input_dtype,
                      ConvertTo<mlir::ElementType>(input.scalar_type()));
  TT_ASSIGN_OR_RETURN(const at::Tensor x_perm, PermuteView(input, plan.perm));
  std::vector<absl::Span<const int64_t>> out_dims_list(out_dims_storage.begin(),
                                                       out_dims_storage.end());

  const int64_t quant_axis = plan.quant_axis;
  const at::blas::SwizzleType plan_swizzle = plan.swizzle_type;
  const BlockShape plan_block_shape = plan.block_shape;
  auto op_builder = [quant_axis, plan_swizzle, plan_block_shape,
                     orig_input_dtype, mode](mlir::MlirOp input_op) {
    return BuildQuantizeMlir(input_op, quant_axis, plan_swizzle,
                             plan_block_shape, orig_input_dtype, mode);
  };

  TT_ASSIGN_OR_RETURN(std::vector<DeviceBufferRef> out_bufs,
                      (DispatchOp<1, kDynamicSize>(
                          std::move(op_builder), x_perm,
                          {.out_dtypes = out_dtypes,
                           .out_dims_list = out_dims_list,
                           .op_param_cache_keys = std::move(param_keys)})));

  const c10::DeviceIndex device_idx = input.device().index();
  for (size_t i = 0; i < out_bufs.size(); ++i) {
    TT_ASSIGN_OR_RETURN(
        at::Tensor viewed,
        PermuteView(MakeTensor(std::move(out_bufs[i]), device_idx),
                    out_inv_perms[i]));
    results.push_back(std::move(viewed));
  }
  return results;
}

// `precalculated_scale_arg` names the first non-None `precalculated_scale`
// argument the caller passed (empty when none); see the boxed kernels below.
std::vector<at::Tensor> AtenQuantizeTensor(
    const at::Tensor& input, const at::IntArrayRef dim,
    const int64_t scaling_type, const at::ScalarType qdata_dtype,
    const int64_t scaling_algorithm, const int64_t swizzle_type,
    const bool scaling_type_use_square_block_size,
    const std::string_view precalculated_scale_arg) {
  TT_KERNEL(
      OpName::kQuantizeTensor, param_keys,
      (input,
       IgnoreInCacheKey(dim, "Canonicalized into x_perm before DispatchOp"),
       scaling_type, qdata_dtype, scaling_algorithm, swizzle_type,
       scaling_type_use_square_block_size,
       IgnoreInCacheKey(precalculated_scale_arg,
                        "Must be empty; rejected by ValidateAndPlanQuantize")),
      {
        TT_ASSIGN_OR_THROW(
            std::vector<at::Tensor> results,
            QuantizeTensorImpl(input, dim, scaling_type, qdata_dtype,
                               scaling_algorithm, swizzle_type,
                               scaling_type_use_square_block_size,
                               precalculated_scale_arg, QuantizeMode::kSingle,
                               std::move(param_keys)));
        return results;
      });
}

std::vector<at::Tensor> AtenQuantizeTensorDual(
    const at::Tensor& input, const at::IntArrayRef dim,
    const int64_t scaling_type, const at::ScalarType qdata_dtype,
    const int64_t scaling_algorithm, const int64_t swizzle_type,
    const bool scaling_type_use_square_block_size,
    const std::string_view precalculated_scale_arg) {
  TT_KERNEL(
      OpName::kQuantizeTensorDual, param_keys,
      (input,
       IgnoreInCacheKey(dim, "Canonicalized into x_perm before DispatchOp"),
       scaling_type, qdata_dtype, scaling_algorithm, swizzle_type,
       scaling_type_use_square_block_size,
       IgnoreInCacheKey(precalculated_scale_arg,
                        "Must be empty; rejected by ValidateAndPlanQuantize")),
      {
        TT_ASSIGN_OR_THROW(
            std::vector<at::Tensor> results,
            QuantizeTensorImpl(input, dim, scaling_type, qdata_dtype,
                               scaling_algorithm, swizzle_type,
                               scaling_type_use_square_block_size,
                               precalculated_scale_arg, QuantizeMode::kDual,
                               std::move(param_keys)));
        return results;
      });
}

using QuantizeKernelFn = std::vector<at::Tensor> (*)(const at::Tensor&,
                                                     at::IntArrayRef, int64_t,
                                                     at::ScalarType, int64_t,
                                                     int64_t, bool,
                                                     std::string_view);

// Unboxes the 7 schema arguments shared by every `_quantize_tensor` variant,
// names the first non-None trailing `precalculated_scale*` argument, calls
// `kernel`, and pushes its outputs.
void RunQuantizeTensorBoxed(const c10::OperatorHandle& op,
                            torch::jit::Stack* const stack,
                            const QuantizeKernelFn kernel) {
  constexpr size_t kBaseArgs = 7;
  const auto& schema_args = op.schema().arguments();
  const size_t num_args = schema_args.size();  // 7, 8 or 9, see the header.
  const at::ArrayRef<c10::IValue> args = torch::jit::last(*stack, num_args);
  std::string_view precalculated_scale_arg;
  for (size_t i = kBaseArgs; i < num_args; ++i) {
    if (!args[i].isNone()) {
      precalculated_scale_arg = schema_args[i].name();
      break;
    }
  }
  std::vector<at::Tensor> results =
      kernel(args[0].toTensor(), args[1].toDimVector(), args[2].toInt(),
             args[3].toScalarType(), args[4].toInt(), args[5].toInt(),
             args[6].toBool(), precalculated_scale_arg);
  torch::jit::drop(*stack, num_args);
  torch::jit::push(*stack, std::move(results));
}

}  // namespace

void AtenQuantizeTensorBoxed(const c10::OperatorHandle& op,
                             torch::jit::Stack* const stack) {
  TranslateTtErrorToC10Error(RunQuantizeTensorBoxed, op, stack,
                             &AtenQuantizeTensor);
}

void AtenQuantizeTensorDualBoxed(const c10::OperatorHandle& op,
                                 torch::jit::Stack* const stack) {
  TranslateTtErrorToC10Error(RunQuantizeTensorBoxed, op, stack,
                             &AtenQuantizeTensorDual);
}

}  // namespace torch_tpu

#endif  // TT_TORCH_VERSION_GE(2, 16)
