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

#include "csrc/distributed/alltoall.h"

#include <cstddef>
#include <cstdint>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/utils.h"
#include "csrc/distributed/types.h"
#include "csrc/distributed/utils.h"
#include "csrc/ops/experimental/ragged_all_to_all/ragged_all_to_all_builder.h"
#include "csrc/ops/op_builder_utils.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {

namespace stablehlo = mlir::stablehlo;

namespace {

// Native TPU tile dimensions (`8 x 128 = 1024` elements).
constexpr int64_t kTpuSublaneDimension = 8;
constexpr int64_t kTpuLaneDimension = 128;
constexpr int64_t k1DRaggedAllToAllTileElements =
    kTpuSublaneDimension * kTpuLaneDimension;

// Element widths supported by native `(8, 128)` TPU tile factoring.
constexpr int64_t kMinFactoredElementBits = 8;
constexpr int64_t kMaxFactoredElementBits = 32;

// Returns true if `group_split_gcd` is a positive multiple of one 1D tile
// (`k1DRaggedAllToAllTileElements` elements). That guarantees every rank's 1D
// split size and buffer size map onto full `(8, 128)` TPU tiles without
// padding.
bool Is1DTileAligned(const int64_t group_split_gcd) {
  return group_split_gcd > 0 &&
         group_split_gcd % k1DRaggedAllToAllTileElements == 0;
}

bool IsTileFactorable1DDtype(const mlir::ElementType element_type) {
  // Packed sub-byte types (such as `F4E2M1FN` / `torch.float4_e2m1fn_x2`)
  // expand dim 0 by `TorchPackingFactor` (2) in StableHLO, so PyTorch split
  // sizes and StableHLO dim 0 use different element units.
  if (IsPackedSubByteType(element_type)) {
    return false;
  }
  // Native `(8, 128)` TPU tiles cover 8-, 16-, and 32-bit element widths.
  // Booleans (1-bit `PRED`), 64-bit types, and complex types use distinct
  // layouts and stay unfactored.
  const int64_t bitwidth = XlaEquivalentBitwidth(element_type);
  return bitwidth >= kMinFactoredElementBits &&
         bitwidth <= kMaxFactoredElementBits;
}

std::vector<int32_t> ScaleSpanByTileElements(
    const absl::Span<const int32_t> values) {
  constexpr int32_t kTileElements =
      static_cast<int32_t>(k1DRaggedAllToAllTileElements);
  std::vector<int32_t> scaled(values.size());
  // Convert element offsets and counts into 1024-element tile indices so
  // `ragged_all_to_all` indexes dimension 0 of the reshaped 3D operand.
  for (size_t i = 0; i < values.size(); ++i) {
    scaled[i] = values[i] / kTileElements;
  }
  return scaled;
}

mlir::MlirOp BuildMetadataConstantOp(mlir::MlirBuilder& builder,
                                     const absl::Span<const int32_t> values,
                                     const bool reshaped_1d) {
  std::vector<int32_t> scaled_values;
  absl::Span<const int32_t> metadata_values = values;
  // Scale metadata values when 1D factoring reshaped dimension 0 from element
  // counts into 1024-element tile counts.
  if (reshaped_1d) {
    scaled_values = ScaleSpanByTileElements(values);
    metadata_values = scaled_values;
  }
  const mlir::RankedTensorType i32_type = mlir::makeTensorType(
      builder.getContext(), {static_cast<int64_t>(metadata_values.size())},
      mlir::ElementType::I32);
  return stablehlo::Constant(
      builder, mlir::makeConstant(AsArrayRef(metadata_values), i32_type));
}

struct MaybeFactored1DOperands {
  mlir::MlirOp input;
  mlir::MlirOp output;
  bool reshaped_1d = false;
  int64_t original_output_size = 0;
};

// Reshapes 1D `input` and `output` to `[N / 1024, 8, 128]` when every rank's
// splits and capacities align to `k1DRaggedAllToAllTileElements` and the dtype
// maps onto native `(8, 128)` TPU tiles.
MaybeFactored1DOperands MaybeReshape1DOperands(mlir::MlirOp input,
                                               mlir::MlirOp output,
                                               const int64_t group_split_gcd) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const mlir::RankedTensorType output_type = GetTensorTypeOrDie(output);
  if (input_type.getRank() != 1 || output_type.getRank() != 1 ||
      !Is1DTileAligned(group_split_gcd)) {
    return MaybeFactored1DOperands{.input = input, .output = output};
  }
  const absl::StatusOr<mlir::ElementType> elem_type =
      ConvertTo<mlir::ElementType>(input_type.getElementType());
  if (!elem_type.ok() || !IsTileFactorable1DDtype(*elem_type)) {
    return MaybeFactored1DOperands{.input = input, .output = output};
  }
  const int64_t input_size = input_type.getShape()[0];
  const int64_t original_output_size = output_type.getShape()[0];
  // `ComputeRaggedAllToAllOffsets` folds every rank's dim-0 buffer sizes and
  // splits into `group_split_gcd`, so `k1DRaggedAllToAllTileElements` divides
  // both `input_size` and `original_output_size`.
  ABSL_CHECK_EQ(input_size % k1DRaggedAllToAllTileElements, 0)  // CRASH_OK
      << "Expected 1D input size " << input_size << " to be divisible by "
      << k1DRaggedAllToAllTileElements << ". This is a TorchTPU bug.";
  ABSL_CHECK_EQ(  // CRASH_OK
      original_output_size % k1DRaggedAllToAllTileElements, 0)
      << "Expected 1D output size " << original_output_size
      << " to be divisible by " << k1DRaggedAllToAllTileElements
      << ". This is a TorchTPU bug.";

  return MaybeFactored1DOperands{
      .input =
          stablehlo::Reshape(input, {input_size / k1DRaggedAllToAllTileElements,
                                     kTpuSublaneDimension, kTpuLaneDimension}),
      .output = stablehlo::Reshape(
          output, {original_output_size / k1DRaggedAllToAllTileElements,
                   kTpuSublaneDimension, kTpuLaneDimension}),
      .reshaped_1d = true,
      .original_output_size = original_output_size,
  };
}

absl::StatusOr<mlir::MlirOp> EmitRaggedAllToAllAndRestore1D(
    const MaybeFactored1DOperands& factored, mlir::MlirOp input_offsets_op,
    mlir::MlirOp send_sizes_op, mlir::MlirOp output_offsets_op,
    mlir::MlirOp recv_sizes_op,
    const mlir::DenseIntElementsAttr replica_groups_attr) {
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp result,
      BuildRaggedAllToAllShlo(factored.input, factored.output, input_offsets_op,
                              send_sizes_op, output_offsets_op, recv_sizes_op,
                              replica_groups_attr));
  // Restore the flat 1D shape so the collective result matches the caller's
  // original output tensor contract.
  if (factored.reshaped_1d) {
    return stablehlo::Reshape(result, {factored.original_output_size});
  }
  return result;
}

}  // namespace

absl::Status SetRaggedAllToAllParamKeys(OpParamCacheKeys& param_keys,
                                        const RaggedAllToAllOffsets& offsets) {
  TT_RETURN_IF_ERROR(param_keys.SetParam(
      "group_tile_aligned", Is1DTileAligned(offsets.group_split_gcd)));
  TT_RETURN_IF_ERROR(
      param_keys.SetParam("input_offsets", offsets.input_offsets));
  TT_RETURN_IF_ERROR(param_keys.SetParam("send_sizes", offsets.send_sizes));
  TT_RETURN_IF_ERROR(
      param_keys.SetParam("output_offsets", offsets.output_offsets));
  TT_RETURN_IF_ERROR(param_keys.SetParam("recv_sizes", offsets.recv_sizes));
  return absl::OkStatus();
}

absl::StatusOr<mlir::MlirOp> BuildDistributedAllToAllBaseShlo(
    mlir::MlirOp input, const DeviceGroupList& device_groups) {
  ABSL_VLOG(3) << "[BuildDistributedAllToAllBaseShlo] input: "
               << input.ToString();

  mlir::MlirBuilder& builder = input.getBuilder();
  // From PyTorch docs, all_to_all_single splits and concats on dimension 0
  const int64_t split_dimension = 0;
  const int64_t concat_dimension = 0;
  const int64_t split_count = device_groups[0].size();

  auto replica_groups_attr = BuildReplicaGroupsAttr(builder, device_groups);

  auto all_to_all_results = stablehlo::AllToAll(
      builder, input,
      /*split_dimension=*/split_dimension,
      /*concat_dimension=*/concat_dimension,
      /*split_count=*/split_count,
      /*replica_groups=*/replica_groups_attr,
      /*channel_id=*/BuildChannelHandleAttr(builder, /*handle=*/1, /*type=*/0));

  ABSL_CHECK_EQ(all_to_all_results.size(), 1);  // CRASH_OK
  mlir::MlirOp result = all_to_all_results[0];

  ABSL_VLOG(3) << "BuildDistributedAllToAllBaseShlo: output: "
               << result.ToString();
  return result;
}

absl::StatusOr<mlir::MlirOp> BuildDistributedAllToAllBaseUnevenSplitsShlo(
    mlir::MlirOp input, mlir::MlirOp output,
    const RaggedAllToAllOffsets& offsets,
    const DeviceGroupList& device_groups) {
  // `ProcessGroupTpu::Init` populates `replica_groups_` with at least one
  // group before collective dispatch.
  ABSL_CHECK(!device_groups.empty())  // CRASH_OK
      << "Expected non-empty device_groups. This is a TorchTPU bug.";
  auto& builder = input.getBuilder();
  const mlir::DenseIntElementsAttr replica_groups_attr =
      BuildReplicaGroupsAttr(builder, device_groups);

  const MaybeFactored1DOperands factored =
      MaybeReshape1DOperands(input, output, offsets.group_split_gcd);

  mlir::MlirOp input_offsets_op = BuildMetadataConstantOp(
      builder, offsets.input_offsets, factored.reshaped_1d);
  mlir::MlirOp send_sizes_op = BuildMetadataConstantOp(
      builder, offsets.send_sizes, factored.reshaped_1d);
  mlir::MlirOp output_offsets_op = BuildMetadataConstantOp(
      builder, offsets.output_offsets, factored.reshaped_1d);
  mlir::MlirOp recv_sizes_op = BuildMetadataConstantOp(
      builder, offsets.recv_sizes, factored.reshaped_1d);

  return EmitRaggedAllToAllAndRestore1D(factored, input_offsets_op,
                                        send_sizes_op, output_offsets_op,
                                        recv_sizes_op, replica_groups_attr);
}

absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> BuildDistributedAllToAllShlo(
    absl::Span<mlir::MlirOp> inputs, const DeviceGroupList& device_groups) {
  ABSL_CHECK_GT(inputs.size(), 0)  // CRASH_OK
      << "[BuildDistributedAllToAllShlo] No inputs provided";

  mlir::MlirBuilder& builder = inputs[0].getBuilder();

  const mlir::RankedTensorType input_rank_type = GetTensorTypeOrDie(inputs[0]);

  // This step concatenates the list of N input tensors
  // (each of shape S = [d0, d1, ..., dk]) along dimension 0.
  // The result concatenated_input will have a shape of [N * d0, d1, ..., dk]
  mlir::MlirOp concatenated_input =
      stablehlo::Concatenate(builder, inputs, /*dimension=*/0);

  // Perform all_to_all_single on the concatenated input.
  TT_ASSIGN_OR_RETURN(
      mlir::MlirOp all_to_all_base_result,
      BuildDistributedAllToAllBaseShlo(concatenated_input, device_groups));

  // Slice to extract the individual tensors received from each rank.
  mlir::SmallVector<mlir::MlirOp> results;
  results.reserve(inputs.size());

  const auto all_to_all_base_result_type =
      GetTensorTypeOrDie(all_to_all_base_result);

  Indices start_indices(all_to_all_base_result_type.getRank(), 0);
  Indices limit_indices = CopyIntVector(all_to_all_base_result_type.getShape());
  Indices stride_indices(all_to_all_base_result_type.getRank(), 1);

  const int64_t dim0 = input_rank_type.getShape()[0];
  for (int i = 0; i < inputs.size(); ++i) {
    const int64_t start_offset = i * dim0;
    const int64_t end_offset = (i + 1) * dim0;

    start_indices[0] = start_offset;
    limit_indices[0] = end_offset;
    mlir::MlirOp sliced_result = stablehlo::Slice(
        all_to_all_base_result, start_indices, limit_indices, stride_indices);

    results.push_back(sliced_result);
  }
  return results;
}

absl::StatusOr<mlir::MlirOp> ConcatenateTensorsAlongDim0(
    absl::Span<mlir::MlirOp> inputs, mlir::ElementType output_dtype,
    absl::Span<const int64_t> total_input_shape, mlir::MlirBuilder& builder) {
  if (inputs.empty()) {
    return BuildFillUninitialized(builder, output_dtype, total_input_shape);
  }
  return stablehlo::Concatenate(builder, inputs, /*dimension=*/0);
}

mlir::SmallVector<mlir::MlirOp> SliceTensorsAlongDim0(
    mlir::MlirOp tensor, absl::Span<const int32_t> split_sizes) {
  const auto tensor_type = GetTensorTypeOrDie(tensor);
  Indices start_indices(tensor_type.getRank(), 0);
  Indices limit_indices = CopyIntVector(tensor_type.getShape());
  Indices stride_indices(tensor_type.getRank(), 1);

  mlir::SmallVector<mlir::MlirOp> results;
  results.reserve(split_sizes.size());

  int64_t current_offset = 0;
  for (const int32_t count : split_sizes) {
    start_indices[0] = current_offset;
    limit_indices[0] = current_offset + count;
    results.push_back(
        stablehlo::Slice(tensor, start_indices, limit_indices, stride_indices));
    current_offset += count;
  }
  return results;
}

}  // namespace torch_tpu
