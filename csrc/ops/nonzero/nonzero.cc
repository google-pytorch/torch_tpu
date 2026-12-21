// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "csrc/ops/nonzero/nonzero.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "absl/algorithm/container.h"
#include "absl/log/absl_log.h"
#include "absl/status/statusor.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/reductions/reductions.h"
#include "csrc/ops/sort/sort.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {

namespace stablehlo = mlir::stablehlo;

namespace {

absl::StatusOr<mlir::MlirOp> FlattenIfNeeded(mlir::MlirOp input) {
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  if (input_type.getRank() == 1) {
    // Already flat, no reshape needed.
    return input;
  }

  return Flatten(input);
}

// Unravels 1D `linear_indices` into `(N, rank)` coordinates for `input`.
// Precondition: `input` has rank >= 1 and all runtime dimension sizes > 0.
absl::StatusOr<mlir::MlirOp> UnravelIndices(mlir::MlirOp input,
                                            mlir::MlirOp linear_indices) {
  mlir::MlirBuilder& builder = input.getBuilder();

  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const int64_t rank = input_type.getRank();
  if (rank == 1) {
    return Unsqueeze(linear_indices, /*dim=*/1);
  }

  const mlir::Type orig_indices_type =
      GetTensorTypeOrDie(linear_indices).getElementType();
  const absl::StatusOr<int64_t> max_num_elements =
      NumElements(GetStaticShape(input));
  const bool downcast_to_i32 =
      orig_indices_type.isInteger(64) && max_num_elements.ok() &&
      *max_num_elements <= std::numeric_limits<int32_t>::max();

  // On TPU, 64-bit integer division and modulo are not supported natively and
  // get unrolled into extensive emulation loops in XLA, causing severe
  // compilation and performance slowdowns. When the total number of elements
  // fits in int32, downcast linear indices to int32 for coordinate calculation
  // and convert the resulting indices back to int64.
  mlir::MlirOp working_indices =
      downcast_to_i32 ? mlir::stablehlo::ConvertElementType(
                            linear_indices, mlir::ElementType::I32)
                      : linear_indices;

  std::vector<mlir::MlirOp> dim_indices(rank);
  const mlir::Type working_element_type =
      GetTensorTypeOrDie(working_indices).getElementType();
  mlir::MlirOp remaining = working_indices;
  for (int64_t dim = rank - 1; dim >= 0; --dim) {
    if (dim == 0) {
      TT_ASSIGN_OR_RETURN(dim_indices[0], Unsqueeze(remaining, /*dim=*/1));
      break;
    }
    mlir::MlirOp dim_size = GetNumElements(input, working_element_type, {dim});
    TT_ASSIGN_OR_RETURN(mlir::MlirOp dim_size_bcast,
                        BroadcastIfNeeded(dim_size, remaining));
    mlir::MlirOp coord = stablehlo::Rem(remaining, dim_size_bcast);
    remaining = stablehlo::Div(remaining, dim_size_bcast);
    TT_ASSIGN_OR_RETURN(dim_indices[dim], Unsqueeze(coord, /*dim=*/1));
  }

  mlir::MlirOp indices =
      stablehlo::Concatenate(builder, dim_indices, /*dim=*/1);
  if (downcast_to_i32) {
    indices = mlir::stablehlo::ConvertElementType(indices, orig_indices_type);
  }
  ABSL_VLOG(3) << "BuildNonzeroShlo indices: " << indices.ToString();
  return indices;
}

}  // namespace

// Algorithm: Nonzero Get Output Size Calculation
//
// This algorithm finds the number of non-zero elements in an input tensor.
//
// 1. Mask: A boolean mask is generated, with True values marking the positions
// of non-zero elements.
//
// 2. Count Non-Zero Elements: A sum reduction is performed on the boolean
// mask over all dimensions. The result is the number of non-zero elements.
//
// Example: Input Tensor A (Shape: 2x5):
// [[0, 8, 9, 0, 6],
//  [0, 0, 7, 0, 0]]
//
// Number of non-zero elements (S) = 4.
//
// Boolean Mask:
// [[F, T, T, F, T],
//  [F, F, T, F, F]]
// Numeric: [[0, 1, 1, 0, 1],
//           [0, 0, 1, 0, 0]]
//
// Sum of Mask: 4
//
absl::StatusOr<mlir::MlirOp> BuildNonzeroGetOutputSizeShlo(
    mlir::ElementType element_type, mlir::MlirOp input) {
  ABSL_VLOG(3) << "BuildNonzeroGetOutputSizeShlo input: " << input.ToString();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);

  mlir::MlirOp input_mask = GetNonzeroMask(input);

  mlir::MlirOp zero_val =
      MakeScalarConstant(input.getBuilder(), 0, element_type);
  mlir::Type mlir_type =
      mlir::getElementType(input.getBuilder().getContext(), element_type);

  auto reduce_fn = [mlir_type](mlir::RegionBuilder& rb) {
    mlir::stablehlo::buildReduceBody<stablehlo::AddOp>(
        mlir_type, rb.getRegion(), rb.getOpBuilder());
  };

  Dimensions dims(input_type.getRank());
  absl::c_iota(dims, 0);
  mlir::MlirOp output_size =
      BuildReductionShlo(input_mask, dims, mlir_type, zero_val, reduce_fn,
                         ReductionMode::kDropDims);
  ABSL_VLOG(3) << "BuildNonzeroGetOutputSizeShlo output_size: "
               << output_size.ToString();
  return output_size;
}

//
// Algorithm: Nonzero Indices Calculation
//
// This algorithm finds the multi-dimensional indices of all non-zero elements
// in an input tensor.
//
// 1. Flatten and Mask: The input tensor is first flattened into a 1D array. A
// boolean mask is generated, with True values marking the positions of non-zero
// elements.
//
// 2. Stable Sort: Perform stable sort on the flattened mask to get the indices
// of the true values in the mask to the beginning of the array.
//
// 3. Slice: Slice to take the first output_size indices.
//
// 4. Unravel Indices: These linear indices are then converted back into
// multi-dimensional coordinates. This is done by repeatedly applying modulo and
// floor division operations with the dimension sizes of the original input
// tensor, typically in reverse order of dimensions (from last to first).
// The unraveled indices for each dimension (each now a 1D
// tensor of size S) are stacked along a new axis to produce the final output
// tensor of shape (S, rank).

// Example:
//
// Input Tensor A (Shape: 2x5):
// [[0, 8, 9, 0, 6],
//  [0, 0, 7, 0, 0]]
//
// Number of non-zero elements (S) = 4.
// Expected Output: [[0, 1], [0, 2], [0, 4], [1, 2]]
//
// Flattened Mask:
// [F, T, T, F, T, F, F, T, F, F]
// Numeric: [0, 1, 1, 0, 1, 0, 0, 1, 0, 0]
//
// Stable Sort:
// [T, T, T, T, F, F, F, F, F, F]
// [1, 2, 4, 7, 3, 4, 6, 8, 9, 10]
//
// Slice (S=4):
// [1, 2, 4, 7]
//
// Unravel Indices [1, 2, 4, 7] (Original Shape 2x5):
//
// Dimension 1 (size 5): [1%5, 2%5, 4%5, 7%5] = [1, 2, 4, 2]
// Dimension 0 (size 2): [1//5, 2//5, 4//5, 7//5] = [0, 0, 0, 1]
// Format Output: Stack Dim 0 and Dim 1 indices:
// Dim 0: [[0], [0], [0], [1]]
// Dim 1: [[1], [2], [4], [2]]
// Concatenated Result: [[0, 1], [0, 2], [0, 4], [1, 2]]
//
absl::StatusOr<mlir::MlirOp> BuildNonzeroShlo(int64_t output_size,
                                              mlir::MlirOp input) {
  mlir::MlirBuilder& builder = input.getBuilder();

  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);

  if (output_size == 0 || input_type.getRank() == 0) {
    return MakeConstant(builder, 0, mlir::ElementType::I64,
                        {output_size, input_type.getRank()});
  }

  if (!input_type.hasStaticShape()) {
    // Check the flattened upper bound before Flatten/Slice, since Flatten
    // accumulates bounds in int (narrowing products above INT32_MAX) and
    // MakeStaticAtBounds encodes them as i32.
    TT_ASSIGN_OR_RETURN(const int64_t max_num_elements,
                        NumElements(GetStaticShape(input)));
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Reaching BuildNonzeroShlo in eager
                   // mode requires allocating a > INT32_MAX-element tensor.
        max_num_elements <= std::numeric_limits<int32_t>::max(),
        error::kInvalidArgument)
        << "expected bounded dynamic tensor element count to fit in int32, got "
        << max_num_elements;
  }

  // STEP 1:
  // The input tensor is first flattened into a 1D array. A
  // boolean mask is generated, with True values marking the positions of
  // non-zero elements.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_flattened, FlattenIfNeeded(input));
  mlir::MlirOp input_mask = GetNonzeroMask(input_flattened);

  // STEP 2:
  // Perform stable sort on the flattened mask to get the indices of the true
  // values in the mask.
  // TODO(mkkhanna): Reconsider switching to topk once it is made optimal
  // for small k or large mask. Currently, it does the sort on the entire mask
  // and then takes the first output_size indices.
  SortShloOutputs sort_shlo_outputs = BuildSortShlo(
      input_mask, /*stable=*/true, /*dim=*/0, /*descending=*/true);

  // STEP 3:
  // Slice to take the first output_size indices.
  mlir::MlirOp input_linear_indices =
      Slice(sort_shlo_outputs.indices, /*start_indices=*/{0},
            /*limit_indices=*/{output_size}, /*strides=*/{1},
            /*out_runtime_sizes=*/{std::nullopt});

  // STEP 4:
  // The linear indices are then converted back into multi-dimensional
  // coordinates.
  TT_ASSIGN_OR_RETURN(mlir::MlirOp indices,
                      UnravelIndices(input, input_linear_indices));
  return indices;
}

absl::StatusOr<mlir::MlirOp> BuildNonzeroStaticShlo(int64_t size,
                                                    int64_t fill_value,
                                                    mlir::MlirOp input) {
  mlir::MlirBuilder& builder = input.getBuilder();
  const mlir::RankedTensorType input_type = GetTensorTypeOrDie(input);
  const int64_t rank = input_type.getRank();
  // TODO: b/598609474 - Support bounded dynamic shapes in
  // BuildNonzeroStaticShlo.
  const int64_t num_elements = input_type.getNumElements();

  if (size == 0 || rank == 0) {
    return MakeConstant(builder, int64_t{0},
                        mlir::makeTensorType(builder.getContext(), {size, rank},
                                             mlir::ElementType::I64));
  }

  if (num_elements == 0) {
    return MakeConstant(builder, fill_value,
                        mlir::makeTensorType(builder.getContext(), {size, rank},
                                             mlir::ElementType::I64));
  }

  TT_ASSIGN_OR_RETURN(mlir::MlirOp input_flattened, FlattenIfNeeded(input));
  mlir::MlirOp input_mask = GetNonzeroMask(input_flattened);

  SortShloOutputs sort_shlo_outputs = BuildSortShlo(
      input_mask, /*stable=*/true, /*dim=*/0, /*descending=*/true);

  const int64_t slice_len = std::min(size, num_elements);
  mlir::MlirOp sorted_mask =
      stablehlo::Slice(sort_shlo_outputs.values, /*start_indices=*/{0},
                       /*limit_indices=*/{slice_len}, /*stride_indices=*/{1});
  mlir::MlirOp input_linear_indices =
      stablehlo::Slice(sort_shlo_outputs.indices, /*start_indices=*/{0},
                       /*limit_indices=*/{slice_len}, /*stride_indices=*/{1});

  TT_ASSIGN_OR_RETURN(mlir::MlirOp unraveled_indices,
                      UnravelIndices(input, input_linear_indices));

  mlir::RankedTensorType mask_2d_type =
      mlir::makeTensorType(builder.getContext(), {slice_len, rank},
                           GetTensorTypeOrDie(sorted_mask).getElementType());
  mlir::MlirOp mask_2d =
      stablehlo::BroadcastInDim(mask_2d_type, sorted_mask, {0});
  mlir::MlirOp fill_slice = MakeConstantLike(unraveled_indices, fill_value);
  mlir::MlirOp result =
      stablehlo::Select(mask_2d, unraveled_indices, fill_slice);

  if (size > slice_len) {
    mlir::MlirOp pad = MakeConstant(
        builder, fill_value,
        mlir::makeTensorType(builder.getContext(), {size - slice_len, rank},
                             mlir::ElementType::I64));
    result = stablehlo::Concatenate(builder, {result, pad}, /*dim=*/0);
  }
  return result;
}

}  // namespace torch_tpu
