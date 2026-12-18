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

// ANY_OP_IMPL_FILENAME_OK=shared chunked linear LM-head helpers used by
// F.linear_cross_entropy and torch.tpu.ops.linear_cross_entropy.
//
// Shared validation, dynamic sanitization, and StableHLO chunking builders for
// batch-chunked linear LM-head kernels across all supported PyTorch versions.

#ifndef TORCH_TPU_CSRC_OPS_LINEAR_CROSS_ENTROPY_CHUNKED_LINEAR_UTILS_H_
#define TORCH_TPU_CSRC_OPS_LINEAR_CROSS_ENTROPY_CHUNKED_LINEAR_UTILS_H_

#include <cstdint>
#include <initializer_list>
#include <optional>
#include <string_view>
#include <tuple>

#include "ATen/core/ATen_fwd.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/ops/op_builder_utils.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

// Controls whether chunk helpers operate directly on a single-chunk tensor
// (`kDirect`, when `num_chunks == 1`) or slice/update via `stablehlo.while`
// (`kDynamicSlice`).
enum class ChunkAccessMode { kDirect, kDynamicSlice };

struct ChunkedLinearGradMask {
  bool input = false;
  bool weight = false;
  bool bias = false;

  [[nodiscard]] bool Any() const { return input || weight || bias; }
};

struct PaddedBatchDims {
  int64_t chunk_size = 1;
  int64_t num_chunks = 1;
  int64_t n_pad = 0;
};

struct AxisBound {
  int64_t bound = 0;
  bool is_dynamic = false;
};

struct ChunkSoftmaxStats {
  mlir::MlirOp row_max;
  mlir::MlirOp shifted;
  std::optional<mlir::MlirOp> probs;
  std::optional<mlir::MlirOp> log_denom;
};

struct ChunkedTargetMaskResult {
  mlir::MlirOp target_pad;
  mlir::MlirOp active;
  std::optional<mlir::MlirOp> global_row_valid;
};

struct ChunkedLinearGradAccumulators {
  std::optional<mlir::MlirOp> grad_input;
  std::optional<mlir::MlirOp> grad_weight;
  std::optional<mlir::MlirOp> grad_bias;
};

struct ChunkedLinearGradOutputs {
  mlir::MlirOp grad_input;
  mlir::MlirOp grad_weight;
  mlir::MlirOp grad_bias;
};

struct ChunkedLinearBackwardMatmulConfig {
  ChunkedLinearGradMask grad_mask;
  mlir::ElementType in_dtype = mlir::ElementType::F32;
  mlir::ElementType bwd_mm_dtype = mlir::ElementType::F32;
  mlir::ElementType reduce_dtype = mlir::ElementType::F32;
  mlir::ElementType grad_weight_acc_dtype = mlir::ElementType::F32;
  mlir::stablehlo::Precision precision{};
  int64_t d_bound = 0;
};

struct ChunkedLinearGradFinalizeSpec {
  ChunkedLinearGradMask grad_mask;
  mlir::ElementType in_dtype = mlir::ElementType::F32;
  int64_t n_bound = 0;
  int64_t d_bound = 0;
  int64_t c_bound = 0;
  int64_t lw_d_bound = 0;
  int64_t n_pad = 0;
  std::optional<mlir::MlirOp> input_n_runtime;
  std::optional<mlir::MlirOp> input_d_runtime;
  std::optional<mlir::MlirOp> lw_c_runtime;
  std::optional<mlir::MlirOp> lw_d_runtime;
};

// -----------------------------------------------------------------------------
// Validation & Meta Helpers
// -----------------------------------------------------------------------------

absl::Status ValidateDtypeMatches(const at::Tensor& tensor,
                                  std::string_view name,
                                  at::ScalarType expected);

absl::Status ValidateFloatingNonLowPrecision(const at::Tensor& tensor,
                                             std::string_view name);

absl::Status ValidateOnTpu(const at::Tensor& tensor);

absl::Status ValidateLinearAccDtype(at::ScalarType in_dtype,
                                    at::ScalarType acc_dtype);

[[nodiscard]] bool HasDynamicTensor(const at::Tensor& tensor);

absl::Status ValidateShape(const at::Tensor& tensor, std::string_view name,
                           absl::Span<const int64_t> expected,
                           bool allow_bound_mismatch = false);

// Computes chunk size, chunk count, and padded batch size (`<= INT32_MAX`).
// Preconditions: `num_batches >= 1` and `batch_chunk_size >= 1`.
absl::StatusOr<PaddedBatchDims> ComputeValidatedPaddedBatchSize(
    int64_t num_batches, int64_t batch_chunk_size);

// Allocates Meta-backend `(grad_input, grad_weight, grad_bias)` tensors. Any
// disabled gradient flag produces an empty `{0, 0}` (for 2D) or `{0}` (for 1D)
// placeholder tensor in `input.options()`.
[[nodiscard]] std::tuple<at::Tensor, at::Tensor, at::Tensor>
MakeMetaLinearGrads(const at::Tensor& input, const at::Tensor& weight,
                    bool compute_input_grad, bool compute_weight_grad,
                    bool compute_bias_grad);

// -----------------------------------------------------------------------------
// StableHLO Utilities
// -----------------------------------------------------------------------------

[[nodiscard]] mlir::MlirOp MakeZeroTensor(mlir::MlirBuilder& builder,
                                          mlir::ElementType elem_type,
                                          absl::Span<const int64_t> shape);

[[nodiscard]] mlir::MlirOp RebindOp(mlir::MlirBuilder& builder,
                                    mlir::MlirOp op);

[[nodiscard]] std::optional<mlir::MlirOp> RebindOptionalOp(
    mlir::MlirBuilder& builder, std::optional<mlir::MlirOp> op);

// Adjusts static dimension `dim` of `op` to `target_size` by slicing from 0
// when `shape[dim] > target_size` or high-padding with `pad_value` when
// `shape[dim] < target_size`.
[[nodiscard]] mlir::MlirOp AlignStaticDim(mlir::MlirOp op, int64_t dim,
                                          int64_t target_size,
                                          mlir::MlirOp pad_value);

[[nodiscard]] mlir::MlirOp SliceChunk(mlir::MlirOp op, mlir::MlirOp offset,
                                      mlir::MlirOp zero_i32, int64_t chunk_size,
                                      ChunkAccessMode mode);

[[nodiscard]] mlir::MlirOp ZeroPastColRuntime(
    mlir::MlirBuilder& builder, mlir::MlirOp op,
    std::optional<mlir::MlirOp> c_runtime);

[[nodiscard]] mlir::MlirOp MaskRows2D(mlir::MlirBuilder& builder,
                                      mlir::MlirOp op, mlir::MlirOp row_mask);

[[nodiscard]] std::optional<mlir::MlirOp> FirstRuntimeSize(
    std::initializer_list<std::optional<mlir::MlirOp>> candidates);

[[nodiscard]] AxisBound MakeAxisBound(const StaticAtBounds& sb, int64_t dim);

// Validates that all static operands sharing `axis_name` agree in size and do
// not exceed the smallest dynamic upper bound among dynamic operands.
absl::Status ValidateAxisCompatibility(std::string_view axis_name,
                                       absl::Span<const AxisBound> operands);

[[nodiscard]] std::optional<mlir::MlirOp> SanitizeOptional1DInput(
    mlir::MlirBuilder& builder, const std::optional<StaticAtBounds>& sb,
    int64_t target_bound, std::optional<mlir::MlirOp> rt);

// -----------------------------------------------------------------------------
// Chunked LM-Head Builders
// -----------------------------------------------------------------------------

[[nodiscard]] ChunkedTargetMaskResult PrepareChunkedTargetMaskAndSafeIndices(
    mlir::MlirBuilder& builder, mlir::MlirOp target, int64_t n_pad,
    int64_t c_bound, int64_t ignore_index, mlir::MlirOp n_runtime_i32,
    bool need_row_valid);

[[nodiscard]] std::optional<mlir::MlirOp> BuildChunkRowValid(
    mlir::MlirBuilder& builder, std::optional<mlir::MlirOp> offset,
    mlir::MlirOp n_runtime_i32, int64_t chunk_size, bool need_row_valid);

[[nodiscard]] mlir::MlirOp BuildChunkLinearLogits(
    mlir::MlirBuilder& builder, std::optional<mlir::MlirOp> x_chunk,
    mlir::MlirOp linear_weight, std::optional<mlir::MlirOp> linear_bias_logits,
    int64_t chunk_size, int64_t d_bound, int64_t c_bound,
    mlir::ElementType logits_dtype, mlir::stablehlo::Precision precision);

// Computes stable row-wise shifted logits and optional `log(sumexp)` and
// `probs` over a `[chunk_size, c_bound]` chunk. When `c_runtime` is set,
// columns `>= c_runtime` are masked to `-inf` before `max`/`exp` and zeroed
// before summation so padded dynamic classes never contribute.
absl::StatusOr<ChunkSoftmaxStats> BuildChunkSoftmaxStats(
    mlir::MlirBuilder& builder, mlir::MlirOp logits,
    std::optional<mlir::MlirOp> c_runtime, mlir::ElementType reduce_dtype,
    bool compute_log_denom, bool compute_probs);

[[nodiscard]] mlir::MlirOp BuildTargetColumnMask(mlir::MlirBuilder& builder,
                                                 mlir::MlirOp t_chunk,
                                                 int64_t c_bound);

absl::StatusOr<mlir::MlirOp> GatherChunkTargetColumn(
    mlir::MlirOp is_target_col, mlir::MlirOp values_2d,
    mlir::ElementType reduce_dtype);

// Projects `grad_logits` back to `grad_input`, `grad_weight`, and `grad_bias`.
// Under `kDirect`, overwrites active fields in `accum` with this single chunk's
// results; under `kDynamicSlice`, updates/adds into the pre-initialized fields
// of `accum` (every active gradient field in `accum` must be populated).
absl::Status BuildChunkBackwardMatmuls(
    const ChunkedLinearBackwardMatmulConfig& config, mlir::MlirOp linear_weight,
    mlir::MlirOp grad_logits, std::optional<mlir::MlirOp> x_chunk,
    mlir::MlirOp offset, mlir::MlirOp zero_i32, ChunkAccessMode mode,
    ChunkedLinearGradAccumulators& accum);

// Finalizes `(grad_input, grad_weight, grad_bias)` from loop accumulators (or
// builds empty/zero tensors for any unset accumulator field): slices `n_pad ->
// n_bound`, aligns `d_bound -> lw_d_bound`, casts to `spec.in_dtype`,
// substitutes `{0, 0}` / `{0}` placeholders for disabled gradients, and
// restores owning dynamic dimension sizes.
absl::StatusOr<ChunkedLinearGradOutputs> FinalizeLinearGradOutputs(
    mlir::MlirBuilder& builder, const ChunkedLinearGradFinalizeSpec& spec,
    const ChunkedLinearGradAccumulators& accum = {});

// Drives a `stablehlo.while` loop over `num_chunks` chunks of size `chunk_size`
// (both must be in `[1, INT32_MAX]`), stopping early when `n_runtime` is set
// and `offset = iter * chunk_size >= *n_runtime`. Prepends an internal `i32`
// iteration counter to `init_state_args`, invokes `step_fn` with
// `(body_builder, curr_state_args, offset)` (matching `init_state_args` order),
// and returns the final state vector in the same order.
absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> RunChunkedWhile(
    mlir::MlirBuilder& builder, mlir::SmallVector<mlir::MlirOp> init_state_args,
    int64_t num_chunks, int64_t chunk_size,
    std::optional<mlir::MlirOp> n_runtime,
    absl::FunctionRef<absl::StatusOr<mlir::SmallVector<mlir::MlirOp>>(
        mlir::RegionBuilder&, mlir::SmallVector<mlir::MlirOp>, mlir::MlirOp)>
        step_fn);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_LINEAR_CROSS_ENTROPY_CHUNKED_LINEAR_UTILS_H_
