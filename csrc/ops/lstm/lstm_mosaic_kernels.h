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

#ifndef TORCH_TPU_CSRC_OPS_LSTM_LSTM_MOSAIC_KERNELS_H_
#define TORCH_TPU_CSRC_OPS_LSTM_LSTM_MOSAIC_KERNELS_H_

#include <cstdint>
#include <optional>

#include "absl/status/statusor.h"
#include "csrc/internal/mosaic/kiln/kiln.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {

// Execution staging mode for the Kiln Mosaic LSTM recurrence kernels.
enum class LstmMosaicStagingMode {
  // Entire per-layer sequence tensors live in VMEM (`InSpec::Vmem` /
  // `OutSpec::Vmem`) with a single `kiln::For` carrying `h` and `c` in VREGs.
  // Eliminates all in-loop DMAs and semaphore waits when the sequence fits in
  // scoped VMEM.
  kFullVmemDirect,
  // Recurrent weights stay pinned in VMEM while `[block_t, batch_tile, cols]`
  // sequence chunks stream between HBM and VMEM via `kiln::EmitPipeline`.
  kPipelinedStreaming,
  // Recurrent weights `W_hh` (and `W_hr` when projected) exceed VMEM and are
  // streamed in `[k_tile, 4*h_tile]` H-tiled blocks from HBM via
  // double-buffered `kiln::EmitPipeline`, while `h` and `c` stay in VMEM.
  kWeightStreamedHTiled,
};

// Sequence tensor layout for Mosaic LSTM layer builders.
enum class LstmSequenceLayout {
  kTimeMajor,
  kBatchFirst,
};

// Whether the forward Mosaic LSTM kernel emits cached activations for backward.
enum class LstmCacheMode {
  kInference,
  kSaveForBackward,
};

// Whether the LSTM layer includes bias parameters.
enum class LstmBiasMode {
  kNoBias,
  kHasBias,
};

// Concrete lowering configuration for one single-direction Mosaic LSTM kernel.
struct LstmMosaicConfig {
  int64_t seq_len = 0;
  int64_t hidden = 0;
  int64_t out_h = 0;
  int64_t padded_batch = 0;
  int64_t padded_hidden = 0;
  int64_t padded_out_h = 0;
  // Batch tile processed per grid program (multiple of 8; multiple of 16 when
  // `use_bf16_weights` is true).
  int64_t batch_tile = 0;
  // Grid-padded batch size (`RoundUp(padded_batch, batch_tile)`).
  int64_t grid_padded_batch = 0;
  // Hidden output and contracting tile sizes for `kWeightStreamedHTiled`
  // (multiples of 128 dividing `padded_hidden` and `padded_out_h`).
  int64_t h_tile = 0;
  int64_t k_tile = 0;
  mlir::stablehlo::Precision precision =
      mlir::stablehlo::Precision::DEFAULT;  // EXPLICIT_PRECISION_OK=default
  LstmCacheMode cache_mode = LstmCacheMode::kInference;
  // When true (DEFAULT precision and `batch_tile % 16 == 0`), recurrent
  // weights `W_hh` (and `W_hr`) are pre-cast to `bf16`, halving VREG/VMEM
  // pressure and eliminating per-step `f32 -> bf16` conversions.
  bool use_bf16_weights = false;
  LstmMosaicStagingMode staging_mode =
      LstmMosaicStagingMode::kPipelinedStreaming;
  int64_t block_t = 1;

  bool IsProjected() const { return out_h != hidden; }
  int64_t NumBatchTiles() const {
    return batch_tile > 0 ? grid_padded_batch / batch_tile : 1;
  }
};

// Rounds `batch` up to the TPU `f32` sublane tile multiple (8).
[[nodiscard]] int64_t RoundUpLstmBatch(int64_t batch);

// Rounds `hidden` (or `out_h`) up to the TPU lane tile multiple (128).
[[nodiscard]] int64_t RoundUpLstmHidden(int64_t hidden);

// Returns whether the Mosaic LSTM path should be selected for this shape/dtype.
// Pure function of shape and dtype (no PJRT/device query), ensuring Meta and
// TPU kernels always agree on cached activation shapes.
// Covers all positive shapes for `float32`, `bfloat16`, and `float16`
// (including `proj_size > 0` and arbitrary batch/hidden sizes). Only `float64`
// and degenerate non-positive dims fall back to StableHLO.
[[nodiscard]] bool ShouldUseMosaicLstm(int64_t seq_len, int64_t batch,
                                       int64_t hidden, int64_t out_h,
                                       c10::ScalarType scalar_type);

// Selects staging mode (`kFullVmemDirect`, `kPipelinedStreaming`, or
// `kWeightStreamedHTiled`), `batch_tile`, `block_t`, and `h_tile`/`k_tile` for
// `vmem_limit_bytes`.
[[nodiscard]] LstmMosaicConfig MakeLstmMosaicConfig(
    int64_t seq_len, int64_t batch, int64_t hidden, int64_t out_h,
    mlir::stablehlo::Precision precision, LstmCacheMode cache_mode,
    int64_t vmem_limit_bytes);

// Builds the Kiln Mosaic forward recurrence kernel for `config`.
//
// Operands:
//   0: `x_gates_pad` `f32[T, BP_grid, 4*HP]` (or `[T, BP_grid, num_n, 4*HT]`
//      in `kWeightStreamedHTiled`)
//   1: `w_hh_fwd_pad` `w_dtype[OP, 4*HP]` (or `[num_n, num_k, KT, 4*HT]`
//      in `kWeightStreamedHTiled`)
//   2: `h0_pad` `f32[BP_grid, OP]`
//   3: `c0_pad` `f32[BP_grid, HP]`
//   4 (optional, if `IsProjected()`): `w_hr_fwd_pad` `w_dtype[HP, OP]`
//      (or `[num_n, HT, OP]` in `kWeightStreamedHTiled`)
// Results:
//   0: `hs_pad` `f32[T, BP_grid, OP]`
//   1: `hn_pad` `f32[BP_grid, OP]`
//   2: `cn_pad` `f32[BP_grid, HP]`
//   3 (if `kSaveForBackward`): `cs_pad` `f32[T, BP_grid, HP]`
//   4 (if `kSaveForBackward`): `gs_pad` `f32[T, BP_grid, 4*HP]` (activated
//     `[i, f, g, o]`, block-interleaved in `kWeightStreamedHTiled`)
absl::StatusOr<kiln::Kernel> CreateLstmForwardKernel(
    const LstmMosaicConfig& config);

// Builds the Kiln Mosaic reverse-time backward recurrence kernel for `config`.
//
// Operands:
//   0: `dh_pad` `f32[T, BP_grid, OP]`
//   1: `cs_pad` `f32[T, BP_grid, HP]`
//   2: `gs_pad` `f32[T, BP_grid, 4*HP]`
//   3: `w_hh_bwd_pad` `w_dtype[4*HP, OP]` (or `[num_op, num_n, 4*HT, KT]`
//      in `kWeightStreamedHTiled`)
//   4: `dh_n_pad` `f32[BP_grid, OP]`
//   5: `dc_n_pad` `f32[BP_grid, HP]`
//   6: `c0_pad` `f32[BP_grid, HP]`
//   7 (optional, if `IsProjected()`): `w_hr_bwd_pad` `w_dtype[OP, HP]`
//      (or `[num_n, OP, HT]` in `kWeightStreamedHTiled`)
// Results:
//   0: `dg_pad` `f32[T, BP_grid, 4*HP]`
//   1: `dh0_pad` `f32[BP_grid, OP]`
//   2: `dc0_pad` `f32[BP_grid, HP]`
//   3 (optional, if `IsProjected()`): `dh_total_pad` `f32[T, BP_grid, OP]`
absl::StatusOr<kiln::Kernel> CreateLstmBackwardKernel(
    const LstmMosaicConfig& config);

// StableHLO outputs for one single-direction Mosaic LSTM forward layer.
struct MosaicLstmLayerForwardResult {
  // Time-major unpadded hidden sequence `f32[T, B, out_h]`.
  mlir::MlirOp output_seq;
  // Unpadded final hidden state `f32[B, out_h]`.
  mlir::MlirOp final_h;
  // Unpadded final cell state `f32[B, H]`.
  mlir::MlirOp final_c;
  // Padded cached activations (valid only for `kSaveForBackward`).
  mlir::MlirOp hs_pad;  // `f32[T, BP, OP]`
  mlir::MlirOp cs_pad;  // `f32[T, BP, HP]`
  mlir::MlirOp gs_pad;  // `f32[T, BP, 4*HP]`
};

// Emits StableHLO input projection + Kiln Mosaic forward recurrence for one
// single-direction layer.
// `x_in` has shape `[B, T, D]` for `kBatchFirst`, else `[T, B, D]`.
absl::StatusOr<MosaicLstmLayerForwardResult> BuildMosaicLstmLayerForward(
    mlir::MlirBuilder& builder, mlir::MlirOp x_in, mlir::MlirOp h0,
    mlir::MlirOp c0, mlir::MlirOp w_ih, mlir::MlirOp w_hh,
    std::optional<mlir::MlirOp> b_ih, std::optional<mlir::MlirOp> b_hh,
    std::optional<mlir::MlirOp> w_hr, int64_t seq_len, int64_t batch,
    int64_t hidden, int64_t out_h, LstmSequenceLayout input_layout,
    mlir::stablehlo::Precision precision, LstmCacheMode cache_mode,
    int64_t vmem_limit_bytes);

// StableHLO gradient outputs for one single-direction Mosaic LSTM backward
// layer (all in `f32`; callers cast to target parameter/input dtypes).
struct MosaicLstmLayerBackwardResult {
  // Input gradient: `[B, T, D]` for `kBatchFirst`, else `[T, B, D]`.
  mlir::MlirOp grad_x;
  mlir::MlirOp grad_h0;                   // `f32[B, out_h]`
  mlir::MlirOp grad_c0;                   // `f32[B, H]`
  mlir::MlirOp grad_w_ih;                 // `f32[4*H, D]`
  mlir::MlirOp grad_w_hh;                 // `f32[4*H, out_h]`
  std::optional<mlir::MlirOp> grad_bias;  // `f32[4*H]`
  std::optional<mlir::MlirOp> grad_w_hr;  // `f32[out_h, H]`
};

// Emits Kiln Mosaic backward recurrence + batched post-loop `dX`, `dW_ih`,
// `dW_hh`, `db`, `dW_hr` contractions for one single-direction layer.
// `grad_y_seq` is time-major `f32[T, B, out_h]`.
absl::StatusOr<MosaicLstmLayerBackwardResult> BuildMosaicLstmLayerBackward(
    mlir::MlirBuilder& builder, mlir::MlirOp x_in, mlir::MlirOp h0,
    mlir::MlirOp c0, mlir::MlirOp w_ih, mlir::MlirOp w_hh,
    std::optional<mlir::MlirOp> w_hr, mlir::MlirOp hs_pad, mlir::MlirOp cs_pad,
    mlir::MlirOp gs_pad, mlir::MlirOp grad_y_seq, mlir::MlirOp grad_hy,
    mlir::MlirOp grad_cy, int64_t seq_len, int64_t batch, int64_t hidden,
    int64_t out_h, LstmBiasMode bias_mode, LstmSequenceLayout input_layout,
    mlir::stablehlo::Precision precision, int64_t vmem_limit_bytes);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_LSTM_LSTM_MOSAIC_KERNELS_H_
