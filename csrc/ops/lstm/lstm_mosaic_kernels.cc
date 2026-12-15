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

// Builds Kiln Mosaic kernels invoked by TT_KERNEL ops in lstm_aten_kernels.cc.

#include "csrc/ops/lstm/lstm_mosaic_kernels.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <optional>
#include <utility>

#include "absl/status/statusor.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/internal/mosaic/kiln/kiln.h"
#include "csrc/internal/mosaic/kiln_custom_call.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/reductions/sum.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/MathExtras.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

constexpr int64_t kBatchTile = 8;
// 2x16-bit bf16 sublane packing packs 16 rows per 8x128 32-bit VREG tile.
constexpr int64_t kBf16BatchTile = 16;
constexpr int64_t kHiddenTile = 128;
constexpr int64_t kF32Bytes = 4;
constexpr int64_t kBf16Bytes = 2;
// Headroom reserved for Mosaic compiler spills and temporary VREG buffers.
constexpr int64_t kCompilerScratchMarginBytes = 4LL * 1024 * 1024;

[[nodiscard]] std::optional<kiln::ContractPrecision> GetLstmContractPrecision(
    const mlir::stablehlo::Precision precision) {
  switch (precision) {
    case mlir::stablehlo::Precision::HIGHEST:  // EXPLICIT_PRECISION_OK=map
      return kiln::ContractPrecision::kFP32;
    case mlir::stablehlo::Precision::HIGH:  // EXPLICIT_PRECISION_OK=map
      return kiln::ContractPrecision::kBF16x3;
    case mlir::stablehlo::Precision::DEFAULT:  // EXPLICIT_PRECISION_OK=map
      return std::nullopt;
  }
}

// Single-pass EUP sigmoid: `0.5 * tanh(0.5 * x) + 0.5`.
[[nodiscard]] kiln::Tile FastSigmoid(const kiln::Tile& x) {
  return Tanh(x * 0.5f) * 0.5f + 0.5f;
}

// Returns a `[rows, padded_cols]` valid-lane mask when `actual_cols <
// padded_cols` so zero-padded lanes never propagate `±Inf * 0 = NaN` into valid
// lanes across recurrent steps or post-loop contractions.
[[nodiscard]] std::optional<kiln::Tile> MakeLaneMask(
    const int64_t rows, const int64_t actual_cols, const int64_t padded_cols) {
  if (actual_cols == padded_cols) {
    return std::nullopt;
  }
  return kiln::Iota(kiln::i32(rows, padded_cols), /*axis=*/1) <
         static_cast<int32_t>(actual_cols);
}

// Returns a dynamic valid-lane mask for hidden block `n_h` (`[rows, h_tile]`)
// in `kWeightStreamedHTiled` when `actual_cols < padded_cols`.
[[nodiscard]] std::optional<kiln::Tile> MakeBlockLaneMask(
    const int64_t rows, const int64_t h_tile, const kiln::Scalar& n_h,
    const int64_t actual_cols, const int64_t padded_cols) {
  if (actual_cols == padded_cols) {
    return std::nullopt;
  }
  const kiln::Tile base =
      kiln::Splat(n_h * static_cast<int32_t>(h_tile), {rows, h_tile});
  return (kiln::Iota(kiln::i32(rows, h_tile), /*axis=*/1) + base) <
         static_cast<int32_t>(actual_cols);
}

[[nodiscard]] kiln::GridSpec MakeBatchGridSpec(std::string name,
                                               const int64_t num_b_tiles) {
  if (num_b_tiles <= 1) {
    return kiln::GridSpec{.name = std::move(name)};
  }
  return kiln::GridSpec{
      .name = std::move(name),
      .grid = {num_b_tiles},
      .dimension_semantics = {kiln::DimensionSemantics::kParallel},
  };
}

[[nodiscard]] kiln::IndexMap MakeBatch2DIndexMap(const int64_t num_b_tiles) {
  if (num_b_tiles <= 1) {
    return kiln::IndexMap();
  }
  return kiln::IndexMap(
      [] { return kiln::IndexIndices{kiln::ProgramId(0), 0}; });
}

[[nodiscard]] kiln::Scalar BatchOffset(const int64_t num_b_tiles,
                                       const int64_t bt) {
  if (num_b_tiles <= 1) {
    return kiln::I32(0);
  }
  return kiln::MultipleOf(kiln::ProgramId(0) * static_cast<int32_t>(bt),
                          static_cast<int32_t>(kBatchTile));
}

void RunForwardChunk(const LstmMosaicConfig& config, const kiln::Scalar& len,
                     const kiln::VmemRef& xg_ref, const kiln::Tile& w_hh,
                     const std::optional<kiln::Tile>& w_hr,
                     const std::optional<kiln::Tile>& h_mask,
                     const std::optional<kiln::Tile>& out_mask, kiln::Tile& h,
                     kiln::Tile& c, const kiln::VmemRef& hs_ref,
                     const std::optional<kiln::VmemRef>& cs_ref,
                     const std::optional<kiln::VmemRef>& gs_ref) {
  const int64_t bt = config.batch_tile;
  const int64_t hp = config.padded_hidden;
  const kiln::DotOptions dot_opts{
      .precision = GetLstmContractPrecision(config.precision)};
  kiln::For(0, len, 1, {&h, &c},
            [&](const kiln::Scalar t) {  // REF_CAPTURE_OK=called synchronously
              const kiln::Tile h_lhs = config.use_bf16_weights ? h.ToBF16() : h;
              const kiln::Tile gates =
                  kiln::Load(xg_ref(t)) + kiln::Dot(h_lhs, w_hh, dot_opts);
              const kiln::Tile i = FastSigmoid(gates.Slice({0, 0}, {bt, hp}));
              const kiln::Tile f = FastSigmoid(gates.Slice({0, hp}, {bt, hp}));
              const kiln::Tile g = Tanh(gates.Slice({0, 2 * hp}, {bt, hp}));
              const kiln::Tile o =
                  FastSigmoid(gates.Slice({0, 3 * hp}, {bt, hp}));
              c = f * c + i * g;
              kiln::Tile h_raw = o * Tanh(c);
              if (h_mask.has_value()) {
                h_raw = Select(*h_mask, h_raw, 0.0f);
              }
              if (w_hr.has_value()) {
                const kiln::Tile hr_lhs =
                    config.use_bf16_weights ? h_raw.ToBF16() : h_raw;
                h = kiln::Dot(hr_lhs, *w_hr, dot_opts);
                if (out_mask.has_value()) {
                  h = Select(*out_mask, h, 0.0f);
                }
              } else {
                h = h_raw;
              }
              kiln::Store(hs_ref(t), h);
              if (cs_ref.has_value() && gs_ref.has_value()) {
                kiln::Store((*cs_ref)(t), c);
                const kiln::VmemRef gs_t = (*gs_ref)(t);
                kiln::Store(gs_t(kiln::all, kiln::Slice(0, hp)), i);
                kiln::Store(gs_t(kiln::all, kiln::Slice(hp, hp)), f);
                kiln::Store(gs_t(kiln::all, kiln::Slice(2 * hp, hp)), g);
                kiln::Store(gs_t(kiln::all, kiln::Slice(3 * hp, hp)), o);
              }
            });
}

void RunBackwardChunk(
    const LstmMosaicConfig& config, const kiln::Scalar& len,
    const kiln::Scalar& t_start, const kiln::Scalar& cs_offset,
    const kiln::VmemRef& dh_ref, const kiln::VmemRef& cs_ref,
    const kiln::VmemRef& gs_ref, const kiln::VmemRef& c0_ref,
    const kiln::Tile& w_hh_bwd, const std::optional<kiln::Tile>& w_hr_bwd,
    const std::optional<kiln::Tile>& h_mask,
    const std::optional<kiln::Tile>& out_mask, const kiln::VmemRef& dg_ref,
    const std::optional<kiln::VmemRef>& dh_total_ref, kiln::Tile& dh_rec,
    kiln::Tile& dc_next, kiln::Tile& c_curr) {
  const int64_t hp = config.padded_hidden;
  const kiln::DotOptions dot_opts{
      .precision = GetLstmContractPrecision(config.precision)};
  kiln::For(
      0, len, 1, {&dh_rec, &dc_next, &c_curr},
      [&](const kiln::Scalar u) {  // REF_CAPTURE_OK=called synchronously
        const kiln::Scalar local_t = len - 1 - u;
        const kiln::Scalar global_t = t_start + local_t;
        const kiln::Tile c_prev = kiln::If(
            global_t == 0,
            [&] {  // REF_CAPTURE_OK=called synchronously
              return kiln::Load(c0_ref);
            },
            [&] {  // REF_CAPTURE_OK=called synchronously
              return kiln::Load(
                  cs_ref(Max(kiln::I32(0), global_t - 1 - cs_offset)));
            });
        const kiln::VmemRef gs_t = gs_ref(local_t);
        const kiln::Tile i = kiln::Load(gs_t(kiln::all, kiln::Slice(0, hp)));
        const kiln::Tile f = kiln::Load(gs_t(kiln::all, kiln::Slice(hp, hp)));
        const kiln::Tile g =
            kiln::Load(gs_t(kiln::all, kiln::Slice(2 * hp, hp)));
        const kiln::Tile o =
            kiln::Load(gs_t(kiln::all, kiln::Slice(3 * hp, hp)));

        kiln::Tile dh_total = kiln::Load(dh_ref(local_t)) + dh_rec;
        if (out_mask.has_value()) {
          dh_total = Select(*out_mask, dh_total, 0.0f);
        }
        if (dh_total_ref.has_value()) {
          kiln::Store((*dh_total_ref)(local_t), dh_total);
        }
        const kiln::Tile dh_raw =
            w_hr_bwd.has_value()
                ? kiln::Dot(
                      config.use_bf16_weights ? dh_total.ToBF16() : dh_total,
                      *w_hr_bwd, dot_opts)
                : dh_total;

        const kiln::Tile tc = Tanh(c_curr);
        const kiln::Tile dc = dc_next + dh_raw * o * (1.0f - tc * tc);
        kiln::Tile di = dc * g * i * (1.0f - i);
        kiln::Tile df = dc * c_prev * f * (1.0f - f);
        kiln::Tile dg = dc * i * (1.0f - g * g);
        kiln::Tile do_gate = dh_raw * tc * o * (1.0f - o);
        if (h_mask.has_value()) {
          di = Select(*h_mask, di, 0.0f);
          df = Select(*h_mask, df, 0.0f);
          dg = Select(*h_mask, dg, 0.0f);
          do_gate = Select(*h_mask, do_gate, 0.0f);
        }

        const kiln::Tile d_gates =
            kiln::Concat({di, df, dg, do_gate}, /*axis=*/1);
        kiln::Store(dg_ref(local_t), d_gates);
        const kiln::Tile dg_lhs =
            config.use_bf16_weights ? d_gates.ToBF16() : d_gates;
        dh_rec = kiln::Dot(dg_lhs, w_hh_bwd, dot_opts);
        dc_next = dc * f;
        c_curr = c_prev;
      });
}

[[nodiscard]] mlir::MlirOp DotGeneralF32(
    mlir::MlirOp lhs, mlir::MlirOp rhs,
    const llvm::ArrayRef<int64_t> lhs_contracting,
    const llvm::ArrayRef<int64_t> rhs_contracting,
    const mlir::stablehlo::Precision precision) {
  mlir::MLIRContext& ctx = lhs.getContext();
  const auto dot_dims = mlir::stablehlo::DotDimensionNumbersAttr::get(
      &ctx, /*lhs_batching_dimensions=*/{}, /*rhs_batching_dimensions=*/{},
      lhs_contracting, rhs_contracting);
  const mlir::stablehlo::Precision precisions[2] = {precision, precision};
  const auto prec_attr =
      mlir::stablehlo::PrecisionConfigAttr::get(&ctx, precisions);
  // Preserve native BF16 @ BF16 -> F32 when both operands are BF16 so HIGH /
  // HIGHEST precision does not pay extra F32 MXU passes.
  const bool both_bf16 = GetTensorTypeOrDie(lhs).getElementType().isBF16() &&
                         GetTensorTypeOrDie(rhs).getElementType().isBF16();
  if (!both_bf16) {
    lhs = mlir::stablehlo::ConvertElementType(lhs, mlir::ElementType::F32);
    rhs = mlir::stablehlo::ConvertElementType(rhs, mlir::ElementType::F32);
  }
  return mlir::stablehlo::DotGeneral(lhs, rhs, dot_dims, prec_attr,
                                     mlir::ElementType::F32);
}

[[nodiscard]] mlir::MlirOp PadZero(mlir::MlirBuilder& builder, mlir::MlirOp op,
                                   const llvm::ArrayRef<int64_t> high_pad) {
  if (std::all_of(high_pad.begin(), high_pad.end(),
                  [](const int64_t p) { return p == 0; })) {
    return op;
  }
  const Dimensions zeros(high_pad.size(), 0);
  const mlir::Type ty = GetTensorTypeOrDie(op).getElementType();
  const mlir::ElementType elem = ty.isBF16()  ? mlir::ElementType::BF16
                                 : ty.isF16() ? mlir::ElementType::F16
                                              : mlir::ElementType::F32;
  mlir::MlirOp zero = MakeScalarConstant(builder, 0.0, elem);
  return mlir::stablehlo::Pad(op, zero, zeros, high_pad, zeros);
}

[[nodiscard]] mlir::MlirOp PadZeroF32(mlir::MlirBuilder& builder,
                                      mlir::MlirOp op,
                                      const llvm::ArrayRef<int64_t> high_pad) {
  op = mlir::stablehlo::ConvertElementType(op, mlir::ElementType::F32);
  return PadZero(builder, op, high_pad);
}

[[nodiscard]] mlir::MlirOp SlicePrefix(mlir::MlirOp op,
                                       const llvm::ArrayRef<int64_t> limits) {
  if (GetTensorTypeOrDie(op).getShape() == limits) {
    return op;
  }
  const Dimensions starts(limits.size(), 0);
  const Strides strides(limits.size(), 1);
  return mlir::stablehlo::Slice(op, starts, limits, strides);
}

[[nodiscard]] mlir::MlirOp PadGates(mlir::MlirBuilder& builder, mlir::MlirOp op,
                                    const int64_t hidden, const int64_t hp,
                                    const int64_t pad_cols = 0) {
  if (hidden == hp && pad_cols == 0) {
    return op;
  }
  const llvm::ArrayRef<int64_t> shape = GetTensorTypeOrDie(op).getShape();
  Dimensions split = {4, hidden};
  Dimensions pad = {0, hp - hidden};
  Dimensions merged = {4 * hp};
  if (shape.size() == 2) {
    split.push_back(shape[1]);
    pad.push_back(pad_cols);
    merged.push_back(shape[1] + pad_cols);
  }
  return mlir::stablehlo::Reshape(
      PadZero(builder, mlir::stablehlo::Reshape(op, split), pad), merged);
}

[[nodiscard]] mlir::MlirOp UnpadGates(mlir::MlirOp op, const int64_t hidden,
                                      const int64_t hp) {
  if (hidden == hp) {
    return op;
  }
  const llvm::ArrayRef<int64_t> shape = GetTensorTypeOrDie(op).getShape();
  Dimensions split = {4, hp};
  Dimensions limits = {4, hidden};
  Dimensions merged = {4 * hidden};
  if (shape.size() == 2) {
    split.push_back(shape[1]);
    limits.push_back(shape[1]);
    merged.push_back(shape[1]);
  }
  return mlir::stablehlo::Reshape(
      SlicePrefix(mlir::stablehlo::Reshape(op, split), limits), merged);
}

// Reorders gate-major `[4*HP, ...]` (`[4, num_n, H_tile, ...]`) into
// block-interleaved `[num_n, 4, H_tile, ...]` -> `[4*HP, ...]` for Regime 2.
[[nodiscard]] mlir::MlirOp InterleaveGateBlocks(mlir::MlirOp op,
                                                const int64_t hp,
                                                const int64_t h_tile) {
  const int64_t num_n = hp / h_tile;
  if (num_n <= 1) {
    return op;
  }
  const llvm::ArrayRef<int64_t> shape = GetTensorTypeOrDie(op).getShape();
  if (shape.size() == 1) {
    mlir::MlirOp r = mlir::stablehlo::Reshape(op, {4, num_n, h_tile});
    return mlir::stablehlo::Reshape(mlir::stablehlo::Transpose(r, {1, 0, 2}),
                                    {4 * hp});
  }
  mlir::MlirOp r = mlir::stablehlo::Reshape(op, {4, num_n, h_tile, shape[1]});
  return mlir::stablehlo::Reshape(mlir::stablehlo::Transpose(r, {1, 0, 2, 3}),
                                  {4 * hp, shape[1]});
}

// Inverse of `InterleaveGateBlocks`: `[num_n, 4, H_tile, ...]` -> `[4*HP,
// ...]`.
[[nodiscard]] mlir::MlirOp DeinterleaveGateBlocks(mlir::MlirOp op,
                                                  const int64_t hp,
                                                  const int64_t h_tile) {
  const int64_t num_n = hp / h_tile;
  if (num_n <= 1) {
    return op;
  }
  const llvm::ArrayRef<int64_t> shape = GetTensorTypeOrDie(op).getShape();
  if (shape.size() == 1) {
    mlir::MlirOp r = mlir::stablehlo::Reshape(op, {num_n, 4, h_tile});
    return mlir::stablehlo::Reshape(mlir::stablehlo::Transpose(r, {1, 0, 2}),
                                    {4 * hp});
  }
  mlir::MlirOp r = mlir::stablehlo::Reshape(op, {num_n, 4, h_tile, shape[1]});
  return mlir::stablehlo::Reshape(mlir::stablehlo::Transpose(r, {1, 0, 2, 3}),
                                  {4 * hp, shape[1]});
}

// Extracts the output gate `o` (`[T, B, H]`) from cached `gs_pad`
// (`[T, BP, 4*HP]`), respecting Regime 1 (`[4, HP]`) vs Regime 2
// (`[num_n, 4, H_tile]`) gate layout.
[[nodiscard]] mlir::MlirOp ExtractOutputGateFromGsPad(
    mlir::MlirOp gs_pad, const LstmMosaicConfig& config, const int64_t batch) {
  const int64_t seq_len = config.seq_len;
  const int64_t hp = config.padded_hidden;
  if (config.staging_mode == LstmMosaicStagingMode::kWeightStreamedHTiled &&
      hp > config.h_tile) {
    const int64_t num_n = hp / config.h_tile;
    mlir::MlirOp r = mlir::stablehlo::Reshape(
        gs_pad, {seq_len, config.padded_batch, num_n, 4, config.h_tile});
    mlir::MlirOp o_sl = mlir::stablehlo::Slice(
        r, {0, 0, 0, 3, 0},
        {seq_len, config.padded_batch, num_n, 4, config.h_tile},
        {1, 1, 1, 1, 1});
    mlir::MlirOp o_full =
        mlir::stablehlo::Reshape(o_sl, {seq_len, config.padded_batch, hp});
    return SlicePrefix(o_full, {seq_len, batch, config.hidden});
  }
  mlir::MlirOp o_sl = mlir::stablehlo::Slice(
      gs_pad, {0, 0, 3 * hp}, {seq_len, batch, 3 * hp + config.hidden},
      {1, 1, 1});
  return o_sl;
}

[[nodiscard]] int64_t ChooseLargestDivisor(const int64_t dim,
                                           const llvm::ArrayRef<int64_t> cands,
                                           const int64_t fallback) {
  for (const int64_t c : cands) {
    if (c <= dim && dim % c == 0) {
      return c;
    }
  }
  return fallback;
}

// Computes Regime 2 (`kWeightStreamedHTiled`) worst-case VMEM footprint (bytes)
// for a candidate `(bt, h_tile, k_tile)`.
[[nodiscard]] int64_t EstimateHTiledVmemBytes(
    const int64_t bt, const int64_t hp, const int64_t op, const int64_t h_tile,
    const int64_t k_tile, const bool is_projected,
    const bool use_bf16_weights) {
  const int64_t w_bytes = use_bf16_weights ? kBf16Bytes : kF32Bytes;
  // Backward worst-case VMEM residents:
  // - `dh_rec` [bt, op], `dh_tmp` [bt, op], `dc_next` [bt, hp], `c_curr` [bt,
  //   hp], `c0` [bt, hp], `dh_n` [bt, op], `dc_n` [bt, hp] (in/out VMEM refs).
  const int64_t state_bytes = (4 * hp + 3 * op) * bt * kF32Bytes;
  // 2-slot double-buffered W_hh tile `[k_tile, 4*h_tile]`.
  const int64_t w_pipe_bytes = 2 * k_tile * 4 * h_tile * w_bytes;
  // 2-slot gate/state pipeline tiles: `gs`/`dg` (4*h_tile) + `cs`/`hs`
  // (h_tile) * 2 slots + `acc` + `xg_buf`.
  const int64_t act_pipe_bytes = (2 * 6 + 2 * 4) * bt * h_tile * kF32Bytes;
  // Optional `W_hr` block `[h_tile, op]` when projected.
  const int64_t whr_bytes = is_projected ? (h_tile * op * w_bytes) : 0;
  return state_bytes + w_pipe_bytes + act_pipe_bytes + whr_bytes;
}

}  // namespace

int64_t RoundUpLstmBatch(const int64_t batch) {
  return llvm::divideCeil(batch, kBatchTile) * kBatchTile;
}

int64_t RoundUpLstmHidden(const int64_t hidden) {
  return llvm::divideCeil(hidden, kHiddenTile) * kHiddenTile;
}

bool ShouldUseMosaicLstm(const int64_t seq_len, const int64_t batch,
                         const int64_t hidden, const int64_t out_h,
                         const c10::ScalarType scalar_type) {
  if (seq_len <= 0 || batch <= 0 || hidden <= 0 || out_h <= 0 ||
      out_h > hidden) {
    return false;
  }
  return scalar_type == c10::ScalarType::Float ||
         scalar_type == c10::ScalarType::BFloat16 ||
         scalar_type == c10::ScalarType::Half;
}

LstmMosaicConfig MakeLstmMosaicConfig(
    const int64_t seq_len, const int64_t batch, const int64_t hidden,
    const int64_t out_h, const mlir::stablehlo::Precision precision,
    const LstmCacheMode cache_mode, const int64_t vmem_limit_bytes) {
  const int64_t bp = RoundUpLstmBatch(batch);
  const int64_t hp = RoundUpLstmHidden(hidden);
  const int64_t op = RoundUpLstmHidden(out_h);
  const bool is_projected = (out_h != hidden);
  const bool save_for_bwd = (cache_mode == LstmCacheMode::kSaveForBackward);
  const bool is_default_precision =
      precision ==
      mlir::stablehlo::Precision::DEFAULT;  // EXPLICIT_PRECISION_OK=bf16_opt
  const int64_t usable_vmem = std::max<int64_t>(
      0, (vmem_limit_bytes * 3) / 4 - kCompilerScratchMarginBytes);

  auto make_weight_bytes = [hp, op, is_projected](const bool use_bf16) {
    const int64_t w_elem = use_bf16 ? kBf16Bytes : kF32Bytes;
    return (4 * hp * op + (is_projected ? hp * op : 0)) * w_elem;
  };

  // --- Regime 1a: Full-VMEM Direct (single grid program, batch_tile == bp) ---
  {
    const bool use_bf16 = is_default_precision && (bp % kBf16BatchTile == 0);
    const int64_t weight_bytes = make_weight_bytes(use_bf16);
    const int64_t state_bytes = (4 * hp + 4 * op) * bp * kF32Bytes;
    const int64_t direct_bytes_per_step =
        ((save_for_bwd ? 9 : 4) * hp + (save_for_bwd ? 2 : 1) * op) * bp *
        kF32Bytes;
    const int64_t remaining = usable_vmem - weight_bytes - state_bytes;
    if (remaining >= direct_bytes_per_step &&
        seq_len <= remaining / direct_bytes_per_step) {
      return LstmMosaicConfig{
          .seq_len = seq_len,
          .hidden = hidden,
          .out_h = out_h,
          .padded_batch = bp,
          .padded_hidden = hp,
          .padded_out_h = op,
          .batch_tile = bp,
          .grid_padded_batch = bp,
          .precision = precision,
          .cache_mode = cache_mode,
          .use_bf16_weights = use_bf16,
          .staging_mode = LstmMosaicStagingMode::kFullVmemDirect,
          .block_t = seq_len,
      };
    }
  }

  // --- Regime 1b: Weight-Resident Pipelined Streaming (with B-grid tiling) ---
  // Pick the largest `batch_tile <= bp` (trying `bp` first, then powers of 2
  // down to 8) where `W_hh` (+ `W_hr`) + state + 2-slot streaming buffers fit.
  llvm::SmallVector<int64_t, 10> bt_cands;
  bt_cands.push_back(bp);
  for (const int64_t c : {512, 256, 128, 64, 32, 16, 8}) {
    if (c < bp) {
      bt_cands.push_back(c);
    }
  }
  for (const int64_t bt : bt_cands) {
    const bool use_bf16 = is_default_precision && (bt % kBf16BatchTile == 0);
    const int64_t weight_bytes = make_weight_bytes(use_bf16);
    const int64_t state_bytes = (4 * hp + 4 * op) * bt * kF32Bytes;
    const int64_t stream_bytes_per_step =
        2 * ((save_for_bwd ? 9 : 4) * hp + (save_for_bwd ? 2 : 1) * op) * bt *
        kF32Bytes;
    const int64_t remaining = usable_vmem - weight_bytes - state_bytes;
    if (remaining >= stream_bytes_per_step) {
      int64_t chosen_bt = 1;
      for (const int64_t cand : {16, 8, 4, 2, 1}) {
        const int64_t block_t = std::min(cand, seq_len);
        if (block_t <= remaining / stream_bytes_per_step) {
          chosen_bt = block_t;
          break;
        }
      }
      return LstmMosaicConfig{
          .seq_len = seq_len,
          .hidden = hidden,
          .out_h = out_h,
          .padded_batch = bp,
          .padded_hidden = hp,
          .padded_out_h = op,
          .batch_tile = bt,
          .grid_padded_batch =
              static_cast<int64_t>(llvm::divideCeil(bp, bt) * bt),
          .precision = precision,
          .cache_mode = cache_mode,
          .use_bf16_weights = use_bf16,
          .staging_mode = LstmMosaicStagingMode::kPipelinedStreaming,
          .block_t = chosen_bt,
      };
    }
  }

  // --- Regime 2: Weight-Streamed H-Tiled (`W_hh` exceeds VMEM) ---
  // Prefer larger `batch_tile` (up to 256) to amortize `W_hh` HBM traffic
  // across batch rows and keep the tiled matmul near the MXU ridge point.
  const int64_t h_tile_pref = ChooseLargestDivisor(hp, {256, 128}, kHiddenTile);
  const int64_t k_tile_pref =
      ChooseLargestDivisor(op, {512, 256, 128}, kHiddenTile);
  llvm::SmallVector<int64_t, 8> r2_bt_cands;
  if (bp <= 256) {
    r2_bt_cands.push_back(bp);
  }
  for (const int64_t c : {256, 128, 64, 32, 16, 8}) {
    if (c < bp || (bp > 256 && c <= 256)) {
      r2_bt_cands.push_back(c);
    }
  }
  for (const int64_t ht : {h_tile_pref, kHiddenTile}) {
    for (const int64_t kt : {k_tile_pref, kHiddenTile}) {
      for (const int64_t bt : r2_bt_cands) {
        const bool use_bf16 =
            is_default_precision && (bt % kBf16BatchTile == 0);
        if (EstimateHTiledVmemBytes(bt, hp, op, ht, kt, is_projected,
                                    use_bf16) <= usable_vmem) {
          return LstmMosaicConfig{
              .seq_len = seq_len,
              .hidden = hidden,
              .out_h = out_h,
              .padded_batch = bp,
              .padded_hidden = hp,
              .padded_out_h = op,
              .batch_tile = bt,
              .grid_padded_batch =
                  static_cast<int64_t>(llvm::divideCeil(bp, bt) * bt),
              .h_tile = ht,
              .k_tile = kt,
              .precision = precision,
              .cache_mode = cache_mode,
              .use_bf16_weights = use_bf16,
              .staging_mode = LstmMosaicStagingMode::kWeightStreamedHTiled,
              .block_t = 1,
          };
        }
      }
    }
  }

  // Fallback minimum tile sizes for extreme `H` shapes.
  const int64_t min_bt = std::min(bp, kBatchTile);
  return LstmMosaicConfig{
      .seq_len = seq_len,
      .hidden = hidden,
      .out_h = out_h,
      .padded_batch = bp,
      .padded_hidden = hp,
      .padded_out_h = op,
      .batch_tile = min_bt,
      .grid_padded_batch =
          static_cast<int64_t>(llvm::divideCeil(bp, min_bt) * min_bt),
      .h_tile = kHiddenTile,
      .k_tile = kHiddenTile,
      .precision = precision,
      .cache_mode = cache_mode,
      .use_bf16_weights =
          is_default_precision && (min_bt % kBf16BatchTile == 0),
      .staging_mode = LstmMosaicStagingMode::kWeightStreamedHTiled,
      .block_t = 1,
  };
}

absl::StatusOr<kiln::Kernel> CreateLstmForwardKernel(
    const LstmMosaicConfig& config) {
  const int64_t seq_len = config.seq_len;
  const int64_t bp_grid = config.grid_padded_batch;
  const int64_t bt = config.batch_tile;
  const int64_t hp = config.padded_hidden;
  const int64_t op = config.padded_out_h;
  const int64_t num_b_tiles = config.NumBatchTiles();
  const bool is_projected = config.IsProjected();
  const bool save_for_bwd =
      (config.cache_mode == LstmCacheMode::kSaveForBackward);
  const kiln::DType w_dtype = config.use_bf16_weights ? kiln::bf16 : kiln::f32;
  const kiln::IndexMap b_map_2d = MakeBatch2DIndexMap(num_b_tiles);

  switch (config.staging_mode) {
    case LstmMosaicStagingMode::kFullVmemDirect: {
      const std::optional<kiln::InSpec> whr_spec =
          is_projected ? std::make_optional(kiln::InSpec::Vmem(w_dtype(hp, op)))
                       : std::nullopt;
      const std::optional<kiln::OutSpec> cs_spec =
          save_for_bwd ? std::make_optional(
                             kiln::OutSpec::Vmem(kiln::f32(seq_len, bt, hp)))
                       : std::nullopt;
      const std::optional<kiln::OutSpec> gs_spec =
          save_for_bwd ? std::make_optional(kiln::OutSpec::Vmem(
                             kiln::f32(seq_len, bt, 4 * hp)))
                       : std::nullopt;
      return kiln::CreateKernel(
          kiln::GridSpec{.name = save_for_bwd ? "lstm_fwd_direct_cached"
                                              : "lstm_fwd_direct"},
          kiln::InSpec::Vmem(kiln::f32(seq_len, bt, 4 * hp)),
          kiln::InSpec::Vmem(w_dtype(op, 4 * hp)),
          kiln::InSpec::Vmem(kiln::f32(bt, op)),
          kiln::InSpec::Vmem(kiln::f32(bt, hp)), whr_spec,
          kiln::OutSpec::Vmem(kiln::f32(seq_len, bt, op)),
          kiln::OutSpec::Vmem(kiln::f32(bt, op)),
          kiln::OutSpec::Vmem(kiln::f32(bt, hp)), cs_spec, gs_spec,
          [&config, seq_len, bt, hp, op](
              const kiln::VmemRef xg_ref, const kiln::VmemRef w_hh_ref,
              const kiln::VmemRef h0_ref, const kiln::VmemRef c0_ref,
              const std::optional<kiln::VmemRef> w_hr_ref,
              const kiln::VmemRef hs_ref, const kiln::VmemRef hn_ref,
              const kiln::VmemRef cn_ref,
              const std::optional<kiln::VmemRef> cs_ref,
              const std::optional<kiln::VmemRef> gs_ref) {
            kiln::Tile h = kiln::Load(h0_ref);
            kiln::Tile c = kiln::Load(c0_ref);
            const std::optional<kiln::Tile> w_hr =
                w_hr_ref.has_value() ? std::make_optional(kiln::Load(*w_hr_ref))
                                     : std::nullopt;
            const std::optional<kiln::Tile> h_mask =
                MakeLaneMask(bt, config.hidden, hp);
            const std::optional<kiln::Tile> out_mask =
                MakeLaneMask(bt, config.out_h, op);
            RunForwardChunk(config, kiln::I32(static_cast<int32_t>(seq_len)),
                            xg_ref, kiln::Load(w_hh_ref), w_hr, h_mask,
                            out_mask, h, c, hs_ref, cs_ref, gs_ref);
            kiln::Store(hn_ref, h);
            kiln::Store(cn_ref, c);
          });
    }
    case LstmMosaicStagingMode::kPipelinedStreaming: {
      const int64_t block_t = config.block_t;
      const int64_t num_chunks = llvm::divideCeil(seq_len, block_t);
      const std::optional<kiln::InSpec> whr_spec =
          is_projected ? std::make_optional(kiln::InSpec::Vmem(w_dtype(hp, op)))
                       : std::nullopt;
      const std::optional<
          kiln::BasicBlockSpec<kiln::BlockRole::kOut, kiln::MemorySpace::kHbm>>
          cs_spec = save_for_bwd ? std::make_optional(kiln::OutSpec::Hbm(
                                       kiln::f32(seq_len, bp_grid, hp)))
                                 : std::nullopt;
      const std::optional<
          kiln::BasicBlockSpec<kiln::BlockRole::kOut, kiln::MemorySpace::kHbm>>
          gs_spec = save_for_bwd ? std::make_optional(kiln::OutSpec::Hbm(
                                       kiln::f32(seq_len, bp_grid, 4 * hp)))
                                 : std::nullopt;
      return kiln::CreateKernel(
          MakeBatchGridSpec(
              save_for_bwd ? "lstm_fwd_pipe_cached" : "lstm_fwd_pipe",
              num_b_tiles),
          kiln::InSpec::Hbm(kiln::f32(seq_len, bp_grid, 4 * hp)),
          kiln::InSpec::Vmem(w_dtype(op, 4 * hp)),
          kiln::InSpec::Vmem(kiln::f32(bt, op), b_map_2d),
          kiln::InSpec::Vmem(kiln::f32(bt, hp), b_map_2d), whr_spec,
          kiln::OutSpec::Hbm(kiln::f32(seq_len, bp_grid, op)),
          kiln::OutSpec::Vmem(kiln::f32(bt, op), b_map_2d),
          kiln::OutSpec::Vmem(kiln::f32(bt, hp), b_map_2d), cs_spec, gs_spec,
          kiln::ScratchSpec::Vmem(kiln::f32(bt, op)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, hp)),
          [&config, seq_len, bt, hp, op, num_b_tiles, block_t, num_chunks,
           save_for_bwd](
              const kiln::HbmRef xg_hbm, const kiln::VmemRef w_hh_ref,
              const kiln::VmemRef h0_ref, const kiln::VmemRef c0_ref,
              const std::optional<kiln::VmemRef> w_hr_ref,
              const kiln::HbmRef hs_hbm, const kiln::VmemRef hn_ref,
              const kiln::VmemRef cn_ref,
              const std::optional<kiln::HbmRef> cs_hbm,
              const std::optional<kiln::HbmRef> gs_hbm,
              const kiln::VmemRef h_scratch, const kiln::VmemRef c_scratch) {
            const kiln::Tile w_hh = kiln::Load(w_hh_ref);
            const std::optional<kiln::Tile> w_hr =
                w_hr_ref.has_value() ? std::make_optional(kiln::Load(*w_hr_ref))
                                     : std::nullopt;
            const std::optional<kiln::Tile> h_mask =
                MakeLaneMask(bt, config.hidden, hp);
            const std::optional<kiln::Tile> out_mask =
                MakeLaneMask(bt, config.out_h, op);
            kiln::Store(h_scratch, kiln::Load(h0_ref));
            kiln::Store(c_scratch, kiln::Load(c0_ref));
            const kiln::Scalar b_off = BatchOffset(num_b_tiles, bt);

            const auto make_op = [seq_len, bt, block_t, b_off](
                                     const kiln::HbmRef& hbm,
                                     const int64_t cols) {
              return kiln::PipelineOperand{
                  .hbm = hbm,
                  .block_shape = kiln::BlockShape{block_t, bt, cols},
                  .region = [seq_len, bt, block_t, cols,
                             b_off](const kiln::Scalar chunk) {
                    const kiln::Scalar offset =
                        chunk * static_cast<int32_t>(block_t);
                    const kiln::Scalar len =
                        Min(kiln::I32(static_cast<int32_t>(block_t)),
                            kiln::I32(static_cast<int32_t>(seq_len)) - offset);
                    return kiln::BlockRegion{.offsets = {offset, b_off, 0},
                                             .sizes = {len, bt, cols}};
                  }};
            };
            const std::array<kiln::PipelineOperand, 1> pipe_in = {
                make_op(xg_hbm, 4 * hp)};
            llvm::SmallVector<kiln::PipelineOperand, 3> pipe_out;
            pipe_out.push_back(make_op(hs_hbm, op));
            if (cs_hbm.has_value() && gs_hbm.has_value()) {
              pipe_out.push_back(make_op(*cs_hbm, hp));
              pipe_out.push_back(make_op(*gs_hbm, 4 * hp));
            }

            kiln::EmitPipeline(
                0, static_cast<int32_t>(num_chunks), pipe_in, pipe_out,
                [&config, seq_len, block_t, save_for_bwd, &w_hh, &w_hr, &h_mask,
                 &out_mask, h_scratch, c_scratch](const kiln::PipelineStep& s) {
                  kiln::Tile h = kiln::Load(h_scratch);
                  kiln::Tile c = kiln::Load(c_scratch);
                  const kiln::Scalar offset =
                      s.step * static_cast<int32_t>(block_t);
                  const kiln::Scalar len =
                      Min(kiln::I32(static_cast<int32_t>(block_t)),
                          kiln::I32(static_cast<int32_t>(seq_len)) - offset);
                  const std::optional<kiln::VmemRef> cs_ref =
                      save_for_bwd ? std::make_optional(s.outputs[1].ref)
                                   : std::nullopt;
                  const std::optional<kiln::VmemRef> gs_ref =
                      save_for_bwd ? std::make_optional(s.outputs[2].ref)
                                   : std::nullopt;
                  RunForwardChunk(config, len, s.inputs[0].ref, w_hh, w_hr,
                                  h_mask, out_mask, h, c, s.outputs[0].ref,
                                  cs_ref, gs_ref);
                  kiln::Store(h_scratch, h);
                  kiln::Store(c_scratch, c);
                });

            kiln::Store(hn_ref, kiln::Load(h_scratch));
            kiln::Store(cn_ref, kiln::Load(c_scratch));
          });
    }
    case LstmMosaicStagingMode::kWeightStreamedHTiled: {
      const int64_t ht = config.h_tile;
      const int64_t kt = config.k_tile;
      const int64_t num_n = hp / ht;
      const int64_t num_k = op / kt;
      const std::optional<
          kiln::BasicBlockSpec<kiln::BlockRole::kIn, kiln::MemorySpace::kHbm>>
          whr_spec = is_projected ? std::make_optional(kiln::InSpec::Hbm(
                                        w_dtype(num_n, ht, op)))
                                  : std::nullopt;
      const std::optional<
          kiln::BasicBlockSpec<kiln::BlockRole::kOut, kiln::MemorySpace::kHbm>>
          cs_spec = save_for_bwd ? std::make_optional(kiln::OutSpec::Hbm(
                                       kiln::f32(seq_len, bp_grid, hp)))
                                 : std::nullopt;
      const std::optional<
          kiln::BasicBlockSpec<kiln::BlockRole::kOut, kiln::MemorySpace::kHbm>>
          gs_spec = save_for_bwd ? std::make_optional(kiln::OutSpec::Hbm(
                                       kiln::f32(seq_len, bp_grid, 4 * hp)))
                                 : std::nullopt;
      const std::optional<kiln::ScratchSpec> whr_scratch_spec =
          is_projected
              ? std::make_optional(kiln::ScratchSpec::Vmem(w_dtype(ht, op)))
              : std::nullopt;
      return kiln::CreateKernel(
          MakeBatchGridSpec(
              save_for_bwd ? "lstm_fwd_htiled_cached" : "lstm_fwd_htiled",
              num_b_tiles),
          kiln::InSpec::Hbm(kiln::f32(seq_len, bp_grid, 4 * hp)),
          kiln::InSpec::Hbm(w_dtype(num_n, num_k, kt, 4 * ht)),
          kiln::InSpec::Vmem(kiln::f32(bt, op), b_map_2d),
          kiln::InSpec::Vmem(kiln::f32(bt, hp), b_map_2d), whr_spec,
          kiln::OutSpec::Hbm(kiln::f32(seq_len, bp_grid, op)),
          kiln::OutSpec::Vmem(kiln::f32(bt, op), b_map_2d),
          kiln::OutSpec::Vmem(kiln::f32(bt, hp), b_map_2d), cs_spec, gs_spec,
          kiln::ScratchSpec::Vmem(kiln::f32(bt, op)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, op)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, hp)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, 4 * ht)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, 4 * ht)), whr_scratch_spec,
          [&config, seq_len, bt, hp, op, ht, kt, num_n, num_k, num_b_tiles,
           is_projected,
           save_for_bwd](const kiln::HbmRef xg_hbm, const kiln::HbmRef w_hh_hbm,
                         const kiln::VmemRef h0_ref, const kiln::VmemRef c0_ref,
                         const std::optional<kiln::HbmRef> w_hr_hbm,
                         const kiln::HbmRef hs_hbm, const kiln::VmemRef hn_ref,
                         const kiln::VmemRef cn_ref,
                         const std::optional<kiln::HbmRef> cs_hbm,
                         const std::optional<kiln::HbmRef> gs_hbm,
                         const kiln::VmemRef h_curr, const kiln::VmemRef h_next,
                         const kiln::VmemRef c_buf, const kiln::VmemRef acc_buf,
                         const kiln::VmemRef xg_buf,
                         const std::optional<kiln::VmemRef> whr_buf) {
            const kiln::DotOptions dot_opts{
                .precision = GetLstmContractPrecision(config.precision)};
            const std::optional<kiln::Tile> out_mask =
                MakeLaneMask(bt, config.out_h, op);
            kiln::Store(h_curr, kiln::Load(h0_ref));
            kiln::Store(c_buf, kiln::Load(c0_ref));
            const kiln::Scalar b_off = BatchOffset(num_b_tiles, bt);
            const int32_t total_steps =
                static_cast<int32_t>(seq_len * num_n * num_k);
            const int32_t num_n_i32 = static_cast<int32_t>(num_n);
            const int32_t num_k_i32 = static_cast<int32_t>(num_k);

            const std::array<kiln::PipelineOperand, 1> pipe_in = {
                kiln::PipelineOperand{
                    .hbm = w_hh_hbm,
                    .block_shape = kiln::BlockShape{kiln::squeezed,
                                                    kiln::squeezed, kt, 4 * ht},
                    .region = [num_n_i32, num_k_i32, kt,
                               ht](const kiln::Scalar step) {
                      const kiln::Scalar tn = step / num_k_i32;
                      const kiln::Scalar k_h = step % num_k_i32;
                      const kiln::Scalar n_h = tn % num_n_i32;
                      return kiln::BlockRegion{.offsets = {n_h, k_h, 0, 0},
                                               .sizes = {1, 1, kt, 4 * ht}};
                    }}};

            auto make_block_out = [bt, num_n_i32, num_k_i32, b_off](
                                      const kiln::HbmRef& hbm,
                                      const int64_t cols) {
              return kiln::PipelineOperand{
                  .hbm = hbm,
                  .block_shape = kiln::BlockShape{kiln::squeezed, bt, cols},
                  .block_index = [num_k_i32](const kiln::Scalar step) {
                    return step / num_k_i32;
                  },
                  .region = [bt, num_n_i32, b_off,
                             cols](const kiln::Scalar blk) {
                    const kiln::Scalar t = blk / num_n_i32;
                    const kiln::Scalar n_h = blk % num_n_i32;
                    const kiln::Scalar c_off = kiln::MultipleOf(
                        n_h * static_cast<int32_t>(cols), kHiddenTile);
                    return kiln::BlockRegion{.offsets = {t, b_off, c_off},
                                             .sizes = {1, bt, cols}};
                  }};
            };
            llvm::SmallVector<kiln::PipelineOperand, 3> pipe_out;
            if (!is_projected) {
              pipe_out.push_back(make_block_out(hs_hbm, ht));
            }
            if (cs_hbm.has_value() && gs_hbm.has_value()) {
              pipe_out.push_back(make_block_out(*cs_hbm, ht));
              pipe_out.push_back(make_block_out(*gs_hbm, 4 * ht));
            }

            kiln::EmitPipeline(
                0, total_steps, pipe_in, pipe_out,
                [&config, bt, hp, ht, kt, num_n_i32, num_k_i32, b_off,
                 is_projected, save_for_bwd, &dot_opts, &out_mask, xg_hbm,
                 w_hr_hbm, hs_hbm, h_curr, h_next, c_buf, acc_buf, xg_buf,
                 whr_buf](const kiln::PipelineStep& s) {
                  const kiln::Scalar tn = s.step / num_k_i32;
                  const kiln::Scalar k_h = s.step % num_k_i32;
                  const kiln::Scalar t = tn / num_n_i32;
                  const kiln::Scalar n_h = tn % num_n_i32;

                  const kiln::Scalar k_off = kiln::MultipleOf(
                      k_h * static_cast<int32_t>(kt), kHiddenTile);
                  const kiln::Tile h_k =
                      kiln::Load(h_curr(kiln::all, kiln::Slice(k_off, kt)));
                  const kiln::Tile h_lhs =
                      config.use_bf16_weights ? h_k.ToBF16() : h_k;
                  const kiln::Tile prod =
                      kiln::Dot(h_lhs, kiln::Load(s.inputs[0].ref), dot_opts);
                  const kiln::Tile acc_val = kiln::If(
                      k_h == 0,
                      [&] {  // REF_CAPTURE_OK=called synchronously
                        return prod;
                      },
                      [&] {  // REF_CAPTURE_OK=called synchronously
                        return kiln::Load(acc_buf) + prod;
                      });
                  kiln::Store(acc_buf, acc_val);

                  kiln::If(
                      k_h == (num_k_i32 - 1),
                      [&] {  // REF_CAPTURE_OK=called synchronously
                        const kiln::Scalar g_off = kiln::MultipleOf(
                            n_h * static_cast<int32_t>(4 * ht), kHiddenTile);
                        const kiln::Scalar h_off = kiln::MultipleOf(
                            n_h * static_cast<int32_t>(ht), kHiddenTile);
                        kiln::SyncCopy(xg_hbm(t, kiln::Slice(b_off, bt),
                                              kiln::Slice(g_off, 4 * ht)),
                                       xg_buf);
                        const kiln::Tile gates =
                            kiln::Load(xg_buf) + kiln::Load(acc_buf);
                        const kiln::Tile i =
                            FastSigmoid(gates.Slice({0, 0}, {bt, ht}));
                        const kiln::Tile f =
                            FastSigmoid(gates.Slice({0, ht}, {bt, ht}));
                        const kiln::Tile g =
                            Tanh(gates.Slice({0, 2 * ht}, {bt, ht}));
                        const kiln::Tile o =
                            FastSigmoid(gates.Slice({0, 3 * ht}, {bt, ht}));

                        const kiln::VmemRef c_n =
                            c_buf(kiln::all, kiln::Slice(h_off, ht));
                        const kiln::Tile c_new = f * kiln::Load(c_n) + i * g;
                        kiln::Store(c_n, c_new);

                        kiln::Tile h_raw = o * Tanh(c_new);
                        if (const std::optional<kiln::Tile> h_mask =
                                MakeBlockLaneMask(bt, ht, n_h, config.hidden,
                                                  hp);
                            h_mask.has_value()) {
                          h_raw = Select(*h_mask, h_raw, 0.0f);
                        }

                        size_t out_idx = 0;
                        if (!is_projected) {
                          kiln::Store(h_next(kiln::all, kiln::Slice(h_off, ht)),
                                      h_raw);
                          kiln::Store(s.outputs[out_idx++].ref, h_raw);
                        } else {
                          kiln::SyncCopy((*w_hr_hbm)(n_h), *whr_buf);
                          const kiln::Tile hr_lhs =
                              config.use_bf16_weights ? h_raw.ToBF16() : h_raw;
                          const kiln::Tile contrib =
                              kiln::Dot(hr_lhs, kiln::Load(*whr_buf), dot_opts);
                          const kiln::Tile h_proj_acc = kiln::If(
                              n_h == 0,
                              [&] {  // REF_CAPTURE_OK=called synchronously
                                return contrib;
                              },
                              [&] {  // REF_CAPTURE_OK=called synchronously
                                return kiln::Load(h_next) + contrib;
                              });
                          kiln::Store(h_next, h_proj_acc);
                        }
                        if (save_for_bwd) {
                          kiln::Store(s.outputs[out_idx++].ref, c_new);
                          const kiln::VmemRef gs_out = s.outputs[out_idx++].ref;
                          kiln::Store(gs_out(kiln::all, kiln::Slice(0, ht)), i);
                          kiln::Store(gs_out(kiln::all, kiln::Slice(ht, ht)),
                                      f);
                          kiln::Store(
                              gs_out(kiln::all, kiln::Slice(2 * ht, ht)), g);
                          kiln::Store(
                              gs_out(kiln::all, kiln::Slice(3 * ht, ht)), o);
                        }

                        kiln::If(n_h == (num_n_i32 - 1),
                                 [&] {  // REF_CAPTURE_OK=called synchronously
                                   kiln::Tile h_done = kiln::Load(h_next);
                                   if (is_projected && out_mask.has_value()) {
                                     h_done = Select(*out_mask, h_done, 0.0f);
                                   }
                                   kiln::Store(h_curr, h_done);
                                   if (is_projected) {
                                     kiln::SyncCopy(
                                         h_curr,
                                         hs_hbm(t, kiln::Slice(b_off, bt),
                                                kiln::all));
                                   }
                                 });
                      });
                });

            kiln::Store(hn_ref, kiln::Load(h_curr));
            kiln::Store(cn_ref, kiln::Load(c_buf));
          });
    }
  }
}

absl::StatusOr<kiln::Kernel> CreateLstmBackwardKernel(
    const LstmMosaicConfig& config) {
  const int64_t seq_len = config.seq_len;
  const int64_t bp_grid = config.grid_padded_batch;
  const int64_t bt = config.batch_tile;
  const int64_t hp = config.padded_hidden;
  const int64_t op = config.padded_out_h;
  const int64_t num_b_tiles = config.NumBatchTiles();
  const bool is_projected = config.IsProjected();
  const kiln::DType w_dtype = config.use_bf16_weights ? kiln::bf16 : kiln::f32;
  const kiln::IndexMap b_map_2d = MakeBatch2DIndexMap(num_b_tiles);

  switch (config.staging_mode) {
    case LstmMosaicStagingMode::kFullVmemDirect: {
      const std::optional<kiln::InSpec> whr_spec =
          is_projected ? std::make_optional(kiln::InSpec::Vmem(w_dtype(op, hp)))
                       : std::nullopt;
      const std::optional<kiln::OutSpec> dh_tot_spec =
          is_projected ? std::make_optional(
                             kiln::OutSpec::Vmem(kiln::f32(seq_len, bt, op)))
                       : std::nullopt;
      return kiln::CreateKernel(
          kiln::GridSpec{.name = "lstm_bwd_direct"},
          kiln::InSpec::Vmem(kiln::f32(seq_len, bt, op)),
          kiln::InSpec::Vmem(kiln::f32(seq_len, bt, hp)),
          kiln::InSpec::Vmem(kiln::f32(seq_len, bt, 4 * hp)),
          kiln::InSpec::Vmem(w_dtype(4 * hp, op)),
          kiln::InSpec::Vmem(kiln::f32(bt, op)),
          kiln::InSpec::Vmem(kiln::f32(bt, hp)),
          kiln::InSpec::Vmem(kiln::f32(bt, hp)), whr_spec,
          kiln::OutSpec::Vmem(kiln::f32(seq_len, bt, 4 * hp)),
          kiln::OutSpec::Vmem(kiln::f32(bt, op)),
          kiln::OutSpec::Vmem(kiln::f32(bt, hp)), dh_tot_spec,
          [&config, seq_len, bt, hp, op](
              const kiln::VmemRef dh_ref, const kiln::VmemRef cs_ref,
              const kiln::VmemRef gs_ref, const kiln::VmemRef w_hh_ref,
              const kiln::VmemRef dh_n_ref, const kiln::VmemRef dc_n_ref,
              const kiln::VmemRef c0_ref,
              const std::optional<kiln::VmemRef> w_hr_ref,
              const kiln::VmemRef dg_ref, const kiln::VmemRef dh0_ref,
              const kiln::VmemRef dc0_ref,
              const std::optional<kiln::VmemRef> dh_tot_ref) {
            kiln::Tile dh_rec = kiln::Load(dh_n_ref);
            kiln::Tile dc_next = kiln::Load(dc_n_ref);
            kiln::Tile c_curr = kiln::Load(cs_ref(seq_len - 1));
            const std::optional<kiln::Tile> w_hr_bwd =
                w_hr_ref.has_value() ? std::make_optional(kiln::Load(*w_hr_ref))
                                     : std::nullopt;
            const std::optional<kiln::Tile> h_mask =
                MakeLaneMask(bt, config.hidden, hp);
            const std::optional<kiln::Tile> out_mask =
                MakeLaneMask(bt, config.out_h, op);
            RunBackwardChunk(config, kiln::I32(static_cast<int32_t>(seq_len)),
                             kiln::I32(0), kiln::I32(0), dh_ref, cs_ref, gs_ref,
                             c0_ref, kiln::Load(w_hh_ref), w_hr_bwd, h_mask,
                             out_mask, dg_ref, dh_tot_ref, dh_rec, dc_next,
                             c_curr);
            kiln::Store(dh0_ref, dh_rec);
            kiln::Store(dc0_ref, dc_next);
          });
    }
    case LstmMosaicStagingMode::kPipelinedStreaming: {
      const int64_t block_t = config.block_t;
      const int64_t num_chunks = llvm::divideCeil(seq_len, block_t);
      const std::optional<kiln::InSpec> whr_spec =
          is_projected ? std::make_optional(kiln::InSpec::Vmem(w_dtype(op, hp)))
                       : std::nullopt;
      const std::optional<
          kiln::BasicBlockSpec<kiln::BlockRole::kOut, kiln::MemorySpace::kHbm>>
          dh_tot_spec = is_projected ? std::make_optional(kiln::OutSpec::Hbm(
                                           kiln::f32(seq_len, bp_grid, op)))
                                     : std::nullopt;
      return kiln::CreateKernel(
          MakeBatchGridSpec("lstm_bwd_pipe", num_b_tiles),
          kiln::InSpec::Hbm(kiln::f32(seq_len, bp_grid, op)),
          kiln::InSpec::Hbm(kiln::f32(seq_len, bp_grid, hp)),
          kiln::InSpec::Hbm(kiln::f32(seq_len, bp_grid, 4 * hp)),
          kiln::InSpec::Vmem(w_dtype(4 * hp, op)),
          kiln::InSpec::Vmem(kiln::f32(bt, op), b_map_2d),
          kiln::InSpec::Vmem(kiln::f32(bt, hp), b_map_2d),
          kiln::InSpec::Vmem(kiln::f32(bt, hp), b_map_2d), whr_spec,
          kiln::OutSpec::Hbm(kiln::f32(seq_len, bp_grid, 4 * hp)),
          kiln::OutSpec::Vmem(kiln::f32(bt, op), b_map_2d),
          kiln::OutSpec::Vmem(kiln::f32(bt, hp), b_map_2d), dh_tot_spec,
          kiln::ScratchSpec::Vmem(kiln::f32(bt, op)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, hp)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, hp)),
          [&config, seq_len, bt, hp, op, num_b_tiles, block_t, num_chunks,
           is_projected](
              const kiln::HbmRef dh_hbm, const kiln::HbmRef cs_hbm,
              const kiln::HbmRef gs_hbm, const kiln::VmemRef w_hh_ref,
              const kiln::VmemRef dh_n_ref, const kiln::VmemRef dc_n_ref,
              const kiln::VmemRef c0_ref,
              const std::optional<kiln::VmemRef> w_hr_ref,
              const kiln::HbmRef dg_hbm, const kiln::VmemRef dh0_ref,
              const kiln::VmemRef dc0_ref,
              const std::optional<kiln::HbmRef> dh_tot_hbm,
              const kiln::VmemRef dh_scratch, const kiln::VmemRef dc_scratch,
              const kiln::VmemRef cc_scratch) {
            const kiln::Tile w_hh_bwd = kiln::Load(w_hh_ref);
            const std::optional<kiln::Tile> w_hr_bwd =
                w_hr_ref.has_value() ? std::make_optional(kiln::Load(*w_hr_ref))
                                     : std::nullopt;
            const std::optional<kiln::Tile> h_mask =
                MakeLaneMask(bt, config.hidden, hp);
            const std::optional<kiln::Tile> out_mask =
                MakeLaneMask(bt, config.out_h, op);
            const kiln::Scalar b_off = BatchOffset(num_b_tiles, bt);
            kiln::Store(dh_scratch, kiln::Load(dh_n_ref));
            kiln::Store(dc_scratch, kiln::Load(dc_n_ref));
            kiln::SyncCopy(
                cs_hbm(seq_len - 1, kiln::Slice(b_off, bt), kiln::all),
                cc_scratch);

            struct ChunkBounds {
              kiln::Scalar t_start;
              kiln::Scalar t_end;
            };
            const auto rev_bounds = [seq_len,
                                     block_t](const kiln::Scalar& chunk) {
              const kiln::Scalar t_end =
                  kiln::I32(static_cast<int32_t>(seq_len)) -
                  chunk * static_cast<int32_t>(block_t);
              const kiln::Scalar t_start =
                  Max(kiln::I32(0), t_end - static_cast<int32_t>(block_t));
              return ChunkBounds{.t_start = t_start, .t_end = t_end};
            };
            const auto make_rev_op = [bt, block_t, b_off, rev_bounds](
                                         const kiln::HbmRef& hbm,
                                         const int64_t cols) {
              return kiln::PipelineOperand{
                  .hbm = hbm,
                  .block_shape = kiln::BlockShape{block_t, bt, cols},
                  .region = [bt, cols, b_off,
                             rev_bounds](const kiln::Scalar chunk) {
                    const ChunkBounds b = rev_bounds(chunk);
                    return kiln::BlockRegion{
                        .offsets = {b.t_start, b_off, 0},
                        .sizes = {b.t_end - b.t_start, bt, cols}};
                  }};
            };
            const std::array<kiln::PipelineOperand, 3> pipe_in = {
                make_rev_op(dh_hbm, op),
                kiln::PipelineOperand{
                    .hbm = cs_hbm,
                    .block_shape = kiln::BlockShape{block_t, bt, hp},
                    .region = [bt, hp, b_off,
                               rev_bounds](const kiln::Scalar chunk) {
                      const ChunkBounds b = rev_bounds(chunk);
                      const kiln::Scalar cs_offset =
                          Max(kiln::I32(0), b.t_start - 1);
                      const kiln::Scalar cs_end =
                          Max(kiln::I32(1), b.t_end - 1);
                      return kiln::BlockRegion{
                          .offsets = {cs_offset, b_off, 0},
                          .sizes = {cs_end - cs_offset, bt, hp}};
                    }},
                make_rev_op(gs_hbm, 4 * hp)};
            llvm::SmallVector<kiln::PipelineOperand, 2> pipe_out;
            pipe_out.push_back(make_rev_op(dg_hbm, 4 * hp));
            if (dh_tot_hbm.has_value()) {
              pipe_out.push_back(make_rev_op(*dh_tot_hbm, op));
            }

            kiln::EmitPipeline(
                0, static_cast<int32_t>(num_chunks), pipe_in, pipe_out,
                [&config, &w_hh_bwd, &w_hr_bwd, &h_mask, &out_mask, &rev_bounds,
                 is_projected, c0_ref, dh_scratch, dc_scratch,
                 cc_scratch](const kiln::PipelineStep& s) {
                  kiln::Tile dh_rec = kiln::Load(dh_scratch);
                  kiln::Tile dc_next = kiln::Load(dc_scratch);
                  kiln::Tile c_curr = kiln::Load(cc_scratch);
                  const ChunkBounds b = rev_bounds(s.step);
                  const std::optional<kiln::VmemRef> dh_tot_ref =
                      is_projected ? std::make_optional(s.outputs[1].ref)
                                   : std::nullopt;
                  RunBackwardChunk(config, b.t_end - b.t_start, b.t_start,
                                   Max(kiln::I32(0), b.t_start - 1),
                                   s.inputs[0].ref, s.inputs[1].ref,
                                   s.inputs[2].ref, c0_ref, w_hh_bwd, w_hr_bwd,
                                   h_mask, out_mask, s.outputs[0].ref,
                                   dh_tot_ref, dh_rec, dc_next, c_curr);
                  kiln::Store(dh_scratch, dh_rec);
                  kiln::Store(dc_scratch, dc_next);
                  kiln::Store(cc_scratch, c_curr);
                });

            kiln::Store(dh0_ref, kiln::Load(dh_scratch));
            kiln::Store(dc0_ref, kiln::Load(dc_scratch));
          });
    }
    case LstmMosaicStagingMode::kWeightStreamedHTiled: {
      const int64_t ht = config.h_tile;
      const int64_t kt = config.k_tile;
      const int64_t num_n = hp / ht;
      const int64_t num_k = op / kt;
      const std::optional<
          kiln::BasicBlockSpec<kiln::BlockRole::kIn, kiln::MemorySpace::kHbm>>
          whr_spec = is_projected ? std::make_optional(kiln::InSpec::Hbm(
                                        w_dtype(num_n, op, ht)))
                                  : std::nullopt;
      const std::optional<
          kiln::BasicBlockSpec<kiln::BlockRole::kOut, kiln::MemorySpace::kHbm>>
          dh_tot_spec = is_projected ? std::make_optional(kiln::OutSpec::Hbm(
                                           kiln::f32(seq_len, bp_grid, op)))
                                     : std::nullopt;
      const std::optional<kiln::ScratchSpec> whr_scratch_spec =
          is_projected
              ? std::make_optional(kiln::ScratchSpec::Vmem(w_dtype(op, ht)))
              : std::nullopt;
      return kiln::CreateKernel(
          MakeBatchGridSpec("lstm_bwd_htiled", num_b_tiles),
          kiln::InSpec::Hbm(kiln::f32(seq_len, bp_grid, op)),
          kiln::InSpec::Hbm(kiln::f32(seq_len, bp_grid, hp)),
          kiln::InSpec::Hbm(kiln::f32(seq_len, bp_grid, 4 * hp)),
          kiln::InSpec::Hbm(w_dtype(num_k, num_n, 4 * ht, kt)),
          kiln::InSpec::Vmem(kiln::f32(bt, op), b_map_2d),
          kiln::InSpec::Vmem(kiln::f32(bt, hp), b_map_2d),
          kiln::InSpec::Vmem(kiln::f32(bt, hp), b_map_2d), whr_spec,
          kiln::OutSpec::Hbm(kiln::f32(seq_len, bp_grid, 4 * hp)),
          kiln::OutSpec::Vmem(kiln::f32(bt, op), b_map_2d),
          kiln::OutSpec::Vmem(kiln::f32(bt, hp), b_map_2d), dh_tot_spec,
          kiln::ScratchSpec::Vmem(kiln::f32(bt, op)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, op)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, hp)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, hp)),
          kiln::ScratchSpec::Vmem(kiln::f32(bt, kt)), whr_scratch_spec,
          [&config, seq_len, bt, hp, op, ht, kt, num_n, num_k, num_b_tiles,
           is_projected](
              const kiln::HbmRef dh_hbm, const kiln::HbmRef cs_hbm,
              const kiln::HbmRef gs_hbm, const kiln::HbmRef w_hh_hbm,
              const kiln::VmemRef dh_n_ref, const kiln::VmemRef dc_n_ref,
              const kiln::VmemRef c0_ref,
              const std::optional<kiln::HbmRef> w_hr_hbm,
              const kiln::HbmRef dg_hbm, const kiln::VmemRef dh0_ref,
              const kiln::VmemRef dc0_ref,
              const std::optional<kiln::HbmRef> dh_tot_hbm,
              const kiln::VmemRef dh_rec_buf, const kiln::VmemRef dh_tot_buf,
              const kiln::VmemRef dc_next_buf, const kiln::VmemRef c_curr_buf,
              const kiln::VmemRef dh_acc_buf,
              const std::optional<kiln::VmemRef> whr_buf) {
            const kiln::DotOptions dot_opts{
                .precision = GetLstmContractPrecision(config.precision)};
            const std::optional<kiln::Tile> out_mask =
                MakeLaneMask(bt, config.out_h, op);
            const kiln::Scalar b_off = BatchOffset(num_b_tiles, bt);
            kiln::Store(dh_rec_buf, kiln::Load(dh_n_ref));
            kiln::Store(dc_next_buf, kiln::Load(dc_n_ref));
            kiln::SyncCopy(
                cs_hbm(seq_len - 1, kiln::Slice(b_off, bt), kiln::all),
                c_curr_buf);

            const int32_t num_n_i32 = static_cast<int32_t>(num_n);
            const int32_t num_k_i32 = static_cast<int32_t>(num_k);
            const int32_t seq_len_i32 = static_cast<int32_t>(seq_len);

            kiln::For(
                0, seq_len_i32, 1,
                [&](const kiln::Scalar u) {  // REF_CAPTURE_OK=called
                                             // synchronously
                  const kiln::Scalar t = kiln::I32(seq_len_i32 - 1) - u;
                  const kiln::Scalar prev_t = Max(kiln::I32(0), t - 1);

                  // Load `dh[t]` and form `dh_total = dh[t] + dh_rec`.
                  kiln::SyncCopy(dh_hbm(t, kiln::Slice(b_off, bt), kiln::all),
                                 dh_tot_buf);
                  kiln::Tile dh_total =
                      kiln::Load(dh_tot_buf) + kiln::Load(dh_rec_buf);
                  if (out_mask.has_value()) {
                    dh_total = Select(*out_mask, dh_total, 0.0f);
                  }
                  kiln::Store(dh_tot_buf, dh_total);
                  if (dh_tot_hbm.has_value()) {
                    kiln::SyncCopy(
                        dh_tot_buf,
                        (*dh_tot_hbm)(t, kiln::Slice(b_off, bt), kiln::all));
                  }

                  // Pass 1: Elementwise gate gradients per hidden block `n_h`.
                  const std::array<kiln::PipelineOperand, 2> elem_in = {
                      kiln::PipelineOperand{
                          .hbm = gs_hbm,
                          .block_shape =
                              kiln::BlockShape{kiln::squeezed, bt, 4 * ht},
                          .region = [t, b_off, bt, ht](const kiln::Scalar n_h) {
                            const kiln::Scalar g_off = kiln::MultipleOf(
                                n_h * static_cast<int32_t>(4 * ht),
                                kHiddenTile);
                            return kiln::BlockRegion{
                                .offsets = {t, b_off, g_off},
                                .sizes = {1, bt, 4 * ht}};
                          }},
                      kiln::PipelineOperand{
                          .hbm = cs_hbm,
                          .block_shape =
                              kiln::BlockShape{kiln::squeezed, bt, ht},
                          .region = [prev_t, b_off, bt,
                                     ht](const kiln::Scalar n_h) {
                            const kiln::Scalar h_off = kiln::MultipleOf(
                                n_h * static_cast<int32_t>(ht), kHiddenTile);
                            return kiln::BlockRegion{
                                .offsets = {prev_t, b_off, h_off},
                                .sizes = {1, bt, ht}};
                          }}};
                  const std::array<kiln::PipelineOperand, 1> elem_out = {
                      kiln::PipelineOperand{
                          .hbm = dg_hbm,
                          .block_shape =
                              kiln::BlockShape{kiln::squeezed, bt, 4 * ht},
                          .region = [t, b_off, bt, ht](const kiln::Scalar n_h) {
                            const kiln::Scalar g_off = kiln::MultipleOf(
                                n_h * static_cast<int32_t>(4 * ht),
                                kHiddenTile);
                            return kiln::BlockRegion{
                                .offsets = {t, b_off, g_off},
                                .sizes = {1, bt, 4 * ht}};
                          }}};

                  kiln::EmitPipeline(
                      0, num_n_i32, elem_in, elem_out,
                      [&config, bt, hp, ht, t, is_projected, &dot_opts, c0_ref,
                       w_hr_hbm, dh_tot_buf, dc_next_buf, c_curr_buf,
                       whr_buf](const kiln::PipelineStep& s) {
                        const kiln::Scalar n_h = s.step;
                        const kiln::Scalar h_off = kiln::MultipleOf(
                            n_h * static_cast<int32_t>(ht), kHiddenTile);
                        const kiln::VmemRef gs_n = s.inputs[0].ref;
                        const kiln::Tile i =
                            kiln::Load(gs_n(kiln::all, kiln::Slice(0, ht)));
                        const kiln::Tile f =
                            kiln::Load(gs_n(kiln::all, kiln::Slice(ht, ht)));
                        const kiln::Tile g = kiln::Load(
                            gs_n(kiln::all, kiln::Slice(2 * ht, ht)));
                        const kiln::Tile o = kiln::Load(
                            gs_n(kiln::all, kiln::Slice(3 * ht, ht)));
                        const kiln::Tile c_prev = kiln::If(
                            t == 0,
                            [&] {  // REF_CAPTURE_OK=called synchronously
                              return kiln::Load(
                                  c0_ref(kiln::all, kiln::Slice(h_off, ht)));
                            },
                            [&] {  // REF_CAPTURE_OK=called synchronously
                              return kiln::Load(s.inputs[1].ref);
                            });
                        const kiln::VmemRef cc_n =
                            c_curr_buf(kiln::all, kiln::Slice(h_off, ht));
                        const kiln::VmemRef dc_n =
                            dc_next_buf(kiln::all, kiln::Slice(h_off, ht));
                        const kiln::Tile c_curr = kiln::Load(cc_n);
                        const kiln::Tile dc_next = kiln::Load(dc_n);

                        kiln::Tile dh_raw =
                            [&] {  // REF_CAPTURE_OK=called synchronously
                              if (!is_projected) {
                                return kiln::Load(dh_tot_buf(
                                    kiln::all, kiln::Slice(h_off, ht)));
                              }
                              kiln::SyncCopy((*w_hr_hbm)(n_h), *whr_buf);
                              const kiln::Tile dht = kiln::Load(dh_tot_buf);
                              const kiln::Tile dht_lhs =
                                  config.use_bf16_weights ? dht.ToBF16() : dht;
                              return kiln::Dot(dht_lhs, kiln::Load(*whr_buf),
                                               dot_opts);
                            }();

                        const kiln::Tile tc = Tanh(c_curr);
                        const kiln::Tile dc =
                            dc_next + dh_raw * o * (1.0f - tc * tc);
                        kiln::Tile di = dc * g * i * (1.0f - i);
                        kiln::Tile df = dc * c_prev * f * (1.0f - f);
                        kiln::Tile dg = dc * i * (1.0f - g * g);
                        kiln::Tile do_gate = dh_raw * tc * o * (1.0f - o);
                        if (const std::optional<kiln::Tile> h_mask =
                                MakeBlockLaneMask(bt, ht, n_h, config.hidden,
                                                  hp);
                            h_mask.has_value()) {
                          di = Select(*h_mask, di, 0.0f);
                          df = Select(*h_mask, df, 0.0f);
                          dg = Select(*h_mask, dg, 0.0f);
                          do_gate = Select(*h_mask, do_gate, 0.0f);
                        }
                        kiln::Store(s.outputs[0].ref,
                                    kiln::Concat({di, df, dg, do_gate},
                                                 /*axis=*/1));
                        kiln::Store(dc_n, dc * f);
                        kiln::Store(cc_n, c_prev);
                      });

                  // Pass 2: Tiled `dh_rec = dg[t] @ W_hh_bwd` over `(k_blk,
                  // n_h)`.
                  const std::array<kiln::PipelineOperand, 2> mm_in = {
                      kiln::PipelineOperand{
                          .hbm = dg_hbm,
                          .block_shape =
                              kiln::BlockShape{kiln::squeezed, bt, 4 * ht},
                          .region = [t, b_off, bt, ht,
                                     num_n_i32](const kiln::Scalar step) {
                            const kiln::Scalar n_h = step % num_n_i32;
                            const kiln::Scalar g_off = kiln::MultipleOf(
                                n_h * static_cast<int32_t>(4 * ht),
                                kHiddenTile);
                            return kiln::BlockRegion{
                                .offsets = {t, b_off, g_off},
                                .sizes = {1, bt, 4 * ht}};
                          }},
                      kiln::PipelineOperand{
                          .hbm = w_hh_hbm,
                          .block_shape = kiln::BlockShape{
                              kiln::squeezed, kiln::squeezed, 4 * ht, kt},
                          .region = [ht, kt,
                                     num_n_i32](const kiln::Scalar step) {
                            const kiln::Scalar k_blk = step / num_n_i32;
                            const kiln::Scalar n_h = step % num_n_i32;
                            return kiln::BlockRegion{
                                .offsets = {k_blk, n_h, 0, 0},
                                .sizes = {1, 1, 4 * ht, kt}};
                          }}};
                  kiln::EmitPipeline(
                      0, num_k_i32 * num_n_i32, mm_in, /*outputs=*/{},
                      [&config, kt, num_n_i32, &dot_opts, dh_rec_buf,
                       dh_acc_buf](const kiln::PipelineStep& s) {
                        const kiln::Scalar k_blk = s.step / num_n_i32;
                        const kiln::Scalar n_h = s.step % num_n_i32;
                        const kiln::Tile dg_n = kiln::Load(s.inputs[0].ref);
                        const kiln::Tile dg_lhs =
                            config.use_bf16_weights ? dg_n.ToBF16() : dg_n;
                        const kiln::Tile prod = kiln::Dot(
                            dg_lhs, kiln::Load(s.inputs[1].ref), dot_opts);
                        const kiln::Tile acc_val = kiln::If(
                            n_h == 0,
                            [&] {  // REF_CAPTURE_OK=called synchronously
                              return prod;
                            },
                            [&] {  // REF_CAPTURE_OK=called synchronously
                              return kiln::Load(dh_acc_buf) + prod;
                            });
                        kiln::Store(dh_acc_buf, acc_val);
                        kiln::If(
                            n_h == (num_n_i32 - 1),
                            [&] {  // REF_CAPTURE_OK=called synchronously
                              const kiln::Scalar k_off = kiln::MultipleOf(
                                  k_blk * static_cast<int32_t>(kt),
                                  kHiddenTile);
                              kiln::Store(
                                  dh_rec_buf(kiln::all, kiln::Slice(k_off, kt)),
                                  kiln::Load(dh_acc_buf));
                            });
                      });
                });

            kiln::Store(dh0_ref, kiln::Load(dh_rec_buf));
            kiln::Store(dc0_ref, kiln::Load(dc_next_buf));
          });
    }
  }
}

absl::StatusOr<MosaicLstmLayerForwardResult> BuildMosaicLstmLayerForward(
    mlir::MlirBuilder& builder, mlir::MlirOp x_in, mlir::MlirOp h0,
    mlir::MlirOp c0, mlir::MlirOp w_ih, mlir::MlirOp w_hh,
    std::optional<mlir::MlirOp> b_ih, std::optional<mlir::MlirOp> b_hh,
    std::optional<mlir::MlirOp> w_hr, const int64_t seq_len,
    const int64_t batch, const int64_t hidden, const int64_t out_h,
    const LstmSequenceLayout input_layout,
    const mlir::stablehlo::Precision precision, const LstmCacheMode cache_mode,
    const int64_t vmem_limit_bytes) {
  const LstmMosaicConfig config = MakeLstmMosaicConfig(
      seq_len, batch, hidden, out_h, precision, cache_mode, vmem_limit_bytes);
  const int64_t bp = config.padded_batch;
  const int64_t bp_grid = config.grid_padded_batch;
  const int64_t hp = config.padded_hidden;
  const int64_t op = config.padded_out_h;
  const bool is_projected = config.IsProjected();
  const bool save_for_bwd = (cache_mode == LstmCacheMode::kSaveForBackward);
  const bool is_htiled =
      (config.staging_mode == LstmMosaicStagingMode::kWeightStreamedHTiled);

  // 1. Pad static weights `[4*H, D] -> [4*HP, D]` (and interleave `[num_n, 4,
  //    H_tile]` in Regime 2) so `x @ W_ih^T` writes the gate-aligned
  //    projection directly without activation transposes.
  mlir::MlirOp w_ih_pad = PadGates(builder, w_ih, hidden, hp);
  if (is_htiled) {
    w_ih_pad = InterleaveGateBlocks(w_ih_pad, hp, config.h_tile);
  }
  mlir::MlirOp x_gates = DotGeneralF32(x_in, w_ih_pad, /*lhs_contracting=*/{2},
                                       /*rhs_contracting=*/{1}, precision);
  if (input_layout == LstmSequenceLayout::kBatchFirst) {
    x_gates = mlir::stablehlo::Transpose(x_gates, {1, 0, 2});
  }
  if (b_ih.has_value() && b_hh.has_value()) {
    mlir::MlirOp b_ih_f32 =
        mlir::stablehlo::ConvertElementType(*b_ih, mlir::ElementType::F32);
    mlir::MlirOp b_hh_f32 =
        mlir::stablehlo::ConvertElementType(*b_hh, mlir::ElementType::F32);
    mlir::MlirOp b_pad =
        PadGates(builder, mlir::stablehlo::Add(b_ih_f32, b_hh_f32), hidden, hp);
    if (is_htiled) {
      b_pad = InterleaveGateBlocks(b_pad, hp, config.h_tile);
    }
    mlir::MlirOp b_bcast = mlir::stablehlo::BroadcastInDim(
        GetTensorTypeOrDie(x_gates), b_pad, {/*broadcast_dimensions=*/2});
    x_gates = mlir::stablehlo::Add(x_gates, b_bcast);
  }
  mlir::MlirOp x_gates_pad =
      PadZeroF32(builder, x_gates, {0, bp_grid - batch, 0});

  // 2. Prepare padded recurrent weights and initial states.
  const mlir::ElementType w_elem = config.use_bf16_weights
                                       ? mlir::ElementType::BF16
                                       : mlir::ElementType::F32;
  mlir::MlirOp w_hh_bwd_pad = PadGates(builder, w_hh, hidden, hp, op - out_h);
  mlir::MlirOp w_hh_fwd_pad = [&] {  // REF_CAPTURE_OK=called synchronously
    if (!is_htiled) {
      return mlir::stablehlo::ConvertElementType(
          mlir::stablehlo::Transpose(w_hh_bwd_pad, {1, 0}), w_elem);
    }
    const int64_t ht = config.h_tile;
    const int64_t kt = config.k_tile;
    const int64_t num_n = hp / ht;
    const int64_t num_k = op / kt;
    // `[4*HP, OP]` -> `[4, num_n, ht, num_k, kt]` -> `[num_n, num_k, kt, 4*ht]`
    mlir::MlirOp r =
        mlir::stablehlo::Reshape(w_hh_bwd_pad, {4, num_n, ht, num_k, kt});
    mlir::MlirOp tr = mlir::stablehlo::Transpose(r, {1, 3, 4, 0, 2});
    return mlir::stablehlo::ConvertElementType(
        mlir::stablehlo::Reshape(tr, {num_n, num_k, kt, 4 * ht}), w_elem);
  }();
  mlir::MlirOp h0_pad = PadZeroF32(builder, h0, {bp_grid - batch, op - out_h});
  mlir::MlirOp c0_pad = PadZeroF32(builder, c0, {bp_grid - batch, hp - hidden});

  // 3. Emit Kiln Mosaic custom call.
  TT_ASSIGN_OR_RETURN(kiln::Kernel kernel, CreateLstmForwardKernel(config));
  const mlir::Type f32_type = builder.getOpBuilder().getF32Type();
  llvm::SmallVector<mlir::Type, 5> result_types = {
      mlir::RankedTensorType::get({seq_len, bp_grid, op}, f32_type),
      mlir::RankedTensorType::get({bp_grid, op}, f32_type),
      mlir::RankedTensorType::get({bp_grid, hp}, f32_type),
  };
  if (save_for_bwd) {
    result_types.push_back(
        mlir::RankedTensorType::get({seq_len, bp_grid, hp}, f32_type));
    result_types.push_back(
        mlir::RankedTensorType::get({seq_len, bp_grid, 4 * hp}, f32_type));
  }
  llvm::SmallVector<mlir::Value, 5> operands = {
      x_gates_pad.getValue(), w_hh_fwd_pad.getValue(), h0_pad.getValue(),
      c0_pad.getValue()};
  if (is_projected && w_hr.has_value()) {
    // `w_hr` is `[out_h, hidden]` -> pad to `[op, hp]`, transpose to `[hp,
    // op]`.
    mlir::MlirOp w_hr_pad =
        PadZeroF32(builder, *w_hr, {op - out_h, hp - hidden});
    mlir::MlirOp w_hr_fwd = mlir::stablehlo::ConvertElementType(
        mlir::stablehlo::Transpose(w_hr_pad, {1, 0}), w_elem);
    if (is_htiled) {
      w_hr_fwd = mlir::stablehlo::Reshape(
          w_hr_fwd, {hp / config.h_tile, config.h_tile, op});
    }
    operands.push_back(w_hr_fwd.getValue());
  }
  TT_ASSIGN_OR_RETURN(
      mlir::stablehlo::CustomCallOp call,
      CreateKilnCustomCallOp(builder.getOpBuilder(), builder.getLoc(),
                             std::move(kernel), operands, result_types,
                             vmem_limit_bytes));

  mlir::MlirOp hs_grid(builder, call.getResult(0));
  MosaicLstmLayerForwardResult res{
      .output_seq = SlicePrefix(hs_grid, {seq_len, batch, out_h}),
      .final_h =
          SlicePrefix(mlir::MlirOp(builder, call.getResult(1)), {batch, out_h}),
      .final_c = SlicePrefix(mlir::MlirOp(builder, call.getResult(2)),
                             {batch, hidden}),
  };
  if (save_for_bwd) {
    // Trim grid batch padding back to `bp` (no-op when `bp == bp_grid`) so
    // cached activation shapes are device-independent for Meta/TPU agreement.
    res.hs_pad = SlicePrefix(hs_grid, {seq_len, bp, op});
    res.cs_pad = SlicePrefix(mlir::MlirOp(builder, call.getResult(3)),
                             {seq_len, bp, hp});
    res.gs_pad = SlicePrefix(mlir::MlirOp(builder, call.getResult(4)),
                             {seq_len, bp, 4 * hp});
  }
  return res;
}

absl::StatusOr<MosaicLstmLayerBackwardResult> BuildMosaicLstmLayerBackward(
    mlir::MlirBuilder& builder, mlir::MlirOp x_in, mlir::MlirOp h0,
    mlir::MlirOp c0, mlir::MlirOp w_ih, mlir::MlirOp w_hh,
    std::optional<mlir::MlirOp> w_hr, mlir::MlirOp hs_pad, mlir::MlirOp cs_pad,
    mlir::MlirOp gs_pad, mlir::MlirOp grad_y_seq, mlir::MlirOp grad_hy,
    mlir::MlirOp grad_cy, const int64_t seq_len, const int64_t batch,
    const int64_t hidden, const int64_t out_h, const LstmBiasMode bias_mode,
    const LstmSequenceLayout input_layout,
    const mlir::stablehlo::Precision precision,
    const int64_t vmem_limit_bytes) {
  const LstmMosaicConfig config =
      MakeLstmMosaicConfig(seq_len, batch, hidden, out_h, precision,
                           LstmCacheMode::kSaveForBackward, vmem_limit_bytes);
  const int64_t bp = config.padded_batch;
  const int64_t bp_grid = config.grid_padded_batch;
  const int64_t hp = config.padded_hidden;
  const int64_t op = config.padded_out_h;
  const bool is_projected = config.IsProjected();
  const bool is_htiled =
      (config.staging_mode == LstmMosaicStagingMode::kWeightStreamedHTiled);

  mlir::MlirOp dh_pad =
      PadZeroF32(builder, grad_y_seq, {0, bp_grid - batch, op - out_h});
  mlir::MlirOp cs_grid = PadZeroF32(builder, cs_pad, {0, bp_grid - bp, 0});
  mlir::MlirOp gs_grid = PadZeroF32(builder, gs_pad, {0, bp_grid - bp, 0});
  mlir::MlirOp dh_n_pad =
      PadZeroF32(builder, grad_hy, {bp_grid - batch, op - out_h});
  mlir::MlirOp dc_n_pad =
      PadZeroF32(builder, grad_cy, {bp_grid - batch, hp - hidden});
  mlir::MlirOp c0_pad = PadZeroF32(builder, c0, {bp_grid - batch, hp - hidden});
  const mlir::ElementType w_elem = config.use_bf16_weights
                                       ? mlir::ElementType::BF16
                                       : mlir::ElementType::F32;
  mlir::MlirOp w_hh_bwd_raw = PadGates(builder, w_hh, hidden, hp, op - out_h);
  mlir::MlirOp w_hh_bwd_pad = [&] {  // REF_CAPTURE_OK=called synchronously
    if (!is_htiled) {
      return mlir::stablehlo::ConvertElementType(w_hh_bwd_raw, w_elem);
    }
    const int64_t ht = config.h_tile;
    const int64_t kt = config.k_tile;
    const int64_t num_n = hp / ht;
    const int64_t num_k = op / kt;
    // `[4*HP, OP]` -> `[4, num_n, ht, num_k, kt]` -> `[num_k, num_n, 4*ht, kt]`
    mlir::MlirOp r =
        mlir::stablehlo::Reshape(w_hh_bwd_raw, {4, num_n, ht, num_k, kt});
    mlir::MlirOp tr = mlir::stablehlo::Transpose(r, {3, 1, 0, 2, 4});
    return mlir::stablehlo::ConvertElementType(
        mlir::stablehlo::Reshape(tr, {num_k, num_n, 4 * ht, kt}), w_elem);
  }();

  // 1. Emit Kiln Mosaic reverse-time backward recurrence.
  TT_ASSIGN_OR_RETURN(kiln::Kernel kernel, CreateLstmBackwardKernel(config));
  const mlir::Type f32_type = builder.getOpBuilder().getF32Type();
  llvm::SmallVector<mlir::Type, 4> result_types = {
      mlir::RankedTensorType::get({seq_len, bp_grid, 4 * hp}, f32_type),
      mlir::RankedTensorType::get({bp_grid, op}, f32_type),
      mlir::RankedTensorType::get({bp_grid, hp}, f32_type),
  };
  if (is_projected) {
    result_types.push_back(
        mlir::RankedTensorType::get({seq_len, bp_grid, op}, f32_type));
  }
  llvm::SmallVector<mlir::Value, 8> operands = {
      dh_pad.getValue(),       cs_grid.getValue(),  gs_grid.getValue(),
      w_hh_bwd_pad.getValue(), dh_n_pad.getValue(), dc_n_pad.getValue(),
      c0_pad.getValue()};
  if (is_projected && w_hr.has_value()) {
    mlir::MlirOp w_hr_bwd = mlir::stablehlo::ConvertElementType(
        PadZeroF32(builder, *w_hr, {op - out_h, hp - hidden}), w_elem);
    if (is_htiled) {
      const int64_t num_n = hp / config.h_tile;
      // `[op, hp]` -> `[op, num_n, ht]` -> `[num_n, op, ht]`
      mlir::MlirOp r =
          mlir::stablehlo::Reshape(w_hr_bwd, {op, num_n, config.h_tile});
      w_hr_bwd = mlir::stablehlo::Transpose(r, {1, 0, 2});
    }
    operands.push_back(w_hr_bwd.getValue());
  }
  TT_ASSIGN_OR_RETURN(
      mlir::stablehlo::CustomCallOp call,
      CreateKilnCustomCallOp(builder.getOpBuilder(), builder.getLoc(),
                             std::move(kernel), operands, result_types,
                             vmem_limit_bytes));

  // Trim padded batch rows so out-of-bounds rows never contaminate reductions
  // under NaN/Inf inputs.
  mlir::MlirOp dg_eff = SlicePrefix(mlir::MlirOp(builder, call.getResult(0)),
                                    {seq_len, batch, 4 * hp});

  // 2. Post-loop batched GEMMs for `dX`, `dW_ih`, `dW_hh`, `db`, and `dW_hr`.
  mlir::MlirOp w_ih_pad = PadGates(builder, w_ih, hidden, hp);
  if (is_htiled) {
    w_ih_pad = InterleaveGateBlocks(w_ih_pad, hp, config.h_tile);
  }
  mlir::MlirOp grad_x = DotGeneralF32(dg_eff, w_ih_pad, /*lhs_contracting=*/{2},
                                      /*rhs_contracting=*/{0}, precision);
  const bool input_is_batch_first =
      (input_layout == LstmSequenceLayout::kBatchFirst);
  if (input_is_batch_first) {
    grad_x = mlir::stablehlo::Transpose(grad_x, {1, 0, 2});
  }

  const std::array<int64_t, 2> x_contract_dims =
      input_is_batch_first ? std::array<int64_t, 2>{1, 0}
                           : std::array<int64_t, 2>{0, 1};
  mlir::MlirOp dw_ih_pad = DotGeneralF32(
      dg_eff, x_in, /*lhs_contracting=*/{0, 1}, x_contract_dims, precision);
  if (is_htiled) {
    dw_ih_pad = DeinterleaveGateBlocks(dw_ih_pad, hp, config.h_tile);
  }
  mlir::MlirOp grad_w_ih = UnpadGates(dw_ih_pad, hidden, hp);

  // Split `dW_hh = dG[0]^T @ h0 + dG[1:]^T @ hs[:-1]` (zero `hprev` concat).
  mlir::MlirOp dg_0 = mlir::stablehlo::Reshape(
      SlicePrefix(dg_eff, {1, batch, 4 * hp}), {batch, 4 * hp});
  mlir::MlirOp dw_hh_pad = DotGeneralF32(dg_0, h0, /*lhs_contracting=*/{0},
                                         /*rhs_contracting=*/{0}, precision);
  if (seq_len > 1) {
    mlir::MlirOp dg_rest = mlir::stablehlo::Slice(
        dg_eff, {1, 0, 0}, {seq_len, batch, 4 * hp}, {1, 1, 1});
    mlir::MlirOp hs_prev = SlicePrefix(hs_pad, {seq_len - 1, batch, out_h});
    mlir::MlirOp dw_hh_rest =
        DotGeneralF32(dg_rest, hs_prev, /*lhs_contracting=*/{0, 1},
                      /*rhs_contracting=*/{0, 1}, precision);
    dw_hh_pad = mlir::stablehlo::Add(dw_hh_pad, dw_hh_rest);
  }
  if (is_htiled) {
    dw_hh_pad = DeinterleaveGateBlocks(dw_hh_pad, hp, config.h_tile);
  }
  mlir::MlirOp grad_w_hh = UnpadGates(dw_hh_pad, hidden, hp);

  std::optional<mlir::MlirOp> grad_bias;
  if (bias_mode == LstmBiasMode::kHasBias) {
    TT_ASSIGN_OR_RETURN(mlir::MlirOp db_pad, BuildSumShlo(dg_eff, {0, 1}));
    if (is_htiled) {
      db_pad = DeinterleaveGateBlocks(db_pad, hp, config.h_tile);
    }
    grad_bias = UnpadGates(db_pad, hidden, hp);
  }

  std::optional<mlir::MlirOp> grad_w_hr;
  if (is_projected) {
    mlir::MlirOp dh_total_eff = SlicePrefix(
        mlir::MlirOp(builder, call.getResult(3)), {seq_len, batch, out_h});
    mlir::MlirOp o_eff = ExtractOutputGateFromGsPad(gs_pad, config, batch);
    mlir::MlirOp cs_eff = SlicePrefix(cs_pad, {seq_len, batch, hidden});
    mlir::MlirOp tanh_cs = mlir::stablehlo::Tanh(cs_eff);
    mlir::MlirOp h_raw_eff = mlir::stablehlo::Mul(o_eff, tanh_cs);
    grad_w_hr = DotGeneralF32(dh_total_eff, h_raw_eff,
                              /*lhs_contracting=*/{0, 1},
                              /*rhs_contracting=*/{0, 1}, precision);
  }

  return MosaicLstmLayerBackwardResult{
      .grad_x = grad_x,
      .grad_h0 =
          SlicePrefix(mlir::MlirOp(builder, call.getResult(1)), {batch, out_h}),
      .grad_c0 = SlicePrefix(mlir::MlirOp(builder, call.getResult(2)),
                             {batch, hidden}),
      .grad_w_ih = grad_w_ih,
      .grad_w_hh = grad_w_hh,
      .grad_bias = grad_bias,
      .grad_w_hr = grad_w_hr,
  };
}

}  // namespace torch_tpu
