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

#include "csrc/experimental/precompiled_kernels/unique.h"

#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/experimental/precompiled_kernels/kernel_utils.h"
#include "csrc/experimental/precompiled_kernels/stream_compaction.h"
#include "csrc/internal/mosaic/kiln/kiln.h"
#include "csrc/internal/mosaic/kiln_utils.h"
#include "csrc/ops/op_names.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/primitive_util.h"
#include "xla/shape.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using kiln::Scalar;
using kiln::Tile;

// Identifies each registered kernel. These IDs are part of the compilation
// cache key and must never be renumbered or reused. The values and counts
// kernels, and the kernels for each input dtype, are told apart by their
// extentless keys, so they share IDs.
enum class UniqueKernelId : int {
  kInputMinorTile1024 = 1,
  kInputMinorTile512 = 2,
  kInputMinorTile256 = 3,
  kInputMinorTile128 = 4,
};

// The graph a kernel serves: what it writes for each run of equal values.
enum class UniqueOutput {
  kValues,  // `kUniqueValuesFromSorted`: the run's value, of the input dtype.
  kCounts,  // `kUniqueCountsFromSorted`: the run's length, as S64[U].
};

// The bit layout of a float type, which `RunStarts::FloatDiffers` compares.
struct FloatBits {
  int width;  // Bits per element.
  // +inf, which is also the exponent mask; NaNs have larger magnitudes.
  int64_t inf_bits;
  // Whether subnormals compare equal to zero, as in the static graph: TPUs
  // flush float32 subnormals to zero in comparisons, and bfloat16 subnormals
  // stay subnormal when widened to float32, while float16 ones become normal.
  bool flushes_subnormals;
};

// Returns the bit layout of `type` if it's a float type.
std::optional<FloatBits> GetFloatBits(const xla::PrimitiveType type) {
  if (!xla::primitive_util::IsFloatingPointType(type)) {
    return std::nullopt;
  }
  const int exponent_width = xla::primitive_util::ExponentWidth(type);
  // Includes the implicit leading bit.
  const int significand_width = xla::primitive_util::SignificandWidth(type);
  return FloatBits{
      .width = xla::primitive_util::StorageBitWidth(type),
      .inf_bits = ((int64_t{1} << exponent_width) - 1)
                  << (significand_width - 1),
      // float32 and bfloat16 have 8 exponent bits, and float16 5.
      .flushes_subnormals = exponent_width == 8,
  };
}

// Streams the sorted input `x` (int32, float32, bfloat16, int16, int8 or
// uint8; float16 and bool inputs are bitcast to int16 and uint8) and finds the
// starts of its runs of equal values: the elements that differ from their
// predecessor, plus element 0 if `first_element_is_start`.
//
// The input is streamed in `kCompactionWindow`-element windows of 1024-element
// tiles. For each tile with at least one start, `Scan` passes its values' bits,
// which it also compares, as S32 (extended by the signedness of the kernel's
// input type for dtypes narrower than 32 bits), the compaction ranks of its
// starts and its first element's index to a callback, which moves the starts
// to the front with `CompactTile` and appends what it writes per run.
class RunStarts {
 public:
  using TileFn = absl::FunctionRef<void(
      Tile values, const CompactionRanks& ranks, Scalar col0)>;

  // Whether element 0 counts as a run start. The values kernel writes each
  // run's value at its start, so it needs element 0. The counts kernel writes
  // each run's length when the next start closes it, and element 0 closes no
  // run. `type` is the input's type, before any bitcast to the kernel's input
  // type.
  RunStarts(kiln::HbmRef x, const bool first_element_is_start,
            const xla::PrimitiveType type)
      : x_(x),
        first_element_is_start_(first_element_is_start),
        packing_(ElementsPerWord(type)),
        float_bits_(GetFloatBits(type)),
        prev_key_(kiln::AllocaSmem(kiln::i32())),
        vectors_(MakeCompactionVectors()),
        n_(x.Dim(0)) {}

  void Scan(const TileFn on_starts) {
    kiln::Store(prev_key_, kiln::I32(0));
    const Scalar windows = ((n_ - 1) >> kCompactionWindowShift) + 1;
    kiln::PipelineOperand in_op = {
        .hbm = x_,
        .block_shape = {kCompactionWindow},
        .region = [this](Scalar window) {
          const TileWindow w = WideWindow(window);
          return kiln::BlockRegion{.offsets = {w.base}, .sizes = {w.n_pad}};
        },
    };
    kiln::EmitPipeline(
        0, windows, {std::move(in_op)}, /*outputs=*/{},
        [this, on_starts](const kiln::PipelineStep& step) {
          const TileWindow w = WideWindow(step.step);
          const kiln::VmemRef block = step.inputs[0].ref;
          kiln::For(w.tiles, [this, on_starts, &w, &block](Scalar tile_idx) {
            ScanTile(w, block, tile_idx, on_starts);
          });
        });
  }

  // Returns `tile` shifted one element later in flat row-major order, with
  // `first` at element 0.
  Tile ShiftRight(const Tile tile, const Scalar first) const {
    const Tile right_lanes = tile.Rotate(1, 1);
    const Tile from_row_above =
        Select(vectors_.sublane > 0, right_lanes.Rotate(1, 0), first);
    return Select(vectors_.lane > 0, right_lanes, from_row_above);
  }

  const CompactionVectors& vectors() const { return vectors_; }
  // Flat row-major index of each element of a tile.
  const Tile& pos() const { return vectors_.pos; }
  const Scalar& n() const { return n_; }

 private:
  TileWindow WideWindow(const Scalar window) {
    const Scalar base = window * kCompactionWindow;
    // DMAs of a 16-bit (8-bit) input move whole T(128)(2,1) (T(128)(4,1))
    // tiles, two (four) 128-element rows packed into 128 words.
    return MakeTileWindow(base, Min(n_ - base, kCompactionWindow),
                          packing_ * kLanes);
  }

  void ScanTile(const TileWindow& w, const kiln::VmemRef block,
                const Scalar tile_idx, const TileFn on_starts) {
    const Scalar offset = tile_idx * kTile;
    const Tile values = Bits(kiln::Load(block(kiln::Slice(offset, kTile))));
    const Scalar col0 = w.base + offset;
    const Tile flags = StartFlags(values, col0);
    kiln::Store(prev_key_, values.Extract({kSublanes - 1, kLanes - 1}));
    const CompactionRanks ranks = ComputePrefixRanks(flags, vectors_);
    kiln::If(ranks.total > 0, [on_starts, &values, &ranks, col0] {
      on_starts(values, ranks, col0);
    });
  }

  // Returns the bits of the 1024 `loaded` elements as an (8, 128) S32 tile.
  // Dtypes narrower than 32 bits are extended by their signedness: u8 (and
  // bool, read as u8) zero-extends, and i16 (also bf16 and f16) and i8
  // sign-extend. Either way, equal bits stay equal.
  static Tile Bits(Tile loaded) {
    if (loaded.dtype() == kiln::f32) {
      loaded = loaded.Bitcast(kiln::i32);
    } else if (loaded.dtype() == kiln::bf16) {
      loaded = loaded.Bitcast(kiln::i16);
    }
    if (loaded.dtype() != kiln::i32) {
      loaded = loaded.ToI32();
    }
    return loaded.Reshape({kSublanes, kLanes});
  }

  // Returns whether the elements with the bits `a` and `b` differ.
  Tile Differs(const Tile a, const Tile b) const {
    return float_bits_.has_value() ? FloatDiffers(a, b, *float_bits_) : a != b;
  }

  // Returns whether the floats with the bits `a` and `b` differ, by IEEE
  // equality as the static `UniqueSortAndCount` graph that computes the output
  // size compares them: NaN equals nothing, and -0.0 equals +0.0 and, if the
  // type `flushes_subnormals`, the subnormals.
  static Tile FloatDiffers(const Tile a, const Tile b, const FloatBits& bits) {
    const int64_t magnitude = (int64_t{1} << (bits.width - 1)) - 1;
    const int64_t zero_mask =
        bits.flushes_subnormals ? bits.inf_bits : magnitude;
    const Tile is_nan = (a & magnitude) > bits.inf_bits;
    const Tile both_zero = ((a | b) & zero_mask) == 0;
    return !(((a == b) & !is_nan) | both_zero);
  }

  // Returns 1 where an in-bounds element starts a new run of equal values:
  // every element that differs from its predecessor across lane, sublane and
  // tile boundaries, and element 0 if `first_element_is_start_`.
  Tile StartFlags(const Tile values, const Scalar col0) const {
    const Tile differs =
        Differs(values, ShiftRight(values, kiln::Load(prev_key_)));
    const Tile is_start = first_element_is_start_
                              ? differs | ((vectors_.pos == 0) & (col0 == 0))
                              : differs & ((vectors_.pos != 0) | (col0 != 0));
    const Tile in_bounds = vectors_.pos < (n_ - col0);
    return Select(is_start & in_bounds, vectors_.pos.Full(1), 0);
  }

  kiln::HbmRef x_;
  const bool first_element_is_start_;
  const int64_t packing_;                      // Elements per 32-bit word.
  const std::optional<FloatBits> float_bits_;  // Set for float inputs.
  kiln::SmemRef prev_key_;  // Bits of the last element of the previous tile.
  CompactionVectors vectors_;
  const Scalar n_;
};

// Writes the unique values of the sorted input `x` to `out`, an S32[R,128]
// view of the output of `x`'s dtype: each run start appends its value's bits,
// packed two (four) to a word for 16-bit (8-bit) dtypes. Each full tile of
// values is copied to `out` asynchronously; the last partial tile is copied at
// the end.
class UniqueValuesKernel {
 public:
  UniqueValuesKernel(kiln::HbmRef x, kiln::HbmRef out,
                     const xla::PrimitiveType type)
      : runs_(x, /*first_element_is_start=*/true, type),
        staged_(out, /*planes=*/1, /*tile_rows=*/1, out.Dim(0),
                ElementsPerWord(type)) {}

  void Build() {
    runs_.Scan([this](Tile values, const CompactionRanks& ranks, Scalar) {
      CompactTile(ranks.distance, /*distance_shift=*/0, runs_.vectors(),
                  {&values});
      staged_.Append({values}, ranks.total);
    });
    staged_.Finish();
  }

 private:
  RunStarts runs_;
  StagedOutput staged_;
};

// Writes the run lengths of the sorted input `x` to `out`, an
// S32[R,128] view of the S64[U] output. Each run start except element 0 closes
// the previous run and appends its length, the start's index minus the previous
// start's; the last run's length, N minus the last start, is appended at the
// end. The counts are below 2^31, so only their low words, the first half of
// `out`'s rows, are staged; the high words are zeroed.
class UniqueCountsKernel {
 public:
  UniqueCountsKernel(kiln::HbmRef x, kiln::HbmRef out,
                     const xla::PrimitiveType type)
      : out_(out),
        runs_(x, /*first_element_is_start=*/false, type),
        last_start_(kiln::AllocaSmem(kiln::i32())),
        staged_(out, /*planes=*/1, /*tile_rows=*/1, out.Dim(0) >> 1) {}

  void Build() {
    kiln::Store(last_start_, kiln::I32(0));
    ZeroHighWords(out_);
    runs_.Scan([this](Tile, const CompactionRanks& ranks, const Scalar col0) {
      Tile starts = runs_.pos() + col0;
      CompactTile(ranks.distance, /*distance_shift=*/0, runs_.vectors(),
                  {&starts});
      // `Append` drops the slots past `total`.
      staged_.Append(
          {starts - runs_.ShiftRight(starts, kiln::Load(last_start_))},
          ranks.total);
      // Starts are increasing, so the last live one is the largest.
      const Tile live_starts = Select(runs_.pos() < ranks.total, starts, 0);
      kiln::Store(
          last_start_,
          kiln::MaxReduce(kiln::MaxReduce(live_starts, 1), 0).Extract({0, 0}));
    });
    staged_.Append({runs_.pos().Splat(runs_.n() - kiln::Load(last_start_))},
                   kiln::I32(1));
    staged_.Finish();
  }

 private:
  kiln::HbmRef out_;
  RunStarts runs_;
  kiln::SmemRef last_start_;  // Index of the last run start so far.
  StagedOutput staged_;
};

absl::StatusOr<kiln::Kernel> BuildUniqueKernel(const mlir::ElementType dtype,
                                               const UniqueOutput output_type) {
  const xla::PrimitiveType type = ConvertTo<xla::PrimitiveType>(dtype);
  TT_ASSIGN_OR_RETURN(const mlir::ElementType kernel_dtype,
                      ConvertTo<mlir::ElementType>(KernelInputType(type)));
  TT_ASSIGN_OR_RETURN(const kiln::DType kiln_dtype, ToKilnDType(kernel_dtype));
  const kiln::Shape rows = kiln::i32(kiln::kDynamic, kiln::kDynamic);
  return kiln::CreateKernel(
      kiln::GridSpec{.name = "main"},
      kiln::InSpec::Hbm(kiln_dtype(kiln::kDynamic)), kiln::InSpec::Hbm(rows),
      kiln::OutSpec::Hbm(rows),
      [type, output_type](kiln::HbmRef x, kiln::HbmRef /*destination*/,
                          kiln::HbmRef out) {
        // The output aliases the private destination; only the output is
        // written.
        if (output_type == UniqueOutput::kValues) {
          UniqueValuesKernel(x, out, type).Build();
        } else {
          UniqueCountsKernel(x, out, type).Build();
        }
      });
}

std::vector<xla::Shape> UniqueParameters(const mlir::ElementType dtype,
                                         const int64_t input_tile_minor) {
  const xla::PrimitiveType type = ConvertTo<xla::PrimitiveType>(dtype);
  const xla::Shape input = MakeUnboundedShape(
      type, /*rank=*/1, Default1DLayout(type, input_tile_minor).tiles());
  return {input, MakeS32RowViewShape(), MakeRuntimeDimsShape(1),
          MakeRuntimeDimsShape(2)};
}

// Maps the logical S64[U] counts output onto the S32[R,128] view the kernel was
// compiled against: twice as many rows as the 32-bit view, with low words in
// [0, R/2) and high words in [R/2, R); see the buffer contract in the header.
absl::StatusOr<xla::Shape> CountsPhysicalShape(const Shape& logical,
                                               const xla::Layout& layout) {
  TT_ASSIGN_OR_RETURN(
      xla::Shape shape,
      Vector32RowViewShape(Shape(logical.dimensions(), mlir::ElementType::I32),
                           layout));
  shape.set_dimensions(0, 2 * shape.dimensions(0));
  return shape;
}

// Builds and compiles the `output_type` kernel for inputs of the dtype of
// `input` with tile `input_tile_minor`.
absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
BuildUniqueExecutable(const Shape& input, const UniqueOutput output_type,
                      const int64_t input_tile_minor, xla::PjRtClient& client,
                      UniqueCompileOptions compile_options) {
  const mlir::ElementType dtype = input.dtype();
  TT_ASSIGN_OR_RETURN(kiln::Kernel kernel,
                      BuildUniqueKernel(dtype, output_type));
  return CompileMosaicKernel(
      client, std::move(compile_options), std::move(kernel),
      UniqueParameters(dtype, input_tile_minor), MakeS32RowViewShape(),
      /*operand_to_metadata=*/{2, 3, -1, -1},
      /*aliased_parameter=*/1,
      MakeKernelInputTypeTransform(ConvertTo<xla::PrimitiveType>(dtype)));
}

UnboundedDynamicExecutionMetadata MakeUniqueMetadata(
    const Shape& input, const UniqueOutput output_type,
    const int64_t input_tile_minor,
    const UnboundedDynamicExecutionMetadata::CompatibilityFunc is_compatible) {
  // One logical input, the sorted input. The output is a donated output:
  // `Execute` allocates it directly in the S32[R,128] view the kernel was
  // compiled against.
  return MakeUnaryDonatedOutputMetadata(
      UniqueParameters(input.dtype(), input_tile_minor),
      output_type == UniqueOutput::kCounts ? CountsPhysicalShape
                                           : Vector32RowViewShape,
      BitcastToLogical1D, is_compatible);
}

// Returns the op name of the graphs that the `output_type` kernels serve.
OpName UniqueOpName(const UniqueOutput output_type) {
  return output_type == UniqueOutput::kCounts ? OpName::kUniqueCountsFromSorted
                                              : OpName::kUniqueValuesFromSorted;
}

// Returns the output dtype of the `output_type` kernels for `dtype` inputs.
mlir::ElementType UniqueOutputDtype(const UniqueOutput output_type,
                                    const mlir::ElementType dtype) {
  return output_type == UniqueOutput::kCounts ? mlir::ElementType::I64 : dtype;
}

// Whether there are kernels for `dtype` inputs.
bool IsDtypeSupported(const mlir::ElementType dtype) {
  switch (dtype) {
    case mlir::ElementType::I32:
    case mlir::ElementType::F32:
    case mlir::ElementType::BF16:
    case mlir::ElementType::F16:
    case mlir::ElementType::I16:
    case mlir::ElementType::I8:
    case mlir::ElementType::UI8:
    case mlir::ElementType::PRED:
      return true;
    default:
      return false;
  }
}

// The minor input tile dimension and ID of a kernel.
struct UniqueInputTile {
  int64_t input_tile_minor;
  UniqueKernelId id;
};

// Returns the input tile and ID of the kernel for `input`, or std::nullopt if
// no kernel accepts its layout. There is one kernel per default input tile,
// T(1024) to T(128 * packing).
std::optional<UniqueInputTile> GetInputTile(const Shape& input) {
  const absl::StatusOr<std::vector<xla::Layout>> layouts =
      ResolveXlaLayouts({input});
  if (!layouts.ok()) {
    return std::nullopt;
  }
  const xla::PrimitiveType type = ConvertTo<xla::PrimitiveType>(input.dtype());
  const int64_t packing = ElementsPerWord(type);
  for (const auto& [input_tile_minor, id] :
       {UniqueInputTile{1024, UniqueKernelId::kInputMinorTile1024},
        UniqueInputTile{512, UniqueKernelId::kInputMinorTile512},
        UniqueInputTile{256, UniqueKernelId::kInputMinorTile256},
        UniqueInputTile{128, UniqueKernelId::kInputMinorTile128}}) {
    if (input_tile_minor >= kLanes * packing &&
        (*layouts)[0] == Default1DLayout(type, input_tile_minor)) {
      return UniqueInputTile{input_tile_minor, id};
    }
  }
  return std::nullopt;
}

// Whether the input and output of `request` have the layouts of the buffer
// contract of a kernel.
bool IsLayoutSupported(const UnboundedDynamicKernelRequest& request) {
  if (!GetInputTile(request.input_shapes[0]).has_value()) {
    return false;
  }
  const Shape& output = request.output_shapes[0];
  const xla::PrimitiveType output_type =
      ConvertTo<xla::PrimitiveType>(output.dtype());
  const int64_t u = output.dimensions()[0];
  const xla::Layout output_layout =
      Default1DLayout(output_type, Default1DTileMinor(output_type, u));
  return HasDeviceLayouts(request.output_shapes, {output_layout});
}

// Whether the `kOutputType` kernels serve `request`: a graph with no op params,
// one rank-1 input of a supported dtype, and one rank-1 output of the input's
// dtype for values or S64 for counts, whose sizes fit in int32 arithmetic and
// whose layouts match the buffer contract.
template <UniqueOutput kOutputType>
bool IsCompatible(const UnboundedDynamicKernelRequest& request) {
  if (!IsUnaryRequestWithoutOpParams(request)) {
    return false;
  }
  const Shape& input = request.input_shapes[0];
  const Shape& output = request.output_shapes[0];
  if (!IsDtypeSupported(input.dtype()) || input.dimensions().size() != 1 ||
      output.dtype() != UniqueOutputDtype(kOutputType, input.dtype()) ||
      output.dimensions().size() != 1) {
    return false;
  }
  // Other input types need an HLO bitcast to `KernelInputType(input_type)`.
  const xla::PrimitiveType input_type =
      ConvertTo<xla::PrimitiveType>(input.dtype());
  if (KernelInputType(input_type) != input_type &&
      !IsUnboundedDynamicBitcastSupported()) {
    return false;
  }
  // Keeps `base + n_pad` and the tile-padded physical element count
  // `ceil(N / 1024) * 1024` within int32 arithmetic. `Unique2` returns early
  // for empty inputs, so N >= 1 and hence U >= 1.
  constexpr int64_t kMaxSupportedN = std::numeric_limits<int32_t>::max() - 1024;
  return input.dimensions()[0] <= kMaxSupportedN && IsLayoutSupported(request);
}

// Returns the `kOutputType` kernel that serves `request`.
template <UniqueOutput kOutputType>
std::optional<UnboundedDynamicKernel> BuildUniqueUnboundedDynamicKernel(
    const UnboundedDynamicKernelRequest& request) {
  // `is_compatible` already checked `request`, so only find the kernel.
  const Shape& input = request.input_shapes[0];
  const std::optional<UniqueInputTile> kernel = GetInputTile(input);
  ABSL_CHECK(  // CRASH_OK=IsCompatible checks the layout
      kernel.has_value())
      << "No unique kernel serves an input that IsCompatible accepted. This "
         "is a TorchTPU bug.";
  const mlir::ElementType dtype = input.dtype();
  const int64_t input_tile_minor = kernel->input_tile_minor;
  return UnboundedDynamicKernel{
      .key = MakeUnboundedDynamicKernelCacheKey(
          ExtentlessKey(FingerprintCat(UniqueOpName(kOutputType), dtype,
                                       UniqueOutputDtype(kOutputType, dtype))),
          static_cast<int>(kernel->id)),
      // The callbacks copy `input`, because the cache may call them after this
      // returns.
      .build = [input, input_tile_minor](xla::PjRtClient& client,
                                         UniqueCompileOptions compile_options) {
        return BuildUniqueExecutable(input, kOutputType, input_tile_minor,
                                     client, std::move(compile_options));
      },
      .make_metadata = [input, input_tile_minor]() {
        return MakeUniqueMetadata(input, kOutputType, input_tile_minor,
                                  /*is_compatible=*/nullptr);
      },
      .enabled_by_default = true,
  };
}

// Returns the registration of the `kOutputType` kernels.
template <UniqueOutput kOutputType>
KernelBuilderRegistration GetUniqueRegistration() {
  return {
      .op_name = UniqueOpName(kOutputType),
      .is_compatible = IsCompatible<kOutputType>,
      .builder = BuildUniqueUnboundedDynamicKernel<kOutputType>,
  };
}

}  // namespace

std::vector<KernelBuilderRegistration> GetUniqueUnboundedDynamicKernels() {
  std::vector<KernelBuilderRegistration> registrations;
  registrations.push_back(GetUniqueRegistration<UniqueOutput::kValues>());
  registrations.push_back(GetUniqueRegistration<UniqueOutput::kCounts>());
  return registrations;
}

}  // namespace torch_tpu
