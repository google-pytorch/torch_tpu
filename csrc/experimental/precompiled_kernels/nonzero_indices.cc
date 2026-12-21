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

#include "csrc/experimental/precompiled_kernels/nonzero_indices.h"

#include <bit>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <utility>
#include <vector>

#include "absl/functional/any_invocable.h"
#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/layout_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/experimental/precompiled_kernels/kernel_utils.h"
#include "csrc/experimental/precompiled_kernels/mosaic_custom_call.h"
#include "csrc/experimental/precompiled_kernels/stream_compaction.h"
#include "csrc/internal/mosaic/kiln/kiln.h"
#include "csrc/internal/mosaic/kiln_utils.h"
#include "csrc/ops/op_names.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

// Identifies a precompiled nonzero indices kernel. Kernels of different input
// ranks or dtypes are told apart by their extentless keys, so they may share
// an id. The value is used as the `id_key` of the kernel's
// `CompilationCacheKey`, which is persisted in the names of the tier-2 cache
// entries, so values must be explicit, non-negative, and must never be reused
// or renumbered. -1 is reserved for keys that don't identify a dynamic kernel.
enum class NonzeroKernelId : int {
  // The nonzero indices kernels named by the minor dimension of their input's
  // first tile: 1D inputs, and 2D to 8D inputs with kNonzeroInputMinorTile128.
  kNonzeroInputMinorTile1024 = 2,
  kNonzeroInputMinorTile512 = 3,
  kNonzeroInputMinorTile256 = 4,
  kNonzeroInputMinorTile128 = 5,
};

using kiln::Scalar;
using kiln::Tile;

// Distance field of a position word.
constexpr int64_t kDistanceShift = kTileShift;

// Storage rows per 128 coordinate tuples in each word plane of the S64[K,rank]
// output: the second-minor tile of its layout {0,1:T(P,128)}, which rounds the
// rank up to a power of two.
constexpr int64_t TileRows(int64_t rank) {
  return static_cast<int64_t>(std::bit_ceil(static_cast<uint64_t>(rank)));
}

// XLA's default layout of the S64[K,rank] output: coordinate-major
// {0,1:T(P,128)}, P = TileRows(rank), if K > P, else row-major
// {1,0:T(B,128)}, B = K rounded up to a power of two.
xla::Layout NonzeroOutputLayout(int64_t k, int64_t rank) {
  if (k > TileRows(rank)) {
    return xla::Layout({0, 1}, {xla::Tile({TileRows(rank), 128})});
  }
  return xla::Layout({1, 0}, {xla::Tile({TileRows(k), 128})});
}

// How the kernel reads an input of some dtype: as `kernel_dtype`, a dtype of
// the same element width that the Mosaic kernel is built for (an HLO bitcast
// converts other dtypes to it; see MakeNonzeroOperandsTransform), packed
// `per_word` elements to a 32-bit word in the input's layout, and with `mask`
// selecting the bits of an element that make it nonzero: all of an integer's,
// and all but a float's sign, so that -0.0 is zero.
struct NonzeroElement {
  mlir::ElementType kernel_dtype;
  int64_t per_word;
  int64_t mask;
};

// Returns the datatype, number of elements per word, and datatype-specific mask
// for nonzero detection, or nullopt if `dtype` is unsupported.
constexpr std::optional<NonzeroElement> FindNonzeroElement(
    const mlir::ElementType dtype) {
  switch (dtype) {
    case mlir::ElementType::F32:
      return NonzeroElement{mlir::ElementType::F32, 1, 0x7fffffff};
    case mlir::ElementType::I32:
    case mlir::ElementType::UI32:
      return NonzeroElement{mlir::ElementType::I32, 1, -1};
    case mlir::ElementType::BF16:
      // Only the exponent: TPU computations flush BF16 subnormals to zero as
      // they read them, and GetNonzeroMask checks the same exponent bits so
      // host constant folding agrees and K counts exactly the elements found.
      return NonzeroElement{mlir::ElementType::UI16, 2, 0x7f80};
    case mlir::ElementType::F16:
      return NonzeroElement{mlir::ElementType::UI16, 2, 0x7fff};
    case mlir::ElementType::I16:
    case mlir::ElementType::UI16:
      return NonzeroElement{mlir::ElementType::UI16, 2, 0xffff};
    case mlir::ElementType::I8:
    case mlir::ElementType::UI8:
    case mlir::ElementType::PRED:
      return NonzeroElement{mlir::ElementType::UI8, 4, 0xff};
    default:
      return std::nullopt;
  }
}

// Index phase of nonzero for a rank-two F32 input: write the (row, column)
// coordinates of every nonzero element, in input row-major order, into the
// caller's native S64[K,2] allocation. The caller already knows K, so nothing
// is returned to the host. As in torch.nonzero, only +0.0 and -0.0 are zero:
// NaNs, infinities and subnormals are nonzero. K must count exactly these
// elements, since every one found is written.
//
// A rank-one F32 input is handled as the single row of a rank-two input, and
// only its column coordinates are written, into an S64[K,1] allocation. An
// input of rank 3 to 8 is handled as its [M,N] slices in row-major order, in
// one loop whose index is split into the leading coordinates. Other dtypes
// are read as F32, S32, U16 or U8 of the same width, and only the bits of
// `mask` make an element nonzero; see NonzeroElement. A U16 or U8 input is
// handled like an F32 one, but rows of its blocks are packed two or four to a
// 32-bit word, so RowSegment reads them through an I32 view of the block and
// NonzeroFlags checks the element of the row in each word.
//
// This is a stream compaction: each nonzero's rank is computed directly and the
// element is routed to it, at a fixed number of vector operations per input
// element.
//
// Work proceeds in tiles of kTile = 1024 elements, held as an (8, 128) vector
// of sublanes by lanes and read in flat row-major order. Per tile:
//
//   1. Classify. NonzeroFlags marks the elements that are both nonzero and
//      inside the logical input, so padding introduced by the physical tiling
//      is masked here rather than trimmed later.
//
//   2. Rank. ComputePrefixRanks counts the zeros strictly before each element,
//      which is exactly how far left a live element must travel. Counting
//      within a 128-lane row is one MXU matmul against an upper-triangular
//      matrix; carrying the row totals down the eight sublanes is three
//      rotate-and-add steps.
//
//   3. Route. CompactSegment packs each live element into one i32 word,
//
//          bits 19..10 | bits 9..0
//          distance    | position
//
//      then runs CompactTile's ten-round butterfly: round s moves every word
//      whose distance still has bit s set exactly 2^s slots to the left and
//      clears that bit. A distance is below 1024, so ten rounds drive all of
//      them to zero, leaving each live position in the slot its rank names. A
//      round is one lane rotate, plus a sublane rotate for the lanes that cross
//      a row boundary.
//
//      Take the tile [0, a, 0, b]: a sits at position 1 behind one zero and b
//      at position 3 behind two, so round 0 moves a to slot 0 and round 1
//      moves b to slot 1.
//
//   4. Emit. Append copies the compacted coordinates into staging planes at
//      the current output offset and flushes to HBM once 1024 nonzeros have
//      accumulated. Only this step touches HBM.
//
// Input arrives by DMA eight physical rows at a time, but compaction always
// visits logical rows in order, so the output never needs reordering. A row
// too wide for the kCompactionWindow scratch buffer, and the single row of a
// rank-one input, is processed one window at a time. In all cases
// kiln::EmitPipeline prefetches the next input block while the current one is
// compacted, and two output slots let a packed tile drain to HBM while the
// next stage fills.
//
// The output operand is an S32 view of the int64 allocation, shaped as
// 128-word storage rows; see the buffer contract in the header. Coordinates are
// nonnegative and fit in a low word, so ZeroHighWords clears the high plane
// once and nothing writes it again. Every 128 pairs occupy two consecutive
// storage rows: 128 row indices, then their 128 column indices. For a rank-one
// input, every 128 indices occupy one storage row. Above rank two, every 128
// tuples occupy TileRows(rank) storage rows, one per coordinate and then tile
// padding. Every write lands inside the allocation's ordinary tile padding, so
// the caller need not over-allocate. If K <= TileRows(rank), the output is
// row-major instead (see NonzeroOutputLayout), and FinishOutput writes tuple k
// to storage row k, its coordinates in lanes 0 to rank - 1.
//
// Written in Kiln, so a `kiln::Scalar` or `kiln::Tile` is a device value and
// `kiln::For` / `kiln::If` emit device control flow; the C++ runs once at
// build time, and ordinary C++ loops unroll fixed instruction patterns.

// Compacted 1024-column segment: positions in [0, total), live count, origin.
struct Stream {
  Tile positions;
  Scalar total, row, col0;
};

class NonzeroKernel {
 public:
  // Allocate scratch and prebuild constant tiles inside `CreateKernel`.
  NonzeroKernel(kiln::HbmRef x, kiln::HbmRef output, int64_t mask)
      : x_(x),
        output_(output),
        element_bits_(x.dtype().GetIntOrFloatBitWidth()),
        per_word_(32 / element_bits_),
        mask_(mask),
        vectors_(MakeCompactionVectors()),
        staged_(output, x.rank(), TileRows(x.rank()), output.Dim(0) >> 1),
        // A rank-one input is a single row.
        m_(x.rank() == 1 ? kiln::I32(1) : x.Dim(x.rank() - 2)),
        n_(x.Dim(x.rank() - 1)) {}

  void Build() {
    ZeroHighWords(output_);
    ProcessInput();
    FinishOutput();
  }

 private:
  // Scan a rank-one input by row windows. Otherwise scan each [M,N] slice in
  // row-major order, with its leading indices in `lead_`.
  void ProcessInput() {
    if (x_.rank() == 1) {
      ProcessWideRows();
      return;
    }
    // Each slice fills at least one 4 KiB tile of HBM, so this fits in S32.
    Scalar slices = kiln::I32(1);
    for (int64_t axis = 0; axis < x_.rank() - 2; ++axis) {
      slices = slices * x_.Dim(axis);
    }
    kiln::For(slices, [this](Scalar slice) {
      // Split the slice index into leading indices, innermost first.
      lead_.clear();
      for (int64_t axis = x_.rank() - 3; axis >= 0; --axis) {
        lead_.insert(lead_.begin(), slice % x_.Dim(axis));
        slice = slice / x_.Dim(axis);
      }
      kiln::If(
          n_ > kCompactionWindow, [this] { ProcessWideRows(); },
          [this] {
            const TileWindow w = MakeTileWindow(kiln::I32(0), n_);
            const Scalar row_blocks = (m_ + (kSublanes - 1)) >> kSublaneShift;
            kiln::EmitPipeline(
                0, row_blocks, {InputBlocks([this, w](Scalar rb) {
                  return BlockRows(w, rb);
                })},
                /*outputs=*/{}, [this, &w](const kiln::PipelineStep& s) {
                  ProcessBlock(w, s.inputs[0].ref, s.step << kSublaneShift);
                });
          });
    });
  }

  // Above kCompactionWindow columns, scan each row window by window to
  // preserve order.
  void ProcessWideRows() {
    // Count windows so `base + kCompactionWindow` cannot overflow S32 near
    // INT32_MAX.
    const Scalar windows = ((n_ - 1) >> kCompactionWindowShift) + 1;
    kiln::For(m_, [this, windows](Scalar row) {
      const Scalar rb = row >> kSublaneShift;
      kiln::EmitPipeline(
          0, windows, {InputBlocks([this, rb](Scalar window) {
            return BlockRows(WideWindow(window), rb);
          })},
          /*outputs=*/{}, [this, row](const kiln::PipelineStep& s) {
            const TileWindow w = WideWindow(s.step);
            const kiln::VmemRef block = s.inputs[0].ref;
            kiln::For(w.tiles, [this, &w, &block, row](Scalar tile_idx) {
              Append(CompactSegment(w, block, tile_idx, row & (kSublanes - 1),
                                    row));
            });
          });
    });
  }

  // Window `window` of a row wider than kCompactionWindow.
  TileWindow WideWindow(Scalar window) {
    const Scalar base = window * kCompactionWindow;
    // DMAs of a rank-one U16 or U8 input move whole T(256)(128)(2,1) or
    // T(512)(128)(4,1) tiles, two or four 128-element rows packed into 128
    // words.
    const int64_t granule = x_.rank() == 1 ? per_word_ * kLanes : kLanes;
    return MakeTileWindow(base, Min(n_ - base, kCompactionWindow), granule);
  }

  // Input stream whose step `s` holds `region(s)` of the input, prefetched
  // while step `s - 1` is compacted, with the leading dimensions squeezed out.
  kiln::PipelineOperand InputBlocks(
      absl::AnyInvocable<kiln::BlockRegion(Scalar) const> region) {
    kiln::BlockShape block_shape =
        x_.rank() == 1 ? kiln::BlockShape{kCompactionWindow}
                       : kiln::BlockShape{kSublanes, kCompactionWindow};
    block_shape.insert(block_shape.begin(), lead_.size(), kiln::squeezed);
    return {.hbm = x_, .block_shape = block_shape, .region = std::move(region)};
  }

  // Eight-row block `rb` of the [M,N] slice at `lead_`, over the columns of
  // `w` (or the window alone when the input is rank one).
  kiln::BlockRegion BlockRows(const TileWindow& w, Scalar rb) const {
    if (x_.rank() == 1) {
      return {.offsets = {w.base}, .sizes = {w.n_pad}};
    }
    kiln::BlockRegion region = {.offsets = {rb * kSublanes, w.base},
                                .sizes = {kSublanes, w.n_pad}};
    region.offsets.insert(region.offsets.begin(), lead_.begin(), lead_.end());
    region.sizes.insert(region.sizes.begin(), lead_.size(), 1);
    return region;
  }

  // Consume rows in logical order, independent of physical input tiling.
  void ProcessBlock(const TileWindow& w, kiln::VmemRef block, Scalar r0) {
    kiln::For(kSublanes, [this, &w, &block, r0](Scalar r) {
      kiln::For(w.tiles, [this, &w, &block, r0, r](Scalar tile_idx) {
        Append(CompactSegment(w, block, tile_idx, r, r0 + r));
      });
    });
  }

  // Compact one 1024-column segment of row `row_in_block` of an input block.
  Stream CompactSegment(const TileWindow& w, kiln::VmemRef block,
                        Scalar tile_idx, Scalar row_in_block, Scalar row) {
    const Scalar offset = tile_idx * kTile;
    const bool is_packed = per_word_ > 1;
    const Tile loaded =
        kiln::Load(RowSegment(block, row_in_block, kiln::Slice(offset, kTile)));
    // A rank-one U16 or U8 segment is loaded whole, so it's widened here.
    const Tile values = (is_packed && x_.rank() == 1 ? loaded.ToI32() : loaded)
                            .Reshape({kSublanes, kLanes});
    // Above rank one, a U16 or U8 row is element `row_in_block % per_word_` of
    // its words.
    const Scalar shift = is_packed && x_.rank() != 1
                             ? (row_in_block & (per_word_ - 1)) * element_bits_
                             : kiln::I32(0);
    const Scalar col0 = w.base + offset;
    const Tile flags =
        NonzeroFlags(values.Bitcast(kiln::i32), shift, row, col0);
    const auto [distance, total] = ComputePrefixRanks(flags, vectors_);
    const Tile positions = CompactTile(
        Select(flags == 1, vectors_.pos | (distance << kDistanceShift), 0),
        kDistanceShift, vectors_);
    return {positions, total, row, col0};
  }

  // Returns `columns` of row `row_in_block` of `block`. A U16 or U8 block
  // packs rows p*g to p*g+p-1, p = per_word_, into the elements of row g of its
  // I32 view, the lowest row in the lowest bits, and Mosaic can't load those
  // rows alone, so above rank one such a row comes with the rows packed
  // alongside it.
  kiln::VmemRef RowSegment(kiln::VmemRef block, Scalar row_in_block,
                           kiln::SliceDim columns) const {
    if (x_.rank() == 1) {
      return block(columns);
    }
    if (per_word_ > 1) {
      return block.Bitcast(kiln::i32)(
          kiln::Slice(row_in_block >>
                          std::countr_zero(static_cast<uint64_t>(per_word_)),
                      1),
          columns);
    }
    return block(kiln::Slice(row_in_block, 1), columns);
  }

  // Mask in-bounds elements with any of the bits of `mask_` set once their I32
  // words are shifted down by `shift` (the bitcast to I32 avoids flushing F32
  // subnormals to zero).
  Tile NonzeroFlags(Tile words, Scalar shift, Scalar row, Scalar col0) {
    const Tile nonzero = ((words >> shift) & mask_) != 0;
    // Subtract `col0` rather than adding it to `vectors_.pos` to avoid S32
    // overflow.
    const Tile in_bounds = vectors_.pos < Select(row < m_, n_ - col0, 0);
    return Select(nonzero & in_bounds, vectors_.pos.Full(1), 0);
  }

  // Stage up to 1024 coordinates: leading indices, row (above rank one), then
  // column.
  void Append(const Stream& stream) {
    std::vector<Scalar> scalar_prefix = lead_;
    if (x_.rank() != 1) {
      scalar_prefix.push_back(stream.row);
    }
    staged_.Append({stream.col0 + stream.positions}, stream.total,
                   scalar_prefix);
  }

  // Drain in-flight flushes and write the staged coordinates that remain, or,
  // if K <= TileRows(rank), write all K tuples to the row-major output; see
  // NonzeroOutputLayout.
  void FinishOutput() {
    const Scalar count = staged_.LoadFill();
    kiln::If(
        count <= TileRows(x_.rank()),
        [this, count] { staged_.FinishRowMajor(count); },
        [this] { staged_.Finish(); });
  }

  kiln::HbmRef x_;              // F32, S32, U16 or U8 input of rank 1 to 8
  kiln::HbmRef output_;         // S32 view of native S64 storage
  const int64_t element_bits_;  // Bits per element of `x_`
  const int64_t per_word_;      // Elements of `x_` per 32-bit word
  const int64_t mask_;          // Bits of an element that make it nonzero
  CompactionVectors vectors_;   // Constant vectors
  StagedOutput staged_;         // Double-buffered HBM output writer
  Scalar m_, n_;                // Runtime extents of an [M,N] slice
  // Leading indices of the [M,N] slice being emitted.
  std::vector<Scalar> lead_;
};

// Define the Mosaic memrefs: input, private destination and aliased result.
// The HLO wrapper provides runtime dimensions and the result/destination
// alias.
absl::StatusOr<kiln::Kernel> BuildNonzeroIndices(int64_t rank,
                                                 kiln::DType dtype,
                                                 int64_t mask) {
  const kiln::Dimensions dynamic_input(rank, kiln::kDynamic);
  const kiln::Dimensions dynamic_2d = {kiln::kDynamic, kiln::kDynamic};
  return kiln::CreateKernel(
      kiln::GridSpec{.name = "main"}, kiln::InSpec::Hbm(dtype(dynamic_input)),
      kiln::InSpec::Hbm(kiln::i32(dynamic_2d)),
      kiln::OutSpec::Hbm(kiln::i32(dynamic_2d)),
      [mask](kiln::HbmRef input, kiln::HbmRef /*destination*/,
             kiln::HbmRef output) {
        // The result aliases the private destination;
        // only the result is written.
        NonzeroKernel(input, output, mask).Build();
      });
}

// Maps the logical S64[K,D] destination onto the S32[R,128] view the Mosaic
// kernel was compiled against; see the buffer contract in the header. Both
// occupy 1024 * T * ceil(K/128) bytes, T the tile rows of NonzeroOutputLayout.
absl::StatusOr<xla::Shape> DestinationPhysicalShape(const Shape& logical,
                                                    const xla::Layout& layout) {
  const Dimensions& dims = logical.dimensions();
  const int64_t tile_rows =
      NonzeroOutputLayout(dims[0], dims[1]).tiles()[0].dimensions()[0];
  const int64_t rows = 2 * tile_rows * ((dims[0] + 127) / 128);
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::S32, {rows, 128});
  *shape.mutable_layout() = layout;
  return shape;
}

// Bitcasts the kernel's only result, the S32[R,128] destination, back to the
// logical S64[K,D] output in XLA's default layout; see NonzeroOutputLayout and
// the buffer contract in the header.
absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>>
BitcastToLogicalIndices(std::vector<std::unique_ptr<xla::PjRtBuffer>> results,
                        const absl::Span<const Shape> logical_output_shapes) {
  const Dimensions dims = logical_output_shapes[0].dimensions();
  const xla::Layout layout = NonzeroOutputLayout(dims[0], dims[1]);
  TT_ASSIGN_OR_RETURN(
      results[0],
      WrapXlaError(results[0]->Bitcast(xla::S64, dims, &layout),
                   /*context=*/"failed to bitcast the nonzero indices to S64"));
  return results;
}

// Returns the input layout of the buffer contract for rank-`rank` inputs whose
// first tile is T(8,tile_minor_dim) or T(tile_minor_dim); see the header. A
// rank-one F32 array is stored in logical order whatever its tile, and the
// kernel reads no further than the T(128) padding, so the 1-D kernels differ
// only in this layout. Layouts of 16-bit and 8-bit dtypes add inner tiles that
// pack two or four rows (of 128 elements for rank one) to a word, which loads
// unpack.
xla::Layout NonzeroInputLayout(const NonzeroElement& element,
                               const int64_t rank,
                               const int64_t tile_minor_dim) {
  Indices minor_to_major(rank);
  std::iota(minor_to_major.rbegin(), minor_to_major.rend(), 0);
  std::vector<xla::Tile> tiles = {rank == 1 ? xla::Tile({tile_minor_dim})
                                            : xla::Tile({8, tile_minor_dim})};
  const int64_t per_word = element.per_word;
  ABSL_DCHECK_GE(tile_minor_dim, (rank == 1 ? per_word : 1) * kLanes)
      << "Tile minor dim must be at least the DMA granule. This is a TorchTPU "
         "bug.";
  if (per_word > 1 && rank == 1) {
    tiles.push_back(xla::Tile({kLanes}));
  }
  if (per_word > 1) {
    tiles.push_back(xla::Tile({per_word, 1}));
  }
  return xla::Layout(minor_to_major, tiles);
}

// Returns the parameters for the nonzero indices kernel.
std::vector<xla::Shape> NonzeroParameters(const mlir::ElementType dtype,
                                          const NonzeroElement& element,
                                          const int64_t rank,
                                          const int64_t tile_minor_dim) {
  const xla::Shape input = MakeUnboundedShape(
      ConvertTo<xla::PrimitiveType>(dtype), rank,
      NonzeroInputLayout(element, rank, tile_minor_dim).tiles());
  return {input, MakeS32RowViewShape(), MakeRuntimeDimsShape(rank),
          MakeRuntimeDimsShape(2)};
}

// Returns the UnboundedDynamicExecutionMetadata for the nonzero indices
// kernel for inputs of the dtype and rank of `input`.
UnboundedDynamicExecutionMetadata MakeNonzeroDynamicMetadata(
    const Shape& input, const int64_t tile_minor_dim) {
  const mlir::ElementType dtype = input.dtype();
  const int64_t rank = input.dimensions().size();
  const std::optional<NonzeroElement> element = FindNonzeroElement(dtype);
  ABSL_CHECK(  // CRASH_OK=caller validates supported nonzero dtype
      element.has_value());
  // One logical input, the [...,M,N] or [N] payload. The
  // S64[K,rank] destination is a donated output: `Execute` allocates it
  // directly in the S32[R,128] view the kernel was compiled against, so callers
  // never see the physical view.
  return MakeUnaryDonatedOutputMetadata(
      NonzeroParameters(dtype, *element, rank, tile_minor_dim),
      DestinationPhysicalShape, BitcastToLogicalIndices,
      /*is_compatible=*/nullptr);
}

// Returns an HLO operands transform for `dtype`, or null if the kernel reads
// `dtype` directly. Other dtypes are bitcast to the kernel dtype of the same
// width, which TPU stores with the same layout, e.g. PRED or S8 to U8, or BF16
// to U16;
// see NonzeroElement.
OperandsTransform MakeNonzeroOperandsTransform(const mlir::ElementType dtype,
                                               const NonzeroElement& element) {
  if (dtype == element.kernel_dtype) {
    return nullptr;
  }
  const xla::PrimitiveType target_type =
      ConvertTo<xla::PrimitiveType>(element.kernel_dtype);
  return [target_type](xla::HloComputation::Builder& builder,
                       absl::Span<xla::HloInstruction*> operands) {
    xla::Shape shape = operands[0]->shape();
    shape.set_element_type(target_type);
    operands[0] = builder.AddInstruction(
        xla::HloInstruction::CreateBitcast(shape, operands[0]));
  };
}

// Builds and compiles the Mosaic nonzero kernel for inputs of the dtype and
// rank of `input`, whose first tile has minor dimension `tile_minor_dim`. See
// `GetNonzeroUnboundedDynamicKernel` in the header for its contracts.
absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
BuildNonzeroIndicesExecutable(const Shape& input, const int64_t tile_minor_dim,
                              xla::PjRtClient& client,
                              UniqueCompileOptions compile_options) {
  const mlir::ElementType dtype = input.dtype();
  const int64_t rank = input.dimensions().size();
  const std::optional<NonzeroElement> element = FindNonzeroElement(dtype);
  ABSL_CHECK(  // CRASH_OK=caller validates supported nonzero dtype
      element.has_value());
  TT_ASSIGN_OR_RETURN(const kiln::DType kiln_dtype,
                      ToKilnDType(element->kernel_dtype));
  TT_ASSIGN_OR_RETURN(kiln::Kernel kernel,
                      BuildNonzeroIndices(rank, kiln_dtype, element->mask));
  return CompileMosaicKernel(
      client, std::move(compile_options), std::move(kernel),
      NonzeroParameters(dtype, *element, rank, tile_minor_dim),
      MakeS32RowViewShape(), {2, 3, -1, -1},
      /*aliased_parameter=*/1, MakeNonzeroOperandsTransform(dtype, *element));
}

// Returns the id of the kernel for inputs whose first tile has minor dimension
// `tile_minor_dim`; see NonzeroKernelId.
constexpr NonzeroKernelId GetNonzeroKernelId(const int64_t tile_minor_dim) {
  switch (tile_minor_dim) {
    case 1024:
      return NonzeroKernelId::kNonzeroInputMinorTile1024;
    case 512:
      return NonzeroKernelId::kNonzeroInputMinorTile512;
    case 256:
      return NonzeroKernelId::kNonzeroInputMinorTile256;
    default:
      return NonzeroKernelId::kNonzeroInputMinorTile128;
  }
}

// Whether a kernel serves rank-`rank` inputs of `element` with `layout`, whose
// first tile has minor dimension `tile_minor_dim`. 1-D: one kernel for each of
// XLA's default 1-D tiles for the dtype, T(B), that holds at least one 128-word
// storage row. NonzeroInputLayout adds the rest of the layout, e.g. the
// (128)(4,1) of U8[N]{0:T(1024)(128)(4,1)}. 2-D to 8-D: T(8,128).
bool MatchesAcceptedLayout(const NonzeroElement& element, const int64_t rank,
                           const int64_t tile_minor_dim,
                           const xla::Layout& layout) {
  if (rank == 1 && tile_minor_dim < kLanes * element.per_word) {
    return false;
  }
  if (rank > 1 && tile_minor_dim != 128) {
    return false;
  }
  return layout == NonzeroInputLayout(element, rank, tile_minor_dim);
}

// Returns the first-tile minor dimension of the kernel for `input`, or
// std::nullopt if no kernel accepts its dtype and layout. Only call it after
// `FitsInt32Math`, because layout resolution needs those bounds.
std::optional<int64_t> GetInputTileMinorDim(const Shape& input) {
  const std::optional<NonzeroElement> element =
      FindNonzeroElement(input.dtype());
  if (!element.has_value()) {
    return std::nullopt;
  }
  const absl::StatusOr<std::vector<xla::Layout>> layouts =
      ResolveXlaLayouts({input});
  if (!layouts.ok()) {
    return std::nullopt;
  }
  const int64_t rank = input.dimensions().size();
  // The first-tile minor dimensions of the kernels' input layouts, largest
  // first.
  constexpr int64_t kNonzeroTileMinorDims[] = {1024, 512, 256, 128};
  for (const int64_t tile_minor_dim : kNonzeroTileMinorDims) {
    if (MatchesAcceptedLayout(*element, rank, tile_minor_dim, (*layouts)[0])) {
      return tile_minor_dim;
    }
  }
  return std::nullopt;
}

// Whether an input of `in_dims` and an output of `out_dims` fit in the kernel's
// signed 32-bit math, with room to round any input dimension up to a whole
// 1024-element tile. `CompilationCache` does not query unbounded dynamic
// kernels with bounded-dynamic tensors.
bool FitsInt32Math(const Dimensions& in_dims, const Dimensions& out_dims) {
  constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
  constexpr int64_t kMaxDim = kMaxInt32 - (kTile - 1);
  if (out_dims[0] < 1 || out_dims[0] > kMaxInt32) {
    return false;
  }
  for (const int64_t d : in_dims) {
    if (d < 1 || d > kMaxDim) {
      return false;
    }
  }
  const int64_t rank = in_dims.size();
  int64_t slices = 1;
  for (int64_t axis = 0; axis + 2 < rank; ++axis) {
    slices *= in_dims[axis];  // Both < 2^31, so int64_t cannot overflow.
    if (slices > kMaxInt32) {
      return false;
    }
  }
  return true;
}

// Whether the input and output of `request` have the layouts of the buffer
// contract of a kernel. Only call it after `FitsInt32Math`, because layout
// resolution needs those bounds.
bool IsLayoutSupported(const UnboundedDynamicKernelRequest& request) {
  if (!GetInputTileMinorDim(request.input_shapes[0]).has_value()) {
    return false;
  }
  const int64_t rank = request.input_shapes[0].dimensions().size();
  const int64_t k = request.output_shapes[0].dimensions()[0];
  const xla::Layout output_layout = NonzeroOutputLayout(k, rank);
  return HasDeviceLayouts(request.output_shapes, {output_layout});
}

// Whether a kernel serves `request`: a nonzero graph with no op params, one
// input of rank 1 to 8 and of a `FindNonzeroElement` dtype, and one S64[K,rank]
// output, whose shapes fit in the kernel's signed 32-bit math and have the
// layouts of its buffer contract.
bool IsCompatible(const UnboundedDynamicKernelRequest& request) {
  if (!IsUnaryRequestWithoutOpParams(request)) {
    return false;
  }
  const Shape& input = request.input_shapes[0];
  const Shape& output = request.output_shapes[0];
  const int64_t rank = input.dimensions().size();
  const std::optional<NonzeroElement> element =
      FindNonzeroElement(input.dtype());
  // `IsLayoutSupported` comes last: layout resolution needs the bounds that
  // `FitsInt32Math` checks.
  return element.has_value() && rank >= 1 && rank <= 8 &&
         output.dtype() == mlir::ElementType::I64 &&
         output.dimensions().size() == 2 && output.dimensions()[1] == rank &&
         // Other dtypes need an HLO bitcast to `kernel_dtype`.
         (element->kernel_dtype == input.dtype() ||
          IsUnboundedDynamicBitcastSupported()) &&
         FitsInt32Math(input.dimensions(), output.dimensions()) &&
         IsLayoutSupported(request);
}

std::optional<UnboundedDynamicKernel> BuildNonzeroUnboundedDynamicKernel(
    const UnboundedDynamicKernelRequest& request) {
  // `is_compatible` already checked `request`, so only find the kernel's tile.
  const Shape& input = request.input_shapes[0];
  const mlir::ElementType dtype = input.dtype();
  const int64_t rank = input.dimensions().size();
  const std::optional<int64_t> found_tile_minor_dim =
      GetInputTileMinorDim(input);
  ABSL_CHECK(  // CRASH_OK=IsCompatible checks the dtype and layout
      found_tile_minor_dim.has_value())
      << "No nonzero kernel serves an input that IsCompatible accepted. This "
         "is a TorchTPU bug.";
  const int64_t tile_minor_dim = *found_tile_minor_dim;
  return UnboundedDynamicKernel{
      .key = MakeUnboundedDynamicKernelCacheKey(
          ExtentlessKey(FingerprintCat(OpName::kNonzero, dtype, rank)),
          static_cast<int>(GetNonzeroKernelId(tile_minor_dim))),
      // The callbacks copy `input`, because the cache may call them after this
      // returns.
      .build = [input, tile_minor_dim](xla::PjRtClient& client,
                                       UniqueCompileOptions compile_options) {
        return BuildNonzeroIndicesExecutable(input, tile_minor_dim, client,
                                             std::move(compile_options));
      },
      .make_metadata = [input, tile_minor_dim]() {
        return MakeNonzeroDynamicMetadata(input, tile_minor_dim);
      },
      .enabled_by_default = true,
  };
}

}  // namespace

KernelBuilderRegistration GetNonzeroUnboundedDynamicKernel() {
  return {
      .op_name = OpName::kNonzero,
      .is_compatible = IsCompatible,
      .builder = BuildNonzeroUnboundedDynamicKernel,
  };
}

}  // namespace torch_tpu
