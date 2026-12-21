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

#include "csrc/internal/mosaic/kiln/kiln.h"

// This is a proxy for "are any MLIR headers being included?"
// The MLIR context will be included in any MLIR-based operation.
#ifdef MLIR_IR_MLIRCONTEXT_H
#error Kiln should not include MLIR headers in the public API.
#endif

#include <cstdint>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "csrc/common/error_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/SmallVector.h"
#include "xla/hlo/testlib/filecheck.h"

namespace torch_tpu::kiln {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Bool;
using ::testing::Combine;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Matcher;
using ::testing::TestParamInfo;
using ::testing::TestWithParam;

// Verifies that the kernel is valid and that its textual form matches
// `pattern`, a FileCheck pattern
// (see https://llvm.org/docs/CommandGuide/FileCheck.html). Patterns are written
// as they would be in an MLIR lit test; lines that are not `CHECK` directives
// (e.g. `//` comments) are ignored by FileCheck.
MATCHER_P(MatchesIr, pattern, "") {
  if (absl::Status status = arg.Verify(); !status.ok()) {
    *result_listener << "verification failed: " << status;
    return false;
  }
  absl::StatusOr<bool> matched = xla::RunFileCheck(arg.ToString(), pattern);
  if (!matched.ok()) {
    *result_listener << "FileCheck error: " << matched.status();
    return false;
  }
  if (!*matched) {
    // We don't need to print the IR here as RunFileCheck prints a
    // ABSL_LOG(ERROR) with detailed diff.
    *result_listener << "FileCheck failed to match IR";
    return false;
  }
  return true;
}

Matcher<const absl::StatusOr<Kernel>&> IsOkAndMatchesIr(
    std::string_view pattern) {
  return IsOkAndHolds(MatchesIr(pattern));
}

// Refs are cheap handles; copy assignment rebinds them. Memory is only
// accessed through `Load` and `Store`, so a ref cannot be assigned from or
// converted to a value.
static_assert(std::is_trivially_copyable_v<Ref>);
static_assert(std::is_trivially_copyable_v<VmemRef>);
static_assert(std::is_copy_assignable_v<Ref>);
static_assert(std::is_copy_assignable_v<VmemRef>);
static_assert(!std::is_assignable_v<Ref&, Tile>);
static_assert(!std::is_assignable_v<Ref&, Scalar>);
static_assert(!std::is_assignable_v<VmemRef&, Tile>);
static_assert(!std::is_assignable_v<SmemRef&, Scalar>);
static_assert(!std::is_constructible_v<Tile, Ref>);
static_assert(!std::is_constructible_v<Scalar, Ref>);
static_assert(!std::is_constructible_v<Tile, VmemRef>);
static_assert(!std::is_constructible_v<Scalar, SmemRef>);

// Typed refs convert implicitly to `Ref`, but not to each other or back (that
// needs the checked `Ref::As`).
static_assert(std::is_convertible_v<VmemRef, Ref>);
static_assert(std::is_convertible_v<SmemRef, Ref>);
static_assert(std::is_convertible_v<HbmRef, Ref>);
static_assert(!std::is_convertible_v<Ref, VmemRef>);
static_assert(!std::is_convertible_v<VmemRef, SmemRef>);
static_assert(!std::is_convertible_v<HbmRef, VmemRef>);
// Nothing can rebind a typed ref through a common base.
static_assert(!std::is_assignable_v<internal::RefBase&, SmemRef>);

// A `ValueHandle` can only be created from an `mlir::Value`, not from an
// arbitrary pointer. Handles stay cheap to copy.
static_assert(!std::is_default_constructible_v<internal::ValueHandle>);
static_assert(!std::is_constructible_v<internal::ValueHandle, const void*>);
static_assert(std::is_trivially_copyable_v<internal::ValueHandle>);
static_assert(std::is_trivially_copyable_v<Scalar>);
static_assert(std::is_trivially_copyable_v<Tile>);
static_assert(std::is_trivially_copyable_v<Semaphore>);
static_assert(std::is_trivially_copyable_v<SemaphoreArray>);

// The memory space of a ref determines what `Load` returns and what `Store`
// accepts; HBM and untyped refs cannot be loaded from or stored to.
static_assert(std::is_same_v<decltype(Load(std::declval<VmemRef>())), Tile>);
static_assert(std::is_same_v<decltype(Load(std::declval<SmemRef>())), Scalar>);
template <typename R>
concept Loadable = requires(R ref) { Load(ref); };
template <typename R, typename V>
concept Storable = requires(R ref, V value) { Store(ref, value); };
static_assert(!Loadable<HbmRef>);
static_assert(!Loadable<Ref>);
static_assert(Storable<VmemRef, Tile>);
static_assert(Storable<SmemRef, Scalar>);
static_assert(!Storable<VmemRef, Scalar>);
static_assert(!Storable<SmemRef, Tile>);
static_assert(!Storable<HbmRef, Tile>);
static_assert(!Storable<Ref, Tile>);

// Slicing and bitcasting preserve `TypedRef<kSpace>` vs `Ref`.
static_assert(
    std::is_same_v<decltype(std::declval<VmemRef>()(0, all)), VmemRef>);
static_assert(std::is_same_v<decltype(std::declval<Ref>()(0, all)), Ref>);
static_assert(
    std::is_same_v<decltype(std::declval<VmemRef>().Bitcast(i32)), VmemRef>);
static_assert(std::is_same_v<decltype(std::declval<Ref>().Bitcast(i32)), Ref>);

// out[i, j] += a[i, k] @ b[k, j], with K as the innermost ("arbitrary") grid
// axis and an f32 accumulator in scratch.
TEST(KilnTest, BlockwiseMatmul) {
  constexpr int64_t kM = 1024, kN = 512, kK = 2048;
  constexpr int64_t kTm = 256, kTn = 256, kTk = 512;

  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{
          .name = "matmul",
          .grid = {kM / kTm, kN / kTn, kK / kTk},
          .dimension_semantics = {DimensionSemantics::kParallel,
                                  DimensionSemantics::kParallel,
                                  DimensionSemantics::kArbitrary},
      },
      InSpec{bf16(kTm, kTk),
             IndexMap([] { return IndexIndices{ProgramId(0), ProgramId(2)}; })},
      InSpec{bf16(kTk, kTn),
             IndexMap([] { return IndexIndices{ProgramId(2), ProgramId(1)}; })},
      OutSpec{bf16(kTm, kTn), IndexMap([] {
                return IndexIndices{ProgramId(0), ProgramId(1)};
              })},
      ScratchSpec{f32(kTm, kTn)},
      [](VmemRef a, VmemRef b, VmemRef out, VmemRef acc) {
        Scalar kk = ProgramId(2);
        If(kk == 0, [&] { Store(acc, Zeros(acc.shape())); });
        Store(acc, Load(acc) + Dot(Load(a), Load(b)));
        If(kk == NumPrograms(2) - 1, [&] { Store(out, Load(acc).ToBF16()); });
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func private @matmul_index_map_0(
    CHECK-SAME:    %[[I:arg[0-9]+]]: i32, %[[J:arg[0-9]+]]: i32, %[[K:arg[0-9]+]]: i32) -> (i32, i32)
    CHECK-NEXT:    return %[[I]], %[[K]]
    CHECK-LABEL: func.func private @matmul_index_map_1(
    CHECK-SAME:    %[[I:arg[0-9]+]]: i32, %[[J:arg[0-9]+]]: i32, %[[K:arg[0-9]+]]: i32) -> (i32, i32)
    CHECK-NEXT:    return %[[K]], %[[J]]
    CHECK-LABEL: func.func private @matmul_index_map_2(
    CHECK-SAME:    %[[I:arg[0-9]+]]: i32, %[[J:arg[0-9]+]]: i32, %[[K:arg[0-9]+]]: i32) -> (i32, i32)
    CHECK-NEXT:    return %[[I]], %[[J]]

    CHECK-LABEL: func.func @matmul(
    CHECK-SAME:    %[[I:arg[0-9]+]]: i32, %[[J:arg[0-9]+]]: i32, %[[K:arg[0-9]+]]: i32,
    CHECK-SAME:    %[[A:arg[0-9]+]]: memref<256x512xbf16, #tpu.memory_space<vmem>>,
    CHECK-SAME:    %[[B:arg[0-9]+]]: memref<512x256xbf16, #tpu.memory_space<vmem>>,
    CHECK-SAME:    %[[OUT:arg[0-9]+]]: memref<256x256xbf16, #tpu.memory_space<vmem>>,
    CHECK-SAME:    %[[ACC:arg[0-9]+]]: memref<256x256xf32, #tpu.memory_space<vmem>>)
    CHECK-SAME:    dimension_semantics = [#tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<parallel>, #tpu.dimension_semantics<arbitrary>]
    CHECK-SAME:    iteration_bounds = array<i64: 4, 2, 4>
    CHECK-SAME:    scratch_operands = 1
    CHECK-SAME:    window_params = [{transform_indices = @matmul_index_map_0, window_bounds = array<i64: 256, 512>}, {transform_indices = @matmul_index_map_1, window_bounds = array<i64: 512, 256>}, {transform_indices = @matmul_index_map_2, window_bounds = array<i64: 256, 256>}]

    CHECK:         %[[C0:.*]] = arith.constant 0 : i32
    CHECK:         %[[IS_FIRST:.*]] = arith.cmpi eq, %[[K]], %[[C0]] : i32
    CHECK:         scf.if %[[IS_FIRST]] {
    CHECK:           %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<256x256xf32>
    CHECK:           tpu.vector_store %[[ACC]][%{{.*}}, %{{.*}}], %[[ZERO]]
    CHECK:         }
    CHECK:         %[[ACC_V:.*]] = vector.load %[[ACC]]
    CHECK:         %[[A_V:.*]] = vector.load %[[A]]
    CHECK:         %[[B_V:.*]] = vector.load %[[B]]
    CHECK:         %[[DOT:.*]] = tpu.matmul %[[A_V]], %[[B_V]], %{{.*}} : vector<256x512xbf16>, vector<512x256xbf16>, vector<256x256xf32> -> vector<256x256xf32>
    CHECK:         %[[SUM:.*]] = arith.addf %[[ACC_V]], %[[DOT]] : vector<256x256xf32>
    CHECK:         tpu.vector_store %[[ACC]][%{{.*}}, %{{.*}}], %[[SUM]]
    CHECK:         %[[C3:.*]] = arith.constant 3 : i32
    CHECK:         %[[IS_LAST:.*]] = arith.cmpi eq, %[[K]], %[[C3]] : i32
    CHECK:         scf.if %[[IS_LAST]] {
    CHECK:           %[[FINAL:.*]] = vector.load %[[ACC]]
    CHECK:           %[[BF16:.*]] = arith.truncf %[[FINAL]] : vector<256x256xf32> to vector<256x256xbf16>
    CHECK:           tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[BF16]]
    CHECK:         }
    CHECK:         return
  )"));
}

// Scalar prefetch + function index map: gathers rows by an index table held in
// SMEM and sums fixed-size chunks of each row.
TEST(KilnTest, ScalarPrefetchAndLoop) {
  constexpr int64_t kRows = 64, kCols = 1024, kChunk = 128;

  IndexMap gathered = IndexMap(
      [] { return IndexIndices{Load(ScalarPrefetch(0)(ProgramId(0))), 0}; });

  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "gather_rows", .grid = {kRows}},
      ScalarPrefetchSpec{i32(kRows)}, InSpec{f32(1, kCols), gathered},
      OutSpec{f32(1, kChunk),
              IndexMap([] { return IndexIndices{ProgramId(0), 0}; })},
      [](SmemRef /*indices*/, VmemRef rows, VmemRef out) {
        Tile total = Zeros(f32(1, kChunk));
        for (int64_t c = 0; c < kCols; c += kChunk) {
          total = total + Load(rows(0, Slice(c, kChunk)));
        }
        Store(out(0, all), total);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func private @gather_rows_index_map_0(
    CHECK-SAME:    %[[I:arg[0-9]+]]: i32, %[[IDX:arg[0-9]+]]: memref<64xi32, #tpu.memory_space<smem>>) -> (i32, i32)
    CHECK:         %[[SLICE:.*]] = tpu.memref_slice %[[IDX]][%[[I]]] : memref<64xi32, #tpu.memory_space<smem>> -> memref<1xi32, #tpu.memory_space<smem>>
    CHECK:         %[[SQ:.*]] = tpu.memref_squeeze %[[SLICE]] : memref<1xi32, #tpu.memory_space<smem>> -> memref<i32, #tpu.memory_space<smem>>
    CHECK:         %[[ROW:.*]] = memref.load %[[SQ]][] : memref<i32, #tpu.memory_space<smem>>
    CHECK:         %[[C0:.*]] = arith.constant 0 : i32
    CHECK:         return %[[ROW]], %[[C0]]

    CHECK-LABEL: func.func private @gather_rows_index_map_1(
    CHECK-SAME:    %[[I:arg[0-9]+]]: i32, %{{.*}}: memref<64xi32, #tpu.memory_space<smem>>) -> (i32, i32)
    CHECK:         return %[[I]], %{{.*}}

    CHECK-LABEL: func.func @gather_rows(
    CHECK-SAME:    %{{.*}}: i32, %{{.*}}: memref<64xi32, #tpu.memory_space<smem>>,
    CHECK-SAME:    %[[ROWS:arg[0-9]+]]: memref<1x1024xf32, #tpu.memory_space<vmem>>,
    CHECK-SAME:    %[[OUT:arg[0-9]+]]: memref<1x128xf32, #tpu.memory_space<vmem>>)
    CHECK-SAME:    iteration_bounds = array<i64: 64>
    CHECK-SAME:    scalar_prefetch = 1
    CHECK-SAME:    window_params = [{transform_indices = @gather_rows_index_map_0, window_bounds = array<i64: 1, 1024>}, {transform_indices = @gather_rows_index_map_1, window_bounds = array<i64: 1, 128>}]

    CHECK:         %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<1x128xf32>
    CHECK:         %[[S0:.*]] = tpu.memref_slice %[[ROWS]][%{{.*}}, %{{.*}}] : memref<1x1024xf32, #tpu.memory_space<vmem>> -> memref<1x128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[SQ0:.*]] = tpu.memref_squeeze %[[S0]] : memref<1x128xf32, #tpu.memory_space<vmem>> -> memref<128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[L0:.*]] = vector.load %[[SQ0]][%{{.*}}] : memref<128xf32, #tpu.memory_space<vmem>>, vector<128xf32>
    CHECK:         %[[B0:.*]] = vector.broadcast %[[L0]] : vector<128xf32> to vector<1x128xf32>
    CHECK:         arith.addf %[[ZERO]], %[[B0]] : vector<1x128xf32>
    CHECK-COUNT-7: tpu.memref_slice %[[ROWS]]
    CHECK:         %[[OUT_SQ:.*]] = tpu.memref_squeeze %[[OUT]] : memref<1x128xf32, #tpu.memory_space<vmem>> -> memref<128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[TOTAL:.*]] = vector.shape_cast %{{.*}} : vector<1x128xf32> to vector<128xf32>
    CHECK:         tpu.vector_store %[[OUT_SQ]][%{{.*}}], %[[TOTAL]]
  )"));
}

TEST(KilnTest, RefSliceRankCollapsing) {
  // 4-D block: (1, 1, 32, 128). Slicing in4d(0, 0) yields a 2-D tile (32, 128).
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "rank_collapse", .grid = {1}},
      InSpec{.shape = f32(1, 1, 32, 128)}, OutSpec{.shape = f32(32, 128)},
      [](VmemRef in4d, VmemRef out2d) {
        // in4d(0, 0) collapses the first 2 dimensions, resulting
        // in rank 2.
        Tile tile2d = Load(in4d(0, 0));
        EXPECT_EQ(tile2d.rank(), 2);
        EXPECT_THAT(tile2d.dims(), ElementsAre(32, 128));
        Store(out2d, tile2d);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @rank_collapse(
    CHECK-SAME:    %{{.*}}: i32, %[[IN:arg[0-9]+]]: memref<1x1x32x128xf32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[SQ:.*]] = tpu.memref_squeeze %[[IN]] : memref<1x1x32x128xf32, #tpu.memory_space<vmem>> -> memref<32x128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[V:.*]] = vector.load %[[SQ]][%{{.*}}, %{{.*}}] : memref<32x128xf32, #tpu.memory_space<vmem>>, vector<32x128xf32>
    CHECK:         tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[V]]
  )"));
}

// Parameterized by whether each of the optional in, out and scratch specs is
// present. A present spec becomes a kernel operand and its body parameter holds
// a `Ref`; an absent one adds no operand and yields `std::nullopt`.
class OptionalOperandsTest
    : public TestWithParam<std::tuple<bool, bool, bool>> {};

TEST_P(OptionalOperandsTest, OnlyPresentSpecsBecomeOperands) {
  const auto [has_in, has_out, has_scratch] = GetParam();

  // Returns `spec` if `present`, otherwise `std::nullopt`.
  auto get_optional_spec = [](bool present, auto spec) {
    return present ? std::make_optional(spec) : std::nullopt;
  };

  // Each operand has a distinct shape so the signature identifies which are
  // present.
  std::vector<std::string> args;
  auto add_arg = [&](bool present, std::string_view shape) {
    if (present) {
      args.push_back(absl::StrCat("%arg", args.size(), ": memref<", shape,
                                  ", #tpu.memory_space<vmem>>"));
    }
  };
  add_arg(has_in, "8x128xf32");
  add_arg(has_out, "16x128xf32");
  add_arg(has_scratch, "32x128xf32");
  const std::string pattern = absl::StrCat(
      "CHECK-LABEL: func.func @optional_operands(", absl::StrJoin(args, ", "),
      ")\nCHECK-SAME: scratch_operands = ", has_scratch ? 1 : 0);

  EXPECT_THAT(
      CreateKernel(GridSpec{.name = "optional_operands"},
                   get_optional_spec(has_in, InSpec{f32(8, 128)}),
                   get_optional_spec(has_out, OutSpec{f32(16, 128)}),
                   get_optional_spec(has_scratch, ScratchSpec{f32(32, 128)}),
                   [&](std::optional<VmemRef> in, std::optional<VmemRef> out,
                       std::optional<VmemRef> scratch) {
                     EXPECT_EQ(in.has_value(), has_in);
                     EXPECT_EQ(out.has_value(), has_out);
                     EXPECT_EQ(scratch.has_value(), has_scratch);
                   }),
      IsOkAndMatchesIr(pattern));
}

INSTANTIATE_TEST_SUITE_P(
    AllCombinations, OptionalOperandsTest, Combine(Bool(), Bool(), Bool()),
    [](const TestParamInfo<OptionalOperandsTest::ParamType>& info) {
      return absl::StrCat(std::get<0>(info.param) ? "In" : "NoIn",
                          std::get<1>(info.param) ? "Out" : "NoOut",
                          std::get<2>(info.param) ? "Scratch" : "NoScratch");
    });

// Float `!=` is unordered, so that NaN differs from everything, unlike `==`,
// which is ordered.
TEST(KilnTest, FloatNotEqualIsUnordered) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "float_ne", .grid = {1}}, InSpec{f32(8, 128)},
      InSpec{f32(8, 128)}, OutSpec{f32(8, 128)},
      [](VmemRef a_in, VmemRef b_in, VmemRef out) {
        Tile a = Load(a_in);
        Tile b = Load(b_in);
        Store(out, Select(a != b, a, Select(a == b, b, 0.0)));
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @float_ne(
    CHECK:         arith.cmpf une, %{{.*}}, %{{.*}} : vector<8x128xf32>
    CHECK:         arith.cmpf oeq, %{{.*}}, %{{.*}} : vector<8x128xf32>
  )"));
}

TEST(KilnTest, LiteralOverloads) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "literal_ops", .grid = {1}}, InSpec{f32(32, 128)},
      InSpec{i32(32, 128)}, OutSpec{f32(32, 128)},
      [](VmemRef f_in, VmemRef i_in, VmemRef out) {
        Tile f = Load(f_in);
        Tile i = Load(i_in);

        // Float tile with int literal and float literal
        Tile f_add_int = f + 1;      // int literal
        Tile f_sub_float = f - 2.5;  // float literal
        Tile f_scale = 0.5 * f;      // literal on LHS
        Tile f_clamp = Max(f, -10000.0);
        Tile f_mask = Select(f > 0, f, 0.0);

        // Int tile with int literal
        Tile i_add_int = i + 10;
        Tile i_cmp = i == 0;
        Tile i_combined = Select(i_cmp, i_add_int, 0);

        // Scalar with int and float literal + bool Scalar
        Scalar s = ProgramId(0);
        Scalar s_plus = s + 1;
        Scalar s_bool = s_plus == 1;
        EXPECT_TRUE(s_bool.dtype().IsBool());
        EXPECT_FALSE(s_bool.dtype().IsIntOrFloat());

        If(
            s_bool,
            [&] {
              Store(out, f_add_int + f_sub_float + f_scale + f_clamp + f_mask +
                             i_combined.ToF32());
            },
            [&] { Store(out, Zeros(out.shape())); });
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @literal_ops(
    CHECK-SAME:    %[[PID:arg[0-9]+]]: i32, %[[F_IN:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>, %[[I_IN:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[F:.*]] = vector.load %[[F_IN]]
    CHECK:         %[[I:.*]] = vector.load %[[I_IN]]

    // Literals adopt the dtype of the tile they are combined with.
    CHECK:         %[[C1:.*]] = arith.constant dense<1.000000e+00> : vector<32x128xf32>
    CHECK:         %[[F_ADD:.*]] = arith.addf %[[F]], %[[C1]] : vector<32x128xf32>
    CHECK:         %[[C2_5:.*]] = arith.constant dense<2.500000e+00> : vector<32x128xf32>
    CHECK:         %[[F_SUB:.*]] = arith.subf %[[F]], %[[C2_5]] : vector<32x128xf32>
    CHECK:         %[[C0_5:.*]] = arith.constant dense<5.000000e-01> : vector<32x128xf32>
    CHECK:         %[[F_SCALE:.*]] = arith.mulf %[[F]], %[[C0_5]] : vector<32x128xf32>
    CHECK:         %[[C_NEG:.*]] = arith.constant dense<-1.000000e+04> : vector<32x128xf32>
    CHECK:         %[[F_CLAMP:.*]] = arith.maximumf %[[F]], %[[C_NEG]] : vector<32x128xf32>
    CHECK:         %[[GT:.*]] = arith.cmpf ogt, %[[F]], %{{.*}} : vector<32x128xf32>
    CHECK:         %[[F_MASK:.*]] = arith.select %[[GT]], %[[F]], %{{.*}} : vector<32x128xi1>, vector<32x128xf32>
    CHECK:         %[[C10:.*]] = arith.constant dense<10> : vector<32x128xi32>
    CHECK:         %[[I_ADD:.*]] = arith.addi %[[I]], %[[C10]] : vector<32x128xi32>
    CHECK:         %[[I_EQ:.*]] = arith.cmpi eq, %[[I]], %{{.*}} : vector<32x128xi32>
    CHECK:         %[[I_SEL:.*]] = arith.select %[[I_EQ]], %[[I_ADD]], %{{.*}} : vector<32x128xi1>, vector<32x128xi32>

    // Bool Scalar yields a plain i1 for scf.if.
    CHECK:         %[[S_PLUS:.*]] = arith.addi %[[PID]], %{{.*}} : i32
    CHECK:         %[[COND:.*]] = arith.cmpi eq, %[[S_PLUS]], %{{.*}} : i32
    CHECK:         scf.if %[[COND]] {
    CHECK:           arith.addf %[[F_ADD]], %[[F_SUB]]
    CHECK:           arith.addf %{{.*}}, %[[F_SCALE]]
    CHECK:           arith.addf %{{.*}}, %[[F_CLAMP]]
    CHECK:           arith.addf %{{.*}}, %[[F_MASK]]
    CHECK:           %[[I_F:.*]] = arith.sitofp %[[I_SEL]] : vector<32x128xi32> to vector<32x128xf32>
    CHECK:           %[[RES:.*]] = arith.addf %{{.*}}, %[[I_F]]
    CHECK:           tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[RES]]
    CHECK:         } else {
    CHECK:           %[[ZERO:.*]] = arith.constant dense<0.000000e+00> : vector<32x128xf32>
    CHECK:           tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[ZERO]]
    CHECK:         }
  )"));
}

TEST(KilnTest, ScalarFloatOperations) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "scalar_float_ops", .grid = {1}},
      InSpec::Smem(f32(32, 128)), OutSpec::Smem(f32(32, 128)),
      [](SmemRef in, SmemRef out) {
        Scalar sf = F32(2.5);
        EXPECT_TRUE(sf.dtype().IsFloat());
        EXPECT_FALSE(sf.dtype().IsInt());

        Scalar sf2 = sf * 2.0;
        Scalar sf3 = sf2 + 1.0;
        Scalar sf_div = sf3 / 2.0;
        Scalar sf_neg = -sf;

        Scalar sf_exp = Exp(sf);
        Scalar sf_log = Log(sf);
        Scalar sf_sqrt = Sqrt(sf);
        Scalar sf_rsqrt = Rsqrt(sf);
        Scalar sf_abs = Abs(sf_neg);

        Scalar sf_sel = Select(sf > 1.0, sf, 0.0);
        Scalar sf_min = Min(sf, 10.0);
        Scalar sf_max = Max(sf, 0.0);

        Scalar loaded = Load(in(0, 0));
        Scalar result = loaded + sf_exp + sf_log + sf_sqrt + sf_rsqrt + sf_abs +
                        sf_sel + sf_min + sf_max + sf_div;
        Store(out(0, 0), result);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @scalar_float_ops(
    CHECK-SAME:    %{{.*}}: i32, %[[IN:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<smem>>, %[[OUT:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<smem>>)
    CHECK:         %[[SF:.*]] = arith.constant 2.500000e+00 : f32
    CHECK:         %[[MUL:.*]] = arith.mulf %[[SF]], %{{.*}} : f32
    CHECK:         %[[ADD:.*]] = arith.addf %[[MUL]], %{{.*}} : f32
    CHECK:         %[[DIV:.*]] = arith.divf %[[ADD]], %{{.*}} : f32
    CHECK:         %[[NEG:.*]] = arith.negf %[[SF]] : f32
    CHECK:         %[[EXP:.*]] = math.exp %[[SF]] : f32
    CHECK:         %[[LOG:.*]] = math.log %[[SF]] : f32
    CHECK:         %[[SQRT:.*]] = math.sqrt %[[SF]] : f32
    CHECK:         %[[RSQRT:.*]] = math.rsqrt %[[SF]] : f32
    CHECK:         %[[ABS:.*]] = math.absf %[[NEG]] : f32
    CHECK:         %[[GT:.*]] = arith.cmpf ogt, %[[SF]], %{{.*}} : f32
    CHECK:         %[[SEL:.*]] = arith.select %[[GT]], %[[SF]], %{{.*}} : f32
    CHECK:         %[[MIN:.*]] = arith.minimumf %[[SF]], %{{.*}} : f32
    CHECK:         %[[MAX:.*]] = arith.maximumf %[[SF]], %{{.*}} : f32

    // Load(ref) on an SMEM ref is a scalar memref.load of the squeezed slice.
    CHECK:         %[[IN_SLICE:.*]] = tpu.memref_slice %[[IN]][%{{.*}}, %{{.*}}] : memref<32x128xf32, #tpu.memory_space<smem>> -> memref<1x1xf32, #tpu.memory_space<smem>>
    CHECK:         %[[IN_SQ:.*]] = tpu.memref_squeeze %[[IN_SLICE]] : memref<1x1xf32, #tpu.memory_space<smem>> -> memref<f32, #tpu.memory_space<smem>>
    CHECK:         %[[LOADED:.*]] = memref.load %[[IN_SQ]][] : memref<f32, #tpu.memory_space<smem>>
    CHECK:         arith.addf %[[LOADED]], %[[EXP]] : f32
    CHECK:         arith.addf %{{.*}}, %[[LOG]] : f32
    CHECK:         arith.addf %{{.*}}, %[[SQRT]] : f32
    CHECK:         arith.addf %{{.*}}, %[[RSQRT]] : f32
    CHECK:         arith.addf %{{.*}}, %[[ABS]] : f32
    CHECK:         arith.addf %{{.*}}, %[[SEL]] : f32
    CHECK:         arith.addf %{{.*}}, %[[MIN]] : f32
    CHECK:         arith.addf %{{.*}}, %[[MAX]] : f32
    CHECK:         %[[RES:.*]] = arith.addf %{{.*}}, %[[DIV]] : f32
    CHECK:         %[[OUT_SLICE:.*]] = tpu.memref_slice %[[OUT]]
    CHECK:         %[[OUT_SQ:.*]] = tpu.memref_squeeze %[[OUT_SLICE]]
    CHECK:         memref.store %[[RES]], %[[OUT_SQ]][] : memref<f32, #tpu.memory_space<smem>>
  )"));
}

TEST(KilnDeathTest, SmemLoadAndStoreRequire0dRefs) {
  EXPECT_THAT(
      CreateKernel(GridSpec{.name = "smem_rank_errors", .grid = {1}},
                   InSpec::Smem(f32(32, 128)), OutSpec::Smem(f32(32, 128)),
                   [](SmemRef in, SmemRef out) {
                     EXPECT_DEATH(static_cast<void>(Load(in)),
                                  "Load\\(\\) of a Scalar requires a 0-D ref");
                     EXPECT_DEATH(Store(out, F32(1.0)),
                                  "Store\\(\\) of a Scalar requires a 0-D ref");
                     Store(out(0, 0), Load(in(0, 0)));
                   }),
      IsOk());
}

// The same integer hash written once and applied to both a Scalar and a Tile.
template <typename T>
T Fmix32(T h) {
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return h;
}

TEST(KilnTest, BitwiseOperations) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "bitwise_ops", .grid = {4}}, InSpec{u32(32, 128)},
      OutSpec{u32(32, 128)}, [](VmemRef in, VmemRef out) {
        Scalar pid = ProgramId(0).AsType(u32);
        Scalar stream = Fmix32(pid ^ 0x9E3779B9u);
        Scalar shifted = (stream << 1) | (stream & 1);

        Tile t = Load(in);
        Tile hashed = Fmix32(t ^ shifted);
        Tile masked = (hashed & 0xFFFF) | (hashed >> 16);
        Tile masked_signed = masked.AsType(i32);
        Store(out, Select(masked_signed >= 0, masked_signed, 0));
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @bitwise_ops(
    CHECK-SAME:    %[[PID:arg[0-9]+]]: i32, %[[IN:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>)
    CHECK-SAME:    iteration_bounds = array<i64: 4>

    // Scalar hash: unsigned literals are emitted as their i32 bit pattern.
    CHECK:         %[[SEED:.*]] = arith.constant -1640531527 : i32
    CHECK:         %[[H0:.*]] = arith.xori %[[PID]], %[[SEED]] : i32
    CHECK:         %[[SHR0:.*]] = arith.shrui %[[H0]], %{{.*}} : i32
    CHECK:         %[[H1:.*]] = arith.xori %[[H0]], %[[SHR0]] : i32
    CHECK:         arith.muli %[[H1]], %{{.*}} : i32
    CHECK:         arith.muli %{{.*}}, %{{.*}} : i32
    CHECK:         %[[STREAM:.*]] = arith.xori %{{.*}}, %{{.*}} : i32
    CHECK:         %[[SHL:.*]] = arith.shli %[[STREAM]], %{{.*}} : i32
    CHECK:         %[[AND:.*]] = arith.andi %[[STREAM]], %{{.*}} : i32
    CHECK:         %[[SHIFTED:.*]] = arith.ori %[[SHL]], %[[AND]] : i32

    // Tile hash: the Scalar is splat once, then the same op sequence follows.
    CHECK:         %[[T:.*]] = vector.load %[[IN]]
    CHECK:         %[[S:.*]] = vector.broadcast %[[SHIFTED]] : i32 to vector<32x128xi32>
    CHECK:         %[[TX:.*]] = arith.xori %[[T]], %[[S]] : vector<32x128xi32>
    CHECK:         arith.shrui %[[TX]], %{{.*}} : vector<32x128xi32>
    CHECK:         arith.muli %{{.*}}, %{{.*}} : vector<32x128xi32>
    CHECK:         arith.muli %{{.*}}, %{{.*}} : vector<32x128xi32>
    CHECK:         %[[HASHED:.*]] = arith.xori %{{.*}}, %{{.*}} : vector<32x128xi32>
    CHECK:         %[[MASK:.*]] = arith.constant dense<65535> : vector<32x128xi32>
    CHECK:         %[[LO:.*]] = arith.andi %[[HASHED]], %[[MASK]] : vector<32x128xi32>
    CHECK:         %[[HI:.*]] = arith.shrui %[[HASHED]], %{{.*}} : vector<32x128xi32>
    CHECK:         %[[MASKED:.*]] = arith.ori %[[LO]], %[[HI]] : vector<32x128xi32>
    CHECK:         %[[GE:.*]] = arith.cmpi sge, %[[MASKED]], %{{.*}} : vector<32x128xi32>
    CHECK:         %[[RES:.*]] = arith.select %[[GE]], %[[MASKED]], %{{.*}} : vector<32x128xi1>, vector<32x128xi32>
    CHECK:         tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[RES]]
  )"));
}

TEST(KilnTest, TileScalarSplat) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "tile_scalar_splat", .grid = {1}}, InSpec{f32(32, 128)},
      OutSpec{i32(32, 128)}, [](VmemRef float_in, VmemRef out) {
        Tile float_tile = Load(float_in);
        Scalar int_scalar = I32(42);

        // Verify 0-D tile properties when splatted from a scalar.
        Tile zero_dim_tile = Splat(int_scalar, {});
        EXPECT_EQ(zero_dim_tile.rank(), 0);
        EXPECT_THAT(zero_dim_tile.dims(), IsEmpty());
        EXPECT_EQ(zero_dim_tile.dtype(), i32);
        EXPECT_EQ(zero_dim_tile.shape(), i32());

        // Verify Tile::Splat broadcasts to the tile's dimensions while
        // preserving the scalar's dtype.
        Tile splatted_int_tile = float_tile.Splat(int_scalar);
        EXPECT_EQ(splatted_int_tile.shape(), i32(32, 128));

        Store(out, splatted_int_tile);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @tile_scalar_splat(
    CHECK-SAME:    %{{.*}}: i32, %[[FLOAT_IN:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>)
    CHECK:         %[[INT_SCALAR:.*]] = arith.constant 42 : i32
    CHECK:         vector.broadcast %[[INT_SCALAR]] : i32 to vector<i32>
    CHECK:         %[[SPLATTED:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[SPLATTED]]
  )"));
}

TEST(KilnTest, TileScalarArithmetic) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "tile_scalar_arith", .grid = {2}}, InSpec{f32(32, 128)},
      InSpec{i32(32, 128)}, OutSpec{f32(32, 128)},
      [](VmemRef float_in, VmemRef int_in, VmemRef out) {
        Tile float_tile = Load(float_in);
        Tile int_tile = Load(int_in);

        Scalar program_id = ProgramId(0);
        Scalar float_scalar = F32(1.5);
        Scalar int_scalar = I32(42);

        Tile sum = float_tile + float_scalar;
        Tile diff = float_scalar - float_tile;
        Tile product = float_tile * program_id.ToF32();
        Tile quotient = float_scalar / float_tile;
        Tile max_tile = Max(float_tile, float_scalar);
        Tile min_tile = Min(float_scalar, float_tile);

        Tile tile_mod_scalar = int_tile % int_scalar;
        Tile scalar_mod_tile = int_scalar % int_tile;

        Store(out, sum + diff + product + quotient + max_tile + min_tile +
                       tile_mod_scalar.ToF32() + scalar_mod_tile.ToF32());
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @tile_scalar_arith(
    CHECK-SAME:    %[[PID:arg[0-9]+]]: i32, %[[FLOAT_IN:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>, %[[INT_IN:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>)
    CHECK-SAME:    iteration_bounds = array<i64: 2>
    CHECK:         %[[FLOAT_TILE:.*]] = vector.load %[[FLOAT_IN]]
    CHECK:         %[[INT_TILE:.*]] = vector.load %[[INT_IN]]
    CHECK:         %[[FLOAT_SCALAR:.*]] = arith.constant 1.500000e+00 : f32
    CHECK:         %[[INT_SCALAR:.*]] = arith.constant 42 : i32
    CHECK:         %[[FLOAT_SPLAT:.*]] = vector.broadcast %[[FLOAT_SCALAR]] : f32 to vector<32x128xf32>
    CHECK:         arith.addf %[[FLOAT_TILE]], %[[FLOAT_SPLAT]] : vector<32x128xf32>
    CHECK:         arith.subf %{{.*}}, %[[FLOAT_TILE]] : vector<32x128xf32>
    CHECK:         %[[PID_F32:.*]] = arith.sitofp %[[PID]] : i32 to f32
    CHECK:         %[[PID_SPLAT:.*]] = vector.broadcast %[[PID_F32]] : f32 to vector<32x128xf32>
    CHECK:         arith.mulf %[[FLOAT_TILE]], %[[PID_SPLAT]] : vector<32x128xf32>
    CHECK:         arith.divf %{{.*}}, %[[FLOAT_TILE]] : vector<32x128xf32>
    CHECK:         arith.maximumf %[[FLOAT_TILE]], %{{.*}} : vector<32x128xf32>
    CHECK:         arith.minimumf %{{.*}}, %[[FLOAT_TILE]] : vector<32x128xf32>
    CHECK:         %[[INT_SPLAT_RHS:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         arith.remsi %[[INT_TILE]], %[[INT_SPLAT_RHS]] : vector<32x128xi32>
    CHECK:         %[[INT_SPLAT_LHS:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         arith.remsi %[[INT_SPLAT_LHS]], %[[INT_TILE]] : vector<32x128xi32>
    CHECK:         tpu.vector_store %[[OUT]]
  )"));
}

TEST(KilnTest, TileScalarBitwise) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "tile_scalar_bitwise", .grid = {1}},
      InSpec{i32(32, 128)}, OutSpec{i32(32, 128)},
      [](VmemRef int_in, VmemRef out) {
        Tile int_tile = Load(int_in);
        Scalar int_scalar = I32(42);

        Tile bitwise_xor = int_tile ^ int_scalar;
        Tile bitwise_or = int_scalar | int_tile;
        Tile bitwise_and = int_tile & int_scalar;
        Tile tile_shl_scalar = int_tile << int_scalar;
        Tile scalar_shl_tile = int_scalar << int_tile;
        Tile tile_shr_scalar = int_tile >> int_scalar;
        Tile scalar_shr_tile = int_scalar >> int_tile;

        Store(out, bitwise_xor + bitwise_or + bitwise_and + tile_shl_scalar +
                       scalar_shl_tile + tile_shr_scalar + scalar_shr_tile);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @tile_scalar_bitwise(
    CHECK-SAME:    %{{.*}}: i32, %[[INT_IN:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>)
    CHECK:         %[[INT_TILE:.*]] = vector.load %[[INT_IN]]
    CHECK:         %[[INT_SCALAR:.*]] = arith.constant 42 : i32
    CHECK:         %[[XOR_SPLAT:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         arith.xori %[[INT_TILE]], %[[XOR_SPLAT]] : vector<32x128xi32>
    CHECK:         %[[OR_SPLAT:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         arith.ori %[[INT_TILE]], %[[OR_SPLAT]] : vector<32x128xi32>
    CHECK:         %[[AND_SPLAT:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         arith.andi %[[INT_TILE]], %[[AND_SPLAT]] : vector<32x128xi32>
    CHECK:         %[[SHL_RHS_SPLAT:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         arith.shli %[[INT_TILE]], %[[SHL_RHS_SPLAT]] : vector<32x128xi32>
    CHECK:         %[[SHL_LHS_SPLAT:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         arith.shli %[[SHL_LHS_SPLAT]], %[[INT_TILE]] : vector<32x128xi32>
    CHECK:         %[[SHR_RHS_SPLAT:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         arith.shrsi %[[INT_TILE]], %[[SHR_RHS_SPLAT]] : vector<32x128xi32>
    CHECK:         %[[SHR_LHS_SPLAT:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         arith.shrsi %[[SHR_LHS_SPLAT]], %[[INT_TILE]] : vector<32x128xi32>
    CHECK:         tpu.vector_store %[[OUT]]
  )"));
}

TEST(KilnTest, TileScalarComparisonAndSelect) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "tile_scalar_cmp_select", .grid = {1}},
      InSpec{f32(32, 128)}, InSpec{i32(32, 128)}, OutSpec{f32(32, 128)},
      [](VmemRef float_in, VmemRef int_in, VmemRef out) {
        Tile float_tile = Load(float_in);
        Tile int_tile = Load(int_in);

        Scalar float_scalar = F32(1.5);
        Scalar int_scalar = I32(42);

        Tile gt_mask = float_tile > float_scalar;
        Tile le_mask = float_scalar <= float_tile;
        Tile eq_mask = int_tile == int_scalar;
        Tile ne_mask = int_scalar != int_tile;

        Tile select_tile_scalar = Select(gt_mask, float_tile, float_scalar);
        Tile select_scalar_tile = Select(le_mask, float_scalar, float_tile);
        Tile select_scalar_literal = Select(eq_mask, float_scalar, 0.0);
        Tile select_scalar_scalar =
            Select(ne_mask, float_scalar, float_scalar * 2.0);
        Tile select_literal_scalar = Select(eq_mask, 0.0, float_scalar);

        Store(out, select_tile_scalar + select_scalar_tile +
                       select_scalar_literal + select_scalar_scalar +
                       select_literal_scalar);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @tile_scalar_cmp_select(
    CHECK-SAME:    %{{.*}}: i32, %[[FLOAT_IN:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>, %[[INT_IN:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[FLOAT_TILE:.*]] = vector.load %[[FLOAT_IN]]
    CHECK:         %[[INT_TILE:.*]] = vector.load %[[INT_IN]]
    CHECK:         %[[FLOAT_SCALAR:.*]] = arith.constant 1.500000e+00 : f32
    CHECK:         %[[INT_SCALAR:.*]] = arith.constant 42 : i32
    CHECK:         %[[GT_SPLAT:.*]] = vector.broadcast %[[FLOAT_SCALAR]] : f32 to vector<32x128xf32>
    CHECK:         %[[GT_MASK:.*]] = arith.cmpf ogt, %[[FLOAT_TILE]], %[[GT_SPLAT]] : vector<32x128xf32>
    CHECK:         %[[LE_SPLAT:.*]] = vector.broadcast %[[FLOAT_SCALAR]] : f32 to vector<32x128xf32>
    CHECK:         %[[LE_MASK:.*]] = arith.cmpf oge, %[[FLOAT_TILE]], %[[LE_SPLAT]] : vector<32x128xf32>
    CHECK:         %[[EQ_SPLAT:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         %[[EQ_MASK:.*]] = arith.cmpi eq, %[[INT_TILE]], %[[EQ_SPLAT]] : vector<32x128xi32>
    CHECK:         %[[NE_SPLAT:.*]] = vector.broadcast %[[INT_SCALAR]] : i32 to vector<32x128xi32>
    CHECK:         %[[NE_MASK:.*]] = arith.cmpi ne, %[[INT_TILE]], %[[NE_SPLAT]] : vector<32x128xi32>
    CHECK:         %[[SEL_TS_SPLAT:.*]] = vector.broadcast %[[FLOAT_SCALAR]] : f32 to vector<32x128xf32>
    CHECK:         arith.select %[[GT_MASK]], %[[FLOAT_TILE]], %[[SEL_TS_SPLAT]] : vector<32x128xi1>, vector<32x128xf32>
    CHECK:         %[[SEL_ST_SPLAT:.*]] = vector.broadcast %[[FLOAT_SCALAR]] : f32 to vector<32x128xf32>
    CHECK:         arith.select %[[LE_MASK]], %[[SEL_ST_SPLAT]], %[[FLOAT_TILE]] : vector<32x128xi1>, vector<32x128xf32>
    CHECK:         %[[SEL_SL_SPLAT:.*]] = vector.broadcast %[[FLOAT_SCALAR]] : f32 to vector<32x128xf32>
    CHECK:         %[[ZERO_SL:.*]] = arith.constant dense<0.000000e+00> : vector<32x128xf32>
    CHECK:         arith.select %[[EQ_MASK]], %[[SEL_SL_SPLAT]], %[[ZERO_SL]] : vector<32x128xi1>, vector<32x128xf32>
    CHECK:         %[[TWO:.*]] = arith.constant 2.000000e+00 : f32
    CHECK:         %[[SCALED_SCALAR:.*]] = arith.mulf %[[FLOAT_SCALAR]], %[[TWO]] : f32
    CHECK:         %[[SEL_SS_TRUE:.*]] = vector.broadcast %[[FLOAT_SCALAR]] : f32 to vector<32x128xf32>
    CHECK:         %[[SEL_SS_FALSE:.*]] = vector.broadcast %[[SCALED_SCALAR]] : f32 to vector<32x128xf32>
    CHECK:         arith.select %[[NE_MASK]], %[[SEL_SS_TRUE]], %[[SEL_SS_FALSE]] : vector<32x128xi1>, vector<32x128xf32>
    CHECK:         %[[SEL_LS_SPLAT:.*]] = vector.broadcast %[[FLOAT_SCALAR]] : f32 to vector<32x128xf32>
    CHECK:         %[[ZERO_LS:.*]] = arith.constant dense<0.000000e+00> : vector<32x128xf32>
    CHECK:         arith.select %[[EQ_MASK]], %[[ZERO_LS]], %[[SEL_LS_SPLAT]] : vector<32x128xi1>, vector<32x128xf32>
    CHECK:         tpu.vector_store %[[OUT]]
  )"));
}

TEST(KilnTest, ScalarCompoundAssignmentArithmetic) {
  absl::StatusOr<Kernel> kernel =
      CreateKernel(GridSpec{.name = "scalar_compound_arith", .grid = {2, 2}},
                   OutSpec::Smem(f32(1)), [](SmemRef out) {
                     Scalar s = ProgramId(0);
                     Scalar rhs = ProgramId(1);
                     Scalar& s_ref = (s += rhs);
                     EXPECT_EQ(&s_ref, &s);
                     s += 2;
                     s -= rhs;
                     s -= 1;
                     s *= rhs;
                     s *= 3;
                     s /= rhs;
                     s /= 2;
                     s %= rhs;
                     s %= 5;

                     Scalar sf = s.ToF32();
                     Scalar rhs_f = rhs.ToF32();
                     sf += rhs_f;
                     sf += 1.5;
                     sf -= rhs_f;
                     sf -= 0.5;
                     sf *= rhs_f;
                     sf *= 2.0;
                     sf /= rhs_f;
                     sf /= 4.0;

                     Store(out(0), sf);
                   });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @scalar_compound_arith(
    CHECK-SAME: %[[PID0:arg[0-9]+]]: i32, %[[PID1:arg[0-9]+]]: i32,
    CHECK-SAME: %[[OUT:arg[0-9]+]]: memref<1xf32, #tpu.memory_space<smem>>)
    CHECK:      %[[S1:.*]] = arith.addi %[[PID0]], %[[PID1]] : i32
    CHECK:      %[[S2:.*]] = arith.addi %[[S1]], %{{.*}} : i32
    CHECK:      %[[S3:.*]] = arith.subi %[[S2]], %[[PID1]] : i32
    CHECK:      %[[S4:.*]] = arith.subi %[[S3]], %{{.*}} : i32
    CHECK:      %[[S5:.*]] = arith.muli %[[S4]], %[[PID1]] : i32
    CHECK:      %[[S6:.*]] = arith.muli %[[S5]], %{{.*}} : i32
    CHECK:      %[[S7:.*]] = arith.divsi %[[S6]], %[[PID1]] : i32
    CHECK:      %[[S8:.*]] = arith.divsi %[[S7]], %{{.*}} : i32
    CHECK:      %[[S9:.*]] = arith.remsi %[[S8]], %[[PID1]] : i32
    CHECK:      %[[S10:.*]] = arith.remsi %[[S9]], %{{.*}} : i32
    CHECK:      %[[SF0:.*]] = arith.sitofp %[[S10]] : i32 to f32
    CHECK:      %[[RHSF:.*]] = arith.sitofp %[[PID1]] : i32 to f32
    CHECK:      %[[SF1:.*]] = arith.addf %[[SF0]], %[[RHSF]] : f32
    CHECK:      %[[SF2:.*]] = arith.addf %[[SF1]], %{{.*}} : f32
    CHECK:      %[[SF3:.*]] = arith.subf %[[SF2]], %[[RHSF]] : f32
    CHECK:      %[[SF4:.*]] = arith.subf %[[SF3]], %{{.*}} : f32
    CHECK:      %[[SF5:.*]] = arith.mulf %[[SF4]], %[[RHSF]] : f32
    CHECK:      %[[SF6:.*]] = arith.mulf %[[SF5]], %{{.*}} : f32
    CHECK:      %[[SF7:.*]] = arith.divf %[[SF6]], %[[RHSF]] : f32
    CHECK:      %[[SF8:.*]] = arith.divf %[[SF7]], %{{.*}} : f32
    CHECK:      memref.store %[[SF8]], %{{.*}}[]
  )"));
}

TEST(KilnTest, ScalarCompoundAssignmentBitwise) {
  absl::StatusOr<Kernel> kernel =
      CreateKernel(GridSpec{.name = "scalar_compound_bitwise", .grid = {2, 2}},
                   OutSpec::Smem(i32(1)), [](SmemRef out) {
                     Scalar s = ProgramId(0);
                     Scalar rhs = ProgramId(1);
                     s &= rhs;
                     s &= 0x7F;
                     s |= rhs;
                     s |= 0x01;
                     s ^= rhs;
                     s ^= 0x55;
                     s <<= rhs;
                     s <<= 2;
                     s >>= rhs;
                     s >>= 1;
                     Store(out(0), s);
                   });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @scalar_compound_bitwise(
    CHECK-SAME: %[[PID0:arg[0-9]+]]: i32, %[[PID1:arg[0-9]+]]: i32,
    CHECK-SAME: %[[OUT:arg[0-9]+]]: memref<1xi32, #tpu.memory_space<smem>>)
    CHECK:      %[[S1:.*]] = arith.andi %[[PID0]], %[[PID1]] : i32
    CHECK:      %[[S2:.*]] = arith.andi %[[S1]], %{{.*}} : i32
    CHECK:      %[[S3:.*]] = arith.ori %[[S2]], %[[PID1]] : i32
    CHECK:      %[[S4:.*]] = arith.ori %[[S3]], %{{.*}} : i32
    CHECK:      %[[S5:.*]] = arith.xori %[[S4]], %[[PID1]] : i32
    CHECK:      %[[S6:.*]] = arith.xori %[[S5]], %{{.*}} : i32
    CHECK:      %[[S7:.*]] = arith.shli %[[S6]], %[[PID1]] : i32
    CHECK:      %[[S8:.*]] = arith.shli %[[S7]], %{{.*}} : i32
    CHECK:      %[[S9:.*]] = arith.shrsi %[[S8]], %[[PID1]] : i32
    CHECK:      %[[S10:.*]] = arith.shrsi %[[S9]], %{{.*}} : i32
    CHECK:      memref.store %[[S10]], %{{.*}}[]
  )"));
}

TEST(KilnTest, TileFloatCompoundAssignment) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "tile_float_compound_assign", .grid = {2}},
      InSpec{f32(8, 128)}, InSpec{f32(8, 128)}, OutSpec{f32(8, 128)},
      [](VmemRef in0, VmemRef in1, VmemRef out) {
        Tile f = Load(in0);
        Tile rhs = Load(in1);
        Scalar sf = ProgramId(0).ToF32();
        Tile& f_ref = (f += rhs);
        EXPECT_EQ(&f_ref, &f);
        f += sf;
        f += 1.0;
        f -= rhs;
        f -= sf;
        f -= 0.5;
        f *= rhs;
        f *= sf;
        f *= 2.0;
        f /= rhs;
        f /= sf;
        f /= 4.0;
        Store(out, f);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @tile_float_compound_assign(
    CHECK-SAME: %[[PID:arg[0-9]+]]: i32,
    CHECK-SAME: %[[IN0:arg[0-9]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>,
    CHECK-SAME: %[[IN1:arg[0-9]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>,
    CHECK-SAME: %[[OUT:arg[0-9]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>)
    CHECK:      %[[F0:.*]] = vector.load %[[IN0]]
    CHECK:      %[[RHS:.*]] = vector.load %[[IN1]]
    CHECK:      %[[SF:.*]] = arith.sitofp %[[PID]] : i32 to f32
    CHECK:      %[[F1:.*]] = arith.addf %[[F0]], %[[RHS]] : vector<8x128xf32>
    CHECK:      %[[SPLAT:.*]] = vector.broadcast %[[SF]] : f32 to vector<8x128xf32>
    CHECK:      %[[F2:.*]] = arith.addf %[[F1]], %[[SPLAT]] : vector<8x128xf32>
    CHECK:      %[[C1:.*]] = arith.constant dense<1.000000e+00> : vector<8x128xf32>
    CHECK:      %[[F3:.*]] = arith.addf %[[F2]], %[[C1]] : vector<8x128xf32>
    CHECK:      %[[F4:.*]] = arith.subf %[[F3]], %[[RHS]] : vector<8x128xf32>
    CHECK:      %[[F5:.*]] = arith.subf %[[F4]], %{{.*}} : vector<8x128xf32>
    CHECK:      %[[F6:.*]] = arith.subf %[[F5]], %{{.*}} : vector<8x128xf32>
    CHECK:      %[[F7:.*]] = arith.mulf %[[F6]], %[[RHS]] : vector<8x128xf32>
    CHECK:      %[[F8:.*]] = arith.mulf %[[F7]], %{{.*}} : vector<8x128xf32>
    CHECK:      %[[F9:.*]] = arith.mulf %[[F8]], %{{.*}} : vector<8x128xf32>
    CHECK:      %[[F10:.*]] = arith.divf %[[F9]], %[[RHS]] : vector<8x128xf32>
    CHECK:      %[[F11:.*]] = arith.divf %[[F10]], %{{.*}} : vector<8x128xf32>
    CHECK:      %[[F12:.*]] = arith.divf %[[F11]], %{{.*}} : vector<8x128xf32>
    CHECK:      tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[F12]]
  )"));
}

TEST(KilnTest, TileIntCompoundAssignmentArithmetic) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "tile_int_compound_arith", .grid = {2}},
      InSpec{i32(8, 128)}, InSpec{i32(8, 128)}, OutSpec{i32(8, 128)},
      [](VmemRef in0, VmemRef in1, VmemRef out) {
        Tile i = Load(in0);
        Tile rhs = Load(in1);
        Scalar s = ProgramId(0);
        i += rhs;
        i += s;
        i += 1;
        i -= rhs;
        i -= s;
        i -= 1;
        i *= rhs;
        i *= s;
        i *= 3;
        i /= rhs;
        i /= s;
        i /= 2;
        i %= rhs;
        i %= s;
        i %= 7;
        Store(out, i);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @tile_int_compound_arith(
    CHECK-SAME: %[[PID:arg[0-9]+]]: i32,
    CHECK-SAME: %[[IN0:arg[0-9]+]]: memref<8x128xi32, #tpu.memory_space<vmem>>,
    CHECK-SAME: %[[IN1:arg[0-9]+]]: memref<8x128xi32, #tpu.memory_space<vmem>>,
    CHECK-SAME: %[[OUT:arg[0-9]+]]: memref<8x128xi32, #tpu.memory_space<vmem>>)
    CHECK:      %[[I0:.*]] = vector.load %[[IN0]]
    CHECK:      %[[RHS:.*]] = vector.load %[[IN1]]
    CHECK:      %[[I1:.*]] = arith.addi %[[I0]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[SPLAT:.*]] = vector.broadcast %[[PID]] : i32 to vector<8x128xi32>
    CHECK:      %[[I2:.*]] = arith.addi %[[I1]], %[[SPLAT]] : vector<8x128xi32>
    CHECK:      %[[C1:.*]] = arith.constant dense<1> : vector<8x128xi32>
    CHECK:      %[[I3:.*]] = arith.addi %[[I2]], %[[C1]] : vector<8x128xi32>
    CHECK:      %[[I4:.*]] = arith.subi %[[I3]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[I5:.*]] = arith.subi %[[I4]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I6:.*]] = arith.subi %[[I5]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I7:.*]] = arith.muli %[[I6]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[I8:.*]] = arith.muli %[[I7]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I9:.*]] = arith.muli %[[I8]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I10:.*]] = arith.divsi %[[I9]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[I11:.*]] = arith.divsi %[[I10]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I12:.*]] = arith.divsi %[[I11]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I13:.*]] = arith.remsi %[[I12]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[I14:.*]] = arith.remsi %[[I13]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I15:.*]] = arith.remsi %[[I14]], %{{.*}} : vector<8x128xi32>
    CHECK:      tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[I15]]
  )"));
}

TEST(KilnTest, TileCompoundAssignmentBitwise) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "tile_compound_bitwise", .grid = {2}},
      InSpec{i32(8, 128)}, InSpec{i32(8, 128)}, OutSpec{i32(8, 128)},
      [](VmemRef in0, VmemRef in1, VmemRef out) {
        Tile i = Load(in0);
        Tile rhs = Load(in1);
        Scalar s = ProgramId(0);
        i &= rhs;
        i &= s;
        i &= 0xFF;
        i |= rhs;
        i |= s;
        i |= 0x0F;
        i ^= rhs;
        i ^= s;
        i ^= 0x55;
        i <<= rhs;
        i <<= s;
        i <<= 1;
        i >>= rhs;
        i >>= s;
        i >>= 1;
        Store(out, i);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @tile_compound_bitwise(
    CHECK-SAME: %[[PID:arg[0-9]+]]: i32,
    CHECK-SAME: %[[IN0:arg[0-9]+]]: memref<8x128xi32, #tpu.memory_space<vmem>>,
    CHECK-SAME: %[[IN1:arg[0-9]+]]: memref<8x128xi32, #tpu.memory_space<vmem>>,
    CHECK-SAME: %[[OUT:arg[0-9]+]]: memref<8x128xi32, #tpu.memory_space<vmem>>)
    CHECK:      %[[I0:.*]] = vector.load %[[IN0]]
    CHECK:      %[[RHS:.*]] = vector.load %[[IN1]]
    CHECK:      %[[I1:.*]] = arith.andi %[[I0]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[SPLAT:.*]] = vector.broadcast %[[PID]] : i32 to vector<8x128xi32>
    CHECK:      %[[I2:.*]] = arith.andi %[[I1]], %[[SPLAT]] : vector<8x128xi32>
    CHECK:      %[[CFF:.*]] = arith.constant dense<255> : vector<8x128xi32>
    CHECK:      %[[I3:.*]] = arith.andi %[[I2]], %[[CFF]] : vector<8x128xi32>
    CHECK:      %[[I4:.*]] = arith.ori %[[I3]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[I5:.*]] = arith.ori %[[I4]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I6:.*]] = arith.ori %[[I5]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I7:.*]] = arith.xori %[[I6]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[I8:.*]] = arith.xori %[[I7]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I9:.*]] = arith.xori %[[I8]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I10:.*]] = arith.shli %[[I9]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[I11:.*]] = arith.shli %[[I10]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I12:.*]] = arith.shli %[[I11]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I13:.*]] = arith.shrsi %[[I12]], %[[RHS]] : vector<8x128xi32>
    CHECK:      %[[I14:.*]] = arith.shrsi %[[I13]], %{{.*}} : vector<8x128xi32>
    CHECK:      %[[I15:.*]] = arith.shrsi %[[I14]], %{{.*}} : vector<8x128xi32>
    CHECK:      tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[I15]]
  )"));
}

TEST(KilnTest, TileReciprocal) {
  EXPECT_THAT(CreateKernel(
                  GridSpec{.name = "tile_reciprocal", .grid = {1}},
                  InSpec{f32(32, 128)}, OutSpec{f32(32, 128)},
                  [&](VmemRef in, VmemRef out) {
                    Tile t = Load(in);
                    Tile exact_default = Reciprocal(t);
                    Tile exact_explicit = Reciprocal(t, ReciprocalMode::kExact);
                    Tile approx = Reciprocal(t, ReciprocalMode::kApprox);
                    Store(out, exact_default + exact_explicit + approx);
                  }),
              IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @tile_reciprocal(
    CHECK-SAME:    %{{.*}}: i32, %[[IN:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[V:.*]] = vector.load %[[IN]]
    CHECK:         %[[EXACT0:.*]] = tpu.reciprocal %[[V]] {{[{<]}}full_range = false{{[}>]}} : vector<32x128xf32> -> vector<32x128xf32>
    CHECK:         %[[EXACT1:.*]] = tpu.reciprocal %[[V]] {{[{<]}}full_range = false{{[}>]}} : vector<32x128xf32> -> vector<32x128xf32>
    CHECK:         %[[APPROX:.*]] = tpu.reciprocal %[[V]] {{[{<]}}approx = true, full_range = false{{[}>]}} : vector<32x128xf32> -> vector<32x128xf32>
    CHECK:         %[[SUM0:.*]] = arith.addf %[[EXACT0]], %[[EXACT1]] : vector<32x128xf32>
    CHECK:         %[[SUM1:.*]] = arith.addf %[[SUM0]], %[[APPROX]] : vector<32x128xf32>
    CHECK:         tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[SUM1]]
  )"));
}

TEST(KilnTest, RotateGatherExtractBitcastAndMaskedStore) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "rotate_gather_extract_bitcast_store", .grid = {1}},
      InSpec{f32(8, 128)}, OutSpec{i32(1, 128)}, [](VmemRef in, VmemRef out) {
        Scalar step = ProgramId(0);
        Tile rotated = Rotate(Load(in), 8 - (step & 7), /*axis=*/0);
        Tile row0 = rotated.Slice({0, 0}, {1, 128});
        Tile gathered = Gather(row0, Splat(step, {1, 128}), /*axis=*/1);
        Scalar lane_f32 = Extract(gathered, {0, 0});
        Scalar lane_bits = Bitcast(lane_f32, i32);
        Tile row_bits = Bitcast(row0, i32);
        Tile mask = Iota(i32(1, 128), /*axis=*/1) == (step & 127);
        Store(out, row_bits + lane_bits, {.mask = mask});
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @rotate_gather_extract_bitcast_store(
    CHECK-SAME:    %[[STEP:arg[0-9]+]]: i32, %[[IN:arg[0-9]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<1x128xi32, #tpu.memory_space<vmem>>)
    CHECK:         %[[V:.*]] = vector.load %[[IN]]
    CHECK:         %[[C7:.*]] = arith.constant 7 : i32
    CHECK:         %[[LOW:.*]] = arith.andi %[[STEP]], %[[C7]] : i32
    CHECK:         %[[C8:.*]] = arith.constant 8 : i32
    CHECK:         %[[AMOUNT:.*]] = arith.subi %[[C8]], %[[LOW]] : i32
    CHECK:         %[[ROTATED:.*]] = tpu.dynamic_rotate %[[V]] by %[[AMOUNT]] dim 0 : vector<8x128xf32>, i32 -> vector<8x128xf32>
    CHECK:         %[[ROW0:.*]] = vector.extract_strided_slice %[[ROTATED]] offsets = [0, 0], sizes = [1, 128], strides = [1, 1] : vector<8x128xf32> to vector<1x128xf32>
    CHECK:         %[[INDICES:.*]] = vector.broadcast %[[STEP]] : i32 to vector<1x128xi32>
    CHECK:         %[[GATHERED:.*]] = tpu.dynamic_gather %[[ROW0]][%[[INDICES]]] in [1] : vector<1x128xf32>, vector<1x128xi32> -> vector<1x128xf32>
    CHECK:         %[[LANE:.*]] = vector.extract %[[GATHERED]][0, 0] : f32 from vector<1x128xf32>
    CHECK:         %[[LANE_BITS:.*]] = arith.bitcast %[[LANE]] : f32 to i32
    CHECK:         %[[ROW_BITS:.*]] = arith.bitcast %[[ROW0]] : vector<1x128xf32> to vector<1x128xi32>
    CHECK:         %[[IOTA:.*]] = tpu.iota {{[{<]}}dimensions = {{(array<i32: 1>|\[1\])}}{{[}>]}} : vector<1x128xi32>
    CHECK:         %[[C127:.*]] = arith.constant 127 : i32
    CHECK:         %[[LANE_ID:.*]] = arith.andi %[[STEP]], %[[C127]] : i32
    CHECK:         %[[LANE_ID_V:.*]] = vector.broadcast %[[LANE_ID]] : i32 to vector<1x128xi32>
    CHECK:         %[[MASK:.*]] = arith.cmpi eq, %[[IOTA]], %[[LANE_ID_V]] : vector<1x128xi32>
    CHECK:         %[[LANE_BITS_V:.*]] = vector.broadcast %[[LANE_BITS]] : i32 to vector<1x128xi32>
    CHECK:         %[[SUM:.*]] = arith.addi %[[ROW_BITS]], %[[LANE_BITS_V]] : vector<1x128xi32>
    CHECK:         tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[SUM]] masked %[[MASK]]
  )"));
}

TEST(KilnTest, ForLoopWithInductionVarAndBounds) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "for_loop", .grid = {1}}, InSpec{f32(32, 128)},
      OutSpec{f32(32, 128)}, [](VmemRef in, VmemRef out) {
        // Loop with static bounds.
        For(0, 10, [&](Scalar i) {
          EXPECT_TRUE(i.dtype().IsInt());
          EXPECT_FALSE(i.dtype().IsFloat());
          EXPECT_EQ(i.dtype(), i32);
          Scalar i_next = i + 1;
          If(i_next < 5, [&] { Store(out, Load(in)); });
        });

        // Loop with dynamic Scalar bounds.
        Scalar iters = I32(10);
        For(iters, [&](Scalar i) {
          EXPECT_EQ(i.dtype(), i32);
          If(i == 0, [&] { Store(out, Load(in)); });
        });
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @for_loop(
    CHECK-SAME:    %{{.*}}: i32, %[[IN:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>)

    // Static bounds become index constants; the induction variable is exposed to
    // the body as an i32.
    CHECK:         %[[C0:.*]] = arith.constant 0 : index
    CHECK:         %[[C10:.*]] = arith.constant 10 : index
    CHECK:         %[[C1:.*]] = arith.constant 1 : index
    CHECK:         scf.for %[[IV:.*]] = %[[C0]] to %[[C10]] step %[[C1]] {
    CHECK:           %[[I:.*]] = arith.index_cast %[[IV]] : index to i32
    CHECK:           %[[I_NEXT:.*]] = arith.addi %[[I]], %{{.*}} : i32
    CHECK:           %[[LT:.*]] = arith.cmpi slt, %[[I_NEXT]], %{{.*}} : i32
    CHECK:           scf.if %[[LT]] {
    CHECK:             %[[V:.*]] = vector.load %[[IN]]
    CHECK:             tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[V]]
    CHECK:           }
    CHECK:         }

    // A Scalar bound is cast from i32 to index.
    CHECK:         %[[ITERS:.*]] = arith.constant 10 : i32
    CHECK:         %[[UB:.*]] = arith.index_cast %[[ITERS]] : i32 to index
    CHECK:         scf.for %[[IV2:.*]] = %{{.*}} to %[[UB]] step %{{.*}} {
    CHECK:           %[[I2:.*]] = arith.index_cast %[[IV2]] : index to i32
    CHECK:           %[[EQ:.*]] = arith.cmpi eq, %[[I2]], %{{.*}} : i32
    CHECK:           scf.if %[[EQ]] {
    CHECK:             vector.load %[[IN]]
    CHECK:             tpu.vector_store %[[OUT]]
    CHECK:           }
    CHECK:         }
  )"));
}

// Carries a scalar and a tile through four iterations.
TEST(KilnTest, ForLoopWithCarriedState) {
  EXPECT_THAT(CreateKernel(GridSpec{.name = "for_carry", .grid = {1}},
                           InSpec{f32(8, 128)}, OutSpec{f32(8, 128)},
                           [](VmemRef in, VmemRef out) {
                             Scalar s = I32(1);
                             Tile t = Load(in);
                             For(0, 4, 1, {&s, &t}, [&](Scalar) {
                               s = s + 2;
                               t = t + Load(in);
                             });
                             Store(out, t * s.ToF32());
                           }),
              IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @for_carry(
    CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
    CHECK:         %[[IN:.*]] = vector.load
    CHECK:         %[[RES:.*]]:2 = scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[S:.*]] = %[[ONE]], %[[T:.*]] = %[[IN]]) -> (i32, vector<8x128xf32>) {
    CHECK:           %[[S2:.*]] = arith.addi %[[S]], %{{.*}} : i32
    CHECK:           %[[T2:.*]] = arith.addf %[[T]], %{{.*}} : vector<8x128xf32>
    CHECK:           scf.yield %[[S2]], %[[T2]] : i32, vector<8x128xf32>
    CHECK:         }
    CHECK:         arith.sitofp %[[RES]]#0 : i32 to f32
    CHECK:         arith.mulf %[[RES]]#1, %{{.*}} : vector<8x128xf32>
  )"));
}

// An i32 -> u32 swap keeps the MLIR type, so only Kiln can catch it.
TEST(KilnDeathTest, ForLoopRejectsChangedStateDtype) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "for_carry_dtype", .grid = {1}}, InSpec{f32(8, 128)},
          OutSpec{f32(8, 128)},
          [](VmemRef, VmemRef) {
            Scalar s = I32(0);
            EXPECT_DEATH(
                For(0, 4, 1, {&s}, [&](Scalar i) { s = i.AsType(u32); }),
                "For\\(\\) loop variable 0 changed dtype: expected i32, got "
                "u32");
          }),
      IsOk());
}

TEST(KilnTest, ForLoopWithEmptyState) {
  EXPECT_THAT(CreateKernel(GridSpec{.name = "for_empty_carry", .grid = {1}},
                           InSpec{f32(8, 128)}, OutSpec{f32(8, 128)},
                           [](VmemRef in, VmemRef out) {
                             For(0, 4, 1, {},
                                 [&](Scalar) { Store(out, Load(in)); });
                           }),
              IsOkAndMatchesIr(R"(
    CHECK:     scf.for
    CHECK:       tpu.vector_store {{.*}}
    CHECK-NEXT:  }
  )"));
}

TEST(KilnDeathTest, ScalarMismatchedTypesFail) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "mismatched", .grid = {1}}, InSpec{f32(32, 128)},
      InSpec{i32(32, 128)}, OutSpec{f32(32, 128)},
      [](VmemRef f_in, VmemRef i_in, VmemRef out) {
        Scalar s_i = I32(1);
        Scalar s_u = U32(1);
        Scalar s_f = F32(1.0);
        EXPECT_DEATH(s_i + s_f, "\\+ requires operands of the same dtype");
        EXPECT_DEATH(s_i + s_u, "\\+ requires operands of the same dtype");
        EXPECT_DEATH(!s_i, "! requires a bool operand");
        EXPECT_DEATH(If(s_i, [] {}),
                     "If\\(\\) condition must be a bool scalar");
        EXPECT_DEATH(If(
                         I32(0) == I32(1), [&] { return Load(f_in); },
                         [&] { return Load(i_in); }),
                     "If\\(\\) else-branch result 0 changed shape");
        EXPECT_DEATH(
            If(
                I32(0) == I32(1), [&] { return s_i; }, [&] { return s_f; }),
            "If\\(\\) else-branch result 0 changed dtype: expected i32, got "
            "f32");
        EXPECT_DEATH(
            If(
                I32(0) == I32(1), [&] { return std::tuple{s_i, Load(f_in)}; },
                [&] { return std::tuple{s_i, Zeros(f32(8, 128))}; }),
            "If\\(\\) else-branch result 1 changed shape");
        EXPECT_DEATH(Select(s_i, s_i, s_i), "Select\\(\\) mask must be bool");
        EXPECT_DEATH(For(s_f, [](Scalar) {}),
                     "IndexArg requires an integer scalar");

        Store(out, Load(f_in));
      });
  ASSERT_THAT(kernel, IsOk());
}

TEST(KilnDeathTest, TileMismatchedTypesFail) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "mismatched", .grid = {1}}, InSpec{f32(32, 128)},
      InSpec{i32(32, 128)}, InSpec{u32(32, 128)}, OutSpec{f32(32, 128)},
      [](VmemRef f_in, VmemRef i_in, VmemRef u_in, VmemRef out) {
        Tile t_f = Load(f_in);
        Tile t_i = Load(i_in);
        Tile t_u = Load(u_in);
        EXPECT_DEATH(t_f + t_i, "\\+ requires operands of the same dtype");
        EXPECT_DEATH(t_i + t_u, "\\+ requires operands of the same dtype");
        EXPECT_DEATH(static_cast<void>(t_i == t_u),
                     "Comparison requires operands of the same dtype");
        EXPECT_DEATH(Min(t_i, t_u),
                     "Min\\(\\) requires operands of the same dtype");
        EXPECT_DEATH(t_f & t_f, "& requires integer or bool operands");
        EXPECT_DEATH(!t_i, "! requires a bool operand");
        EXPECT_DEATH(Reciprocal(t_i),
                     "Reciprocal\\(\\) requires a floating-point tile");

        Store(out, t_f);
      });
  ASSERT_THAT(kernel, IsOk());
}

TEST(KilnDeathTest, InvalidRefAccessesFail) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "mismatched", .grid = {1}}, InSpec{f32(32, 128)},
      InSpec{i32(32, 128)}, OutSpec{f32(32, 128)},
      [](VmemRef f_in, VmemRef i_in, VmemRef out) {
        Tile t_f = Load(f_in);
        Tile t_i = Load(i_in);
        EXPECT_DEATH(f_in(0, 0, 0), "Too many slice indices");
        EXPECT_DEATH(f_in(0, Slice(0, 0)), "Slice size must be positive");
        EXPECT_DEATH(Load(f_in, {0}, {8, 128}),
                     "Load\\(\\) requires one offset per ref dimension");
        EXPECT_DEATH(Load(f_in, {0, 0}, {8}),
                     "Load\\(\\) requires one size per ref dimension");
        EXPECT_DEATH(Load(f_in, {0, 0}, {0, 128}),
                     "Load\\(\\) size must be positive");
        EXPECT_DEATH(Load(f_in, {24, 0}, {16, 128}),
                     "Load\\(\\) offset \\+ size must not exceed dimension");
        EXPECT_DEATH(Concat({}, 0), "Concat\\(\\) requires at least one tile");
        EXPECT_DEATH(Concat({t_f, t_f}, 2),
                     "Concat\\(\\) axis 2 out of bounds");
        EXPECT_DEATH(Concat({t_f, t_i}, 0),
                     "Concat\\(\\) requires all tiles to have the same dtype");
        EXPECT_DEATH(Concat({t_f, Zeros(f32(32, 128, 1))}, 0),
                     "Concat\\(\\) requires all tiles to have the same rank");
        EXPECT_DEATH(Concat({t_f, Zeros(f32(8, 256))}, 0),
                     "Concat\\(\\) dimension mismatch on axis 1");
        EXPECT_DEATH(Store(out, t_f, {.mask = t_i}),
                     "Masked Store\\(\\) requires an i1 mask tile");

        Store(out, t_f);
      });
  ASSERT_THAT(kernel, IsOk());
}

// Rewrapping a handle as the wrong kind of handle, in the wrong memory space,
// or with a dtype that doesn't match its IR element type fails.
TEST(KilnDeathTest, RewrapHandleWithMismatchedTypeFails) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "rewrap_mismatched", .grid = {1}}, InSpec{i32(32, 128)},
      OutSpec{i32(32, 128)}, [](VmemRef in, VmemRef out) {
        Scalar scalar = I32(1);
        Tile tile = Load(in);
        EXPECT_DEATH(static_cast<void>(Scalar(tile.handle(), i32)),
                     "Scalar should not be a shaped type");
        EXPECT_DEATH(static_cast<void>(Tile(scalar.handle(), i32)),
                     "Tile must be a vector value");
        EXPECT_DEATH(static_cast<void>(Ref(scalar.handle(), i32)),
                     "Ref must be a memref value");
        EXPECT_DEATH(static_cast<void>(Semaphore(in.handle())),
                     "Semaphore must be in semaphore_mem memory space");
        EXPECT_DEATH(static_cast<void>(SmemRef(in.handle(), i32)),
                     "Ref is in .* but its type requires");
        EXPECT_DEATH(static_cast<void>(Scalar(scalar.handle(), f32)),
                     "Scalar dtype .* does not match its IR element type i32");
        EXPECT_DEATH(static_cast<void>(Tile(tile.handle(), f32)),
                     "Tile dtype .* does not match its IR element type i32");
        EXPECT_DEATH(static_cast<void>(VmemRef(in.handle(), f32)),
                     "Ref dtype .* does not match its IR element type i32");

        Store(out, tile);
      });
  ASSERT_THAT(kernel, IsOk());
}

struct DTypePropertiesTestCase {
  DType dtype;
  DType::Kind expected_kind;
  unsigned int bit_width;
  std::string_view str;
  bool is_bool = false;
  bool is_float = false;
  bool is_signed = false;
  bool is_unsigned = false;

  template <typename Sink>
  friend void AbslStringify(Sink& sink, const DTypePropertiesTestCase& tc) {
    sink.Append(tc.str);
  }
};

using DTypePropertiesTest = testing::TestWithParam<DTypePropertiesTestCase>;

TEST_P(DTypePropertiesTest, HasExpectedTypePredicatesAndFormatting) {
  const DTypePropertiesTestCase& tc = GetParam();
  const bool is_int = tc.is_signed || tc.is_unsigned;

  EXPECT_EQ(tc.dtype.kind(), tc.expected_kind);
  EXPECT_EQ(tc.dtype, DType(tc.expected_kind));
  EXPECT_EQ(tc.dtype.IsBool(), tc.is_bool);
  EXPECT_EQ(tc.dtype.IsFloat(), tc.is_float);
  EXPECT_EQ(tc.dtype.IsSigned(), tc.is_signed);
  EXPECT_EQ(tc.dtype.IsUnsigned(), tc.is_unsigned);
  EXPECT_EQ(tc.dtype.IsInt(), is_int);
  EXPECT_EQ(tc.dtype.IsIntOrFloat(), tc.is_float || is_int);
  EXPECT_EQ(tc.dtype.GetIntOrFloatBitWidth(), tc.bit_width);
  EXPECT_EQ(tc.dtype.IsInteger(tc.bit_width), is_int);
  EXPECT_FALSE(tc.dtype.IsInteger(tc.bit_width + 8));
  EXPECT_EQ(tc.dtype.IsSignedInteger(tc.bit_width), tc.is_signed);
  EXPECT_FALSE(tc.dtype.IsSignedInteger(tc.bit_width + 8));
  EXPECT_EQ(tc.dtype.IsUnsignedInteger(tc.bit_width), tc.is_unsigned);
  EXPECT_FALSE(tc.dtype.IsUnsignedInteger(tc.bit_width + 8));
  EXPECT_EQ(tc.dtype.ToString(), tc.str);
  EXPECT_EQ(absl::StrCat(tc.dtype), tc.str);

  std::ostringstream ss;
  ss << tc.dtype;
  EXPECT_EQ(ss.str(), tc.str);
}

INSTANTIATE_TEST_SUITE_P(
    DTypePropertiesTests, DTypePropertiesTest,
    testing::ValuesIn<DTypePropertiesTestCase>({
        {.dtype = bool_,
         .expected_kind = DType::Kind::kBool,
         .bit_width = 1,
         .str = "bool",
         .is_bool = true},
        {.dtype = i8,
         .expected_kind = DType::Kind::kI8,
         .bit_width = 8,
         .str = "i8",
         .is_signed = true},
        {.dtype = i16,
         .expected_kind = DType::Kind::kI16,
         .bit_width = 16,
         .str = "i16",
         .is_signed = true},
        {.dtype = i32,
         .expected_kind = DType::Kind::kI32,
         .bit_width = 32,
         .str = "i32",
         .is_signed = true},
        {.dtype = i64,
         .expected_kind = DType::Kind::kI64,
         .bit_width = 64,
         .str = "i64",
         .is_signed = true},
        {.dtype = u8,
         .expected_kind = DType::Kind::kU8,
         .bit_width = 8,
         .str = "u8",
         .is_unsigned = true},
        {.dtype = u16,
         .expected_kind = DType::Kind::kU16,
         .bit_width = 16,
         .str = "u16",
         .is_unsigned = true},
        {.dtype = u32,
         .expected_kind = DType::Kind::kU32,
         .bit_width = 32,
         .str = "u32",
         .is_unsigned = true},
        {.dtype = u64,
         .expected_kind = DType::Kind::kU64,
         .bit_width = 64,
         .str = "u64",
         .is_unsigned = true},
        {.dtype = f16,
         .expected_kind = DType::Kind::kF16,
         .bit_width = 16,
         .str = "f16",
         .is_float = true},
        {.dtype = bf16,
         .expected_kind = DType::Kind::kBF16,
         .bit_width = 16,
         .str = "bf16",
         .is_float = true},
        {.dtype = f32,
         .expected_kind = DType::Kind::kF32,
         .bit_width = 32,
         .str = "f32",
         .is_float = true},
    }),
    [](const testing::TestParamInfo<DTypePropertiesTest::ParamType>& info) {
      return std::string(info.param.str);
    });

TEST(KilnTest, DTypeInTileAndScalarOps) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "dtype_ops", .grid = {1}}, InSpec{f32(32, 128)},
      OutSpec{f32(32, 128)}, [](VmemRef in, VmemRef out) {
        EXPECT_EQ(in.dtype(), f32);
        EXPECT_EQ(out.dtype(), f32);
        EXPECT_EQ(in.shape(), f32(32, 128));
        EXPECT_EQ(out.shape(), Shape({32, 128}, f32));

        Tile t = Load(in);
        EXPECT_EQ(t.dtype(), f32);
        EXPECT_EQ(t.shape(), f32(32, 128));
        EXPECT_EQ(t.shape().rank(), 2);

        Tile t_bf16 = t.ToBF16();
        EXPECT_EQ(t_bf16.dtype(), bf16);
        EXPECT_EQ(t_bf16.shape(), bf16(32, 128));
        EXPECT_NE(t_bf16.shape(), t.shape());

        Tile t_i32 = t.ToI32();
        EXPECT_EQ(t_i32.dtype(), i32);
        EXPECT_EQ(t_i32.shape(), i32(in.dims()));

        Scalar s = ProgramId(0);
        EXPECT_EQ(s.dtype(), i32);

        Scalar s_f32 = s.AsType(f32);
        EXPECT_EQ(s_f32.dtype(), f32);

        Tile z = Zeros(in.shape());
        EXPECT_EQ(z.dtype(), f32);
        EXPECT_EQ(z.shape(), in.shape());

        Tile f = Full(t.shape(), /*value=*/3.0);
        EXPECT_EQ(f.shape(), f32(32, 128));

        Tile ninf = NInf(f32({32, 128}));
        EXPECT_EQ(ninf.shape(), f32(32, 128));

        Store(out, t_bf16.ToF32());
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @dtype_ops(
    CHECK-SAME:    %[[PID:arg[0-9]+]]: i32, %[[IN:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[T:.*]] = vector.load %[[IN]]
    CHECK:         %[[T_BF16:.*]] = arith.truncf %[[T]] : vector<32x128xf32> to vector<32x128xbf16>
    CHECK:         arith.fptosi %[[T]] : vector<32x128xf32> to vector<32x128xi32>
    CHECK:         arith.sitofp %[[PID]] : i32 to f32
    CHECK:         %[[T_F32:.*]] = arith.extf %[[T_BF16]] : vector<32x128xbf16> to vector<32x128xf32>
    CHECK:         tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[T_F32]]
  )"));
}

TEST(KilnTest, SimplifiedOverloadsAndBounds) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "simplified_ops", .grid = {1}}, InSpec{f32(32, 128)},
      OutSpec{f32(32, 128)}, [](VmemRef in, VmemRef out) {
        Scalar zero = I32(0);
        Scalar ten = I32(10);

        // For with (Scalar, int64_t) - previously unsupported combination.
        For(zero, 10,
            [&](Scalar i) { If(i == 0, [&] { Store(out, Load(in)); }); });

        // For with (int64_t, Scalar).
        For(0, ten,
            [&](Scalar i) { If(i == 5, [&] { Store(out, Load(in)); }); });

        // Bitwise shifts with Literal on LHS: 1 << i, 1024 >> i.
        Scalar shift_val = I32(2);
        Scalar shl = 1 << shift_val;
        Scalar shr = 1024 >> shift_val;
        EXPECT_EQ(shl.dtype(), i32);
        EXPECT_EQ(shr.dtype(), i32);

        // Min/Max with literals on both sides.
        Scalar min1 = Min(shift_val, 1);
        Scalar min2 = Min(1, shift_val);
        Scalar max1 = Max(shift_val, 10);
        Scalar max2 = Max(10, shift_val);
        EXPECT_EQ(min1.dtype(), i32);
        EXPECT_EQ(min2.dtype(), i32);
        EXPECT_EQ(max1.dtype(), i32);
        EXPECT_EQ(max2.dtype(), i32);

        // Select with literals.
        Scalar cond = shift_val == 2;
        Scalar sel1 = Select(cond, shift_val, 0);
        Scalar sel2 = Select(cond, 0, shift_val);
        EXPECT_EQ(sel1.dtype(), i32);
        EXPECT_EQ(sel2.dtype(), i32);

        // Logical ops with literals and on tiles.
        Scalar s_logic = (cond & true) | (false | !cond);
        EXPECT_EQ(s_logic.dtype(), bool_);
        Tile t_cond = Load(in) > 0.0;
        Tile t_logic = (t_cond & true) | (false | !t_cond);
        EXPECT_EQ(t_logic.dtype(), bool_);

        // Slicing with IndexArg and 0-arg operator().
        VmemRef in_full = in();
        EXPECT_EQ(in_full.rank(), 2);
        VmemRef in_slice = in(zero, all);
        VmemRef in_ds = in(0, Slice(zero, 64));
        EXPECT_EQ(in_slice.rank(), 1);
        EXPECT_EQ(in_ds.rank(), 1);
        VmemRef in_2d = in(all, Slice(zero, 64));
        EXPECT_EQ(in_2d.rank(), 2);

        // Tile modulo with Tile and Literal.
        Tile iota = Iota(i32(32, 128), /*axis=*/1);
        Tile mod1 = iota % 4;
        Tile mod2 = 100 % (iota + 1);
        Tile mod3 = mod1 % mod2;
        EXPECT_EQ(mod3.dtype(), i32);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @simplified_ops(
    CHECK-SAME:    %{{.*}}: i32, %[[IN:arg[0-9]+]]: memref<32x128xf32, #tpu.memory_space<vmem>>, %{{.*}}: memref<32x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[ZERO:.*]] = arith.constant 0 : i32
    CHECK:         %[[TEN:.*]] = arith.constant 10 : i32

    // For(Scalar, int64_t): only the Scalar bound needs an index_cast.
    CHECK:         %[[LB:.*]] = arith.index_cast %[[ZERO]] : i32 to index
    CHECK:         %[[C10:.*]] = arith.constant 10 : index
    CHECK:         scf.for %{{.*}} = %[[LB]] to %[[C10]] step %{{.*}} {

    // For(int64_t, Scalar).
    CHECK:         %[[UB:.*]] = arith.index_cast %[[TEN]] : i32 to index
    CHECK:         scf.for %{{.*}} = %{{.*}} to %[[UB]] step %{{.*}} {

    // Literal on the LHS of a shift.
    CHECK:         %[[TWO:.*]] = arith.constant 2 : i32
    CHECK:         %[[ONE:.*]] = arith.constant 1 : i32
    CHECK:         arith.shli %[[ONE]], %[[TWO]] : i32
    CHECK:         %[[C1024:.*]] = arith.constant 1024 : i32
    CHECK:         arith.shrsi %[[C1024]], %[[TWO]] : i32

    // Min/Max/Select with a literal on either side.
    CHECK:         arith.minsi %[[TWO]], %{{.*}} : i32
    CHECK:         arith.minsi %{{.*}}, %[[TWO]] : i32
    CHECK:         arith.maxsi %[[TWO]], %{{.*}} : i32
    CHECK:         arith.maxsi %{{.*}}, %[[TWO]] : i32
    CHECK:         %[[COND:.*]] = arith.cmpi eq, %[[TWO]], %{{.*}} : i32
    CHECK:         arith.select %[[COND]], %[[TWO]], %{{.*}} : i32
    CHECK:         arith.select %[[COND]], %{{.*}}, %[[TWO]] : i32

    // Logical ops with literals and on tiles.
    CHECK:         arith.andi %[[COND]], %{{.*}} : i1
    CHECK:         arith.xori %[[COND]], %{{.*}} : i1
    CHECK:         arith.ori %{{.*}}, %{{.*}} : i1
    CHECK:         %[[T_COND:.*]] = arith.cmpf ogt
    CHECK:         arith.andi %[[T_COND]], %{{.*}} : vector<32x128xi1>
    CHECK:         arith.xori %[[T_COND]], %{{.*}} : vector<32x128xi1>
    CHECK:         arith.ori %{{.*}}, %{{.*}} : vector<32x128xi1>

    // Ref slicing with an IndexArg (dynamic index / dynamic slice start).
    CHECK:         %[[ROW:.*]] = tpu.memref_slice %[[IN]][%[[ZERO]], %{{.*}}] : memref<32x128xf32, #tpu.memory_space<vmem>> -> memref<1x128xf32, #tpu.memory_space<vmem>>
    CHECK:         tpu.memref_squeeze %[[ROW]] : memref<1x128xf32, #tpu.memory_space<vmem>> -> memref<128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[DS:.*]] = tpu.memref_slice %[[IN]][%{{.*}}, %[[ZERO]]] : memref<32x128xf32, #tpu.memory_space<vmem>> -> memref<1x64xf32, #tpu.memory_space<vmem>>
    CHECK:         tpu.memref_squeeze %[[DS]] : memref<1x64xf32, #tpu.memory_space<vmem>> -> memref<64xf32, #tpu.memory_space<vmem>>
    CHECK:         tpu.memref_slice %[[IN]][%{{.*}}, %[[ZERO]]] : memref<32x128xf32, #tpu.memory_space<vmem>> -> memref<32x64xf32, #tpu.memory_space<vmem>>

    // Tile modulo with a Tile or Literal on either side.
    CHECK:         %[[IOTA:.*]] = tpu.iota {{[{<]}}dimensions = {{(array<i32: 1>|\[1\])}}{{[}>]}} : vector<32x128xi32>
    CHECK:         %[[C4:.*]] = arith.constant dense<4> : vector<32x128xi32>
    CHECK:         %[[MOD1:.*]] = arith.remsi %[[IOTA]], %[[C4]] : vector<32x128xi32>
    CHECK:         %[[PLUS1:.*]] = arith.addi %[[IOTA]], %{{.*}} : vector<32x128xi32>
    CHECK:         %[[C100:.*]] = arith.constant dense<100> : vector<32x128xi32>
    CHECK:         %[[MOD2:.*]] = arith.remsi %[[C100]], %[[PLUS1]] : vector<32x128xi32>
    CHECK:         arith.remsi %[[MOD1]], %[[MOD2]] : vector<32x128xi32>
  )"));
}

TEST(KilnTest, UnsignedOperations) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "unsigned_ops", .grid = {1}}, InSpec{u32(32, 128)},
      InSpec{u32(32, 128)}, OutSpec{u32(32, 128)},
      [](VmemRef in_a, VmemRef in_b, VmemRef out) {
        Tile a = Load(in_a);
        Tile b = Load(in_b);
        EXPECT_TRUE(a.dtype().IsUnsigned());
        EXPECT_FALSE(a.dtype().IsSigned());
        EXPECT_TRUE(b.dtype().IsUnsigned());

        // Arithmetic
        Tile div = a / b;
        Tile rem = a % b;
        Tile min_val = Min(a, b);
        Tile max_val = Max(a, b);

        // Shifts: >> on unsigned should be logical right shift (shrui).
        Tile shr = a >> b;

        // Comparisons
        Tile lt = a < b;
        Tile le = a <= b;
        Tile gt = a > b;
        Tile ge = a >= b;
        Tile eq = a == b;
        Tile ne = a != b;

        // Select
        Tile sel = Select(lt, a, b) + Select(le, a, b) + Select(gt, a, b) +
                   Select(ge, a, b) + Select(eq, a, b) + Select(ne, a, b);

        // MaxReduce on unsigned uses MAXUI and 0 init
        Tile max_red = MaxReduce(a, 1);
        Tile red_lane = max_red.Lanes(128);

        // Abs on unsigned is identity
        Tile abs_a = Abs(a);

        // Scalar unsigned
        Scalar s_u = U32(42);
        EXPECT_TRUE(s_u.dtype().IsUnsigned());
        Scalar s_div = s_u / U32(2);
        Scalar s_rem = s_u % U32(5);
        Scalar s_shr = s_u >> U32(1);
        Scalar s_lt = s_u < U32(100);

        Tile s_tile = Splat(s_div + s_rem + s_shr, {32, 128});
        If(s_lt, [&] {
          Store(out, sel + red_lane + div + rem + min_val + max_val + shr +
                         abs_a + s_tile);
        });
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @unsigned_ops(
    CHECK-SAME:    %{{.*}}: i32, %[[A:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>, %[[B:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<32x128xi32, #tpu.memory_space<vmem>>)
    CHECK-DAG:     %[[VA:.*]] = vector.load %[[A]]
    CHECK-DAG:     %[[VB:.*]] = vector.load %[[B]]
    CHECK:         arith.divui %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.remui %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.minui %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.maxui %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.shrui %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.cmpi ult, %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.cmpi ule, %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.cmpi ugt, %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.cmpi uge, %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.cmpi eq, %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.cmpi ne, %[[VA]], %[[VB]] : vector<32x128xi32>
    CHECK:         arith.select %{{.*}}, %[[VA]], %[[VB]] : vector<32x128xi1>, vector<32x128xi32>
    CHECK:         %[[ZERO:.*]] = arith.constant dense<0> : vector<32xi32>
    CHECK:         vector.multi_reduction <maxui>, %[[VA]], %[[ZERO]] [1] : vector<32x128xi32> to vector<32xi32>
    CHECK:         %[[C42:.*]] = arith.constant 42 : i32
    CHECK:         %[[C2:.*]] = arith.constant 2 : i32
    CHECK:         arith.divui %[[C42]], %[[C2]] : i32
    CHECK:         %[[C5:.*]] = arith.constant 5 : i32
    CHECK:         arith.remui %[[C42]], %[[C5]] : i32
    CHECK:         %[[C1:.*]] = arith.constant 1 : i32
    CHECK:         arith.shrui %[[C42]], %[[C1]] : i32
    CHECK:         %[[C100:.*]] = arith.constant 100 : i32
    CHECK:         arith.cmpi ult, %[[C42]], %[[C100]] : i32
  )"));
}

TEST(KilnTest, UnsignedAndSignedCasts) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "unsigned_casts", .grid = {1}}, InSpec{f32(32, 128)},
      InSpec{u8(32, 128)}, InSpec{i8(32, 128)}, OutSpec{f32(32, 128)},
      [](VmemRef in_f, VmemRef in_u8, VmemRef in_i8, VmemRef out) {
        Tile f = Load(in_f);
        Tile u = Load(in_u8);
        Tile i = Load(in_i8);

        // Float to Unsigned vs Signed
        Tile f_to_u32 = f.AsType(u32);
        Tile f_to_i32 = f.AsType(i32);

        // Unsigned vs Signed to Float
        Tile u_to_f = u.AsType(f32);
        Tile i_to_f = i.AsType(f32);

        // Extension: extui vs extsi
        Tile u8_to_u32 = u.AsType(u32);
        Tile i8_to_i32 = i.AsType(i32);

        // Bitcast between same-width int types (identity)
        Tile u_bitcast_i = f_to_u32.Bitcast(i32);
        EXPECT_EQ(u_bitcast_i.dtype(), i32);

        Store(out, f_to_u32.AsType(f32) + f_to_i32.AsType(f32) + u_to_f +
                       i_to_f + u8_to_u32.AsType(f32) + i8_to_i32.AsType(f32));
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @unsigned_casts(
    CHECK:         %[[F:.*]] = vector.load %{{.*}} : memref<32x128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[U8:.*]] = vector.load %{{.*}} : memref<32x128xi8, #tpu.memory_space<vmem>>
    CHECK:         %[[I8:.*]] = vector.load %{{.*}} : memref<32x128xi8, #tpu.memory_space<vmem>>
    CHECK:         arith.fptoui %[[F]] : vector<32x128xf32> to vector<32x128xi32>
    CHECK:         arith.fptosi %[[F]] : vector<32x128xf32> to vector<32x128xi32>
    CHECK:         arith.uitofp %[[U8]] : vector<32x128xi8> to vector<32x128xf32>
    CHECK:         arith.sitofp %[[I8]] : vector<32x128xi8> to vector<32x128xf32>
    CHECK:         arith.extui %[[U8]] : vector<32x128xi8> to vector<32x128xi32>
    CHECK:         arith.extsi %[[I8]] : vector<32x128xi8> to vector<32x128xi32>
  )"));
}

TEST(KilnTest, DynamicMemrefSliceSizesAndAll) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "dynamic_slices"},
      InSpec::Vmem(f32(kDynamic, kDynamic, 128)), OutSpec::Vmem(f32(8, 128)),
      [](VmemRef dyn_in, VmemRef /*vmem_out*/) {
        EXPECT_EQ(dyn_in.memory_space(), MemorySpace::kVmem);
        EXPECT_FALSE(dyn_in.HasStaticShape());
        EXPECT_TRUE(dyn_in.IsDynamicDim(0));
        EXPECT_TRUE(dyn_in.IsDynamicDim(1));
        EXPECT_FALSE(dyn_in.IsDynamicDim(2));

        Scalar batch = dyn_in.Dim(0);
        Scalar rows = dyn_in.Dim(1);
        Scalar static_cols = dyn_in.Dim(2);
        Scalar half_rows = MultipleOf((rows >> 1), 8);
        Scalar aligned_cols = MultipleOf(static_cols, 128);

        // Identity slice on dynamic ref does not emit memref_slice.
        VmemRef full = dyn_in(all, all, all);
        EXPECT_FALSE(full.HasStaticShape());

        // `all` on untiled leading dynamic dim 0 + dynamic slice size on dim 1
        // + `all` on static dim 2.
        VmemRef sub_in = dyn_in(all, Slice(0, half_rows), all);
        EXPECT_TRUE(sub_in.IsDynamicDim(0));
        EXPECT_TRUE(sub_in.IsDynamicDim(1));
        EXPECT_FALSE(sub_in.IsDynamicDim(2));
        EXPECT_EQ(sub_in.rank(), 3);

        // Explicit dynamic slice sizes on all 3 dimensions.
        VmemRef sub_in2 = dyn_in(Slice(0, batch), Slice(0, half_rows),
                                 Slice(0, aligned_cols));
        EXPECT_TRUE(sub_in2.IsDynamicDim(0));
        EXPECT_TRUE(sub_in2.IsDynamicDim(1));
        EXPECT_TRUE(sub_in2.IsDynamicDim(2));
        EXPECT_EQ(sub_in2.rank(), 3);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @dynamic_slices(
    CHECK-SAME:    %[[IN:arg[0-9]+]]: memref<?x?x128xf32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[C0_IDX:.*]] = arith.constant 0 : index
    CHECK:         %[[DIM0:.*]] = memref.dim %[[IN]], %[[C0_IDX]] : memref<?x?x128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[BATCH:.*]] = arith.index_cast %[[DIM0]] : index to i32
    CHECK:         %[[C1_IDX:.*]] = arith.constant 1 : index
    CHECK:         %[[DIM1:.*]] = memref.dim %[[IN]], %[[C1_IDX]] : memref<?x?x128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[ROWS:.*]] = arith.index_cast %[[DIM1]] : index to i32
    CHECK:         %[[STATIC_COLS:.*]] = arith.constant 128 : i32
    CHECK-NOT:     memref.dim
    CHECK:         %[[HALF:.*]] = arith.shrsi %[[ROWS]], %{{.*}} : i32
    CHECK:         %[[HALF_ROWS:.*]] = tpu.assume_multiple %[[HALF]], 8 : i32
    CHECK:         %[[ALIGNED_COLS:.*]] = tpu.assume_multiple %[[STATIC_COLS]], 128 : i32
    CHECK:         %[[SLICE0_DIM0:.*]] = memref.dim %[[IN]], %{{.*}} : memref<?x?x128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[SLICE0_DYN0:.*]] = arith.index_cast %[[SLICE0_DIM0]] : index to i32
    CHECK:         tpu.memref_slice %[[IN]][%{{.*}}, %{{.*}}, %{{.*}}] <%[[SLICE0_DYN0]], %[[HALF_ROWS]]> : memref<?x?x128xf32, #tpu.memory_space<vmem>> -> memref<?x?x128xf32, #tpu.memory_space<vmem>>
    CHECK:         tpu.memref_slice %[[IN]][%{{.*}}, %{{.*}}, %{{.*}}] <%[[BATCH]], %[[HALF_ROWS]], %[[ALIGNED_COLS]]> : memref<?x?x128xf32, #tpu.memory_space<vmem>> -> memref<?x?x?xf32, #tpu.memory_space<vmem>>
    CHECK-NOT:     tpu.memref_slice
  )"));
}

TEST(KilnTest, SteppedForScopedAllocaAndUnsignedBounds) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "stepped_for_alloca"}, InSpec::Vmem(f32(kDynamic, 128)),
      OutSpec::Vmem(f32(8, 128)), [](VmemRef dyn_in, VmemRef vmem_out) {
        SmemRef local_smem = AllocaSmem(i32(1));
        SmemRef scalar_smem = AllocaSmem(i32());
        EXPECT_EQ(local_smem.memory_space(), MemorySpace::kSmem);
        EXPECT_TRUE(local_smem.HasStaticShape());
        EXPECT_EQ(scalar_smem.rank(), 0);
        EXPECT_EQ(scalar_smem.shape(), i32());

        Scalar rows = dyn_in.Dim(0);
        For(0, rows, 8, [&](Scalar r) {
          Scalar aligned_r = MultipleOf(r, 8);
          RunScoped([&] {
            VmemRef scratch_tile = AllocaVmem(f32(8, 128));
            EXPECT_EQ(scratch_tile.memory_space(), MemorySpace::kVmem);
            VmemRef tile_in = dyn_in(Slice(aligned_r, 8), all);
            EXPECT_TRUE(tile_in.HasStaticShape());
            Store(scratch_tile, Load(tile_in));
            Store(vmem_out, Load(scratch_tile));
          });
        });

        For(U32(0), U32(8), U32(4),
            [&](Scalar idx) { Store(local_smem(0), idx); });
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @stepped_for_alloca(
    CHECK-SAME:    %[[IN:arg[0-9]+]]: memref<?x128xf32, #tpu.memory_space<vmem>>, %[[OUT:arg[0-9]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[SMEM:.*]] = memref.alloca() : memref<1xi32, #tpu.memory_space<smem>>
    CHECK:         %[[DIM0:.*]] = memref.dim %[[IN]], %{{.*}} : memref<?x128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[ROWS:.*]] = arith.index_cast %[[DIM0]] : index to i32
    CHECK:         %[[LB:.*]] = arith.constant 0 : index
    CHECK:         %[[UB:.*]] = arith.index_cast %[[ROWS]] : i32 to index
    CHECK:         %[[STEP:.*]] = arith.constant 8 : index
    CHECK:         scf.for %[[IV:.*]] = %[[LB]] to %[[UB]] step %[[STEP]] {
    CHECK:           %[[R:.*]] = arith.index_cast %[[IV]] : index to i32
    CHECK:           %[[ALIGNED_R:.*]] = tpu.assume_multiple %[[R]], 8 : i32
    CHECK:           "tpu.region"() ({
    CHECK:             %[[SCRATCH:.*]] = memref.alloca() : memref<8x128xf32, #tpu.memory_space<vmem>>
    CHECK:             %[[TILE_IN:.*]] = tpu.memref_slice %[[IN]][%[[ALIGNED_R]], %{{.*}}] : memref<?x128xf32, #tpu.memory_space<vmem>> -> memref<8x128xf32, #tpu.memory_space<vmem>>
    CHECK:             %[[V:.*]] = vector.load %[[TILE_IN]]
    CHECK:             tpu.vector_store %[[SCRATCH]][%{{.*}}, %{{.*}}], %[[V]]
    CHECK:             %[[V2:.*]] = vector.load %[[SCRATCH]]
    CHECK:             tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[V2]]
    CHECK:             tpu.yield
    CHECK:           }) : () -> ()
    CHECK:         }
    CHECK:         %[[ULB:.*]] = arith.index_castui %{{.*}} : i32 to index
    CHECK:         %[[UUB:.*]] = arith.index_castui %{{.*}} : i32 to index
    CHECK:         %[[USTEP:.*]] = arith.index_castui %{{.*}} : i32 to index
    CHECK:         scf.for %{{.*}} = %[[ULB]] to %[[UUB]] step %[[USTEP]] {
  )"));
}

TEST(KilnDeathTest, DynamicShapeSliceAndAllocaValidationErrors) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "validation_errors"}, InSpec::Vmem(f32(kDynamic, 128)),
      OutSpec::Vmem(f32(8, 128)), [](VmemRef dyn_in, VmemRef vmem_out) {
        Scalar rows = dyn_in.Dim(0);
        EXPECT_DEATH(static_cast<void>(Load(dyn_in)),
                     "Load\\(\\) requires a Ref with a static shape");
        EXPECT_DEATH(
            Store(dyn_in, Load(vmem_out)),
            "Store\\(\\) of a Tile requires a Ref with a static shape");
        EXPECT_DEATH(static_cast<void>(dyn_in.IsDynamicDim(-1)),
                     "Dimension axis must be non-negative");
        EXPECT_DEATH(static_cast<void>(dyn_in.IsDynamicDim(2)),
                     "Dimension axis 2 out of bounds for rank 2");
        EXPECT_DEATH(static_cast<void>(dyn_in.Dim(2)),
                     "Dimension axis 2 out of bounds for rank 2");
        EXPECT_DEATH(static_cast<void>(MultipleOf(F32(1.0), 8)),
                     "MultipleOf\\(\\) requires an integer scalar");
        EXPECT_DEATH(static_cast<void>(MultipleOf(rows, 0)),
                     "MultipleOf\\(\\) multiple must be positive");
        EXPECT_DEATH(static_cast<void>(dyn_in(Slice(0, kDynamic), all)),
                     "Slice size cannot be kDynamic");
        EXPECT_DEATH(static_cast<void>(dyn_in(Slice(0, I32(0)), all)),
                     "Slice size must be positive");
        EXPECT_DEATH(static_cast<void>(dyn_in(Slice(I32(-1), 8), all)),
                     "Slice offset must be non-negative");
        EXPECT_DEATH(static_cast<void>(dyn_in(Slice(0, 1LL << 40), all)),
                     "Slice size exceeds int32_t max");
        EXPECT_DEATH(static_cast<void>(dyn_in(Slice(1LL << 40, 8), all)),
                     "Slice offset exceeds int32_t max");
        EXPECT_DEATH(static_cast<void>(dyn_in(Slice(0, U32(0x80000000u)), all)),
                     "Slice size exceeds int32_t max");
        EXPECT_DEATH(static_cast<void>(dyn_in(
                         all, Slice(std::numeric_limits<int32_t>::max(), 8))),
                     "Slice offset \\+ size must not exceed dimension size");
        EXPECT_DEATH(For(0, 16, 0, [](Scalar) {}),
                     "Loop step must be positive");
        EXPECT_DEATH(For(0, 16, I32(0), [](Scalar) {}),
                     "Loop step must be positive");
        EXPECT_DEATH(static_cast<void>(AllocaSmem(i32(0))),
                     "AllocaSmem\\(\\) requires static positive dimensions");
        EXPECT_DEATH(static_cast<void>(AllocaSmem(bf16())),
                     "AllocaSmem\\(\\) requires a 32-bit element type");
        EXPECT_DEATH(static_cast<void>(AllocaSmem(i16(1))),
                     "AllocaSmem\\(\\) requires a 32-bit element type");
        EXPECT_DEATH(static_cast<void>(AllocaVmem(f32(0, 128))),
                     "AllocaVmem\\(\\) requires static positive dimensions");
        EXPECT_DEATH(static_cast<void>(AllocaVmem(f32())),
                     "AllocaVmem\\(\\) requires at least a 1D shape");
        EXPECT_DEATH(static_cast<void>(AllocaVmem(bool_(8, 128))),
                     "AllocaVmem\\(\\) does not support bool");
        EXPECT_DEATH(static_cast<void>(AllocaVmem(i64(8, 128))),
                     "AllocaVmem\\(\\) does not support bool \\(i1\\) or "
                     "64-bit element types");
      });
  ASSERT_THAT(kernel, IsOk());

  // Verify BuilderScope::~BuilderScope() restores tls_builder_scope to nullptr
  // after BuildKernel() completes.
  EXPECT_DEATH(static_cast<void>(I32(1)),
               "Kiln operations may only be called inside BuildKernel");
}

TEST(KilnTest, SemaphoreAndBarrierOperations) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "semaphores", .grid = {1}}, InSpec::Hbm(f32(8, 128)),
      OutSpec::Vmem(f32(8, 128)), [](HbmRef, VmemRef) {
        Scalar dst_dev = (ProgramId(0) + 1) % 2;

        Semaphore dma_sem0 = AllocaDmaSemaphore();
        SemaphoreArray dma_sems = AllocaDmaSemaphore({2});
        Semaphore dma_sem = dma_sems(0);
        Semaphore sync_sem = AllocaSemaphore();
        EXPECT_TRUE(dma_sem0.is_dma());
        EXPECT_EQ(dma_sems.rank(), 1);
        EXPECT_EQ(dma_sems.shape()[0], 2);
        EXPECT_TRUE(dma_sems.is_dma());
        EXPECT_TRUE(dma_sem.is_dma());
        EXPECT_FALSE(sync_sem.is_dma());

        Semaphore barrier_sem = GetBarrierSemaphore();
        EXPECT_FALSE(barrier_sem.is_dma());
        barrier_sem.Signal(1, {.device_id = dst_dev, .core_id = 0});
        barrier_sem.Wait(1);

        sync_sem.Signal(2);
        Scalar count = sync_sem.Read();
        sync_sem.Wait(count);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @semaphores(
    CHECK-SAME:    %[[PID:arg0]]: i32, %[[HBM_IN:arg1]]: memref<8x128xf32, #tpu.memory_space<hbm>>, %[[VMEM_OUT:arg2]]: memref<8x128xf32, #tpu.memory_space<vmem>>)
    CHECK-SAME:    window_params = [{}, {transform_indices = affine_map<(d0) -> (0, 0)>}]
    CHECK:         %[[C1_PID:.*]] = arith.constant 1 : i32
    CHECK:         %[[NEXT_DEV:.*]] = arith.addi %[[PID]], %[[C1_PID]] : i32
    CHECK:         %[[C2_MOD:.*]] = arith.constant 2 : i32
    CHECK:         %[[DST_DEV:.*]] = arith.remsi %[[NEXT_DEV]], %[[C2_MOD]] : i32
    CHECK:         %[[DMA_SEM0:.*]] = tpu.sem_alloc : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[DMA_SEMS:.*]] = tpu.sem_alloc : memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[C0_SLICE:.*]] = arith.constant 0 : i32
    CHECK:         %[[DMA_SLICE:.*]] = tpu.memref_slice %[[DMA_SEMS]][%[[C0_SLICE]]] : memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[DMA_SEM:.*]] = tpu.memref_squeeze %[[DMA_SLICE]] : memref<1x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>> -> memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[SYNC_SEM:.*]] = tpu.sem_alloc : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[BARRIER_SEM:.*]] = tpu.sem_barrier : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[SIG1_AMT:.*]] = arith.constant 1 : i32
    CHECK:         %[[CORE0:.*]] = arith.constant 0 : i32
    CHECK:         tpu.sem_signal %[[BARRIER_SEM]], %[[SIG1_AMT]] device_id %[[DST_DEV]] core_id %[[CORE0]] : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[WAIT1_AMT:.*]] = arith.constant 1 : i32
    CHECK:         tpu.sem_wait %[[BARRIER_SEM]], %[[WAIT1_AMT]] : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[SIG2_AMT:.*]] = arith.constant 2 : i32
    CHECK:         tpu.sem_signal %[[SYNC_SEM]], %[[SIG2_AMT]] : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[COUNT:.*]] = tpu.sem_read %[[SYNC_SEM]] : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>> -> i32
    CHECK:         tpu.sem_wait %[[SYNC_SEM]], %[[COUNT]] : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
  )"));
}

TEST(KilnTest, HbmInSpecWithIndexMapIsRejected) {
  EXPECT_THAT(CreateKernel(
                  GridSpec{.name = "bad_hbm_in", .grid = {1}},
                  BasicBlockSpec<BlockRole::kIn, MemorySpace::kHbm>{
                      f32(8, 128), IndexMap([] { return IndexIndices{0, 0}; })},
                  OutSpec::Vmem(f32(8, 128)), [](HbmRef, VmemRef) {}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("HBM operands do not support index_map")));
}

TEST(KilnTest, HbmOutSpecWithIndexMapIsRejected) {
  EXPECT_THAT(CreateKernel(
                  GridSpec{.name = "bad_hbm_out", .grid = {1}},
                  InSpec::Vmem(f32(8, 128)),
                  BasicBlockSpec<BlockRole::kOut, MemorySpace::kHbm>{
                      f32(8, 128), IndexMap([] { return IndexIndices{0, 0}; })},
                  [](VmemRef, HbmRef) {}),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("HBM operands do not support index_map")));
}

TEST(KilnTest, IndexMapWithoutGridIsRejected) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "bad_grid_free_map"},
          InSpec{f32(8, 128), IndexMap([] { return IndexIndices{0, 0}; })},
          OutSpec::Vmem(f32(8, 128)), [](VmemRef, VmemRef) {}),
      StatusIs(error::kInvalidArgument,
               HasSubstr("index_map windowing requires a non-empty grid")));
}

TEST(KilnDeathTest, HbmRefCannotBeUsedAsVmemRef) {
  EXPECT_THAT(
      CreateKernel(GridSpec{.name = "hbm_as_vmem_errors"},
                   InSpec::Hbm(f32(kDynamic, 128)), OutSpec::Vmem(f32(8, 128)),
                   [](HbmRef hbm_in, VmemRef) {
                     HbmRef hbm_tile = hbm_in(Slice(0, 8), all);
                     const Ref erased_hbm = hbm_tile;
                     EXPECT_EQ(erased_hbm.memory_space(), MemorySpace::kHbm);
                     EXPECT_DEATH(static_cast<void>(erased_hbm.As<VmemRef>()),
                                  "Ref is in HBM but its type requires VMEM");
                   }),
      IsOk());
}

TEST(KilnDeathTest, SemaphoreAllocationRequiresStaticPositiveShape) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "sem_alloc_errors"}, InSpec::Vmem(f32(8, 128)),
          OutSpec::Vmem(f32(8, 128)),
          [](VmemRef, VmemRef) {
            EXPECT_DEATH(static_cast<void>(AllocaDmaSemaphore(Dimensions{})),
                         "AllocaDmaSemaphore\\(shape\\) requires a non-empty "
                         "shape");
            EXPECT_DEATH(static_cast<void>(AllocaSemaphore(Dimensions{})),
                         "AllocaSemaphore\\(shape\\) requires a non-empty "
                         "shape");
            EXPECT_DEATH(static_cast<void>(AllocaDmaSemaphore({0})),
                         "AllocaDmaSemaphore\\(shape\\) requires static "
                         "positive dimensions");
            EXPECT_DEATH(static_cast<void>(AllocaSemaphore({-1})),
                         "AllocaSemaphore\\(shape\\) requires static positive "
                         "dimensions");
          }),
      IsOk());
}

TEST(KilnDeathTest, SemaphoreArrayIndexingIsValidated) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "sem_index_errors"}, InSpec::Vmem(f32(8, 128)),
          OutSpec::Vmem(f32(8, 128)),
          [](VmemRef, VmemRef) {
            SemaphoreArray dma_sems = AllocaDmaSemaphore({2});
            SemaphoreArray reg_sems = AllocaSemaphore({2, 3});
            EXPECT_EQ(reg_sems.rank(), 2);
            EXPECT_FALSE(reg_sems.is_dma());
            EXPECT_DEATH(static_cast<void>(reg_sems(0)),
                         "SemaphoreArray indexing requires exactly 2 indices");
            EXPECT_DEATH(static_cast<void>(dma_sems(0, 0)),
                         "SemaphoreArray indexing requires exactly 1 indices");
            EXPECT_DEATH(static_cast<void>(dma_sems(2)),
                         "Slice offset \\+ size must not exceed "
                         "dimension size");
          }),
      IsOk());
}

TEST(KilnDeathTest, SemaphoreSignalAndWaitAreValidated) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "sem_signal_wait_errors"}, InSpec::Vmem(f32(8, 128)),
          OutSpec::Vmem(f32(8, 128)),
          [](VmemRef, VmemRef) {
            SemaphoreArray dma_sems = AllocaDmaSemaphore({2});
            Semaphore reg_sem = AllocaSemaphore();
            EXPECT_DEATH(
                dma_sems(0).Signal(1),
                "Semaphore::Signal\\(\\) requires a regular semaphore");
            EXPECT_DEATH(dma_sems(0).Wait(1),
                         "Semaphore::Wait\\(\\) requires a regular semaphore");
            EXPECT_DEATH(reg_sem.Signal(0),
                         "Semaphore::Signal\\(\\) amount must be positive");
            EXPECT_DEATH(reg_sem.Wait(0),
                         "Semaphore::Wait\\(\\) amount must be positive");
            EXPECT_DEATH(
                reg_sem.Signal(1, {.device_id = -1}),
                "SemaphoreSignalOptions::device_id must be non-negative");
            EXPECT_DEATH(reg_sem.Signal(I32(1).AsType(i64)),
                         "Semaphore::Signal\\(\\) amount scalar bitwidth must "
                         "be <= 32");
          }),
      IsOk());
}

TEST(KilnTest, DmaOperations) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "dma_ops"}, InSpec::Hbm(f32(8, 128)),
      OutSpec::Vmem(f32(8, 128)), [](HbmRef hbm_in, VmemRef vmem_out) {
        Scalar dev_id = DeviceId();
        Semaphore sem = AllocaDmaSemaphore();
        Semaphore send_sem = AllocaDmaSemaphore();
        Semaphore recv_sem = AllocaDmaSemaphore();

        // Local AsyncCopy (immediate start + Wait).
        AsyncCopy(hbm_in, vmem_out, sem).Wait();

        // Local MakeAsyncCopy with non-default priority.
        AsyncCopyDescriptor local =
            MakeAsyncCopy(vmem_out, hbm_in, sem, {.priority = 1});
        EXPECT_EQ(local.src_ref().memory_space(), MemorySpace::kVmem);
        EXPECT_EQ(local.dst_ref().memory_space(), MemorySpace::kHbm);
        EXPECT_TRUE(local.sem().is_dma());
        EXPECT_EQ(local.options().priority, 1);
        local.Start();
        local.Wait();

        // Remote AsyncRemoteCopy with explicit WaitSend + WaitRecv.
        AsyncRemoteCopyDescriptor remote = AsyncRemoteCopy(
            hbm_in, vmem_out, send_sem, recv_sem, {.device_id = dev_id});
        EXPECT_EQ(remote.src_ref().memory_space(), MemorySpace::kHbm);
        EXPECT_EQ(remote.dst_ref().memory_space(), MemorySpace::kVmem);
        EXPECT_TRUE(remote.send_sem().is_dma());
        EXPECT_TRUE(remote.recv_sem().is_dma());
        EXPECT_TRUE(remote.device_id().has_value());
        EXPECT_FALSE(remote.core_id().has_value());
        remote.WaitSend();
        remote.WaitRecv();

        // Remote MakeAsyncRemoteCopy with both device_id and core_id + Wait.
        AsyncRemoteCopyDescriptor remote2 =
            MakeAsyncRemoteCopy(hbm_in, vmem_out, send_sem, recv_sem,
                                {.device_id = dev_id, .core_id = 0});
        EXPECT_TRUE(remote2.device_id().has_value());
        EXPECT_TRUE(remote2.core_id().has_value());
        remote2.Start();
        remote2.Wait();

        // Local MakeAsyncCopy with a regular semaphore + Semaphore::Wait.
        Semaphore reg_sem = AllocaSemaphore();
        MakeAsyncCopy(hbm_in, vmem_out, reg_sem).Start();
        reg_sem.Wait(1);

        // Remote MakeAsyncRemoteCopy with only core_id and regular semaphores.
        Semaphore reg_send_sem = AllocaSemaphore();
        Semaphore reg_recv_sem = AllocaSemaphore();
        AsyncRemoteCopyDescriptor remote_core_only = MakeAsyncRemoteCopy(
            hbm_in, vmem_out, reg_send_sem, reg_recv_sem, {.core_id = 1});
        EXPECT_FALSE(remote_core_only.device_id().has_value());
        EXPECT_TRUE(remote_core_only.core_id().has_value());
        EXPECT_FALSE(remote_core_only.send_sem().is_dma());
        EXPECT_FALSE(remote_core_only.recv_sem().is_dma());
        remote_core_only.Start();
        reg_send_sem.Wait(1);
        reg_recv_sem.Wait(1);
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @dma_ops(
    CHECK-SAME:    %[[HBM:arg0]]: memref<8x128xf32, #tpu.memory_space<hbm>>, %[[VMEM:arg1]]: memref<8x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[DEV:.*]] = tpu.device_id : i32
    CHECK:         %[[SEM:.*]] = tpu.sem_alloc : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[SEND_SEM:.*]] = tpu.sem_alloc : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[RECV_SEM:.*]] = tpu.sem_alloc : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         tpu.enqueue_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) target_semaphore(%[[SEM]] : {{.*}})
    CHECK:         tpu.wait_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) target_semaphore(%[[SEM]] : {{.*}}) {{[{<]}}wait_target = true{{[}>]}}
    CHECK:         tpu.enqueue_dma source(%[[VMEM]] : {{.*}}) target(%[[HBM]] : {{.*}}) target_semaphore(%[[SEM]] : {{.*}}) {{[{<]}}priority = 1{{( : i32)?}}{{[}>]}}
    CHECK:         tpu.wait_dma source(%[[VMEM]] : {{.*}}) target(%[[HBM]] : {{.*}}) target_semaphore(%[[SEM]] : {{.*}}) {{[{<]}}priority = 1{{( : i32)?}}, wait_target = true{{[}>]}}
    CHECK:         tpu.enqueue_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) source_semaphore(%[[SEND_SEM]] : {{.*}}) target_semaphore(%[[RECV_SEM]] : {{.*}}) device_id(%[[DEV]])
    CHECK:         tpu.wait_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) source_semaphore(%[[SEND_SEM]] : {{.*}}) target_semaphore(%[[RECV_SEM]] : {{.*}}) device_id(%[[DEV]]) {{[{<]}}wait_target = false{{[}>]}}
    CHECK:         tpu.wait_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) source_semaphore(%[[SEND_SEM]] : {{.*}}) target_semaphore(%[[RECV_SEM]] : {{.*}}) device_id(%[[DEV]]) {{[{<]}}wait_target = true{{[}>]}}
    CHECK:         %[[CORE0:.*]] = arith.constant 0 : i32
    CHECK:         tpu.enqueue_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) source_semaphore(%[[SEND_SEM]] : {{.*}}) target_semaphore(%[[RECV_SEM]] : {{.*}}) device_id(%[[DEV]]) core_id(%[[CORE0]])
    CHECK:         tpu.wait_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) source_semaphore(%[[SEND_SEM]] : {{.*}}) target_semaphore(%[[RECV_SEM]] : {{.*}}) device_id(%[[DEV]]) core_id(%[[CORE0]]) {{[{<]}}wait_target = false{{[}>]}}
    CHECK:         tpu.wait_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) source_semaphore(%[[SEND_SEM]] : {{.*}}) target_semaphore(%[[RECV_SEM]] : {{.*}}) device_id(%[[DEV]]) core_id(%[[CORE0]]) {{[{<]}}wait_target = true{{[}>]}}
    CHECK:         %[[REG_SEM:.*]] = tpu.sem_alloc : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         tpu.enqueue_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) target_semaphore(%[[REG_SEM]] : {{.*}})
    CHECK:         %[[WAIT_AMT:.*]] = arith.constant 1 : i32
    CHECK:         tpu.sem_wait %[[REG_SEM]], %[[WAIT_AMT]] : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[REG_SEND_SEM:.*]] = tpu.sem_alloc : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[REG_RECV_SEM:.*]] = tpu.sem_alloc : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[CORE1:.*]] = arith.constant 1 : i32
    CHECK:         tpu.enqueue_dma source(%[[HBM]] : {{.*}}) target(%[[VMEM]] : {{.*}}) source_semaphore(%[[REG_SEND_SEM]] : {{.*}}) target_semaphore(%[[REG_RECV_SEM]] : {{.*}}) core_id(%[[CORE1]])
    CHECK:         %[[SEND_WAIT_AMT:.*]] = arith.constant 1 : i32
    CHECK:         tpu.sem_wait %[[REG_SEND_SEM]], %[[SEND_WAIT_AMT]] : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[RECV_WAIT_AMT:.*]] = arith.constant 1 : i32
    CHECK:         tpu.sem_wait %[[REG_RECV_SEM]], %[[RECV_WAIT_AMT]] : memref<!tpu.semaphore, #tpu.memory_space<semaphore_mem>>
  )"));
}

TEST(KilnTest, SyncCopyScopesItsSemaphore) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "sync_copy"}, InSpec::Hbm(f32(8, 128)),
      OutSpec::Vmem(f32(8, 128)),
      [](HbmRef hbm_in, VmemRef vmem_out) { SyncCopy(hbm_in, vmem_out); });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK:      "tpu.region"() ({
    CHECK-NEXT:   %[[SEM:.*]] = tpu.sem_alloc : memref<!tpu.dma_semaphore
    CHECK-NEXT:   tpu.enqueue_dma {{.*}} target_semaphore(%[[SEM]]
    CHECK-NEXT:   tpu.wait_dma {{.*}} target_semaphore(%[[SEM]]
  )"));
}

TEST(KilnTest, UnboundedDynamicDma) {
  // Unbounded-dynamic HBM <-> VMEM tiled copy loop.
  absl::StatusOr<Kernel> dyn_kernel = CreateKernel(
      GridSpec{.name = "unbounded_dynamic_dma"},
      InSpec::Hbm(f32(kDynamic, 128)), OutSpec::Hbm(f32(kDynamic, 128)),
      ScratchSpec::Vmem(f32(8, 128)),
      [](HbmRef hbm_in, HbmRef hbm_out, VmemRef vmem_buf) {
        Semaphore in_sem = AllocaDmaSemaphore();
        Semaphore out_sem = AllocaDmaSemaphore();
        Scalar rows = hbm_in.Dim(0);
        For(0, rows, 8, [&](Scalar r) {
          Scalar aligned_r = MultipleOf(r, 8);
          HbmRef in_tile = hbm_in(Slice(aligned_r, 8), all);
          HbmRef out_tile = hbm_out(Slice(aligned_r, 8), all);
          AsyncCopy(in_tile, vmem_buf, in_sem).Wait();
          Store(vmem_buf, Load(vmem_buf) + 1.0f);
          AsyncCopy(vmem_buf, out_tile, out_sem).Wait();
        });
      });
  EXPECT_THAT(dyn_kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @unbounded_dynamic_dma(
    CHECK-SAME:    %[[HBM_IN:arg0]]: memref<?x128xf32, #tpu.memory_space<hbm>>, %[[HBM_OUT:arg1]]: memref<?x128xf32, #tpu.memory_space<hbm>>, %[[VMEM_BUF:arg2]]: memref<8x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[IN_SEM:.*]] = tpu.sem_alloc : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[OUT_SEM:.*]] = tpu.sem_alloc : memref<!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:         %[[DIM0:.*]] = memref.dim %[[HBM_IN]], %{{.*}} : memref<?x128xf32, #tpu.memory_space<hbm>>
    CHECK:         %[[ROWS:.*]] = arith.index_cast %[[DIM0]] : index to i32
    CHECK:         scf.for %[[IV:.*]] = %{{.*}} to %{{.*}} step %{{.*}} {
    CHECK:           %[[R:.*]] = arith.index_cast %[[IV]] : index to i32
    CHECK:           %[[ALIGNED_R:.*]] = tpu.assume_multiple %[[R]], 8 : i32
    CHECK:           %[[IN_TILE:.*]] = tpu.memref_slice %[[HBM_IN]][%[[ALIGNED_R]], %{{.*}}] : memref<?x128xf32, #tpu.memory_space<hbm>> -> memref<8x128xf32, #tpu.memory_space<hbm>>
    CHECK:           %[[OUT_TILE:.*]] = tpu.memref_slice %[[HBM_OUT]][%[[ALIGNED_R]], %{{.*}}] : memref<?x128xf32, #tpu.memory_space<hbm>> -> memref<8x128xf32, #tpu.memory_space<hbm>>
    CHECK:           tpu.enqueue_dma source(%[[IN_TILE]] : {{.*}}) target(%[[VMEM_BUF]] : {{.*}}) target_semaphore(%[[IN_SEM]] : {{.*}})
    CHECK:           tpu.wait_dma source(%[[IN_TILE]] : {{.*}}) target(%[[VMEM_BUF]] : {{.*}}) target_semaphore(%[[IN_SEM]] : {{.*}}) {{[{<]}}wait_target = true{{[}>]}}
    CHECK:           %[[V:.*]] = vector.load %[[VMEM_BUF]]
    CHECK:           %[[V_PLUS_1:.*]] = arith.addf %[[V]], %{{.*}} : vector<8x128xf32>
    CHECK:           tpu.vector_store %[[VMEM_BUF]][%{{.*}}, %{{.*}}], %[[V_PLUS_1]]
    CHECK:           tpu.enqueue_dma source(%[[VMEM_BUF]] : {{.*}}) target(%[[OUT_TILE]] : {{.*}}) target_semaphore(%[[OUT_SEM]] : {{.*}})
    CHECK:           tpu.wait_dma source(%[[VMEM_BUF]] : {{.*}}) target(%[[OUT_TILE]] : {{.*}}) target_semaphore(%[[OUT_SEM]] : {{.*}}) {{[{<]}}wait_target = true{{[}>]}}
    CHECK:         }
  )"));
}

TEST(KilnDeathTest, DmaValidationErrors) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "dma_errors"}, InSpec::Hbm(f32(kDynamic, 128)),
      OutSpec::Vmem(f32(8, 128)), [](HbmRef hbm_in, VmemRef vmem_out) {
        SemaphoreArray dma_sems = AllocaDmaSemaphore({2});
        Semaphore reg_sem = AllocaSemaphore();
        HbmRef hbm_tile = hbm_in(Slice(0, 8), all);
        VmemRef vmem_i32 = AllocaVmem(i32(8, 128));
        SmemRef smem_f32 = AllocaSmem(f32(8, 128));

        EXPECT_DEATH(AsyncCopy(hbm_tile, vmem_i32, dma_sems(0)),
                     "DMA source and destination Refs must have matching "
                     "shapes");
        EXPECT_DEATH(AsyncCopy(hbm_in, vmem_out, dma_sems(0)),
                     "DMA source and destination Refs must have matching "
                     "shapes");
        EXPECT_DEATH(
            AsyncCopy(hbm_tile, vmem_out, dma_sems(0), {.priority = -1}),
            "DMA priority must be 0 or 1");
        EXPECT_DEATH(
            AsyncCopy(hbm_tile, vmem_out, dma_sems(0), {.priority = 2}),
            "DMA priority must be 0 or 1");
        EXPECT_DEATH(MakeAsyncCopy(hbm_tile, smem_f32, reg_sem),
                     "Non-DMA semaphores are not supported for DMAs involving "
                     "SMEM");
        EXPECT_DEATH(MakeAsyncCopy(smem_f32, vmem_out, reg_sem),
                     "Non-DMA semaphores are not supported for DMAs involving "
                     "SMEM");
        EXPECT_DEATH(MakeAsyncRemoteCopy(smem_f32, vmem_out, reg_sem, reg_sem,
                                         {.device_id = 0}),
                     "Non-DMA semaphores are not supported for DMAs involving "
                     "SMEM");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, smem_f32, reg_sem, reg_sem,
                                         {.device_id = 0}),
                     "Non-DMA semaphores are not supported for DMAs involving "
                     "SMEM");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, dma_sems(0),
                                         dma_sems(1), {}),
                     "Remote DMA requires device_id or core_id");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, dma_sems(0),
                                         dma_sems(1), {.device_id = -1}),
                     "AsyncRemoteCopyOptions::device_id must be non-negative");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, dma_sems(0),
                                         dma_sems(1), {.core_id = -1}),
                     "AsyncRemoteCopyOptions::core_id must be non-negative");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, dma_sems(0),
                                         dma_sems(1), {.device_id = I32(-1)}),
                     "AsyncRemoteCopyOptions::device_id must be non-negative");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, dma_sems(0),
                                         dma_sems(1), {.core_id = I32(-1)}),
                     "AsyncRemoteCopyOptions::core_id must be non-negative");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, dma_sems(0),
                                         dma_sems(1), {.device_id = 1LL << 40}),
                     "AsyncRemoteCopyOptions::device_id exceeds int32_t max");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, dma_sems(0),
                                         dma_sems(1), {.core_id = 1LL << 40}),
                     "AsyncRemoteCopyOptions::core_id exceeds int32_t max");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, dma_sems(0),
                                         reg_sem, {.device_id = 0}),
                     "DMA source and target semaphores must have the same "
                     "kind");
        EXPECT_DEATH(MakeAsyncCopy(hbm_tile, vmem_out, reg_sem).Wait(),
                     "Wait\\(\\) requires a DMA semaphore");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, reg_sem, reg_sem,
                                         {.device_id = 0})
                         .WaitSend(),
                     "WaitSend\\(\\) requires a DMA semaphore");
        EXPECT_DEATH(MakeAsyncRemoteCopy(vmem_out, vmem_out, reg_sem, reg_sem,
                                         {.device_id = 0})
                         .WaitRecv(),
                     "WaitRecv\\(\\) requires a DMA semaphore");
      });
  ASSERT_THAT(kernel, IsOk());
}

TEST(KilnTest, CanonicalizeFoldsMemRefSliceAndEliminatesDeadOps) {
  absl::StatusOr<Kernel> kernel =
      CreateKernel(GridSpec{.name = "canonicalize_smem", .grid = {4}},
                   ScalarPrefetchSpec{i32(4)}, OutSpec::Smem(i32(4, 8)),
                   [](SmemRef idx, SmemRef out) {
                     Scalar i = ProgramId(0);
                     Scalar v = Load(idx(i));
                     Store(out(i, 0), v);
                   });
  ASSERT_THAT(kernel, IsOk());
  ASSERT_THAT(kernel->Canonicalize(), IsOk());

  EXPECT_THAT(*kernel, MatchesIr(R"(
    CHECK-LABEL: func.func @canonicalize_smem(
    CHECK-SAME:    %[[I:arg[0-9]+]]: i32,
    CHECK-SAME:    %[[IDX:arg[0-9]+]]: memref<4xi32, #tpu.memory_space<smem>>,
    CHECK-SAME:    %[[OUT:arg[0-9]+]]: memref<4x8xi32, #tpu.memory_space<smem>>)
    CHECK-NOT:     tpu.memref_slice
    CHECK-NOT:     tpu.memref_squeeze
    CHECK:         %[[I_IDX:.*]] = arith.index_cast %[[I]] : i32 to index
    CHECK:         %[[V:.*]] = memref.load %[[IDX]][%[[I_IDX]]] : memref<4xi32, #tpu.memory_space<smem>>
    CHECK:         %[[C0:.*]] = arith.constant 0 : index
    CHECK:         memref.store %[[V]], %[[OUT]][%[[I_IDX]], %[[C0]]] : memref<4x8xi32, #tpu.memory_space<smem>>
    CHECK:         return
  )"));
}

TEST(KilnTest, ConstructsShapesFromDTypeCallOperator) {
  Shape scalar_i32 = i32();
  EXPECT_EQ(scalar_i32.rank(), 0);
  EXPECT_THAT(scalar_i32.dims(), IsEmpty());
  EXPECT_EQ(scalar_i32.dtype(), i32);
  EXPECT_EQ(scalar_i32, i32(/*dims=*/{}));
  EXPECT_EQ(scalar_i32, (Shape{/*dims=*/{}, i32}));

  Shape vec_i32 = i32(128);
  EXPECT_EQ(vec_i32.rank(), 1);
  EXPECT_THAT(vec_i32.dims(), ElementsAre(128));
  EXPECT_EQ(vec_i32, i32({128}));

  Shape mat_f32 = f32(8, 128);
  EXPECT_EQ(mat_f32.rank(), 2);
  EXPECT_THAT(mat_f32.dims(), ElementsAre(8, 128));
  EXPECT_EQ(mat_f32.dtype(), f32);
  EXPECT_EQ(mat_f32, f32({8, 128}));
  EXPECT_EQ(mat_f32, (Shape{{8, 128}, f32}));
  EXPECT_NE(mat_f32, bf16(8, 128));
  EXPECT_NE(mat_f32, f32(16, 128));

  EXPECT_EQ(scalar_i32.ToString(), "i32[]");
  EXPECT_EQ(vec_i32.ToString(), "i32[128]");
  EXPECT_EQ(mat_f32.ToString(), "f32[8, 128]");
  EXPECT_EQ(f32(kDynamic, 128).ToString(), "f32[?, 128]");
  EXPECT_EQ(absl::StrCat(mat_f32), "f32[8, 128]");

  std::ostringstream ss;
  ss << mat_f32;
  EXPECT_EQ(ss.str(), "f32[8, 128]");
}

TEST(KilnTest, RefAtSlicesWithAListOfIndexers) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "ref_at", .grid = {1}}, InSpec::Vmem(f32(4, 32, 128)),
      OutSpec::Vmem(f32(8, 128)), [&](VmemRef in, VmemRef out) {
        // The same view as `in(1, Slice(8, 8), all)`.
        const llvm::SmallVector<Indexer, 3> indexers = {1, Slice(8, 8), all};
        VmemRef view = in.At(indexers);
        EXPECT_THAT(view.dims(), ElementsAre(8, 128));
        Store(out, Load(view));
      });
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @ref_at(
    CHECK-SAME:    %{{.*}}: i32, %[[IN:arg[0-9]+]]: memref<4x32x128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[SLICE:.*]] = tpu.memref_slice %[[IN]]{{.*}} -> memref<1x8x128xf32, #tpu.memory_space<vmem>>
    CHECK:         tpu.memref_squeeze %[[SLICE]] : {{.*}} -> memref<8x128xf32, #tpu.memory_space<vmem>>
  )"));
}

struct RefBitcastTestCase {
  std::string_view name;
  Shape from;
  Shape to;
};

using RefBitcastTest = TestWithParam<RefBitcastTestCase>;

TEST_P(RefBitcastTest, ScalesTheSecondMinorDimByTheBitwidthRatio) {
  const RefBitcastTestCase& tc = GetParam();
  EXPECT_THAT(
      CreateKernel(GridSpec{.name = "ref_bitcast"}, InSpec::Vmem(tc.from),
                   [&](VmemRef in) {
                     EXPECT_EQ(in.Bitcast(tc.to.dtype()).shape(), tc.to);
                   }),
      IsOkAndMatchesIr("CHECK: tpu.memref_bitcast"));
}

INSTANTIATE_TEST_SUITE_P(
    KilnTest, RefBitcastTest,
    testing::ValuesIn<RefBitcastTestCase>({
        // Equal bitwidths keep the shape, even of rank one or with dynamic
        // rows.
        {"F32ToI32", f32(8, 128), i32(8, 128)},
        {"F32ToI32Rank1", f32(128), i32(128)},
        {"F32ToI32DynamicRows", f32(kDynamic, 128), i32(kDynamic, 128)},
        // Rows of a narrower dtype pack into fewer rows of a wider one.
        {"U8ToI32", u8(8, 128), i32(2, 128)},
        {"Bf16ToI32", bf16(16, 128), i32(8, 128)},
        {"U8ToBf16", u8(16, 128), bf16(8, 128)},
        // Rows of a wider dtype unpack into more rows of a narrower one.
        {"I32ToU8", i32(2, 128), u8(8, 128)},
        {"I32ToBf16", i32(8, 128), bf16(16, 128)},
        {"Bf16ToU8", bf16(8, 128), u8(16, 128)},
        // Only the second-minor dimension scales.
        {"U8ToI32Rank3", u8(2, 8, 128), i32(2, 2, 128)},
    }),
    [](const TestParamInfo<RefBitcastTestCase>& info) {
      return std::string(info.param.name);
    });

TEST(KilnTest, UntypedRefBitcastPreservesMemorySpace) {
  EXPECT_THAT(CreateKernel(GridSpec{.name = "untyped_ref_bitcast"},
                           InSpec::Vmem(u8(8, 128)),
                           [&](Ref in) {
                             Ref words = in.Bitcast(i32);
                             EXPECT_EQ(words.shape(), i32(2, 128));
                             EXPECT_EQ(words.memory_space(),
                                       MemorySpace::kVmem);
                           }),
              IsOkAndMatchesIr("CHECK: tpu.memref_bitcast"));
}

struct RefBitcastDeathTestCase {
  std::string_view name;
  Shape from;
  DType to;
  std::string error;
};

using RefBitcastDeathTest = TestWithParam<RefBitcastDeathTestCase>;

TEST_P(RefBitcastDeathTest, RejectsInvalidShapesAndDTypes) {
  const RefBitcastDeathTestCase& tc = GetParam();
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "ref_bitcast"}, InSpec::Vmem(tc.from),
          [&](VmemRef in) { EXPECT_DEATH(in.Bitcast(tc.to), tc.error); }),
      IsOk());
}

INSTANTIATE_TEST_SUITE_P(
    KilnTest, RefBitcastDeathTest,
    testing::ValuesIn<RefBitcastDeathTestCase>({
        {"FromBool", bool_(32, 128), i32,
         "does not support bool \\(i1\\) or 64-bit element types"},
        {"ToBool", i32(1, 128), bool_,
         "does not support bool \\(i1\\) or 64-bit element types"},
        {"FromI64", i64(4, 128), i32,
         "does not support bool \\(i1\\) or 64-bit element types"},
        {"ToU64", i32(8, 128), u64,
         "does not support bool \\(i1\\) or 64-bit element types"},
        {"Rank1", u8(128), i32, "rank 2 or more"},
        {"DynamicRows", u8(kDynamic, 128), i32,
         "static second-minor dimension"},
        {"PartialRows", u8(6, 128), i32, "whole number of i32 rows"},
    }),
    [](const TestParamInfo<RefBitcastDeathTestCase>& info) {
      return std::string(info.param.name);
    });

// Copy assignment rebinds the handle and emits no IR; a later `Store` writes
// to the newly bound memref.
TEST(KilnTest, RefCopyAssignmentRebinds) {
  EXPECT_THAT(
      CreateKernel(GridSpec{.name = "ref_rebind", .grid = {1}},
                   InSpec::Vmem(f32(8, 128)), OutSpec::Vmem(f32(8, 128)),
                   ScratchSpec::Vmem(f32(8, 128)),
                   [](VmemRef in, VmemRef out, VmemRef scratch) {
                     VmemRef dst = scratch;
                     dst = out;
                     Store(dst, Load(in));
                   }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @ref_rebind(
    CHECK-SAME:    %{{.*}}: i32, %[[IN:arg[0-9]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>,
    CHECK-SAME:    %[[OUT:arg[0-9]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>,
    CHECK-SAME:    %[[SCRATCH:arg[0-9]+]]: memref<8x128xf32, #tpu.memory_space<vmem>>)
    CHECK:         %[[V:.*]] = vector.load %[[IN]]
    CHECK-NOT:     %[[SCRATCH]]
    CHECK:         tpu.vector_store %[[OUT]][%{{.*}}, %{{.*}}], %[[V]]
    CHECK-NOT:     %[[SCRATCH]]
    CHECK:         return
  )"));
}

// Like Pallas, a grid-free kernel has no grid or window attributes, so that XLA
// copies its VMEM operands in and out whole.
TEST(KilnTest, GridFreeKernelOmitsGridAttributes) {
  EXPECT_THAT(CreateKernel(GridSpec{.name = "grid_free"},
                           InSpec::Hbm(f32(8, 128)), OutSpec::Vmem(f32(8, 128)),
                           [](HbmRef in, VmemRef out) {
                             AsyncCopy(in, out, AllocaDmaSemaphore()).Wait();
                           }),
              IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @grid_free(
    CHECK-NOT:     iteration_bounds
    CHECK-NOT:     dimension_semantics
    CHECK-NOT:     window_params
    CHECK:         tpu.enqueue_dma
  )"));
}

TEST(KilnTest, EmitPipeline) {
  constexpr int64_t kBlock = 128;
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "emit_pipeline_inputs"}, InSpec::Hbm(f32(kDynamic)),
      OutSpec::Hbm(f32(kBlock)), ScratchSpec::Vmem(f32(kBlock)),
      [&](HbmRef in, HbmRef out, VmemRef acc) {
        PipelineOperand input{
            .hbm = in, .block_shape = {kBlock}, .region = [](Scalar step) {
              return BlockRegion{.offsets = {step * kBlock}, .sizes = {kBlock}};
            }};
        Store(acc, Zeros(acc.shape()));
        EmitPipeline(0, in.Dim(0) / kBlock, {std::move(input)},
                     /*outputs=*/{}, [&](const PipelineStep& s) {
                       Store(acc, Load(acc) + Load(s.inputs[0].ref));
                     });
        AsyncCopy(acc, out, AllocaDmaSemaphore()).Wait();
      });

  // Each copy goes from a chunk of `in` into a slot of the two-slot buffer, and
  // the copy of step s + 1 starts before the wait for step s.
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @emit_pipeline_inputs(
    CHECK-SAME:    %[[IN:arg[0-9]+]]: memref<?xf32, #tpu.memory_space<hbm>>, %[[OUT:arg[0-9]+]]: memref<128xf32, #tpu.memory_space<hbm>>, %[[ACC:arg[0-9]+]]: memref<128xf32, #tpu.memory_space<vmem>>
    CHECK:         "tpu.region"() ({
    CHECK:           %[[SLOTS:.*]] = memref.alloca() : memref<256xf32, #tpu.memory_space<vmem>>
    CHECK:           %[[SEMS:.*]] = tpu.sem_alloc : memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:           scf.if
    CHECK-DAG:         %[[FIRST_SRC:.*]] = tpu.memref_slice %[[IN]]
    CHECK-DAG:         %[[FIRST_DST:.*]] = tpu.memref_slice %[[SLOTS]]
    CHECK-DAG:         tpu.memref_slice %[[SEMS]]
    CHECK:             tpu.enqueue_dma source(%[[FIRST_SRC]] : {{.*}}) target(%[[FIRST_DST]] : {{.*}})
    CHECK:             scf.for
    CHECK:               scf.if
    CHECK-DAG:             %[[NEXT_SRC:.*]] = tpu.memref_slice %[[IN]]
    CHECK-DAG:             %[[NEXT_DST:.*]] = tpu.memref_slice %[[SLOTS]]
    CHECK:                 tpu.enqueue_dma source(%[[NEXT_SRC]] : {{.*}}) target(%[[NEXT_DST]] : {{.*}})
    CHECK:               tpu.wait_dma
    CHECK:               %[[SLOT:.*]] = tpu.memref_slice %[[SLOTS]]
    CHECK:               vector.load %[[SLOT]]
    CHECK:               arith.addf
    CHECK:               tpu.vector_store %[[ACC]]
    CHECK:           tpu.yield
    CHECK:         tpu.enqueue_dma source(%[[ACC]] : {{.*}}) target(%[[OUT]] : {{.*}})
  )"));
}

TEST(KilnTest, EmitPipelineWithTwo2dInputs) {
  auto rows = [](Scalar step) {
    return BlockRegion{.offsets = {step * 8, 0}, .sizes = {8, 128}};
  };
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "emit_pipeline_2d"}, InSpec::Hbm(f32(kDynamic, 128)),
      InSpec::Hbm(f32(kDynamic, 128)), OutSpec::Hbm(f32(8, 128)),
      ScratchSpec::Vmem(f32(8, 128)),
      [&](HbmRef a, HbmRef b, HbmRef out, VmemRef acc) {
        Store(acc, Zeros(acc.shape()));
        EmitPipeline(0, a.Dim(0) / 8,
                     {{.hbm = a, .block_shape = {8, 128}, .region = rows},
                      {.hbm = b, .block_shape = {8, 128}, .region = rows}},
                     /*outputs=*/{}, [&](const PipelineStep& s) {
                       Store(acc, Load(acc) + Load(s.inputs[0].ref) *
                                                  Load(s.inputs[1].ref));
                     });
        AsyncCopy(acc, out, AllocaDmaSemaphore()).Wait();
      });

  // Each input has its own `{2, 8, 128}` buffer and semaphores. The copies of
  // both inputs are started together, and both are waited for before the body.
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @emit_pipeline_2d(
    CHECK-SAME:    %[[A:arg[0-9]+]]: memref<?x128xf32, #tpu.memory_space<hbm>>, %[[B:arg[0-9]+]]: memref<?x128xf32, #tpu.memory_space<hbm>>
    CHECK:         "tpu.region"() ({
    CHECK:           %[[A_SLOTS:.*]] = memref.alloca() : memref<2x8x128xf32, #tpu.memory_space<vmem>>
    CHECK:           %[[A_SEMS:.*]] = tpu.sem_alloc : memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:           %[[B_SLOTS:.*]] = memref.alloca() : memref<2x8x128xf32, #tpu.memory_space<vmem>>
    CHECK:           %[[B_SEMS:.*]] = tpu.sem_alloc : memref<2x!tpu.dma_semaphore, #tpu.memory_space<semaphore_mem>>
    CHECK:           scf.if
    CHECK-DAG:         %[[A_SRC:.*]] = tpu.memref_slice %[[A]]
    CHECK-DAG:         tpu.memref_slice %[[A_SLOTS]]
    CHECK-DAG:         tpu.memref_slice %[[A_SEMS]]
    CHECK:             tpu.enqueue_dma source(%[[A_SRC]] : {{.*}})
    CHECK-DAG:         %[[B_SRC:.*]] = tpu.memref_slice %[[B]]
    CHECK-DAG:         tpu.memref_slice %[[B_SLOTS]]
    CHECK-DAG:         tpu.memref_slice %[[B_SEMS]]
    CHECK:             tpu.enqueue_dma source(%[[B_SRC]] : {{.*}})
    CHECK:             scf.for
    CHECK:               scf.if
    CHECK:                 tpu.enqueue_dma
    CHECK:                 tpu.enqueue_dma
    CHECK:               tpu.wait_dma
    CHECK:               tpu.wait_dma
    CHECK:               arith.mulf
    CHECK:               arith.addf
    CHECK:           tpu.yield
  )"));
}

TEST(KilnTest, EmitPipelineWithSqueezedDim) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "emit_pipeline_squeezed"},
      InSpec::Hbm(f32(kDynamic, 8, 128)), OutSpec::Hbm(f32(8, 128)),
      ScratchSpec::Vmem(f32(8, 128)), [&](HbmRef in, HbmRef out, VmemRef acc) {
        PipelineOperand input{.hbm = in,
                              .block_shape = {squeezed, 8, 128},
                              .region = [](Scalar step) {
                                return BlockRegion{.offsets = {step, 0, 0},
                                                   .sizes = {1, 8, 128}};
                              }};
        Store(acc, Zeros(acc.shape()));
        EmitPipeline(0, in.Dim(0), {std::move(input)}, /*outputs=*/{},
                     [&](const PipelineStep& s) {
                       Store(acc, Load(acc) + Load(s.inputs[0].ref));
                     });
        AsyncCopy(acc, out, AllocaDmaSemaphore()).Wait();
      });

  // The slots leave out the squeezed dimension, which each copy indexes away
  // from `in`.
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @emit_pipeline_squeezed(
    CHECK:         memref.alloca() : memref<2x8x128xf32, #tpu.memory_space<vmem>>
    CHECK:         %[[SRC:.*]] = tpu.memref_squeeze {{.*}} -> memref<8x128xf32, #tpu.memory_space<hbm>>
    CHECK:         tpu.enqueue_dma source(%[[SRC]] : {{.*}})
  )"));
}

TEST(KilnTest, EmitPipelineWithSqueezedOutputDim) {
  auto slice = [](Scalar i) {
    return BlockRegion{.offsets = {i, 0, 0}, .sizes = {1, 8, 128}};
  };
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "emit_pipeline_squeezed_output"},
      InSpec::Hbm(f32(kDynamic, 8, 128)), OutSpec::Hbm(f32(kDynamic, 8, 128)),
      [&](HbmRef in, HbmRef out) {
        EmitPipeline(
            0, in.Dim(0),
            {{.hbm = in, .block_shape = {squeezed, 8, 128}, .region = slice}},
            {{.hbm = out, .block_shape = {squeezed, 8, 128}, .region = slice}},
            [&](const PipelineStep& s) {
              Store(s.outputs[0].ref, Load(s.inputs[0].ref) * 2.0);
            });
      });

  // The output slots leave out the squeezed dimension too, and each copy out
  // goes from a slot to a squeezed window of `out`.
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @emit_pipeline_squeezed_output(
    CHECK:         memref.alloca() : memref<2x8x128xf32, #tpu.memory_space<vmem>>
    CHECK:         memref.alloca() : memref<2x8x128xf32, #tpu.memory_space<vmem>>
    CHECK:         tpu.enqueue_dma source(%{{.*}} : memref<8x128xf32, #tpu.memory_space<vmem>>) target(%{{.*}} : memref<8x128xf32, #tpu.memory_space<hbm>>)
  )"));
}

TEST(KilnDeathTest, EmitPipelineRejectsSqueezedMinorDims) {
  auto emit = [](HbmRef hbm, BlockShape block_shape) {
    EmitPipeline(0, 1,
                 {{.hbm = hbm,
                   .block_shape = std::move(block_shape),
                   .region = [](Scalar) { return BlockRegion{}; }}},
                 /*outputs=*/{}, [](const PipelineStep&) {});
  };
  EXPECT_THAT(
      CreateKernel(GridSpec{.name = "emit_pipeline_squeezed_minor_errors"},
                   InSpec::Hbm(f32(128)), InSpec::Hbm(f32(8, 128)),
                   OutSpec::Vmem(f32(8, 128)),
                   [&](HbmRef hbm_1d, HbmRef hbm_2d, VmemRef) {
                     EXPECT_DEATH(emit(hbm_1d, {squeezed}),
                                  "the two minor dimensions can't be squeezed");
                     EXPECT_DEATH(emit(hbm_2d, {squeezed, 128}),
                                  "the two minor dimensions can't be squeezed");
                     EXPECT_DEATH(emit(hbm_2d, {8, squeezed}),
                                  "the two minor dimensions can't be squeezed");
                   }),
      IsOk());
}

TEST(KilnTest, EmitPipelineWithOutputs) {
  constexpr int64_t kBlock = 128;
  auto block = [](Scalar step) {
    return BlockRegion{.offsets = {step * kBlock}, .sizes = {kBlock}};
  };
  // Each output copy goes from an output slot to a chunk of `out`. Step s
  // starts the input copy of step s + 1 before waiting for the output copy of
  // step s - 2, whose slot it reuses; the last two are waited for after the
  // loop.
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "emit_pipeline_io"}, InSpec::Hbm(f32(kDynamic)),
          OutSpec::Hbm(f32(kDynamic)),
          [&](HbmRef in, HbmRef out) {
            EmitPipeline(
                0, in.Dim(0) / kBlock,
                {{.hbm = in, .block_shape = {kBlock}, .region = block}},
                {{.hbm = out, .block_shape = {kBlock}, .region = block}},
                [&](const PipelineStep& s) {
                  Store(s.outputs[0].ref, Load(s.inputs[0].ref) * 2.0);
                });
          }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @emit_pipeline_io(
    CHECK-SAME:    %{{.*}}: memref<?xf32, #tpu.memory_space<hbm>>, %[[OUT:arg[0-9]+]]: memref<?xf32, #tpu.memory_space<hbm>>
    CHECK:         "tpu.region"() ({
    CHECK:           %[[IN_SLOTS:.*]] = memref.alloca() : memref<256xf32, #tpu.memory_space<vmem>>
    CHECK:           tpu.sem_alloc
    CHECK:           %[[OUT_SLOTS:.*]] = memref.alloca() : memref<256xf32, #tpu.memory_space<vmem>>
    CHECK:           %[[OUT_SEMS:.*]] = tpu.sem_alloc
    CHECK:           scf.if
    CHECK:             tpu.enqueue_dma source(%{{.*}} : memref<128xf32, #tpu.memory_space<hbm>>)
    CHECK:             scf.for
    CHECK:               scf.if
    CHECK:                 tpu.enqueue_dma source(%{{.*}} : memref<128xf32, #tpu.memory_space<hbm>>)
    CHECK:               tpu.wait_dma source(%{{.*}} : memref<128xf32, #tpu.memory_space<hbm>>)
    CHECK:               %[[IN_SLOT:.*]] = tpu.memref_slice %[[IN_SLOTS]]
    CHECK:               scf.if
    CHECK-DAG:             %[[REUSE_SRC:.*]] = tpu.memref_slice %[[OUT_SLOTS]]
    CHECK-DAG:             %[[REUSE_DST:.*]] = tpu.memref_slice %[[OUT]]
    CHECK-DAG:             tpu.memref_slice %[[OUT_SEMS]]
    CHECK:                 tpu.wait_dma source(%[[REUSE_SRC]] : {{.*}}) target(%[[REUSE_DST]] : {{.*}})
    CHECK:               %[[OUT_SLOT:.*]] = tpu.memref_slice %[[OUT_SLOTS]]
    CHECK:               vector.load %[[IN_SLOT]]
    CHECK:               arith.mulf
    CHECK:               tpu.vector_store %[[OUT_SLOT]]
    CHECK-DAG:           %[[COPY_SRC:.*]] = tpu.memref_slice %[[OUT_SLOTS]]
    CHECK-DAG:           %[[COPY_DST:.*]] = tpu.memref_slice %[[OUT]]
    CHECK-DAG:           tpu.memref_slice %[[OUT_SEMS]]
    CHECK:               tpu.enqueue_dma source(%[[COPY_SRC]] : {{.*}}) target(%[[COPY_DST]] : {{.*}})
    CHECK:             }
    CHECK:             scf.if
    CHECK:               tpu.memref_slice %[[OUT_SEMS]]
    CHECK:               tpu.wait_dma source({{.*}}vmem>>) target({{.*}}hbm>>)
    CHECK:             }
    CHECK:             tpu.memref_slice %[[OUT_SEMS]]
    CHECK:             tpu.wait_dma source({{.*}}vmem>>) target({{.*}}hbm>>)
    CHECK:           tpu.yield
  )"));
}

TEST(KilnTest, EmitPipelineContraction) {
  auto rows = [](Scalar i) {
    return BlockRegion{.offsets = {i * 8, 0}, .sizes = {8, 128}};
  };
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "pipeline_contraction"}, InSpec::Hbm(f32(kDynamic, 128)),
      OutSpec::Hbm(f32(kDynamic, 128)), [&](HbmRef in, HbmRef out) {
        EmitPipeline(0, in.Dim(0) / 8,
                     {{.hbm = in, .block_shape = {8, 128}, .region = rows}},
                     {{.hbm = out,
                       .block_shape = {8, 128},
                       .block_index = [](Scalar step) { return step / 2; },
                       .region = rows}},
                     [&](const PipelineStep& s) {
                       VmemRef acc = s.outputs[0].ref;
                       If(s.outputs[0].is_first_step,
                          [&] { Store(acc, Zeros(acc.shape())); });
                       Store(acc, Load(acc) + Load(s.inputs[0].ref));
                     });
      });

  // One block index is computed per step and carried to the next. A new block
  // flips the slot and waits for that slot's previous copy out; the body writes
  // the slot, which is copied out on the block's last step. The last two copies
  // are waited for after the loop.
  EXPECT_THAT(kernel, IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @pipeline_contraction(
    CHECK:           memref.alloca() : memref<2x8x128xf32, #tpu.memory_space<vmem>>
    CHECK:           %[[OUT_SLOTS:.*]] = memref.alloca() : memref<2x8x128xf32, #tpu.memory_space<vmem>>
    CHECK:             scf.for {{.*}} iter_args(%[[BLOCK:.*]] = %{{.*}}, %[[SLOT:.*]] = %{{.*}}, %[[CUR:.*]] = %{{.*}}, %{{.*}} = %{{.*}}, %{{.*}} = %{{.*}}) -> (i32, i32, i32, i32, i32)
    CHECK-NOT:           arith.divsi
    CHECK:               %[[NEXT:.*]] = arith.divsi
    CHECK-NOT:           arith.divsi
    CHECK:               %[[CHANGED:.*]] = arith.cmpi ne, %[[CUR]], %[[BLOCK]]
    CHECK:               %[[NEW_SLOT:.*]] = arith.select %[[CHANGED]], %{{.*}}, %[[SLOT]]
    CHECK:               scf.if
    CHECK:                 tpu.wait_dma source({{.*}}vmem>>) target({{.*}}hbm>>)
    CHECK:               tpu.memref_slice %[[OUT_SLOTS]][%[[NEW_SLOT]],
    CHECK:               arith.cmpi ne, %[[NEXT]], %[[CUR]]
    CHECK:               tpu.vector_store
    CHECK:               scf.if
    CHECK:                 tpu.enqueue_dma source({{.*}}vmem>>) target({{.*}}hbm>>)
    CHECK:               scf.yield %[[CUR]], %[[NEW_SLOT]], %[[NEXT]],
    CHECK:             scf.if
    CHECK:               tpu.wait_dma
    CHECK:             tpu.wait_dma
  )"));
}

TEST(KilnTest, EmitPipelineMultiSlotInput) {
  auto rows = [](Scalar i) {
    return BlockRegion{.offsets = {i * 8, 0}, .sizes = {8, 128}};
  };
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "pipeline_3slots"}, InSpec::Hbm(f32(kDynamic, 128)),
          OutSpec::Hbm(f32(kDynamic, 128)),
          [&](HbmRef in, HbmRef out) {
            EmitPipeline(
                0, in.Dim(0) / 8,
                {{.hbm = in,
                  .block_shape = {8, 128},
                  .region = rows,
                  .num_slots = 3}},
                {{.hbm = out, .block_shape = {8, 128}, .region = rows}},
                [&](const PipelineStep& s) {
                  Store(s.outputs[0].ref, Load(s.inputs[0].ref));
                });
          }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @pipeline_3slots(
    CHECK:           memref.alloca() : memref<3x8x128xf32, #tpu.memory_space<vmem>>
    CHECK:           tpu.sem_alloc : memref<3x!tpu.dma_semaphore
    CHECK-NOT:       arith.remsi
    CHECK:           tpu.enqueue_dma source({{.*}}hbm>>) target({{.*}}vmem>>)
    CHECK-NOT:       arith.remsi
    CHECK:           scf.if
    CHECK-NOT:         arith.remsi
    CHECK:             tpu.enqueue_dma source({{.*}}hbm>>) target({{.*}}vmem>>)
    CHECK:           scf.for %[[IV:[^ ]+]] =
    CHECK:             %[[STEP:.*]] = arith.index_cast %[[IV]] : index to i32
    CHECK:             %[[REM:.*]] = arith.subi {{.*}}, %[[STEP]] : i32
    CHECK:             %[[C2_CMP:.*]] = arith.constant 2 : i32
    CHECK:             arith.cmpi sgt, %[[REM]], %[[C2_CMP]] : i32
    CHECK:             scf.if
    CHECK:               %[[C2:.*]] = arith.constant 2 : i32
    CHECK:               %[[PF:.*]] = arith.addi %[[STEP]], %[[C2]] : i32
    CHECK:               %[[C3_PF:.*]] = arith.constant 3 : i32
    CHECK:               arith.remsi {{.*}}, %[[C3_PF]] : i32
    CHECK:               tpu.enqueue_dma source({{.*}}hbm>>) target({{.*}}vmem>>)
    CHECK:             %[[C3_WAIT:.*]] = arith.constant 3 : i32
    CHECK:             arith.remsi {{.*}}, %[[C3_WAIT]] : i32
    CHECK:             tpu.wait_dma source({{.*}}hbm>>) target({{.*}}vmem>>)
  )"));
}

TEST(KilnDeathTest, EmitPipelineRejectsInvalidNumSlots) {
  auto chunk = [](Scalar i) {
    return BlockRegion{.offsets = {i * 128}, .sizes = {128}};
  };
  EXPECT_THAT(CreateKernel(GridSpec{.name = "bad_input_slots"},
                           InSpec::Hbm(f32(kDynamic)),
                           [&](HbmRef in) {
                             EXPECT_DEATH(
                                 EmitPipeline(0, in.Dim(0) / 128,
                                              {{.hbm = in,
                                                .block_shape = {128},
                                                .region = chunk,
                                                .num_slots = 1}},
                                              /*outputs=*/{},
                                              [](const PipelineStep&) {}),
                                 "need at least 2 slots");
                           }),
              IsOk());
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "bad_output_slots"}, OutSpec::Hbm(f32(kDynamic)),
          [&](HbmRef out) {
            EXPECT_DEATH(EmitPipeline(0, out.Dim(0) / 128, /*inputs=*/{},
                                      {{.hbm = out,
                                        .block_shape = {128},
                                        .region = chunk,
                                        .num_slots = 3}},
                                      [](const PipelineStep&) {}),
                         "not supported for outputs");
          }),
      IsOk());
}

TEST(KilnTest, IfReturnsValues) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "if_returns_values", .grid = {2}},
          InSpec{f32(8, 128)}, OutSpec{f32(8, 128)},
          [](VmemRef in, VmemRef out) {
            Scalar cond = ProgramId(0) == 0;
            // `absl::FunctionRef<void()>` binds to the void overload.
            absl::FunctionRef<void()> noop = +[]() {};
            If(cond, noop, noop);
            Scalar scale =
                If(cond, [] { return F32(2.0f); }, [] { return F32(0.5f); });
            auto [offset, val] = If(
                cond, [&] { return std::tuple{F32(1.0f), Load(in) * scale}; },
                [&] { return std::tuple{F32(-1.0f), Zeros(f32(8, 128))}; });
            Store(out, val + offset);
          }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @if_returns_values
    CHECK:         scf.if %{{.*}} {
    CHECK:         } else {
    CHECK:         }
    CHECK:         %[[SCALE:.*]] = scf.if %{{.*}} -> (f32) {
    CHECK:           scf.yield %{{.*}} : f32
    CHECK:         } else {
    CHECK:           scf.yield %{{.*}} : f32
    CHECK:         }
    CHECK:         %[[R:.*]]:2 = scf.if %{{.*}} -> (f32, vector<8x128xf32>) {
    CHECK:           vector.load
    CHECK:           %[[MUL:.*]] = arith.mulf
    CHECK:           scf.yield %{{.*}}, %[[MUL]] : f32, vector<8x128xf32>
    CHECK:         } else {
    CHECK:           scf.yield %{{.*}}, %{{.*}} : f32, vector<8x128xf32>
    CHECK:         }
    CHECK:         vector.broadcast %[[R]]#0 : f32 to vector<8x128xf32>
    CHECK:         arith.addf %[[R]]#1, %{{.*}} : vector<8x128xf32>
  )"));
}

TEST(KilnTest, Concat) {
  EXPECT_THAT(
      CreateKernel(GridSpec{.name = "concat", .grid = {1}},
                   InSpec{bf16(16, 128)}, OutSpec{bf16(32, 256)},
                   [](VmemRef in, VmemRef out) {
                     Tile x = Load(in);
                     // Single-tile Concat is a no-op.
                     Tile single = Concat({x}, 0);
                     Tile rows = Concat({single, Zeros(bf16(16, 128))}, 0);
                     Tile full = Concat({rows, Zeros(bf16(32, 128))}, 1);
                     Store(out, full);
                   }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @concat
    CHECK:         %[[X:.*]] = vector.load %{{.*}} : memref<16x128xbf16, #tpu.memory_space<vmem>>, vector<16x128xbf16>
    CHECK-NOT:     tpu.concatenate %[[X]] in
    CHECK:         %[[R:.*]] = tpu.concatenate %[[X]], %{{.*}} in 0 : vector<16x128xbf16>, vector<16x128xbf16> -> vector<32x128xbf16>
    CHECK:         %[[C:.*]] = tpu.concatenate %[[R]], %{{.*}} in 1 : vector<32x128xbf16>, vector<32x128xbf16> -> vector<32x256xbf16>
    CHECK:         tpu.vector_store %{{.*}}[{{.*}}], %[[C]]
  )"));
}

TEST(KilnTest, WindowedLoad) {
  EXPECT_THAT(CreateKernel(GridSpec{.name = "windowed_load", .grid = {1}},
                           InSpec{bf16(128, 256)}, OutSpec{bf16(19, 100)},
                           [](VmemRef in, VmemRef out) {
                             // The window starts at a tile-aligned offset, but
                             // its sizes are not multiples of the (16, 128)
                             // bf16 tiling.
                             Store(out, Load(in, {16, 128}, {19, 100}));
                           }),
              IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @windowed_load
    CHECK-DAG:     %[[R:.*]] = arith.constant 16 : index
    CHECK-DAG:     %[[C:.*]] = arith.constant 128 : index
    CHECK:         %[[W:.*]] = vector.load %{{.*}}[%[[R]], %[[C]]] : memref<128x256xbf16, #tpu.memory_space<vmem>>, vector<19x100xbf16>
    CHECK:         tpu.vector_store %{{.*}}[{{.*}}], %[[W]]
  )"));
}

TEST(KilnTest, WindowedLoadDynamicOffset) {
  EXPECT_THAT(
      CreateKernel(GridSpec{.name = "windowed_load_dynamic", .grid = {1}},
                   InSpec{bf16(128, 256)}, OutSpec{bf16(16, 128)},
                   [](VmemRef in, VmemRef out) {
                     Store(out, Load(in, {ProgramId(0) * 16, 0}, {16, 128}));
                   }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @windowed_load_dynamic
    CHECK:         %[[R:.*]] = arith.index_cast %{{.*}} : i32 to index
    CHECK:         %[[W:.*]] = vector.load %{{.*}}[%[[R]], %{{.*}}] : memref<128x256xbf16, #tpu.memory_space<vmem>>, vector<16x128xbf16>
    CHECK:         tpu.vector_store %{{.*}}[{{.*}}], %[[W]]
  )"));
}

TEST(KilnTest, SmemSliceFoldedInsideLoopDominance) {
  absl::StatusOr<Kernel> kernel = CreateKernel(
      GridSpec{.name = "smem_slice_loop", .grid = {1}},
      ScalarPrefetchSpec{i32(32)}, OutSpec{i32(8, 128)},
      [](SmemRef tbl, VmemRef out) {
        const Scalar base = Load(tbl(0));
        const SmemRef win = tbl(Slice(base, 16));
        Scalar sum = I32(0);
        For(0, 8, 1, {&sum}, [&](Scalar i) { sum = sum + Load(win(i)); });
        Store(out, Splat(sum, {8, 128}));
      });
  ASSERT_THAT(kernel, IsOk());
  ASSERT_THAT(kernel->Verify(), IsOk());
  // `Serialize()` runs `FoldMemRefSlicePass` and re-verifies dominance.
  EXPECT_THAT(std::move(*kernel).Serialize(), IsOk());
}

TEST(KilnTest, MemRefCollapseAndExpandDynamicStridedBandDma) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "strided_band_dma"}, ScalarPrefetchSpec{i32(3)},
          InSpec::Hbm(u32({kDynamic, 1, 128})),
          OutSpec::Hbm(u32({kDynamic, 1, 128})),
          [](SmemRef meta, HbmRef in, HbmRef out) {
            const Scalar bands = Load(meta(0));
            const Scalar width = Load(meta(1));
            const Scalar stride = Load(meta(2));
            VmemRef stage = AllocaVmem(u32(512, 1, 128));
            HbmRef in_bands = in(Slice(0, bands * stride), all, all)
                                  .Collapse(0, 2)
                                  .Expand(0, {bands, stride})(
                                      Slice(0, bands), Slice(0, width), all);
            VmemRef stage_bands = stage(Slice(0, bands * width), all, all)
                                      .Collapse(0, 2)
                                      .Expand(0, {bands, width});
            SyncCopy(in_bands, stage_bands);
            HbmRef out_bands = out(Slice(0, bands * stride), all, all)
                                   .Collapse(0, 2)
                                   .Expand(0, {bands, stride})(
                                       Slice(0, bands), Slice(0, width), all);
            static_assert(
                std::is_same_v<decltype(Ref(out).Collapse(0, 2)), Ref>);
            static_assert(
                std::is_same_v<decltype(Ref(out).Expand(0, {bands, width})),
                               Ref>);
            SyncCopy(stage_bands, out_bands);
          }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @strided_band_dma
    CHECK:         memref.collapse_shape %{{.*}} {{\[\[0, 1\], \[2\]\]}} : memref<?x1x128xi32, #tpu.memory_space<hbm>> into memref<?x128xi32, #tpu.memory_space<hbm>>
    CHECK:         memref.expand_shape %{{.*}} {{\[\[0, 1\], \[2\]\]}} output_shape [%{{.*}}, %{{.*}}, 128] : memref<?x128xi32, #tpu.memory_space<hbm>> into memref<?x?x128xi32, #tpu.memory_space<hbm>>
    CHECK:         memref.collapse_shape %{{.*}} {{\[\[0, 1\], \[2\]\]}} : memref<?x1x128xi32, #tpu.memory_space<vmem>> into memref<?x128xi32, #tpu.memory_space<vmem>>
    CHECK:         memref.expand_shape %{{.*}} {{\[\[0, 1\], \[2\]\]}} output_shape [%{{.*}}, %{{.*}}, 128] : memref<?x128xi32, #tpu.memory_space<vmem>> into memref<?x?x128xi32, #tpu.memory_space<vmem>>
  )"));
}

TEST(KilnTest, MemRefExpandPreservesUntouchedDynamicDims) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "expand_inner_axis"}, ScalarPrefetchSpec{i32(2)},
          InSpec::Hbm(u32({kDynamic, kDynamic, 128})),
          OutSpec::Hbm(u32({kDynamic, kDynamic, 128})),
          [](SmemRef meta, HbmRef in, HbmRef out) {
            const Scalar bands = Load(meta(0));
            const Scalar width = Load(meta(1));
            HbmRef expanded = in.Expand(1, {bands, width});
            HbmRef collapsed = expanded.Collapse(1, 3);
            VmemRef stage = AllocaVmem(u32(64, 128));
            SyncCopy(collapsed(0), stage(Slice(0, collapsed.Dim(1)), all));
            SyncCopy(stage(Slice(0, collapsed.Dim(1)), all), out(0));
          }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @expand_inner_axis
    CHECK:         %[[D0:.*]] = memref.dim %{{.*}}, %c0
    CHECK:         %[[EXP:.*]] = memref.expand_shape %{{.*}} {{\[\[0\], \[1, 2\], \[3\]\]}} output_shape [%[[D0]], %{{.*}}, %{{.*}}, 128] : memref<?x?x128xi32, #tpu.memory_space<hbm>> into memref<?x?x?x128xi32, #tpu.memory_space<hbm>>
    CHECK:         memref.collapse_shape %[[EXP]] {{\[\[0\], \[1, 2\], \[3\]\]}} : memref<?x?x?x128xi32, #tpu.memory_space<hbm>> into memref<?x?x128xi32, #tpu.memory_space<hbm>>
  )"));
}

TEST(KilnTest, MemRefCollapseAndExpandStaticAndDynamicityCast) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "collapse_expand_casts"}, ScalarPrefetchSpec{i32(2)},
          InSpec::Hbm(u32({kDynamic, 128})), OutSpec::Hbm(u32({64, 128})),
          [](SmemRef meta, HbmRef in, HbmRef out) {
            const Scalar bands = Load(meta(0));
            const Scalar width = Load(meta(1));
            // Dynamic -> static expand emits a cast to static first.
            HbmRef in_static = in.Expand(0, {4, 16}).Collapse(0, 2);
            // Static -> dynamic expand emits a cast to dynamic first.
            HbmRef out_dyn =
                out.Collapse(0, 1).Expand(0, {64}).Expand(0, {bands, width});
            VmemRef stage = AllocaVmem(u32(64, 128));
            SyncCopy(in_static, stage);
            SyncCopy(stage.Expand(0, {bands, width}), out_dyn);
          }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @collapse_expand_casts
    CHECK:         %[[IN_STATIC:.*]] = memref.cast %{{.*}} : memref<?x128xi32, #tpu.memory_space<hbm>> to memref<64x128xi32, #tpu.memory_space<hbm>>
    CHECK:         %[[IN_EXP:.*]] = memref.expand_shape %[[IN_STATIC]] {{\[\[0, 1\], \[2\]\]}} output_shape [4, 16, 128] : memref<64x128xi32, #tpu.memory_space<hbm>> into memref<4x16x128xi32, #tpu.memory_space<hbm>>
    CHECK:         memref.collapse_shape %[[IN_EXP]] {{\[\[0, 1\], \[2\]\]}} : memref<4x16x128xi32, #tpu.memory_space<hbm>> into memref<64x128xi32, #tpu.memory_space<hbm>>
    CHECK:         %[[OUT_DYN:.*]] = memref.cast %{{.*}} : memref<64x128xi32, #tpu.memory_space<hbm>> to memref<?x128xi32, #tpu.memory_space<hbm>>
    CHECK:         memref.expand_shape %[[OUT_DYN]] {{\[\[0, 1\], \[2\]\]}} output_shape [%{{.*}}, %{{.*}}, 128] : memref<?x128xi32, #tpu.memory_space<hbm>> into memref<?x?x128xi32, #tpu.memory_space<hbm>>
  )"));
}

TEST(KilnDeathTest, MemRefCollapseAndExpandValidationErrors) {
  (void)CreateKernel(
      GridSpec{.name = "collapse_expand_errors", .grid = {1}},
      InSpec{u32(8, 128)}, OutSpec{u32(8, 128)}, [](VmemRef in, VmemRef out) {
        EXPECT_DEATH(static_cast<void>(in.Collapse(-1, 1)),
                     "start_dim must be non-negative");
        EXPECT_DEATH(static_cast<void>(in.Collapse(1, 1)),
                     "requires start_dim < end_dim");
        EXPECT_DEATH(static_cast<void>(in.Collapse(0, 3)),
                     "end_dim 3 out of bounds");
        EXPECT_DEATH(static_cast<void>(in.Expand(-1, {2, 4})),
                     "axis must be non-negative");
        EXPECT_DEATH(static_cast<void>(in.Expand(2, {2, 4})),
                     "axis 2 out of bounds");
        EXPECT_DEATH(static_cast<void>(in.Expand(0, {})),
                     "requires at least one dimension");
        EXPECT_DEATH(static_cast<void>(in.Expand(0, {kDynamic, 4})),
                     "Pass a runtime Scalar for dynamic dims");
        EXPECT_DEATH(static_cast<void>(in.Expand(0, {3, 3})),
                     "product of dims \\(9\\) must equal dimension 0 size "
                     "\\(8\\)");
        Store(out, Load(in));
      });
}

TEST(KilnTest, CrossBitwidthTileBitcast) {
  EXPECT_THAT(
      CreateKernel(GridSpec{.name = "cross_bitwidth_bitcast", .grid = {1}},
                   InSpec{u32(16, 128)}, OutSpec{u32(16, 128)},
                   [](VmemRef in, VmemRef out) {
                     Store(out, Load(in).Bitcast(bf16).Bitcast(u32));
                   }),
      IsOkAndMatchesIr(R"(
    CHECK-LABEL: func.func @cross_bitwidth_bitcast
    CHECK:         %[[X:.*]] = vector.load %{{.*}} : memref<16x128xi32, #tpu.memory_space<vmem>>, vector<16x128xi32>
    CHECK:         %[[B:.*]] = tpu.bitcast %[[X]] : vector<16x128xi32> -> vector<32x128xbf16>
    CHECK:         %[[W:.*]] = tpu.bitcast %[[B]] : vector<32x128xbf16> -> vector<16x128xi32>
    CHECK:         tpu.vector_store %{{.*}}[{{.*}}], %[[W]]
  )"));
}

TEST(KilnDeathTest, CrossBitwidthBitcastValidationErrors) {
  EXPECT_THAT(
      CreateKernel(
          GridSpec{.name = "cross_bitwidth_bitcast_errors", .grid = {1}},
          InSpec{u32(8, 128)}, OutSpec{u32(8, 128)},
          [](VmemRef in, VmemRef out) {
            EXPECT_DEATH(static_cast<void>(I32(0).Bitcast(bf16)),
                         "Cross-bitwidth Bitcast\\(\\) requires a Tile of "
                         "rank >= 2");
            EXPECT_DEATH(static_cast<void>(Zeros(u32(128)).Bitcast(bf16)),
                         "Cross-bitwidth Bitcast\\(\\) requires a Tile of "
                         "rank >= 2");
            EXPECT_DEATH(static_cast<void>(Zeros(bf16(3, 128)).Bitcast(u32)),
                         "Cross-bitwidth Bitcast\\(\\) requires sublane dim "
                         "\\* src_bits to be divisible by dst_bits");
            Store(out, Load(in));
          }),
      IsOk());
}

}  // namespace
}  // namespace torch_tpu::kiln
