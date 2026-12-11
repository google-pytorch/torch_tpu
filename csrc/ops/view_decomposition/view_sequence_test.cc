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

#include "csrc/ops/view_decomposition/view_sequence.h"

#include <cstdint>
#include <string>
#include <utility>
#include <variant>

#include "ATen/core/TensorBody.h"
#include "ATen/ops/empty.h"
#include "absl/status/status.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/view_decomposition/bitcast_primitive.h"
#include "csrc/ops/view_decomposition/broadcast_primitive.h"
#include "csrc/ops/view_decomposition/conj_primitive.h"
#include "csrc/ops/view_decomposition/pad_primitive.h"
#include "csrc/ops/view_decomposition/reshape_primitive.h"
#include "csrc/ops/view_decomposition/slice_primitive.h"
#include "csrc/ops/view_decomposition/strided_layout.h"
#include "csrc/ops/view_decomposition/transpose_primitive.h"
#include "csrc/ops/view_decomposition/unfold_primitive.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "stablehlo/transforms/StablehloBroadcastLowering.h"

namespace torch_tpu {
namespace {

using testing::ElementsAre;
using testing::Pair;

void SimplifyTest(absl::Span<const int64_t> contiguous_base_shape,
                  ViewSequence sequence, ViewSequenceSpan expected,
                  bool expect_physical_layout_change = true) {
  const auto unmodified_layout =
      MakeContiguousBaseLayout(contiguous_base_shape);

  // The simplified sequence should return the same final layout as the
  // original un-simplified sequence.
  auto expected_layout = MakeContiguousBaseLayout(contiguous_base_shape);
  UpdateLayout(expected_layout, sequence);

  // If the simplified sequence is empty, then the simplified sequence should
  // not update the layout; otherwise, there should be a meaningful update.
  const bool expected_updated = !expected.empty();

  Simplify(sequence, contiguous_base_shape);
  EXPECT_EQ(sequence, expected);

  auto actual_layout = MakeContiguousBaseLayout(contiguous_base_shape);
  auto updated_status = UpdateLayout(actual_layout, sequence);
  EXPECT_EQ(updated_status, expected_updated);
  EXPECT_EQ(actual_layout, expected_layout);

  // After simplification, a non-empty sequence should not be a net no-op,
  // while an empty sequence should be a no-op.
  const bool layout_changed = actual_layout != unmodified_layout;
  if (expect_physical_layout_change) {
    EXPECT_EQ(layout_changed, expected_updated);
  } else {
    EXPECT_EQ(layout_changed, false);
  }
}

TEST(Simplify, EmptyList) { SimplifyTest({54}, {}, {}); }

TEST(Simplify, NothingToSimplify) {
  Dimensions contiguous_base_shape = {54};
  // Equivalent to:
  // torch.arange(54).view(6, 9)[:, 1:].view(
  //   6, 4, 2, 1).permute(0, 3, 2, 1).expand(6, 999, 2, 4)
  // No no-ops, nothing to merge
  ViewSequence sequence = {
      ReshapePrimitive{.base_sizes = {54}, .new_sizes = {6, 9}},
      SlicePrimitive{
          .slice_dims = {{.start_index = 0, .limit_index = 6, .stride = 1},
                         {.start_index = 1, .limit_index = 9, .stride = 1}}},
      ReshapePrimitive{.base_sizes = {6, 8}, .new_sizes = {6, 4, 2, 1}},
      TransposePrimitive{.permutation = {0, 3, 2, 1}},
      BroadcastPrimitive{.base_shape = {6, 1, 2, 4},
                         .new_sizes = {6, 999, 2, 4},
                         .broadcast_dimensions = {0, 1, 2, 3}}};
  ViewSequence expected = sequence;  // Should not be modified

  SimplifyTest(contiguous_base_shape, std::move(sequence), std::move(expected));
}

TEST(Simplify, RemoveNoOpReshape) {
  SimplifyTest({6, 9},
               {ReshapePrimitive{.base_sizes = {6, 9}, .new_sizes = {6, 9}}},
               {});
}

TEST(Simplify, RemoveNoOpPermute) {
  SimplifyTest({1, 2, 3, 4}, {TransposePrimitive{.permutation = {0, 1, 2, 3}}},
               {});
}

TEST(Simplify, RemoveNoOpBroadcast) {
  SimplifyTest({6, 2, 4},
               {BroadcastPrimitive{.base_shape = {6, 2, 4},
                                   .new_sizes = {6, 2, 4},
                                   .broadcast_dimensions = {0, 1, 2}}},
               {});
}

TEST(Simplify, RemoveNoOpSlice) {
  SimplifyTest(
      {2, 3, 4},
      {SlicePrimitive{
          .slice_dims = {{.start_index = 0, .limit_index = 2, .stride = 1},
                         {.start_index = 0, .limit_index = 3, .stride = 1},
                         {.start_index = 0, .limit_index = 4, .stride = 1}}}},
      {});
}

TEST(Simplify, RemoveNoOpPad) {
  SimplifyTest(
      {6, 9},
      {PadPrimitive{
          .pad_dims = {
              {.low_padding = 0, .high_padding = 0, .interior_padding = 0},
              {.low_padding = 0, .high_padding = 0, .interior_padding = 0}}}},
      {});
}

TEST(Simplify, RemoveNoOpBitcast) {
  SimplifyTest({6, 9},
               {RealToRealBitcast{.from_type = mlir::ElementType::F32,
                                  .to_type = mlir::ElementType::F32}},
               {});
}

TEST(Simplify, RemoveNoOpUnfold) {
  SimplifyTest({6, 1, 9},
               {UnfoldPrimitive{.start_index = 0,
                                .limit_index = 9,
                                .window_stride = 999,
                                .window_size = 9}},
               {});
}

// Can't use SimplifyTest because it should be a non-no-op operation that
// doesn't change the layout.
TEST(Simplify, DoNotRemoveSameSizeBitcast) {
  const Dimensions contiguous_base_shape = {6, 9};
  ViewSequence sequence = {RealToRealBitcast{
      .from_type = mlir::ElementType::F32, .to_type = mlir::ElementType::UI32}};
  const ViewSequence expected = sequence;

  const auto unmodified_layout =
      MakeContiguousBaseLayout(contiguous_base_shape);

  auto expected_layout = MakeContiguousBaseLayout(contiguous_base_shape);
  UpdateLayout(expected_layout, sequence);

  // Same-size bitcasts to a new type are not no-ops. They should not be
  // removed by Simplify.
  const bool expected_updated = true;

  Simplify(sequence, contiguous_base_shape);
  EXPECT_EQ(sequence, expected);

  // There is no layout change, even though the sequence is not a no-op,
  // because the values would be reinterpreted.
  auto actual_layout = MakeContiguousBaseLayout(contiguous_base_shape);
  auto updated_status = UpdateLayout(actual_layout, sequence);
  EXPECT_EQ(updated_status, expected_updated);
  EXPECT_EQ(actual_layout, unmodified_layout);
}

TEST(Simplify, MergedReshape) {
  SimplifyTest({54},
               {ReshapePrimitive{.base_sizes = {54}, .new_sizes = {27, 2}},
                ReshapePrimitive{.base_sizes = {27, 2}, .new_sizes = {6, 9}}},
               {ReshapePrimitive{.base_sizes = {54}, .new_sizes = {6, 9}}});
}

TEST(Simplify, MergedSlice) {
  SimplifyTest(
      {6, 9},
      {SlicePrimitive{
           .slice_dims = {{.start_index = 0, .limit_index = 6, .stride = 1},
                          {.start_index = 1, .limit_index = 9, .stride = 1}}},
       SlicePrimitive{
           .slice_dims = {{.start_index = 0, .limit_index = 6, .stride = 2},
                          {.start_index = 0, .limit_index = 8, .stride = 1}}}},
      {SlicePrimitive{
          .slice_dims = {{.start_index = 0, .limit_index = 6, .stride = 2},
                         {.start_index = 1, .limit_index = 9, .stride = 1}}}});
}

TEST(Simplify, MergedReshapeAndSlice) {
  SimplifyTest({54},
               {
                   ReshapePrimitive{.base_sizes = {54}, .new_sizes = {27, 2}},
                   ReshapePrimitive{.base_sizes = {27, 2}, .new_sizes = {6, 9}},
                   SlicePrimitive{
                       .slice_dims = {
                           {.start_index = 0, .limit_index = 6, .stride = 1},
                           {.start_index = 0, .limit_index = 9, .stride = 3}}},
                   SlicePrimitive{
                       .slice_dims = {
                           {.start_index = 0, .limit_index = 6, .stride = 2},
                           {.start_index = 0, .limit_index = 3, .stride = 1}}},
               },
               {
                   ReshapePrimitive{.base_sizes = {54}, .new_sizes = {6, 9}},
                   SlicePrimitive{
                       .slice_dims = {
                           {.start_index = 0, .limit_index = 6, .stride = 2},
                           {.start_index = 0, .limit_index = 9, .stride = 3}}},
               });
}

TEST(Simplify, DoNotMoveUnalignedSliceBeforeReshape) {
  // Equivalent to:
  // torch.arange(12).view(6, 2).view(12)[1:11]
  // No slice of the (6, 2) base selects elements [1, 11), so the slice stays
  // after the reshape.
  ViewSequence sequence = {
      ReshapePrimitive{.base_sizes = {6, 2}, .new_sizes = {12}},
      SlicePrimitive{
          .slice_dims = {{.start_index = 1, .limit_index = 11, .stride = 1}}}};
  ViewSequence expected = sequence;  // Should not be modified

  SimplifyTest({6, 2}, std::move(sequence), std::move(expected));
}

TEST(Simplify, RecursiveSimplify) {
  // The slice and transpose are no ops that get removed.
  // Then we have 3 sequential reshapes that get merged.
  // The final remaining reshape is redundant and gets removed.
  SimplifyTest(
      {54},
      {ReshapePrimitive{.base_sizes = {54}, .new_sizes = {27, 2}},
       SlicePrimitive{
           .slice_dims = {{.start_index = 0, .limit_index = 27, .stride = 1},
                          {.start_index = 0, .limit_index = 2, .stride = 1}}},
       ReshapePrimitive{.base_sizes = {27, 2}, .new_sizes = {6, 9}},
       TransposePrimitive{.permutation = {0, 1}},
       ReshapePrimitive{.base_sizes = {6, 9}, .new_sizes = {54}}},
      {});
}

TEST(Simplify, ConjReal) {
  // ConjPrimitive isn't created for real types by decomposition. If one
  // manually creates it, it's treated as active is_set=true, and it will NOT be
  // simplified away. This is fine since conjugate on real is a no-op anyway.
  SimplifyTest({6, 9}, {ConjPrimitive{}}, {ConjPrimitive{}},
               /*expect_physical_layout_change=*/false);
}

TEST(Simplify, ConjComplex) {
  // Conjugate on complex is preserved.
  SimplifyTest({6, 9}, {ConjPrimitive{}}, {ConjPrimitive{}},
               /*expect_physical_layout_change=*/false);
}

TEST(Simplify, DoubleConj) {
  // Two conjugates on complex are merged into a no-op (identity) and removed.
  SimplifyTest({6, 9},
               {
                   ConjPrimitive{},
                   ConjPrimitive{},
               },
               {},
               /*expect_physical_layout_change=*/false);
}

TEST(Simplify, ReshapeConj) {
  // Reshape then Conj.
  SimplifyTest({54},
               {
                   ReshapePrimitive{.base_sizes = {54}, .new_sizes = {6, 9}},
                   ConjPrimitive{},
               },
               {
                   ReshapePrimitive{.base_sizes = {54}, .new_sizes = {6, 9}},
                   ConjPrimitive{},
               });
}

TEST(Simplify, MoveSliceBeforeReshape) {
  // Equivalent to:
  // torch.arange(32).view(4, 8).view(32)[8:16]
  // which is the same as torch.arange(32).view(4, 8)[1:2, :].view(8).
  SimplifyTest(
      {4, 8},
      {ReshapePrimitive{.base_sizes = {4, 8}, .new_sizes = {32}},
       SlicePrimitive{
           .slice_dims = {{.start_index = 8, .limit_index = 16, .stride = 1}}}},
      {SlicePrimitive{
           .slice_dims = {{.start_index = 1, .limit_index = 2, .stride = 1},
                          {.start_index = 0, .limit_index = 8, .stride = 1}}},
       ReshapePrimitive{.base_sizes = {1, 8}, .new_sizes = {8}}});
}

TEST(Simplify, DoNotMoveSliceBeforeReshapeThatSelectsOtherElements) {
  // Equivalent to:
  // torch.arange(16).view(8, 2).view(2, 8)[:, :3]
  // The slice [0:6, 0:1] of the (8, 2) base has the same storage offset and
  // last element, but selects elements [0, 2, 4, 6, 8, 10] instead of
  // [0, 1, 2, 8, 9, 10], so the slice stays after the reshape.
  ViewSequence sequence = {
      ReshapePrimitive{.base_sizes = {8, 2}, .new_sizes = {2, 8}},
      SlicePrimitive{
          .slice_dims = {{.start_index = 0, .limit_index = 2, .stride = 1},
                         {.start_index = 0, .limit_index = 3, .stride = 1}}}};
  ViewSequence expected = sequence;  // Should not be modified

  SimplifyTest({8, 2}, std::move(sequence), std::move(expected));
}

TEST(Simplify, DoNotMoveSliceBeforeReshapeThatWidensNarrowMinorDim) {
  // Equivalent to:
  // torch.arange(32).view(2, 2, 4, 2).view(4, 8)[2:4]
  // The slice [1:2, :, :, :] of the (2, 2, 4, 2) base selects the same
  // elements, but the (1, 2, 4, 2) intermediate keeps a minor-most dimension of
  // size 2. With TPU (8, 128) tile padding it takes more space than the whole
  // (4, 8) reshape, so the slice stays after the reshape.
  ViewSequence sequence = {
      ReshapePrimitive{.base_sizes = {2, 2, 4, 2}, .new_sizes = {4, 8}},
      SlicePrimitive{
          .slice_dims = {{.start_index = 2, .limit_index = 4, .stride = 1},
                         {.start_index = 0, .limit_index = 8, .stride = 1}}}};
  ViewSequence expected = sequence;  // Should not be modified

  SimplifyTest({2, 2, 4, 2}, std::move(sequence), std::move(expected));
}

TEST(Simplify, MoveSliceBeforeReshapeSelectsRowOfLargeBase) {
  // Equivalent to:
  // torch.ones(1024, 1024).view(-1)[0:1024]
  // which is torch.ones(1024, 1024)[0:1, :].view(1024). The (1, 1024) slice is
  // far smaller on TPU than the whole (1048576) reshape, so it still moves
  // first.
  SimplifyTest(
      {1024, 1024},
      {ReshapePrimitive{.base_sizes = {1024, 1024}, .new_sizes = {1048576}},
       SlicePrimitive{
           .slice_dims = {
               {.start_index = 0, .limit_index = 1024, .stride = 1}}}},
      {SlicePrimitive{
           .slice_dims = {
               {.start_index = 0, .limit_index = 1, .stride = 1},
               {.start_index = 0, .limit_index = 1024, .stride = 1}}},
       ReshapePrimitive{.base_sizes = {1, 1024}, .new_sizes = {1024}}});
}

TEST(Simplify, MoveSliceBeforeReshapeIgnoresTrailingUnitDim) {
  // Equivalent to:
  // torch.arange(1024).view(4, 256, 1).view(4, 256)[:2]
  // The (2, 256, 1) intermediate is no larger on TPU than the (4, 256) reshape
  // (size-1 dimensions are not tiled), so the slice still moves first.
  SimplifyTest(
      {4, 256, 1},
      {ReshapePrimitive{.base_sizes = {4, 256, 1}, .new_sizes = {4, 256}},
       SlicePrimitive{
           .slice_dims = {
               {.start_index = 0, .limit_index = 2, .stride = 1},
               {.start_index = 0, .limit_index = 256, .stride = 1}}}},
      {SlicePrimitive{
           .slice_dims = {{.start_index = 0, .limit_index = 2, .stride = 1},
                          {.start_index = 0, .limit_index = 256, .stride = 1},
                          {.start_index = 0, .limit_index = 1, .stride = 1}}},
       ReshapePrimitive{.base_sizes = {2, 256, 1}, .new_sizes = {2, 256}}});
}

TEST(Simplify, MoveSliceBeforeReshapeWhenNextReshapeCancels) {
  // Equivalent to:
  // torch.empty(5, 128, 5).narrow(0, 1, 3)
  // BuildHeadFlatten emits a temporary 1-D flatten (3200), then a 1-D slice
  // [640:2560], then a reshape back to (3, 128, 5). Moving the slice before the
  // first reshape cancels both reshapes and introduces no extra padded
  // intermediate, so it should simplify to a single 3-D slice.
  SimplifyTest(
      {5, 128, 5},
      {ReshapePrimitive{.base_sizes = {5, 128, 5}, .new_sizes = {3200}},
       SlicePrimitive{
           .slice_dims = {
               {.start_index = 640, .limit_index = 2560, .stride = 1}}},
       ReshapePrimitive{.base_sizes = {1920}, .new_sizes = {3, 128, 5}}},
      {SlicePrimitive{
          .slice_dims = {{.start_index = 1, .limit_index = 4, .stride = 1},
                         {.start_index = 0, .limit_index = 128, .stride = 1},
                         {.start_index = 0, .limit_index = 5, .stride = 1}}}});
}

TEST(ViewSequenceShlo, MovesSliceBeforeReshapeForBoundedDynamicInput) {
  // Equivalent to torch.empty(5, ?, 5).narrow(0, 1, 3).reshape(-1) where dim 1
  // is bounded dynamic (upper bound 128). Even without a trailing reshape to
  // cancel the 1-D flatten, ViewSequenceShlo must move the slice ahead of the
  // reshape onto static dim 0 so SlicePrimitive does not slice dynamic dim 0 of
  // tensor<?xf32, #stablehlo.bounds<3200>>.
  mlir::MLIRContext context;
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();

  mlir::ModuleBuilder mb(context, mlir::unknownLoc(context));
  mlir::func::FunctionBuilder fb(mb, "main");
  mlir::OpBuilder& op_builder = fb.getOpBuilder();
  mlir::MlirOp input = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({5, 128, 5}, op_builder.getF32Type()));
  mlir::MlirOp dim1_size = mlir::func::Argument(
      fb, mlir::RankedTensorType::get({}, op_builder.getI32Type()));
  input = mlir::stablehlo::SetDimensionSize(input, dim1_size, /*dim=*/1);

  ViewSequence sequence = {
      ReshapePrimitive{.base_sizes = {5, 128, 5}, .new_sizes = {3200}},
      SlicePrimitive{
          .slice_dims = {
              {.start_index = 640, .limit_index = 2560, .stride = 1}}},
  };
  // Static Simplify keeps Reshape before Slice here because (3, 128, 5) takes
  // more TPU tiles than (3200) and there is no trailing reshape to cancel it.
  Simplify(sequence, {5, 128, 5});
  ASSERT_EQ(sequence.size(), 2);
  ASSERT_TRUE(std::holds_alternative<ReshapePrimitive>(sequence[0]));

  TT_ASSERT_OK_AND_ASSIGN(mlir::MlirOp result,
                          ViewSequenceShlo(input, sequence));
  mlir::func::Return(fb, result);
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  ASSERT_TRUE(mlir::succeeded(mlir::verify(module.get())))
      << DebugString(module.get());

  // Without the bounded-dynamic fallback in ViewSequenceShlo this fails with
  // "slicing dynamic dimension 0 for input tensor<?xf32,
  // #stablehlo.bounds<3200>>". With it, the slice lands on static dim 0 of the
  // 3-D input; its limits cover dim 1 up to the bound, so stablehlo.slice
  // infers a static (3, 128, 5) result and the reshape yields (1920).
  const mlir::stablehlo::Dimensions dims = GetDimensions(result);
  ASSERT_EQ(dims.size(), 1);
  EXPECT_EQ(dims[0].size, 1920);
}

TEST(ViewPrimitiveEquality, ConjPrimitive) {
  ViewPrimitive c1 = ConjPrimitive{.is_set = true};
  ViewPrimitive c2 = ConjPrimitive{.is_set = true};
  ViewPrimitive c3 = ConjPrimitive{.is_set = false};

  EXPECT_EQ(c1, c2);
  EXPECT_NE(c1, c3);
}

TEST(ViewPrimitiveEquality, BroadcastPrimitive) {
  ViewPrimitive b1 = BroadcastPrimitive{.base_shape = {1, 2},
                                        .new_sizes = {2, 2},
                                        .broadcast_dimensions = {0, 1}};
  ViewPrimitive b2 = BroadcastPrimitive{.base_shape = {1, 2},
                                        .new_sizes = {2, 2},
                                        .broadcast_dimensions = {0, 1}};
  ViewPrimitive b3 = BroadcastPrimitive{.base_shape = {2, 2},
                                        .new_sizes = {2, 2},
                                        .broadcast_dimensions = {0, 1}};

  EXPECT_EQ(b1, b2);
  EXPECT_NE(b1, b3);
}

TEST(SymbolicViewPrimitive, ReshapeViewCacheKeys) {
  // Create a fallback tensor which is only used when symbolic keygen fails
  at::Tensor tensor = at::empty({4, 6}).reshape({6, 4});

  auto param_keys = OpParamCacheKeys::Empty();
  ViewSequence flatten = {
      ReshapePrimitive{.base_sizes = {2, 2}, .new_sizes = {4}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys, ViewSequenceCacheKey(flatten, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair("view", Fingerprint("reshape:flatten"))));

  ViewSequence collapse = {
      ReshapePrimitive{.base_sizes = {2, 3, 4}, .new_sizes = {6, 4}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(collapse, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(
      param_keys,
      ElementsAre(Pair("view", Fingerprint("reshape:collapse{0,1},{2}"))));

  ViewSequence squeeze = {
      ReshapePrimitive{.base_sizes = {1, 4, 1, 4, 1}, .new_sizes = {4, 4}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys, ViewSequenceCacheKey(squeeze, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(
      param_keys,
      ElementsAre(Pair("view", Fingerprint("reshape:collapse{0,1},{2,3,4}"))));

  ViewSequence unsqueeze = {
      ReshapePrimitive{.base_sizes = {4, 4}, .new_sizes = {1, 4, 1, 4, 1}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(unsqueeze, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(
      param_keys,
      ElementsAre(Pair(
          "view", Fingerprint("reshape:expand{0,1},{2,3,4}d0=1,d2=1,d4=1"))));

  ViewSequence scalar_unsqueeze = {
      ReshapePrimitive{.base_sizes = {}, .new_sizes = {1}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(scalar_unsqueeze, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair(
                  "view", Fingerprint("reshape:expand:scalar_unsqueeze(1)"))));

  ViewSequence scalar_squeeze = {
      ReshapePrimitive{.base_sizes = {1}, .new_sizes = {}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(scalar_squeeze, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair(
                  "view", Fingerprint("reshape:collapse:scalar_squeeze"))));

  // Unflatten encodes static dimensions when reassociation is has ambiguous
  // factorizations.
  //  {6} => {2,3} or {3,2}, use suffix `d0=2,d1=3`
  ViewSequence unflatten = {
      ReshapePrimitive{.base_sizes = {6, 4}, .new_sizes = {2, 3, 4}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(unflatten, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair(
                  "view", Fingerprint("reshape:expand{0,1},{2}d0=2,d1=3"))));

  ViewSequence transpose_like = {
      ReshapePrimitive{.base_sizes = {1, 4, 6}, .new_sizes = {4, 1, 6}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(transpose_like, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(
      param_keys,
      ElementsAre(Pair("view", Fingerprint("reshape:transpose_like:d1=1"))));

  ViewSequence transpose_like_cross_rank_expand = {ReshapePrimitive{
      .base_sizes = {4, 128, 1, 32}, .new_sizes = {4, 1, 1, 128, 32}}};
  TT_ASSERT_OK_AND_ASSIGN(param_keys,
                          ViewSequenceCacheKey(transpose_like_cross_rank_expand,
                                               *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair(
                  "view", Fingerprint("reshape:transpose_like:d1=1,d2=1"))));

  ViewSequence transpose_like_cross_rank_shrink = {ReshapePrimitive{
      .base_sizes = {4, 1, 1, 128, 32}, .new_sizes = {4, 128, 1, 32}}};
  TT_ASSERT_OK_AND_ASSIGN(param_keys,
                          ViewSequenceCacheKey(transpose_like_cross_rank_shrink,
                                               *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(
      param_keys,
      ElementsAre(Pair("view", Fingerprint("reshape:transpose_like:d2=1"))));
}

TEST(SymbolicViewPrimitive, TransposeViewCacheKeys) {
  // Create a fallback tensor which is only used when symbolic keygen fails
  at::Tensor tensor = at::empty({4, 6}).reshape({6, 4});

  auto param_keys = OpParamCacheKeys::Empty();
  ViewSequence transpose = {TransposePrimitive{.permutation = {1, 0}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(transpose, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair("view", Fingerprint("transpose:[1,0]"))));
}

TEST(SymbolicViewPrimitive, CastingViewCacheKeys) {
  // Create a fallback tensor which is only used when symbolic keygen fails
  at::Tensor tensor = at::empty({4, 6}).reshape({6, 4});

  auto param_keys = OpParamCacheKeys::Empty();
  ViewSequence conj = {ConjPrimitive{true}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys, ViewSequenceCacheKey(conj, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys, ElementsAre(Pair("view", Fingerprint("conj:1"))));

  ViewSequence view_as_complex = {
      ViewAsComplex{ComplexElementType::kComplexFloat}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(view_as_complex, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair("view", Fingerprint("view_as_complex:cfloat"))));

  ViewSequence real_to_real_bitcast = {RealToRealBitcast{
      .from_type = mlir::ElementType::F32, .to_type = mlir::ElementType::UI32}};
  TT_ASSERT_OK_AND_ASSIGN(param_keys,
                          ViewSequenceCacheKey(real_to_real_bitcast,
                                               *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(
      param_keys,
      ElementsAre(
          Pair("view", Fingerprint("real_to_real_bitcast:float32->uint32"))));

  ViewSequence complex_to_real_bitcast = {ComplexToRealBitcast{
      .complex_element_type = ComplexElementType::kComplexFloat,
      .bitcast_type = ComplexToRealBitcastType::kViewAsReal}};
  TT_ASSERT_OK_AND_ASSIGN(param_keys,
                          ViewSequenceCacheKey(complex_to_real_bitcast,
                                               *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(
      param_keys,
      ElementsAre(Pair(
          "view", Fingerprint("complex_to_real_bitcast:cfloat:view_as_real"))));
}

TEST(SymbolicViewPrimitive, PadViewCacheKeys) {
  // Create a fallback tensor which is only used when symbolic keygen fails
  at::Tensor tensor = at::empty({4, 6}).reshape({6, 4});

  auto param_keys = OpParamCacheKeys::Empty();
  ViewSequence pad = {PadPrimitive{
      .pad_dims = {
          {.low_padding = 0, .high_padding = 0, .interior_padding = 0}}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys, ViewSequenceCacheKey(pad, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair("view", Fingerprint("pad:[{l0,h0,i0}]"))));
}

TEST(SymbolicViewPrimitive, BroadcastViewCacheKeys) {
  // Create a fallback tensor which is only used when symbolic keygen fails
  at::Tensor tensor = at::empty({4, 6}).reshape({6, 4});

  auto param_keys = OpParamCacheKeys::Empty();
  ViewSequence bcast_size_one = {BroadcastPrimitive{
      .base_shape{1, 1}, .new_sizes = {2, 2}, .broadcast_dimensions = {0, 1}}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(bcast_size_one, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair("view", Fingerprint("broadcast:[2,2]"))));

  ViewSequence bcast_expand_replicate = {BroadcastPrimitive{
      .base_shape{4}, .new_sizes = {4, 2, 1}, .broadcast_dimensions = {0}}};
  TT_ASSERT_OK_AND_ASSIGN(param_keys,
                          ViewSequenceCacheKey(bcast_expand_replicate,
                                               *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair("view", Fingerprint("broadcast:[in0,2,1]"))));
}

TEST(SymbolicViewPrimitive, MultipleViewCacheKeys) {
  // Create a fallback tensor which is only used when symbolic keygen fails
  at::Tensor tensor = at::empty({4, 6}).reshape({6, 4});

  auto param_keys = OpParamCacheKeys::Empty();
  ViewSequence reshape_transpose = {
      ReshapePrimitive{.base_sizes = {2, 2, 2}, .new_sizes = {4, 2}},
      TransposePrimitive{.permutation = {1, 0}},
  };
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(reshape_transpose, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(
      param_keys,
      ElementsAre(Pair(
          "view", Fingerprint("reshape:collapse{0,1},{2};transpose:[1,0]"))));

  ViewSequence transpose_transpose = {
      TransposePrimitive{{1, 0}},
      TransposePrimitive{{1, 0}},
  };
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys,
      ViewSequenceCacheKey(transpose_transpose, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair(
                  "view", Fingerprint("transpose:[1,0];transpose:[1,0]"))));
}

TEST(SymbolicViewPrimitive, UnsupportedViewCacheKeys) {
  // Create a fallback tensor which is only used when symbolic keygen fails
  at::Tensor tensor = at::empty({4, 6}).reshape({6, 4});

  auto param_keys = OpParamCacheKeys::Empty();

  // Unfolds are mostly static shape, symbolic keygen not very useful.
  ViewSequence unfold = {UnfoldPrimitive{.start_index = 0,
                                         .limit_index = 9,
                                         .window_stride = 999,
                                         .window_size = 9}};
  TT_ASSERT_OK_AND_ASSIGN(
      param_keys, ViewSequenceCacheKey(unfold, *tensor.unsafeGetTensorImpl()));
  EXPECT_THAT(param_keys,
              ElementsAre(Pair("storage_offset", 0),
                          Pair("strides", FingerprintCat("", 4, 1))));
}

}  // namespace
}  // namespace torch_tpu
