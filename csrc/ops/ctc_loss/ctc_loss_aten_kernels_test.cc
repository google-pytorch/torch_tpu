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

// ANY_OP_IMPL_FILENAME_OK=unit test file

#include "csrc/ops/ctc_loss/ctc_loss_aten_kernels.h"

#include <array>
#include <cstdint>
#include <limits>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/Reduction.h"
#include "ATen/core/TensorBody.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_check.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "c10/util/Exception.h"
#include "csrc/common/compilation.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/to_string.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/ops/mlir_test_helper.h"
#include "csrc/ops/op_builder_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

constexpr int64_t kTime = 5;
constexpr int64_t kBatch = 2;
constexpr int64_t kNumLabels = 4;
constexpr int64_t kTargetLen = 2;

class CtcLossAtenKernelsTest : public testing::Test {
 protected:
  static at::Tensor MakePlaceholderTensor(Dimensions dimensions,
                                          const mlir::ElementType dtype) {
    absl::StatusOr<at::Tensor> tensor = MakePlaceholder(
        Shape(std::move(dimensions), dtype), /*requires_grad=*/false);
    ABSL_CHECK_OK(tensor.status());
    return *std::move(tensor);
  }

  static bool IsPosInfFloatSplat(mlir::Value value) {
    if (auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
            value.getDefiningOp())) {
      const auto dense =
          mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
      if (!dense || !dense.isSplat() ||
          !mlir::isa<mlir::FloatType>(dense.getElementType())) {
        return false;
      }
      const llvm::APFloat apf = dense.getSplatValue<llvm::APFloat>();
      return apf.isInfinity() && !apf.isNegative();
    }
    if (auto bcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
            value.getDefiningOp())) {
      return IsPosInfFloatSplat(bcast.getOperand());
    }
    return false;
  }

  static bool IsZeroFloatSplat(mlir::Value value) {
    if (auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
            value.getDefiningOp())) {
      const auto dense =
          mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
      return dense != nullptr && dense.isSplat() &&
             mlir::isa<mlir::FloatType>(dense.getElementType()) &&
             dense.getSplatValue<llvm::APFloat>().isZero();
    }
    if (auto bcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
            value.getDefiningOp())) {
      return IsZeroFloatSplat(bcast.getOperand());
    }
    return false;
  }

  static bool ValueReachesMainResult0(mlir::ModuleOp module,
                                      const mlir::Value start) {
    auto main_func = module.lookupSymbol<mlir::func::FuncOp>("main");
    if (!main_func || main_func.getBody().empty()) return false;
    mlir::Operation* term = main_func.getBody().front().getTerminator();
    if (!term || term->getNumOperands() == 0) return false;
    const mlir::Value ret0 = term->getOperand(0);

    llvm::SmallVector<mlir::Value> worklist = {start};
    llvm::SmallDenseSet<mlir::Value> visited;
    while (!worklist.empty()) {
      const mlir::Value cur = worklist.pop_back_val();
      if (cur == ret0) return true;
      if (!visited.insert(cur).second) continue;
      for (mlir::Operation* user : cur.getUsers()) {
        for (const mlir::Value res : user->getResults()) {
          worklist.push_back(res);
        }
      }
    }
    return false;
  }

  static mlir::stablehlo::SelectOp FindZeroInfinityPosInfMask(
      mlir::ModuleOp module) {
    mlir::stablehlo::SelectOp found;
    module.walk([&](mlir::stablehlo::SelectOp select_op) {
      if (!IsZeroFloatSplat(select_op.getOnTrue())) return;
      mlir::Value pred = select_op.getPred();
      if (auto bcast =
              mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
                  pred.getDefiningOp())) {
        pred = bcast.getOperand();
      }
      auto cmp = mlir::dyn_cast_or_null<mlir::stablehlo::CompareOp>(
          pred.getDefiningOp());
      if (!cmp || cmp.getComparisonDirection() !=
                      mlir::stablehlo::ComparisonDirection::EQ) {
        return;
      }
      if (IsPosInfFloatSplat(cmp.getRhs()) ||
          IsPosInfFloatSplat(cmp.getLhs())) {
        found = select_op;
      }
    });
    return found;
  }

  static bool HasZeroInfinityPosInfMask(mlir::ModuleOp module) {
    return static_cast<bool>(FindZeroInfinityPosInfMask(module));
  }

 private:
  const ScopedEagerMode eager_mode_{EagerMode::kInternalCompileFxGraph};
};

TEST_F(CtcLossAtenKernelsTest, RawCtcLossIgnoresZeroInfinityInForward) {
  const at::Tensor log_probs = MakePlaceholderTensor(
      {kTime, kBatch, kNumLabels}, mlir::ElementType::F32);
  const at::Tensor targets =
      MakePlaceholderTensor({kBatch, kTargetLen}, mlir::ElementType::I64);
  const at::Tensor input_lengths =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);
  const at::Tensor target_lengths =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);

  const auto [nll_no_zero, alpha_no_zero] =
      AtenCtcLossTensor(log_probs, targets, input_lengths, target_lengths,
                        /*blank=*/0, /*zero_infinity=*/false);
  EXPECT_EQ(nll_no_zero.sizes(), at::IntArrayRef({kBatch}));
  EXPECT_EQ(alpha_no_zero.sizes(),
            at::IntArrayRef({kBatch, kTime, 2 * kTargetLen + 1}));
  const auto [nll_zero_inf, alpha_zero_inf] =
      AtenCtcLossTensor(log_probs, targets, input_lengths, target_lengths,
                        /*blank=*/0, /*zero_infinity=*/true);

  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule mod_no_zero,
      ExtractMlirFromGraph({log_probs, targets, input_lengths, target_lengths},
                           {nll_no_zero, alpha_no_zero},
                           /*use_stablehlo_bounds=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule mod_zero_inf,
      ExtractMlirFromGraph({log_probs, targets, input_lengths, target_lengths},
                           {nll_zero_inf, alpha_zero_inf},
                           /*use_stablehlo_bounds=*/false));

  // Raw _ctc_loss ignores `zero_infinity` in forward and leaves +inf intact.
  EXPECT_EQ(DebugString(mod_no_zero.get()), DebugString(mod_zero_inf.get()));
  EXPECT_FALSE(HasZeroInfinityPosInfMask(mod_zero_inf.get()));
}

TEST_F(CtcLossAtenKernelsTest, PublicCtcLossZerosPosInfBeforeReduction) {
  const at::Tensor log_probs_3d = MakePlaceholderTensor(
      {kTime, kBatch, kNumLabels}, mlir::ElementType::F32);
  const at::Tensor log_probs_2d =
      MakePlaceholderTensor({kTime, kNumLabels}, mlir::ElementType::F32);
  const at::Tensor targets =
      MakePlaceholderTensor({kBatch, kTargetLen}, mlir::ElementType::I64);
  const at::Tensor input_lengths =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);
  const at::Tensor target_lengths =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);

  for (const int64_t reduction :
       {at::Reduction::None, at::Reduction::Sum, at::Reduction::Mean}) {
    for (const bool zero_infinity : {false, true}) {
      SCOPED_TRACE(testing::Message() << "reduction=" << reduction
                                      << ", zero_infinity=" << zero_infinity);
      const at::Tensor loss = AtenCtcLossPublicTensorAutograd(
          log_probs_3d, targets, input_lengths, target_lengths, /*blank=*/0,
          reduction, zero_infinity);
      TT_ASSERT_OK_AND_ASSIGN(
          ContextedModule ctx_mod,
          ExtractMlirFromGraph(
              {log_probs_3d, targets, input_lengths, target_lengths}, {loss},
              /*use_stablehlo_bounds=*/false));
      mlir::stablehlo::SelectOp pos_inf_mask =
          FindZeroInfinityPosInfMask(ctx_mod.get());
      EXPECT_EQ(static_cast<bool>(pos_inf_mask), zero_infinity);
      if (zero_infinity && pos_inf_mask) {
        EXPECT_TRUE(
            ValueReachesMainResult0(ctx_mod.get(), pos_inf_mask.getResult()));
      }
    }
  }

  // Also cover the inference-only public entry point (`CtcLossPublicInternal`)
  // and 2D unbatched input.
  const at::Tensor infer_loss_3d = AtenCtcLossPublicTensor(
      log_probs_3d, targets, input_lengths, target_lengths, /*blank=*/0,
      at::Reduction::None, /*zero_infinity=*/true);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule infer_mod,
      ExtractMlirFromGraph(
          {log_probs_3d, targets, input_lengths, target_lengths},
          {infer_loss_3d}, /*use_stablehlo_bounds=*/false));
  mlir::stablehlo::SelectOp infer_mask =
      FindZeroInfinityPosInfMask(infer_mod.get());
  ASSERT_TRUE(infer_mask);
  EXPECT_TRUE(ValueReachesMainResult0(infer_mod.get(), infer_mask.getResult()));

  const at::Tensor targets_1 =
      MakePlaceholderTensor({1, kTargetLen}, mlir::ElementType::I64);
  const at::Tensor input_lengths_1 =
      MakePlaceholderTensor({1}, mlir::ElementType::I32);
  const at::Tensor target_lengths_1 =
      MakePlaceholderTensor({1}, mlir::ElementType::I32);
  const at::Tensor loss_2d = AtenCtcLossPublicTensorAutograd(
      log_probs_2d, targets_1, input_lengths_1, target_lengths_1, /*blank=*/0,
      at::Reduction::Mean, /*zero_infinity=*/true);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule mod_2d,
      ExtractMlirFromGraph(
          {log_probs_2d, targets_1, input_lengths_1, target_lengths_1},
          {loss_2d}, /*use_stablehlo_bounds=*/false));
  EXPECT_TRUE(HasZeroInfinityPosInfMask(mod_2d.get()));
}

TEST_F(CtcLossAtenKernelsTest, ValidatesLogProbsRankEmptyAndBlankEagerly) {
  const at::Tensor lp_1d = MakePlaceholderTensor({5}, mlir::ElementType::F32);
  const at::Tensor lp_empty =
      MakePlaceholderTensor({0, kBatch, 3}, mlir::ElementType::F32);
  const at::Tensor lp_valid =
      MakePlaceholderTensor({kTime, kBatch, 3}, mlir::ElementType::F32);
  const at::Tensor targets =
      MakePlaceholderTensor({kBatch, kTargetLen}, mlir::ElementType::I64);
  const at::Tensor input_lengths =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);
  const at::Tensor target_lengths =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);
  const at::Tensor grad_out =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::F32);
  const at::Tensor nll =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::F32);
  const at::Tensor log_alpha = MakePlaceholderTensor(
      {kBatch, kTime, 2 * kTargetLen + 1}, mlir::ElementType::F32);

  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensor(lp_1d, targets, input_lengths,
                                      target_lengths, /*blank=*/0,
                                      at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected log_probs to be 2D or 3D, got 1D")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensorAutograd(lp_1d, targets, input_lengths,
                                              target_lengths, /*blank=*/0,
                                              at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected log_probs to be 2D or 3D, got 1D")));

  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensor(lp_empty, targets, input_lengths,
                                      target_lengths, /*blank=*/0,
                                      at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected log_probs to be non-empty, got shape [0, 2, 3]")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensorAutograd(lp_empty, targets, input_lengths,
                                              target_lengths, /*blank=*/0,
                                              at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected log_probs to be non-empty, got shape [0, 2, 3]")));

  for (const int64_t bad_blank : {int64_t{-1}, int64_t{3}}) {
    SCOPED_TRACE(testing::Message() << "bad_blank=" << bad_blank);
    EXPECT_THAT(
        [&] {
          (void)AtenCtcLossTensor(lp_valid, targets, input_lengths,
                                  target_lengths, bad_blank, false);
        },
        ThrowsMessage<c10::Error>(
            HasSubstr("expected blank to be in range [0, 3), got " +
                      std::to_string(bad_blank))));
    EXPECT_THAT(
        [&] {
          (void)AtenCtcLossPublicTensor(lp_valid, targets, input_lengths,
                                        target_lengths, bad_blank,
                                        at::Reduction::Mean, false);
        },
        ThrowsMessage<c10::Error>(
            HasSubstr("expected blank to be in range [0, 3), got " +
                      std::to_string(bad_blank))));
    EXPECT_THAT(
        [&] {
          (void)AtenCtcLossPublicTensorAutograd(
              lp_valid, targets, input_lengths, target_lengths, bad_blank,
              at::Reduction::Mean, false);
        },
        ThrowsMessage<c10::Error>(
            HasSubstr("expected blank to be in range [0, 3), got " +
                      std::to_string(bad_blank))));
  }

  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossBackwardTensor(grad_out, lp_1d, targets, input_lengths,
                                        target_lengths, nll, log_alpha,
                                        /*blank=*/0, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected log_probs to be 3D, got 1D")));

  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossBackwardTensor(grad_out, lp_valid, targets,
                                        input_lengths, target_lengths, nll,
                                        log_alpha, /*blank=*/3, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected blank to be in range [0, 3), got 3")));

  const at::Tensor valid_bwd = AtenCtcLossBackwardTensor(
      grad_out, lp_valid, targets, input_lengths, target_lengths, nll,
      log_alpha, /*blank=*/0, /*zero_infinity=*/true);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule bwd_mod,
      ExtractMlirFromGraph({grad_out, lp_valid, targets, input_lengths,
                            target_lengths, nll, log_alpha},
                           {valid_bwd}, /*use_stablehlo_bounds=*/false));
  EXPECT_TRUE(HasZeroInfinityPosInfMask(bwd_mod.get()));
}

TEST_F(CtcLossAtenKernelsTest, PublicMeanFlattensNon1dTargetLengths) {
  const at::Tensor log_probs_3d = MakePlaceholderTensor(
      {kTime, kBatch, kNumLabels}, mlir::ElementType::F32);
  const at::Tensor log_probs_2d =
      MakePlaceholderTensor({kTime, kNumLabels}, mlir::ElementType::F32);
  const at::Tensor targets_3d =
      MakePlaceholderTensor({kBatch, kTargetLen}, mlir::ElementType::I64);
  const at::Tensor in_lens_2d =
      MakePlaceholderTensor({1, kBatch}, mlir::ElementType::I32);
  const at::Tensor tgt_lens_2d =
      MakePlaceholderTensor({1, kBatch}, mlir::ElementType::I32);

  const at::Tensor loss_2d_lens = AtenCtcLossPublicTensorAutograd(
      log_probs_3d, targets_3d, in_lens_2d, tgt_lens_2d, /*blank=*/0,
      at::Reduction::Mean, /*zero_infinity=*/false);
  EXPECT_EQ(loss_2d_lens.dim(), 0);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule mod_2d_lens,
      ExtractMlirFromGraph({log_probs_3d, targets_3d, in_lens_2d, tgt_lens_2d},
                           {loss_2d_lens}, /*use_stablehlo_bounds=*/false));
  EXPECT_TRUE(mod_2d_lens.get());
  bool found_2d_batch_div = false;
  mod_2d_lens.get().walk([&](mlir::stablehlo::DivOp div_op) {
    const auto div_type =
        mlir::dyn_cast<mlir::RankedTensorType>(div_op.getResult().getType());
    ASSERT_TRUE(div_type);
    EXPECT_LE(div_type.getRank(), 1);
    if (div_type.getShape() == llvm::ArrayRef<int64_t>{kBatch}) {
      found_2d_batch_div = true;
    }
  });
  EXPECT_TRUE(found_2d_batch_div);

  const at::Tensor targets_1 =
      MakePlaceholderTensor({1, kTargetLen}, mlir::ElementType::I64);
  const at::Tensor in_len_0d =
      MakePlaceholderTensor({}, mlir::ElementType::I32);
  const at::Tensor tgt_len_0d =
      MakePlaceholderTensor({}, mlir::ElementType::I32);
  const at::Tensor loss_0d_lens = AtenCtcLossPublicTensorAutograd(
      log_probs_2d, targets_1, in_len_0d, tgt_len_0d, /*blank=*/0,
      at::Reduction::Mean, /*zero_infinity=*/false);
  EXPECT_EQ(loss_0d_lens.dim(), 0);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule mod_0d_lens,
      ExtractMlirFromGraph({log_probs_2d, targets_1, in_len_0d, tgt_len_0d},
                           {loss_0d_lens}, /*use_stablehlo_bounds=*/false));
  EXPECT_TRUE(mod_0d_lens.get());
  bool found_0d_unit_div = false;
  mod_0d_lens.get().walk([&](mlir::stablehlo::DivOp div_op) {
    const auto div_type =
        mlir::dyn_cast<mlir::RankedTensorType>(div_op.getResult().getType());
    ASSERT_TRUE(div_type);
    EXPECT_LE(div_type.getRank(), 1);
    if (div_type.getShape() == llvm::ArrayRef<int64_t>{1}) {
      found_0d_unit_div = true;
    }
  });
  EXPECT_TRUE(found_0d_unit_div);
}

TEST_F(CtcLossAtenKernelsTest, ValidatesInputsDtypesAndLengthBoundsEagerly) {
  const at::Tensor log_probs = MakePlaceholderTensor(
      {kTime, kBatch, kNumLabels}, mlir::ElementType::F32);
  const at::Tensor targets =
      MakePlaceholderTensor({kBatch, kTargetLen}, mlir::ElementType::I64);
  const at::Tensor targets_f32 =
      MakePlaceholderTensor({kBatch, kTargetLen}, mlir::ElementType::F32);
  const at::Tensor targets_i16 =
      MakePlaceholderTensor({kBatch, kTargetLen}, mlir::ElementType::I16);
  const at::Tensor targets_bad_batch =
      MakePlaceholderTensor({kBatch + 1, kTargetLen}, mlir::ElementType::I64);
  const at::Tensor targets_1d_len3 =
      MakePlaceholderTensor({3}, mlir::ElementType::I64);
  const at::Tensor input_lengths =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);
  const at::Tensor target_lengths =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);
  const at::Tensor lengths_bad_size =
      MakePlaceholderTensor({kBatch + 1}, mlir::ElementType::I32);
  const at::Tensor lengths_f32 =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::F32);
  const at::Tensor lengths_bool =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::PRED);
  const at::Tensor grad_out =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::F32);
  const at::Tensor nll =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::F32);
  const at::Tensor log_alpha = MakePlaceholderTensor(
      {kBatch, kTime, 2 * kTargetLen + 1}, mlir::ElementType::F32);

  const at::Tensor lp_i32 = MakePlaceholderTensor({kTime, kBatch, kNumLabels},
                                                  mlir::ElementType::I32);
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossTensor(lp_i32, targets, input_lengths, target_lengths,
                                /*blank=*/0, false);
      },
      ThrowsMessage<c10::Error>(HasSubstr("not implemented for")));

  for (const at::Tensor& bad_targets : {targets_f32, targets_i16}) {
    SCOPED_TRACE(testing::Message()
                 << "bad_targets=" << ToString(bad_targets.scalar_type()));
    EXPECT_THAT(
        [&] {
          (void)AtenCtcLossTensor(log_probs, bad_targets, input_lengths,
                                  target_lengths, /*blank=*/0, false);
        },
        ThrowsMessage<c10::Error>(
            HasSubstr("expected targets dtype to be int32 or int64")));
    EXPECT_THAT(
        [&] {
          (void)AtenCtcLossBackwardTensor(grad_out, log_probs, bad_targets,
                                          input_lengths, target_lengths, nll,
                                          log_alpha, /*blank=*/0, false);
        },
        ThrowsMessage<c10::Error>(
            HasSubstr("expected targets dtype to be int32 or int64")));
  }

  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensor(log_probs, targets_bad_batch,
                                      input_lengths, target_lengths,
                                      /*blank=*/0, at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected targets dim 0 to have size batch_size")));

  for (const at::Tensor& bad_lengths : {lengths_f32, lengths_bool}) {
    SCOPED_TRACE(testing::Message()
                 << "bad_lengths=" << ToString(bad_lengths.scalar_type()));
    EXPECT_THAT(
        [&] {
          (void)AtenCtcLossTensor(log_probs, targets, bad_lengths,
                                  target_lengths, /*blank=*/0, false);
        },
        ThrowsMessage<c10::Error>(HasSubstr(
            "expected input_lengths to have an integer dtype, got ")));
    EXPECT_THAT(
        [&] {
          (void)AtenCtcLossPublicTensor(log_probs, targets, input_lengths,
                                        bad_lengths, /*blank=*/0,
                                        at::Reduction::Mean, false);
        },
        ThrowsMessage<c10::Error>(HasSubstr(
            "expected target_lengths to have an integer dtype, got ")));
    EXPECT_THAT(
        [&] {
          (void)AtenCtcLossBackwardTensor(grad_out, log_probs, targets,
                                          bad_lengths, target_lengths, nll,
                                          log_alpha, /*blank=*/0, false);
        },
        ThrowsMessage<c10::Error>(HasSubstr(
            "expected input_lengths to have an integer dtype, got ")));
  }

  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensor(log_probs, targets, lengths_bad_size,
                                      target_lengths, /*blank=*/0,
                                      at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected input_lengths to have batch_size (2) elements")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensor(log_probs, targets, input_lengths,
                                      lengths_bad_size, /*blank=*/0,
                                      at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected target_lengths to have batch_size (2) elements")));

  EXPECT_THAT(
      [&] {
        (void)AtenCtcLoss(log_probs, targets, {-1, 5}, {2, 2}, /*blank=*/0,
                          false);
      },
      ThrowsMessage<c10::Error>(HasSubstr("expected input_lengths >= 0")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLoss(log_probs, targets, {kTime + 1, 5}, {2, 2},
                          /*blank=*/0, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected input_lengths <= 5, got 6")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLoss(log_probs, targets, {5, 5}, {-1, 2}, /*blank=*/0,
                          false);
      },
      ThrowsMessage<c10::Error>(HasSubstr("expected target_lengths >= 0")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLoss(log_probs, targets, {5, 5}, {kTargetLen + 1, 1},
                          /*blank=*/0, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected targets to have size at least 3 at dim 1")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLoss(log_probs, targets_1d_len3, {5, 5}, {2, 2},
                          /*blank=*/0, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected 1D targets to have size 4, got 3")));

  // Guard 2 * s + 1 against signed int64 overflow.
  constexpr int64_t kOverflowTargetLen =
      (std::numeric_limits<int64_t>::max() - 1) / 2 + 1;
  const at::Tensor lp_b1 =
      MakePlaceholderTensor({kTime, 1, kNumLabels}, mlir::ElementType::F32);
  const at::Tensor targets_overflow =
      MakePlaceholderTensor({1, kOverflowTargetLen}, mlir::ElementType::I8);
  const at::Tensor len_b1 = MakePlaceholderTensor({1}, mlir::ElementType::I32);
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensor(lp_b1, targets_overflow, len_b1, len_b1,
                                      /*blank=*/0, at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected max target length in [0,")));

  // Length tensor dtype checks run before log_probs emptiness/rank and length
  // shape checks, and raw targets dtype checks run before targets rank checks.
  const at::Tensor empty_lp =
      MakePlaceholderTensor({0, kBatch, kNumLabels}, mlir::ElementType::F32);
  const at::Tensor lengths_f32_bad_size =
      MakePlaceholderTensor({kBatch + 1}, mlir::ElementType::F32);
  const at::Tensor targets_3d_f32 =
      MakePlaceholderTensor({kBatch, kTargetLen, 1}, mlir::ElementType::F32);
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossTensor(empty_lp, targets, lengths_f32_bad_size,
                                target_lengths, /*blank=*/0, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected input_lengths to have an integer dtype, got ")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensor(empty_lp, targets, lengths_f32_bad_size,
                                      target_lengths, /*blank=*/0,
                                      at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected input_lengths to have an integer dtype, got ")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossPublicTensorAutograd(
            empty_lp, targets, lengths_f32_bad_size, target_lengths,
            /*blank=*/0, at::Reduction::Mean, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected input_lengths to have an integer dtype, got ")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossBackwardTensor(grad_out, empty_lp, targets,
                                        lengths_f32_bad_size, target_lengths,
                                        nll, log_alpha, /*blank=*/0, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected input_lengths to have an integer dtype, got ")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossTensor(log_probs, targets_3d_f32, input_lengths,
                                target_lengths, /*blank=*/0, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected targets dtype to be int32 or int64")));
  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossBackwardTensor(grad_out, log_probs, targets_3d_f32,
                                        input_lengths, target_lengths, nll,
                                        log_alpha, /*blank=*/0, false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected targets dtype to be int32 or int64")));
}

TEST_F(CtcLossAtenKernelsTest, NonSyncModesSkipLengthD2H) {
  SetEagerMode(EagerMode::kDeferAndFuse);
  absl::Cleanup restore_mode = [] {
    SetEagerMode(EagerMode::kInternalCompileFxGraph);
  };

  const at::Tensor log_probs = MakePlaceholderTensor(
      {kTime, kBatch, kNumLabels}, mlir::ElementType::F32);
  const at::Tensor targets =
      MakePlaceholderTensor({kBatch, kTargetLen}, mlir::ElementType::I64);

  const DeviceStreamId stream = {
      .device_index = 0,
      .stream_id = NextStreamId(/*device_index=*/0),
  };
  const StreamId prev_stream_id =
      ExchangeCurrentStreamId(stream.device_index, stream.stream_id);
  ASSERT_TRUE(TryBeginActiveGraphCapture(stream).has_value());
  absl::Cleanup end_capture = [stream, prev_stream_id] {
    ExchangeCurrentStreamId(stream.device_index, prev_stream_id);
    EndStreamGraphCapture(stream.device_index, stream.stream_id);
    EndActiveGraphCapture();
  };

  const at::Tensor tpu_in_lens =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);
  const at::Tensor tpu_tgt_lens =
      MakePlaceholderTensor({kBatch}, mlir::ElementType::I32);
  const auto [nll, log_alpha] = AtenCtcLossTensor(
      log_probs, targets, tpu_in_lens, tpu_tgt_lens, /*blank=*/0,
      /*zero_infinity=*/false);
  EXPECT_EQ(nll.sizes(), at::IntArrayRef({kBatch}));
  EXPECT_EQ(log_alpha.sizes(),
            at::IntArrayRef({kBatch, kTime, 2 * kTargetLen + 1}));

  std::move(end_capture).Invoke();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto [defer_nll, defer_log_alpha] = AtenCtcLossTensor(
      log_probs, targets, tpu_in_lens, tpu_tgt_lens, /*blank=*/0,
      /*zero_infinity=*/false);
  EXPECT_EQ(defer_nll.sizes(), at::IntArrayRef({kBatch}));
  EXPECT_EQ(defer_log_alpha.sizes(),
            at::IntArrayRef({kBatch, kTime, 2 * kTargetLen + 1}));
}

TEST_F(CtcLossAtenKernelsTest, ForwardUsesUninitializedAlphaBuffer) {
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor log_probs,
      MakePlaceholder(Shape({8, 2, 5}, mlir::ElementType::F32),
                      /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor targets,
                          MakePlaceholder(Shape({2, 3}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor input_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor target_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));

  const auto [neg_log_likelihood, log_alpha] =
      AtenCtcLossTensor(log_probs, targets, input_lengths, target_lengths,
                        /*blank=*/0, /*zero_infinity=*/false);

  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule ctx_mod,
      ExtractMlirFromGraph({log_probs, targets, input_lengths, target_lengths},
                           {neg_log_likelihood, log_alpha},
                           /*use_stablehlo_bounds=*/false));

  EXPECT_GE(CountAllocateBuffers(ctx_mod.get()), 1);
  TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                          GetSingleWhileOp(ctx_mod.get()));
  ASSERT_GT(while_op->getNumOperands(), 2U);

  // Slot 2 seeds t=0 of `AllocateBuffer` before entering the recurrence loop.
  auto seed_dus = mlir::dyn_cast_or_null<mlir::stablehlo::DynamicUpdateSliceOp>(
      while_op->getOperand(2).getDefiningOp());
  ASSERT_TRUE(seed_dus);
  EXPECT_TRUE(VerifyAllocateBufferOp(
      mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
          seed_dus.getOperand().getDefiningOp()),
      {.shape = std::array<int64_t, 3>{2, 8, 7},
       .expect_f32 = true,
       .require_single_use = true}));
  for (mlir::Value idx : seed_dus.getStartIndices()) {
    auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
        idx.getDefiningOp());
    ASSERT_TRUE(cst);
    const auto dense = mlir::cast<mlir::DenseElementsAttr>(cst.getValue());
    EXPECT_EQ(dense.getSplatValue<int32_t>(), 0);
  }
  EXPECT_TRUE(VerifyWhileLoopDusSlot(while_op, /*slot=*/2));
}

TEST_F(CtcLossAtenKernelsTest, BackwardUsesUninitializedBetaBuffer) {
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor grad_out,
                          MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor log_probs,
      MakePlaceholder(Shape({8, 2, 5}, mlir::ElementType::F32),
                      /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor targets,
                          MakePlaceholder(Shape({2, 3}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor input_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor target_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor neg_log_likelihood,
                          MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor log_alpha,
      MakePlaceholder(Shape({2, 8, 7}, mlir::ElementType::F32),
                      /*requires_grad=*/false));

  const at::Tensor grad_log_probs = AtenCtcLossBackwardTensor(
      grad_out, log_probs, targets, input_lengths, target_lengths,
      neg_log_likelihood, log_alpha, /*blank=*/0, /*zero_infinity=*/false);

  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule ctx_mod,
      ExtractMlirFromGraph({grad_out, log_probs, targets, input_lengths,
                            target_lengths, neg_log_likelihood, log_alpha},
                           {grad_log_probs}, /*use_stablehlo_bounds=*/false));

  EXPECT_GE(CountAllocateBuffers(ctx_mod.get()), 1);
  TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                          GetSingleWhileOp(ctx_mod.get()));
  ASSERT_GT(while_op->getNumOperands(), 2U);
  EXPECT_TRUE(VerifyAllocateBufferOp(
      mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
          while_op->getOperand(2).getDefiningOp()),
      {.shape = std::array<int64_t, 3>{2, 8, 7},
       .expect_f32 = true,
       .require_single_use = true}));
  EXPECT_TRUE(VerifyWhileLoopDusSlot(while_op, /*slot=*/2));
}

TEST_F(CtcLossAtenKernelsTest,
       SingleTimestepAndBlankOnlyTargetsUseUninitializedBuffers) {
  for (const auto& [T, S, L] :
       {std::tuple<int64_t, int64_t, int64_t>{1, 1, 3},
        std::tuple<int64_t, int64_t, int64_t>{8, 0, 1}}) {
    SCOPED_TRACE(testing::Message() << "T=" << T << ", S=" << S << ", L=" << L);
    TT_ASSERT_OK_AND_ASSIGN(
        const at::Tensor log_probs,
        MakePlaceholder(Shape({T, 2, 5}, mlir::ElementType::F32),
                        /*requires_grad=*/false));
    TT_ASSERT_OK_AND_ASSIGN(
        const at::Tensor targets,
        MakePlaceholder(Shape({2, S}, mlir::ElementType::I64),
                        /*requires_grad=*/false));
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor input_lengths,
                            MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                            /*requires_grad=*/false));
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor target_lengths,
                            MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                            /*requires_grad=*/false));
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor grad_out,
                            MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                            /*requires_grad=*/false));
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor neg_log_likelihood,
                            MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                            /*requires_grad=*/false));
    TT_ASSERT_OK_AND_ASSIGN(
        const at::Tensor log_alpha,
        MakePlaceholder(Shape({2, T, L}, mlir::ElementType::F32),
                        /*requires_grad=*/false));

    const auto [fwd_loss, fwd_alpha] =
        AtenCtcLossTensor(log_probs, targets, input_lengths, target_lengths,
                          /*blank=*/0, /*zero_infinity=*/false);
    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule fwd_mod,
        ExtractMlirFromGraph(
            {log_probs, targets, input_lengths, target_lengths},
            {fwd_loss, fwd_alpha},
            /*use_stablehlo_bounds=*/false));
    if (T == 1) {
      // At T=1, Canonicalizer folds the full-tensor `{2, 1, 3}`
      // DynamicUpdateSlice directly to `alpha_0_unsqueezed` and DCEs
      // `AllocateBuffer` while keeping the `WhileOp`.
      EXPECT_EQ(CountAllocateBuffers(fwd_mod.get()), 0);
      EXPECT_THAT(GetSingleWhileOp(fwd_mod.get()), IsOk());
    } else {
      EXPECT_EQ(CountAllocateBuffers(fwd_mod.get()), 1);
      TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp fwd_while,
                              GetSingleWhileOp(fwd_mod.get()));
      auto fwd_seed =
          mlir::dyn_cast_or_null<mlir::stablehlo::DynamicUpdateSliceOp>(
              fwd_while->getOperand(2).getDefiningOp());
      ASSERT_TRUE(fwd_seed);
      EXPECT_TRUE(VerifyAllocateBufferOp(
          mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
              fwd_seed.getOperand().getDefiningOp()),
          {.shape = std::array<int64_t, 3>{2, T, L},
           .expect_f32 = true,
           .require_single_use = true}));
      EXPECT_TRUE(VerifyWhileLoopDusSlot(fwd_while, /*slot=*/2));
    }

    const at::Tensor grad_log_probs = AtenCtcLossBackwardTensor(
        grad_out, log_probs, targets, input_lengths, target_lengths,
        neg_log_likelihood, log_alpha, /*blank=*/0, /*zero_infinity=*/false);
    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule bwd_mod,
        ExtractMlirFromGraph({grad_out, log_probs, targets, input_lengths,
                              target_lengths, neg_log_likelihood, log_alpha},
                             {grad_log_probs},
                             /*use_stablehlo_bounds=*/false));
    EXPECT_TRUE(VerifyLiveAllocateBuffers(bwd_mod.get(), {}));
    TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp bwd_while,
                            GetSingleWhileOp(bwd_mod.get()));
    EXPECT_TRUE(VerifyAllocateBufferOp(
        mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
            bwd_while->getOperand(2).getDefiningOp()),
        {.shape = std::array<int64_t, 3>{2, T, L},
         .expect_f32 = true,
         .require_single_use = true}));
    EXPECT_TRUE(VerifyWhileLoopDusSlot(bwd_while, /*slot=*/2));
  }
}

TEST_F(CtcLossAtenKernelsTest, RejectsTimeExceedingInt32Max) {
  const int64_t oversized_t =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor log_probs,
      MakePlaceholder(Shape({oversized_t, 2, 5}, mlir::ElementType::F32),
                      /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor targets,
                          MakePlaceholder(Shape({2, 3}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor input_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor target_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor grad_out,
                          MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor neg_log_likelihood,
                          MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor log_alpha,
      MakePlaceholder(Shape({2, oversized_t, 7}, mlir::ElementType::F32),
                      /*requires_grad=*/false));

  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossTensor(log_probs, targets, input_lengths,
                                target_lengths, /*blank=*/0,
                                /*zero_infinity=*/false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected input sequence length to be <=")));

  EXPECT_THAT(
      [&] {
        (void)AtenCtcLossBackwardTensor(grad_out, log_probs, targets,
                                        input_lengths, target_lengths,
                                        neg_log_likelihood, log_alpha,
                                        /*blank=*/0, /*zero_infinity=*/false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected input sequence length to be <=")));
}

TEST_F(CtcLossAtenKernelsTest, RejectsDynamicShapesRecoverably) {
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor dyn_log_probs,
      MakePlaceholder(Shape({8, 2, 5}, mlir::ElementType::F32, {{0, 2, 8}}),
                      /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor static_log_probs,
      MakePlaceholder(Shape({8, 2, 5}, mlir::ElementType::F32),
                      /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor targets,
                          MakePlaceholder(Shape({2, 3}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor input_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor target_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor grad_out,
                          MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor neg_log_likelihood,
                          MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor dyn_log_alpha,
      MakePlaceholder(Shape({2, 8, 7}, mlir::ElementType::F32, {{1, 2, 8}}),
                      /*requires_grad=*/false));

  const auto [fwd_loss, fwd_alpha] =
      AtenCtcLossTensor(dyn_log_probs, targets, input_lengths, target_lengths,
                        /*blank=*/0, /*zero_infinity=*/false);
  EXPECT_THAT(
      ExtractMlirFromGraph(
          {dyn_log_probs, targets, input_lengths, target_lengths},
          {fwd_loss, fwd_alpha}, /*use_stablehlo_bounds=*/true)
          .status(),
      StatusIs(
          error::kInvalidArgument,
          HasSubstr(
              "expected all dimensions of the log_probs tensor to be static, "
              "got")));

  const at::Tensor grad_log_probs = AtenCtcLossBackwardTensor(
      grad_out, static_log_probs, targets, input_lengths, target_lengths,
      neg_log_likelihood, dyn_log_alpha, /*blank=*/0, /*zero_infinity=*/false);
  EXPECT_THAT(
      ExtractMlirFromGraph({grad_out, static_log_probs, targets, input_lengths,
                            target_lengths, neg_log_likelihood, dyn_log_alpha},
                           {grad_log_probs}, /*use_stablehlo_bounds=*/true)
          .status(),
      StatusIs(
          error::kInvalidArgument,
          HasSubstr(
              "expected all dimensions of the log_alpha tensor to be static, "
              "got")));
}

TEST_F(CtcLossAtenKernelsTest, AcceptsMaxInt32Timestep) {
  const int64_t max_t = std::numeric_limits<int32_t>::max();
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor log_probs,
      MakePlaceholder(Shape({max_t, 2, 5}, mlir::ElementType::F32),
                      /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor targets,
                          MakePlaceholder(Shape({2, 3}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor input_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor target_lengths,
                          MakePlaceholder(Shape({2}, mlir::ElementType::I64),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor grad_out,
                          MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor neg_log_likelihood,
                          MakePlaceholder(Shape({2}, mlir::ElementType::F32),
                                          /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor log_alpha,
      MakePlaceholder(Shape({2, max_t, 7}, mlir::ElementType::F32),
                      /*requires_grad=*/false));
  const auto [fwd_loss, fwd_alpha] =
      AtenCtcLossTensor(log_probs, targets, input_lengths, target_lengths,
                        /*blank=*/0, /*zero_infinity=*/false);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule fwd_mod,
      ExtractMlirFromGraph({log_probs, targets, input_lengths, target_lengths},
                           {fwd_loss, fwd_alpha},
                           /*use_stablehlo_bounds=*/false));
  EXPECT_EQ(CountAllocateBuffers(fwd_mod.get()), 1);
  TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp fwd_while,
                          GetSingleWhileOp(fwd_mod.get()));
  auto fwd_seed = mlir::dyn_cast_or_null<mlir::stablehlo::DynamicUpdateSliceOp>(
      fwd_while->getOperand(2).getDefiningOp());
  ASSERT_TRUE(fwd_seed);
  EXPECT_TRUE(VerifyAllocateBufferOp(
      mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
          fwd_seed.getOperand().getDefiningOp()),
      {.shape = std::array<int64_t, 3>{2, max_t, 7},
       .expect_f32 = true,
       .require_single_use = true}));
  EXPECT_TRUE(VerifyWhileLoopDusSlot(fwd_while, /*slot=*/2));

  const at::Tensor grad_log_probs = AtenCtcLossBackwardTensor(
      grad_out, log_probs, targets, input_lengths, target_lengths,
      neg_log_likelihood, log_alpha, /*blank=*/0, /*zero_infinity=*/false);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule bwd_mod,
      ExtractMlirFromGraph({grad_out, log_probs, targets, input_lengths,
                            target_lengths, neg_log_likelihood, log_alpha},
                           {grad_log_probs}, /*use_stablehlo_bounds=*/false));
  EXPECT_TRUE(VerifyLiveAllocateBuffers(bwd_mod.get(), {}));
}

}  // namespace
}  // namespace torch_tpu
