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

#include <cstdint>
#include <string>
#include <utility>

#include "ATen/core/Reduction.h"
#include "ATen/core/TensorBody.h"
#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "c10/util/Exception.h"
#include "csrc/common/compilation.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/internal/compile/compiled_mode.h"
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

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

constexpr int64_t kTime = 5;
constexpr int64_t kBatch = 2;
constexpr int64_t kNumLabels = 4;
constexpr int64_t kTargetLen = 2;

class CtcLossAtenKernelsTest : public testing::Test {
 protected:
  CtcLossAtenKernelsTest() : prev_mode_(GetEagerMode()) {
    SetEagerMode(EagerMode::kInternalCompileFxGraph);
  }

  ~CtcLossAtenKernelsTest() override { SetEagerMode(prev_mode_); }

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
  const EagerMode prev_mode_;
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

}  // namespace
}  // namespace torch_tpu
