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

#include "csrc/ops/mlir_test_helper.h"

#include <cstddef>
#include <cstdint>
#include <optional>

#include "ATen/core/TensorBody.h"
#include "absl/algorithm/container.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/util/ArrayRef.h"
#include "csrc/common/to_string.h"
#include "gtest/gtest.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace torch_tpu {
namespace {

bool IsZeroSplat(const mlir::Value value) {
  if (auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
          value.getDefiningOp())) {
    const auto attr = mlir::dyn_cast<mlir::DenseElementsAttr>(cst.getValue());
    if (attr == nullptr || !attr.isSplat()) {
      return false;
    }
    if (mlir::isa<mlir::FloatType>(attr.getElementType())) {
      return attr.getSplatValue<llvm::APFloat>().isZero();
    }
    if (mlir::isa<mlir::IntegerType>(attr.getElementType())) {
      return attr.getSplatValue<llvm::APInt>().isZero();
    }
    return false;
  }
  if (auto bcast = mlir::dyn_cast_or_null<mlir::stablehlo::BroadcastInDimOp>(
          value.getDefiningOp())) {
    return IsZeroSplat(bcast.getOperand());
  }
  return false;
}

bool IsAllocateBuffer(mlir::Operation* const op) {
  auto cc = mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(op);
  return cc && cc.getCallTargetName() == "AllocateBuffer";
}

bool IsAllocateBuffer(const mlir::Value value) {
  return IsAllocateBuffer(value.getDefiningOp());
}

bool IsWriteOnlyDusSlot(mlir::stablehlo::WhileOp while_op,
                        const unsigned slot) {
  return VerifyWhileLoopDusSlot(while_op, slot, DusSlotLiveness::kAny);
}

testing::AssertionResult VerifyNoZeroInitializedWriteOnlyDusSlots(
    mlir::stablehlo::WhileOp while_op) {
  for (unsigned slot = 0; slot < while_op->getNumOperands(); ++slot) {
    if (IsWriteOnlyDusSlot(while_op, slot) &&
        IsZeroSplat(while_op->getOperand(slot))) {
      return testing::AssertionFailure()
             << "expected write-only DUS while slot " << slot
             << " not to be zero-initialized";
    }
  }
  return testing::AssertionSuccess();
}

testing::AssertionResult VerifyAllocateBufferWhileUse(
    mlir::stablehlo::CustomCallOp alloc) {
  if (testing::AssertionResult alloc_ok = VerifyAllocateBufferOp(alloc);
      !alloc_ok) {
    return alloc_ok;
  }
  const mlir::Value alloc_val = alloc.getResult(0);
  if (!alloc_val.hasOneUse()) {
    return testing::AssertionFailure()
           << "expected AllocateBuffer result to have exactly one use";
  }
  mlir::OpOperand& use = *alloc_val.getUses().begin();
  auto while_op = mlir::dyn_cast<mlir::stablehlo::WhileOp>(use.getOwner());
  if (!while_op) {
    return testing::AssertionFailure()
           << "expected AllocateBuffer user to be stablehlo.while";
  }
  return VerifyWhileLoopDusSlot(while_op, use.getOperandNumber(),
                                DusSlotLiveness::kRequireLive);
}

std::optional<size_t> FindParamAccumIndex(
    const mlir::Value init, const absl::Span<const int64_t> param_accum_dim0s) {
  const auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(init.getType());
  if (!ranked || ranked.getRank() == 0 || ranked.getRank() > 2) {
    return std::nullopt;
  }
  const auto it = absl::c_find(param_accum_dim0s, ranked.getDimSize(0));
  if (it == param_accum_dim0s.end()) {
    return std::nullopt;
  }
  return static_cast<size_t>(it - param_accum_dim0s.begin());
}

testing::AssertionResult VerifyParamAccumulatorSlot(
    const mlir::Value init, const unsigned slot, const bool require_zero_init) {
  if (IsAllocateBuffer(init)) {
    return testing::AssertionFailure() << "expected param accumulator slot "
                                       << slot << " not to use AllocateBuffer";
  }
  if (require_zero_init && !IsZeroSplat(init)) {
    return testing::AssertionFailure()
           << "expected zero splat for param accumulator slot " << slot;
  }
  return testing::AssertionSuccess();
}

testing::AssertionResult VerifyParamAccumulatorsInWhile(
    mlir::stablehlo::WhileOp while_op,
    const absl::Span<const int64_t> param_accum_dim0s,
    const bool require_zero_init,
    llvm::SmallVectorImpl<int>& matched_param_accum_counts) {
  for (unsigned slot = 0; slot < while_op->getNumOperands(); ++slot) {
    const mlir::Value init = while_op->getOperand(slot);
    const std::optional<size_t> dim_idx =
        FindParamAccumIndex(init, param_accum_dim0s);
    if (!dim_idx.has_value()) {
      continue;
    }
    if (testing::AssertionResult ok =
            VerifyParamAccumulatorSlot(init, slot, require_zero_init);
        !ok) {
      return ok;
    }
    ++matched_param_accum_counts[*dim_idx];
  }
  return testing::AssertionSuccess();
}

testing::AssertionResult VerifyParamAccumulators(
    const llvm::ArrayRef<mlir::stablehlo::WhileOp> while_ops,
    const absl::Span<const int64_t> param_accum_dim0s,
    const bool require_zero_init) {
  if (param_accum_dim0s.empty()) {
    return testing::AssertionFailure()
           << "expected non-empty param_accum_dim0s when "
              "check_zero_param_accums is enabled";
  }
  llvm::SmallVector<int> matched_param_accum_counts(param_accum_dim0s.size(),
                                                    0);
  for (mlir::stablehlo::WhileOp while_op : while_ops) {
    if (testing::AssertionResult ok = VerifyParamAccumulatorsInWhile(
            while_op, param_accum_dim0s, require_zero_init,
            matched_param_accum_counts);
        !ok) {
      return ok;
    }
  }
  for (size_t i = 0; i < param_accum_dim0s.size(); ++i) {
    if (matched_param_accum_counts[i] == 0) {
      return testing::AssertionFailure()
             << "expected at least one matched param accumulator with dim0="
             << param_accum_dim0s[i] << ", got 0";
    }
  }
  return testing::AssertionSuccess();
}

}  // namespace

int CountAllocateBuffers(mlir::ModuleOp module) {
  int count = 0;
  module.walk([&count](mlir::stablehlo::CustomCallOp cc) {
    if (IsAllocateBuffer(cc)) {
      ++count;
    }
  });
  return count;
}

absl::StatusOr<mlir::stablehlo::WhileOp> GetSingleWhileOp(
    mlir::ModuleOp module) {
  llvm::SmallVector<mlir::stablehlo::WhileOp> while_ops;
  module.walk(
      [&while_ops](mlir::stablehlo::WhileOp op) { while_ops.push_back(op); });
  if (while_ops.size() != 1U) {
    return absl::InternalError(  // Test helper; avoids error_coverage macro.
        absl::StrCat("expected 1 stablehlo.while op, got ", while_ops.size()));
  }
  return while_ops.front();
}

testing::AssertionResult VerifyAllocateBufferOp(
    mlir::stablehlo::CustomCallOp alloc,
    const AllocateBufferExpectations& expected) {
  if (!alloc) {
    return testing::AssertionFailure() << "expected CustomCallOp";
  }
  if (alloc.getCallTargetName() != "AllocateBuffer") {
    return testing::AssertionFailure()
           << "expected AllocateBuffer call target, got "
           << alloc.getCallTargetName().str();
  }
  if (alloc.getNumOperands() != 0U) {
    return testing::AssertionFailure()
           << "expected AllocateBuffer to have 0 operands, got "
           << alloc.getNumOperands();
  }
  if (alloc.getHasSideEffect()) {
    return testing::AssertionFailure()
           << "expected AllocateBuffer has_side_effect to be false";
  }
  if (alloc.getNumResults() != 1U) {
    return testing::AssertionFailure()
           << "expected AllocateBuffer to have 1 result, got "
           << alloc.getNumResults();
  }
  if (expected.require_single_use && !alloc.getResult(0).hasOneUse()) {
    return testing::AssertionFailure()
           << "expected AllocateBuffer result to have exactly one use";
  }
  const auto alloc_type =
      mlir::dyn_cast<mlir::RankedTensorType>(alloc.getResult(0).getType());
  if (!alloc_type) {
    return testing::AssertionFailure()
           << "expected RankedTensorType AllocateBuffer result";
  }
  if (expected.shape.has_value()) {
    const llvm::ArrayRef<int64_t> actual_shape = alloc_type.getShape();
    if (absl::Span<const int64_t>(actual_shape.data(), actual_shape.size()) !=
        *expected.shape) {
      return testing::AssertionFailure()
             << "expected AllocateBuffer shape " << ToString(*expected.shape)
             << ", got " << ToString(actual_shape);
    }
  }
  if (expected.expect_f32 && !alloc_type.getElementType().isF32()) {
    return testing::AssertionFailure()
           << "expected F32 AllocateBuffer element, got "
           << ToString(alloc_type.getElementType());
  }
  return testing::AssertionSuccess();
}

testing::AssertionResult VerifyWhileLoopDusSlot(
    mlir::stablehlo::WhileOp while_op, const unsigned slot,
    const DusSlotLiveness liveness) {
  if (!while_op) {
    return testing::AssertionFailure() << "expected non-null WhileOp";
  }
  if (slot >= while_op->getNumOperands()) {
    return testing::AssertionFailure()
           << "while slot " << slot
           << " out of bounds for numOperands=" << while_op->getNumOperands();
  }
  if (!while_op.getCond().front().getArgument(slot).use_empty()) {
    return testing::AssertionFailure()
           << "expected cond argument at slot " << slot << " to be unused";
  }
  mlir::Block& body = while_op.getBody().front();
  mlir::Operation* const terminator = body.getTerminator();
  if (slot >= terminator->getNumOperands()) {
    return testing::AssertionFailure()
           << "while terminator missing operand at slot " << slot;
  }
  auto dus = mlir::dyn_cast_or_null<mlir::stablehlo::DynamicUpdateSliceOp>(
      terminator->getOperand(slot).getDefiningOp());
  if (!dus) {
    return testing::AssertionFailure()
           << "expected DynamicUpdateSliceOp feeding while body slot " << slot;
  }
  if (dus.getOperand() != body.getArgument(slot) ||
      !body.getArgument(slot).hasOneUse() || !dus.getResult().hasOneUse() ||
      dus.getResult().use_begin()->getOwner() != terminator) {
    return testing::AssertionFailure()
           << "expected body arg " << slot
           << " to be read only by DynamicUpdateSliceOp";
  }
  if (liveness == DusSlotLiveness::kRequireLive &&
      while_op.getResult(slot).use_empty()) {
    return testing::AssertionFailure()
           << "expected while result at slot " << slot << " to be live";
  }
  return testing::AssertionSuccess();
}

testing::AssertionResult VerifyWhileSlotUsesAllocateBuffer(
    mlir::stablehlo::WhileOp while_op, const unsigned slot,
    const absl::Span<const int64_t> expected_shape) {
  if (!while_op) {
    return testing::AssertionFailure() << "expected non-null WhileOp";
  }
  if (slot >= while_op->getNumOperands()) {
    return testing::AssertionFailure()
           << "while slot " << slot
           << " out of bounds for numOperands=" << while_op->getNumOperands();
  }
  auto alloc = mlir::dyn_cast_or_null<mlir::stablehlo::CustomCallOp>(
      while_op->getOperand(slot).getDefiningOp());
  AllocateBufferExpectations expected;
  expected.shape = expected_shape;
  expected.require_single_use = true;
  if (testing::AssertionResult alloc_ok =
          VerifyAllocateBufferOp(alloc, expected);
      !alloc_ok) {
    return alloc_ok;
  }
  return VerifyWhileLoopDusSlot(while_op, slot, DusSlotLiveness::kRequireLive);
}

testing::AssertionResult VerifyWhileSlotIsZeroInitialized(
    mlir::stablehlo::WhileOp while_op, const unsigned slot,
    const absl::Span<const int64_t> expected_shape) {
  if (!while_op) {
    return testing::AssertionFailure() << "expected non-null WhileOp";
  }
  if (slot >= while_op->getNumOperands()) {
    return testing::AssertionFailure()
           << "while slot " << slot
           << " out of bounds for numOperands=" << while_op->getNumOperands();
  }
  const mlir::Value init = while_op->getOperand(slot);
  if (IsAllocateBuffer(init)) {
    return testing::AssertionFailure()
           << "expected while slot " << slot
           << " to be zero-initialized, not AllocateBuffer";
  }
  if (!IsZeroSplat(init)) {
    return testing::AssertionFailure()
           << "expected while slot " << slot << " to be a zero splat";
  }
  const auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(init.getType());
  if (!ranked) {
    return testing::AssertionFailure()
           << "expected RankedTensorType on while slot " << slot;
  }
  const llvm::ArrayRef<int64_t> actual_shape = ranked.getShape();
  if (absl::Span<const int64_t>(actual_shape.data(), actual_shape.size()) !=
      expected_shape) {
    return testing::AssertionFailure()
           << "expected zero-init slot shape " << ToString(expected_shape)
           << ", got " << ToString(actual_shape);
  }
  return testing::AssertionSuccess();
}

testing::AssertionResult VerifyLiveAllocateBuffers(
    mlir::ModuleOp module, const LiveAllocateBufferOptions& opts) {
  llvm::SmallVector<mlir::stablehlo::CustomCallOp> allocs;
  llvm::SmallVector<mlir::stablehlo::WhileOp> while_ops;
  module.walk([&allocs, &while_ops](mlir::Operation* op) {
    if (auto whl = mlir::dyn_cast<mlir::stablehlo::WhileOp>(op)) {
      while_ops.push_back(whl);
    } else if (IsAllocateBuffer(op)) {
      allocs.push_back(mlir::cast<mlir::stablehlo::CustomCallOp>(op));
    }
  });
  if (allocs.empty()) {
    return testing::AssertionFailure()
           << "expected at least one AllocateBuffer op, got 0";
  }
  if (while_ops.empty()) {
    return testing::AssertionFailure()
           << "expected at least one WhileOp, got 0";
  }

  for (mlir::stablehlo::CustomCallOp alloc : allocs) {
    if (testing::AssertionResult use_ok = VerifyAllocateBufferWhileUse(alloc);
        !use_ok) {
      return use_ok;
    }
  }
  for (mlir::stablehlo::WhileOp while_op : while_ops) {
    if (testing::AssertionResult no_zero_dus =
            VerifyNoZeroInitializedWriteOnlyDusSlots(while_op);
        !no_zero_dus) {
      return no_zero_dus;
    }
  }
  if (opts.check_zero_param_accums) {
    return VerifyParamAccumulators(while_ops, opts.param_accum_dim0s,
                                   opts.require_zero_param_init);
  }
  return testing::AssertionSuccess();
}

testing::AssertionResult VerifyMainResultShapes(
    mlir::ModuleOp module,
    const absl::Span<const at::Tensor> expected_outputs) {
  auto main_func = module.lookupSymbol<mlir::func::FuncOp>("main");
  if (!main_func) {
    return testing::AssertionFailure() << "missing @main function in module";
  }
  const llvm::ArrayRef<mlir::Type> result_types = main_func.getResultTypes();
  if (result_types.size() != expected_outputs.size()) {
    return testing::AssertionFailure()
           << "expected " << expected_outputs.size() << " results, got "
           << result_types.size();
  }
  for (size_t i = 0; i < expected_outputs.size(); ++i) {
    const auto ranked = mlir::dyn_cast<mlir::RankedTensorType>(result_types[i]);
    if (!ranked) {
      return testing::AssertionFailure()
             << "expected RankedTensorType for result " << i;
    }
    const llvm::ArrayRef<int64_t> actual_shape = ranked.getShape();
    const c10::IntArrayRef expected_shape = expected_outputs[i].sizes();
    if (absl::Span<const int64_t>(actual_shape.data(), actual_shape.size()) !=
        absl::Span<const int64_t>(expected_shape.data(),
                                  expected_shape.size())) {
      return testing::AssertionFailure()
             << "result " << i << " shape mismatch: expected "
             << ToString(expected_shape) << ", got " << ToString(actual_shape);
    }
  }
  return testing::AssertionSuccess();
}

}  // namespace torch_tpu
