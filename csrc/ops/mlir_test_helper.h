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

#ifndef TORCH_TPU_CSRC_OPS_MLIR_TEST_HELPER_H_
#define TORCH_TPU_CSRC_OPS_MLIR_TEST_HELPER_H_

#include <cstdint>
#include <optional>

#include "ATen/core/TensorBody.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/eager/eager_mode.h"
#include "gtest/gtest.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/IR/BuiltinOps.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace torch_tpu {

class [[nodiscard]] ScopedEagerMode {
 public:
  explicit ScopedEagerMode(const EagerMode mode) : prev_mode_(GetEagerMode()) {
    SetEagerMode(mode);
  }
  ~ScopedEagerMode() { SetEagerMode(prev_mode_); }

  ScopedEagerMode(const ScopedEagerMode&) = delete;
  ScopedEagerMode& operator=(const ScopedEagerMode&) = delete;

 private:
  const EagerMode prev_mode_;
};

struct AllocateBufferExpectations {
  std::optional<absl::Span<const int64_t>> shape = std::nullopt;
  bool expect_f32 = false;
  bool require_single_use = false;
};

enum class DusSlotLiveness { kAny, kRequireLive };

struct LiveAllocateBufferOptions {
  bool check_zero_param_accums = false;
  llvm::SmallVector<int64_t, 2> param_accum_dim0s;
  // Remainder steps before a while loop pre-populate param accumulators.
  bool require_zero_param_init = true;
};

[[nodiscard]] int CountAllocateBuffers(mlir::ModuleOp module);

absl::StatusOr<mlir::stablehlo::WhileOp> GetSingleWhileOp(
    mlir::ModuleOp module);

testing::AssertionResult VerifyAllocateBufferOp(
    mlir::stablehlo::CustomCallOp alloc,
    const AllocateBufferExpectations& expected = {});

testing::AssertionResult VerifyWhileLoopDusSlot(
    mlir::stablehlo::WhileOp while_op, unsigned slot,
    DusSlotLiveness liveness = DusSlotLiveness::kRequireLive);

testing::AssertionResult VerifyWhileSlotUsesAllocateBuffer(
    mlir::stablehlo::WhileOp while_op, unsigned slot,
    absl::Span<const int64_t> expected_shape);

testing::AssertionResult VerifyWhileSlotIsZeroInitialized(
    mlir::stablehlo::WhileOp while_op, unsigned slot,
    absl::Span<const int64_t> expected_shape);

testing::AssertionResult VerifyLiveAllocateBuffers(
    mlir::ModuleOp module, const LiveAllocateBufferOptions& opts);

testing::AssertionResult VerifyMainResultShapes(
    mlir::ModuleOp module, absl::Span<const at::Tensor> expected_outputs);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_OPS_MLIR_TEST_HELPER_H_
