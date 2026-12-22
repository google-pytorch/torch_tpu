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

#include "csrc/ops/linear_cross_entropy/linear_cross_entropy_aten_kernels.h"

#include <cstdint>
#include <optional>
#include <utility>

#include "ATen/core/TensorBody.h"
#include "absl/container/inlined_vector.h"
#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/compilation.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/macro_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/ops/mlir_test_helper.h"
#include "gtest/gtest.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"

namespace torch_tpu {
namespace {

#if TT_TORCH_VERSION_GE(2, 14)

constexpr int64_t kBatchSize = 13;
constexpr int64_t kFeatures = 8;
constexpr int64_t kNumClasses = 7;
constexpr int64_t kChunkSize = 8;
constexpr int64_t kPaddedBatch = 16;

class LinearCrossEntropyAtenKernelsTest : public testing::Test {
 protected:
  static at::Tensor MakeTensorPlaceholder(
      Dimensions dimensions, const mlir::ElementType dtype,
      absl::InlinedVector<BoundedDynamicDimension, 1> dynamic_dims = {}) {
    absl::StatusOr<at::Tensor> tensor = MakePlaceholder(
        Shape(std::move(dimensions), dtype, std::move(dynamic_dims)),
        /*requires_grad=*/false);
    ABSL_CHECK_OK(tensor.status());
    return *std::move(tensor);
  }

 private:
  const ScopedEagerMode eager_mode_{EagerMode::kInternalCompileFxGraph};
};

TEST_F(
    LinearCrossEntropyAtenKernelsTest,
    StaticBatchScalarReductionUsesUninitializedGradInputAndZeroAccumulators) {
  const at::Tensor input =
      MakeTensorPlaceholder({kBatchSize, kFeatures}, mlir::ElementType::F32);
  const at::Tensor linear_weight =
      MakeTensorPlaceholder({kNumClasses, kFeatures}, mlir::ElementType::F32);
  const at::Tensor linear_bias =
      MakeTensorPlaceholder({kNumClasses}, mlir::ElementType::F32);
  const at::Tensor target =
      MakeTensorPlaceholder({kBatchSize}, mlir::ElementType::I64);

  {
    const auto [loss, grad_input, grad_weight, grad_bias] =
        TorchNnLinearCrossEntropyBatchChunked(
            input, linear_weight, target, linear_bias, /*weight=*/std::nullopt,
            /*reduction=*/"mean", /*ignore_index=*/-100,
            /*label_smoothing=*/0.0, kChunkSize, /*acc_policy=*/"compact",
            /*acc_dtype=*/at::kFloat, /*allow_retain_graph=*/false,
            /*compute_input_grad=*/true, /*compute_linear_weight_grad=*/true,
            /*compute_linear_bias_grad=*/true);

    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule ctx_mod,
        ExtractMlirFromGraph({input, linear_weight, target, linear_bias},
                             {loss, grad_input, grad_weight, grad_bias},
                             /*use_stablehlo_bounds=*/false));
    EXPECT_GE(CountAllocateBuffers(ctx_mod.get()), 1);
    TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                            GetSingleWhileOp(ctx_mod.get()));
    // Slots: 0=iter, 1=total_loss, 2=grad_input, 3=grad_weight, 4=grad_bias.
    ASSERT_EQ(while_op->getNumOperands(), 5U);
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(while_op, 1, {}));
    EXPECT_TRUE(VerifyWhileSlotUsesAllocateBuffer(while_op, 2,
                                                  {kPaddedBatch, kFeatures}));
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(while_op, 3,
                                                 {kNumClasses, kFeatures}));
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(while_op, 4, {kNumClasses}));
  }

  {
    const auto [loss, grad_input, grad_weight, grad_bias] =
        TorchNnLinearCrossEntropyBatchChunked(
            input, linear_weight, target, linear_bias, /*weight=*/std::nullopt,
            /*reduction=*/"mean", /*ignore_index=*/-100,
            /*label_smoothing=*/0.0, kChunkSize, /*acc_policy=*/"compact",
            /*acc_dtype=*/at::kFloat, /*allow_retain_graph=*/false,
            /*compute_input_grad=*/false, /*compute_linear_weight_grad=*/true,
            /*compute_linear_bias_grad=*/true);

    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule ctx_mod,
        ExtractMlirFromGraph({input, linear_weight, target, linear_bias},
                             {loss, grad_weight, grad_bias},
                             /*use_stablehlo_bounds=*/false));
    EXPECT_EQ(CountAllocateBuffers(ctx_mod.get()), 0);
    TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                            GetSingleWhileOp(ctx_mod.get()));
    // Slots: 0=iter, 1=total_loss, 2=grad_weight, 3=grad_bias.
    ASSERT_EQ(while_op->getNumOperands(), 4U);
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(while_op, 1, {}));
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(while_op, 2,
                                                 {kNumClasses, kFeatures}));
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(while_op, 3, {kNumClasses}));
    (void)grad_input;
  }
}

TEST_F(LinearCrossEntropyAtenKernelsTest,
       StaticBatchNoReductionForwardAndBackwardUseUninitializedBuffers) {
  const at::Tensor input =
      MakeTensorPlaceholder({kBatchSize, kFeatures}, mlir::ElementType::F32);
  const at::Tensor linear_weight =
      MakeTensorPlaceholder({kNumClasses, kFeatures}, mlir::ElementType::F32);
  const at::Tensor linear_bias =
      MakeTensorPlaceholder({kNumClasses}, mlir::ElementType::F32);
  const at::Tensor target =
      MakeTensorPlaceholder({kBatchSize}, mlir::ElementType::I64);
  const at::Tensor grad_output =
      MakeTensorPlaceholder({kBatchSize}, mlir::ElementType::F32);

  const at::Tensor per_sample_loss =
      TorchNnLinearCrossEntropyBatchChunkedNoReduction(
          input, linear_weight, target, linear_bias, /*weight=*/std::nullopt,
          /*ignore_index=*/-100, kChunkSize, /*acc_policy=*/"compact",
          /*acc_dtype=*/at::kFloat);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule fwd_mod,
      ExtractMlirFromGraph({input, linear_weight, target, linear_bias},
                           {per_sample_loss}, /*use_stablehlo_bounds=*/false));
  EXPECT_TRUE(VerifyLiveAllocateBuffers(fwd_mod.get(), {}));
  TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp fwd_while,
                          GetSingleWhileOp(fwd_mod.get()));
  ASSERT_EQ(fwd_while->getNumOperands(), 2U);
  EXPECT_TRUE(VerifyWhileSlotUsesAllocateBuffer(fwd_while, 1, {kPaddedBatch}));

  {
    const auto [grad_input, grad_weight, grad_bias] =
        TpuLinearCrossEntropyBatchChunkedNoReductionBackward(
            grad_output, input, linear_weight, target, linear_bias,
            /*weight=*/std::nullopt, /*ignore_index=*/-100, kChunkSize,
            /*acc_policy=*/"compact", /*acc_dtype=*/at::kFloat,
            /*compute_input_grad=*/true, /*compute_linear_weight_grad=*/true,
            /*compute_linear_bias_grad=*/true);
    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule bwd_mod,
        ExtractMlirFromGraph(
            {grad_output, input, linear_weight, target, linear_bias},
            {grad_input, grad_weight, grad_bias},
            /*use_stablehlo_bounds=*/false));
    EXPECT_GE(CountAllocateBuffers(bwd_mod.get()), 1);
    TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp bwd_while,
                            GetSingleWhileOp(bwd_mod.get()));
    // Slots: 0=iter, 1=grad_input, 2=grad_weight, 3=grad_bias.
    ASSERT_EQ(bwd_while->getNumOperands(), 4U);
    EXPECT_TRUE(VerifyWhileSlotUsesAllocateBuffer(bwd_while, 1,
                                                  {kPaddedBatch, kFeatures}));
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(bwd_while, 2,
                                                 {kNumClasses, kFeatures}));
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(bwd_while, 3, {kNumClasses}));
  }

  {
    const auto [grad_input, grad_weight, grad_bias] =
        TpuLinearCrossEntropyBatchChunkedNoReductionBackward(
            grad_output, input, linear_weight, target, linear_bias,
            /*weight=*/std::nullopt, /*ignore_index=*/-100, kChunkSize,
            /*acc_policy=*/"compact", /*acc_dtype=*/at::kFloat,
            /*compute_input_grad=*/false, /*compute_linear_weight_grad=*/true,
            /*compute_linear_bias_grad=*/true);
    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule bwd_mod,
        ExtractMlirFromGraph(
            {grad_output, input, linear_weight, target, linear_bias},
            {grad_weight, grad_bias}, /*use_stablehlo_bounds=*/false));
    EXPECT_EQ(CountAllocateBuffers(bwd_mod.get()), 0);
    TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp bwd_while,
                            GetSingleWhileOp(bwd_mod.get()));
    // Slots: 0=iter, 1=grad_weight, 2=grad_bias.
    ASSERT_EQ(bwd_while->getNumOperands(), 3U);
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(bwd_while, 1,
                                                 {kNumClasses, kFeatures}));
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(bwd_while, 2, {kNumClasses}));
    (void)grad_input;
  }
}

TEST_F(LinearCrossEntropyAtenKernelsTest,
       DynamicBatchKeepsZeroInitializedWriteOnlyBuffers) {
  const at::Tensor input = MakeTensorPlaceholder(
      {kBatchSize, kFeatures}, mlir::ElementType::F32, {{0, 2, kPaddedBatch}});
  const at::Tensor linear_weight =
      MakeTensorPlaceholder({kNumClasses, kFeatures}, mlir::ElementType::F32);
  const at::Tensor linear_bias =
      MakeTensorPlaceholder({kNumClasses}, mlir::ElementType::F32);
  const at::Tensor target = MakeTensorPlaceholder(
      {kBatchSize}, mlir::ElementType::I64, {{0, 2, kPaddedBatch}});
  const at::Tensor grad_output = MakeTensorPlaceholder(
      {kBatchSize}, mlir::ElementType::F32, {{0, 2, kPaddedBatch}});

  for (const bool use_stablehlo_bounds : {false, true}) {
    SCOPED_TRACE(testing::Message()
                 << "use_stablehlo_bounds=" << use_stablehlo_bounds);
    {
      const auto [loss, scalar_gi, scalar_gw, scalar_gb] =
          TorchNnLinearCrossEntropyBatchChunked(
              input, linear_weight, target, linear_bias,
              /*weight=*/std::nullopt,
              /*reduction=*/"mean", /*ignore_index=*/-100,
              /*label_smoothing=*/0.0, kChunkSize, /*acc_policy=*/"compact",
              /*acc_dtype=*/at::kFloat, /*allow_retain_graph=*/false,
              /*compute_input_grad=*/true, /*compute_linear_weight_grad=*/true,
              /*compute_linear_bias_grad=*/true);
      TT_ASSERT_OK_AND_ASSIGN(
          ContextedModule scalar_mod,
          ExtractMlirFromGraph({input, linear_weight, target, linear_bias},
                               {loss, scalar_gi, scalar_gw, scalar_gb},
                               use_stablehlo_bounds));
      EXPECT_EQ(CountAllocateBuffers(scalar_mod.get()), 0);
      TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp scalar_while,
                              GetSingleWhileOp(scalar_mod.get()));
      ASSERT_EQ(scalar_while->getNumOperands(), 5U);
      EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(scalar_while, 1, {}));
      EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(scalar_while, 2,
                                                   {kPaddedBatch, kFeatures}));
      EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(scalar_while, 3,
                                                   {kNumClasses, kFeatures}));
      EXPECT_TRUE(
          VerifyWhileSlotIsZeroInitialized(scalar_while, 4, {kNumClasses}));
    }

    {
      const at::Tensor per_sample_loss =
          TorchNnLinearCrossEntropyBatchChunkedNoReduction(
              input, linear_weight, target, linear_bias,
              /*weight=*/std::nullopt,
              /*ignore_index=*/-100, kChunkSize, /*acc_policy=*/"compact",
              /*acc_dtype=*/at::kFloat);
      TT_ASSERT_OK_AND_ASSIGN(
          ContextedModule fwd_mod,
          ExtractMlirFromGraph({input, linear_weight, target, linear_bias},
                               {per_sample_loss}, use_stablehlo_bounds));
      EXPECT_EQ(CountAllocateBuffers(fwd_mod.get()), 0);
      TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp fwd_while,
                              GetSingleWhileOp(fwd_mod.get()));
      ASSERT_EQ(fwd_while->getNumOperands(), 2U);
      EXPECT_TRUE(
          VerifyWhileSlotIsZeroInitialized(fwd_while, 1, {kPaddedBatch}));
    }

    {
      const auto [grad_input, grad_weight, grad_bias] =
          TpuLinearCrossEntropyBatchChunkedNoReductionBackward(
              grad_output, input, linear_weight, target, linear_bias,
              /*weight=*/std::nullopt, /*ignore_index=*/-100, kChunkSize,
              /*acc_policy=*/"compact", /*acc_dtype=*/at::kFloat,
              /*compute_input_grad=*/true, /*compute_linear_weight_grad=*/true,
              /*compute_linear_bias_grad=*/true);
      TT_ASSERT_OK_AND_ASSIGN(
          ContextedModule bwd_mod,
          ExtractMlirFromGraph(
              {grad_output, input, linear_weight, target, linear_bias},
              {grad_input, grad_weight, grad_bias}, use_stablehlo_bounds));
      EXPECT_EQ(CountAllocateBuffers(bwd_mod.get()), 0);
      TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp bwd_while,
                              GetSingleWhileOp(bwd_mod.get()));
      ASSERT_EQ(bwd_while->getNumOperands(), 4U);
      EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(bwd_while, 1,
                                                   {kPaddedBatch, kFeatures}));
      EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(bwd_while, 2,
                                                   {kNumClasses, kFeatures}));
      EXPECT_TRUE(
          VerifyWhileSlotIsZeroInitialized(bwd_while, 3, {kNumClasses}));
    }
  }
}

TEST_F(LinearCrossEntropyAtenKernelsTest,
       StaticBatchDynamicInnerDimsStillUseAllocateBuffer) {
  const at::Tensor input = MakeTensorPlaceholder(
      {kBatchSize, kFeatures}, mlir::ElementType::F32, {{1, 2, kFeatures}});
  const at::Tensor linear_weight =
      MakeTensorPlaceholder({kNumClasses, kFeatures}, mlir::ElementType::F32,
                            {{0, 2, kNumClasses}, {1, 2, kFeatures}});
  const at::Tensor linear_bias = MakeTensorPlaceholder(
      {kNumClasses}, mlir::ElementType::F32, {{0, 2, kNumClasses}});
  const at::Tensor target =
      MakeTensorPlaceholder({kBatchSize}, mlir::ElementType::I64);

  const auto [loss, scalar_gi, scalar_gw, scalar_gb] =
      TorchNnLinearCrossEntropyBatchChunked(
          input, linear_weight, target, linear_bias, /*weight=*/std::nullopt,
          /*reduction=*/"mean", /*ignore_index=*/-100,
          /*label_smoothing=*/0.0, kChunkSize, /*acc_policy=*/"compact",
          /*acc_dtype=*/at::kFloat, /*allow_retain_graph=*/false,
          /*compute_input_grad=*/true, /*compute_linear_weight_grad=*/true,
          /*compute_linear_bias_grad=*/true);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule scalar_mod,
      ExtractMlirFromGraph({input, linear_weight, target, linear_bias},
                           {loss, scalar_gi, scalar_gw, scalar_gb},
                           /*use_stablehlo_bounds=*/true));
  EXPECT_TRUE(VerifyLiveAllocateBuffers(scalar_mod.get(), {}));

  const at::Tensor per_sample_loss =
      TorchNnLinearCrossEntropyBatchChunkedNoReduction(
          input, linear_weight, target, linear_bias, /*weight=*/std::nullopt,
          /*ignore_index=*/-100, kChunkSize, /*acc_policy=*/"compact",
          /*acc_dtype=*/at::kFloat);
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule fwd_mod,
      ExtractMlirFromGraph({input, linear_weight, target, linear_bias},
                           {per_sample_loss}, /*use_stablehlo_bounds=*/true));
  EXPECT_TRUE(VerifyLiveAllocateBuffers(fwd_mod.get(), {}));
}

TEST_F(LinearCrossEntropyAtenKernelsTest,
       ZeroElementAndSingleChunkEmitNoAllocateBuffers) {
  // Single chunk (kBatchSize <= kChunkSize) skips the while loop.
  {
    const at::Tensor input =
        MakeTensorPlaceholder({kChunkSize, kFeatures}, mlir::ElementType::F32);
    const at::Tensor linear_weight =
        MakeTensorPlaceholder({kNumClasses, kFeatures}, mlir::ElementType::F32);
    const at::Tensor target =
        MakeTensorPlaceholder({kChunkSize}, mlir::ElementType::I64);
    const at::Tensor per_sample_loss =
        TorchNnLinearCrossEntropyBatchChunkedNoReduction(
            input, linear_weight, target, /*linear_bias=*/std::nullopt,
            /*weight=*/std::nullopt, /*ignore_index=*/-100, kChunkSize,
            /*acc_policy=*/"compact", /*acc_dtype=*/at::kFloat);
    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule mod,
        ExtractMlirFromGraph({input, linear_weight, target}, {per_sample_loss},
                             /*use_stablehlo_bounds=*/false));
    EXPECT_EQ(CountAllocateBuffers(mod.get()), 0);
  }
  // Zero batch or zero hidden dim emits empty constants instead of
  // AllocateBuffer.
  for (const auto [batch, features] :
       {std::pair<int64_t, int64_t>{0, kFeatures},
        std::pair<int64_t, int64_t>{kBatchSize, 0}}) {
    const at::Tensor input =
        MakeTensorPlaceholder({batch, features}, mlir::ElementType::F32);
    const at::Tensor linear_weight =
        MakeTensorPlaceholder({kNumClasses, features}, mlir::ElementType::F32);
    const at::Tensor target =
        MakeTensorPlaceholder({batch}, mlir::ElementType::I64);
    const at::Tensor grad_output =
        MakeTensorPlaceholder({batch}, mlir::ElementType::F32);
    const auto [grad_input, grad_weight, grad_bias] =
        TpuLinearCrossEntropyBatchChunkedNoReductionBackward(
            grad_output, input, linear_weight, target,
            /*linear_bias=*/std::nullopt, /*weight=*/std::nullopt,
            /*ignore_index=*/-100, kChunkSize, /*acc_policy=*/"compact",
            /*acc_dtype=*/at::kFloat, /*compute_input_grad=*/true,
            /*compute_linear_weight_grad=*/false,
            /*compute_linear_bias_grad=*/false);
    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule mod,
        ExtractMlirFromGraph({grad_output, input, linear_weight, target},
                             {grad_input}, /*use_stablehlo_bounds=*/false));
    EXPECT_EQ(CountAllocateBuffers(mod.get()), 0);
  }
}

#else  // !TT_TORCH_VERSION_GE(2, 14)

TEST(LinearCrossEntropyAtenKernelsTest, RequiresTorch214OrNewer) {
  GTEST_SKIP() << "LinearCrossEntropyAtenKernels requires PyTorch 2.14 or "
                  "later.";
}

#endif  // TT_TORCH_VERSION_GE(2, 14)

}  // namespace
}  // namespace torch_tpu
