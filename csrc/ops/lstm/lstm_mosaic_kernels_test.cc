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

#include "csrc/ops/lstm/lstm_mosaic_kernels.h"

#include <cstdint>
#include <limits>
#include <string>
#include <utility>

#include "absl/status/status_matchers.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/internal/mosaic/kiln/kiln.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "torch/headeronly/core/ScalarType.h"
#include "xla/hlo/testlib/filecheck.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;

constexpr int64_t kTpuHalfVmem32MiB = 33521664;
constexpr mlir::stablehlo::Precision kDefaultPrec =
    mlir::stablehlo::Precision::DEFAULT;  // EXPLICIT_PRECISION_OK=unit_test
constexpr mlir::stablehlo::Precision kHighPrec =
    mlir::stablehlo::Precision::HIGH;  // EXPLICIT_PRECISION_OK=unit_test
constexpr mlir::stablehlo::Precision kHighestPrec =
    mlir::stablehlo::Precision::HIGHEST;  // EXPLICIT_PRECISION_OK=unit_test

TEST(LstmMosaicKernelsTest, EligibilityChecks) {
  // Arrange / Act / Assert
  EXPECT_TRUE(ShouldUseMosaicLstm(/*seq_len=*/100, /*batch=*/32, /*hidden=*/64,
                                  /*out_h=*/64, c10::ScalarType::Float));
  EXPECT_TRUE(ShouldUseMosaicLstm(/*seq_len=*/512, /*batch=*/32, /*hidden=*/64,
                                  /*out_h=*/64, c10::ScalarType::BFloat16));
  EXPECT_TRUE(ShouldUseMosaicLstm(/*seq_len=*/100, /*batch=*/32, /*hidden=*/64,
                                  /*out_h=*/64, c10::ScalarType::Half));
  // Projected LSTM and large batch/hidden shapes are handled by Kiln Mosaic.
  EXPECT_TRUE(ShouldUseMosaicLstm(/*seq_len=*/100, /*batch=*/32, /*hidden=*/64,
                                  /*out_h=*/32, c10::ScalarType::Float));
  EXPECT_TRUE(ShouldUseMosaicLstm(/*seq_len=*/100, /*batch=*/4096,
                                  /*hidden=*/4096, /*out_h=*/4096,
                                  c10::ScalarType::Float));

  // Non-positive dimensions, invalid out_h > hidden, and float64 fall back to
  // StableHLO.
  EXPECT_FALSE(ShouldUseMosaicLstm(/*seq_len=*/0, /*batch=*/32, /*hidden=*/64,
                                   /*out_h=*/64, c10::ScalarType::Float));
  EXPECT_FALSE(ShouldUseMosaicLstm(/*seq_len=*/10, /*batch=*/0, /*hidden=*/64,
                                   /*out_h=*/64, c10::ScalarType::Float));
  EXPECT_FALSE(ShouldUseMosaicLstm(/*seq_len=*/10, /*batch=*/32, /*hidden=*/-1,
                                   /*out_h=*/-1, c10::ScalarType::Float));
  EXPECT_FALSE(ShouldUseMosaicLstm(/*seq_len=*/10, /*batch=*/32, /*hidden=*/64,
                                   /*out_h=*/128, c10::ScalarType::Float));
  EXPECT_FALSE(ShouldUseMosaicLstm(/*seq_len=*/100, /*batch=*/32, /*hidden=*/64,
                                   /*out_h=*/64, c10::ScalarType::Double));
}

TEST(LstmMosaicKernelsTest, ScheduleSelectsAllThreeRegimes) {
  // Arrange & Act
  const LstmMosaicConfig direct_cfg = MakeLstmMosaicConfig(
      /*seq_len=*/100, /*batch=*/32, /*hidden=*/64, /*out_h=*/64, kDefaultPrec,
      LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB);
  const LstmMosaicConfig pipe_cfg = MakeLstmMosaicConfig(
      /*seq_len=*/512, /*batch=*/32, /*hidden=*/64, /*out_h=*/64, kDefaultPrec,
      LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB);
  const LstmMosaicConfig bgrid_cfg = MakeLstmMosaicConfig(
      /*seq_len=*/32, /*batch=*/2048, /*hidden=*/256, /*out_h=*/256,
      kDefaultPrec, LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB);
  const LstmMosaicConfig htiled_cfg = MakeLstmMosaicConfig(
      /*seq_len=*/32, /*batch=*/64, /*hidden=*/2048, /*out_h=*/2048,
      kHighestPrec, LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB);
  const LstmMosaicConfig high_prec_cfg = MakeLstmMosaicConfig(
      /*seq_len=*/100, /*batch=*/32, /*hidden=*/64, /*out_h=*/64, kHighestPrec,
      LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB);
  const LstmMosaicConfig huge_seq_cfg = MakeLstmMosaicConfig(
      /*seq_len=*/std::numeric_limits<int64_t>::max(), /*batch=*/32,
      /*hidden=*/64, /*out_h=*/64, kDefaultPrec,
      LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB);

  // Assert
  EXPECT_EQ(direct_cfg.padded_batch, 32);
  EXPECT_EQ(direct_cfg.padded_hidden, 128);
  EXPECT_EQ(direct_cfg.staging_mode, LstmMosaicStagingMode::kFullVmemDirect);
  EXPECT_EQ(direct_cfg.NumBatchTiles(), 1);
  EXPECT_TRUE(direct_cfg.use_bf16_weights);

  EXPECT_EQ(pipe_cfg.staging_mode, LstmMosaicStagingMode::kPipelinedStreaming);
  EXPECT_GE(pipe_cfg.block_t, 8);
  EXPECT_TRUE(pipe_cfg.use_bf16_weights);

  EXPECT_EQ(bgrid_cfg.staging_mode, LstmMosaicStagingMode::kPipelinedStreaming);
  EXPECT_GT(bgrid_cfg.NumBatchTiles(), 1);
  EXPECT_EQ(bgrid_cfg.grid_padded_batch % bgrid_cfg.batch_tile, 0);

  EXPECT_EQ(htiled_cfg.staging_mode,
            LstmMosaicStagingMode::kWeightStreamedHTiled);
  EXPECT_EQ(htiled_cfg.padded_hidden % htiled_cfg.h_tile, 0);
  EXPECT_EQ(htiled_cfg.padded_out_h % htiled_cfg.k_tile, 0);
  EXPECT_FALSE(htiled_cfg.use_bf16_weights);

  EXPECT_FALSE(high_prec_cfg.use_bf16_weights);
  EXPECT_EQ(huge_seq_cfg.staging_mode,
            LstmMosaicStagingMode::kPipelinedStreaming);
}

TEST(LstmMosaicKernelsTest, ForwardKernelsVerifyAndMatchIr) {
  // Arrange
  struct ForwardCase {
    LstmMosaicConfig cfg;
    std::string filecheck;
  };
  const ForwardCase cases[] = {
      {MakeLstmMosaicConfig(/*seq_len=*/100, /*batch=*/32, /*hidden=*/64,
                            /*out_h=*/64, kDefaultPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_fwd_direct_cached(
         CHECK-SAME:    memref<100x32x512xf32, #tpu.memory_space<vmem>>
         CHECK-SAME:    memref<128x512xbf16, #tpu.memory_space<vmem>>
         CHECK:         scf.for
         CHECK:           tpu.matmul
         CHECK:           math.tanh
         CHECK:           arith.select
       )"},
      {MakeLstmMosaicConfig(/*seq_len=*/32, /*batch=*/32, /*hidden=*/128,
                            /*out_h=*/64, kDefaultPrec,
                            LstmCacheMode::kInference, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_fwd_direct(
         CHECK:         scf.for
         CHECK:           tpu.matmul
         CHECK:           tpu.matmul
       )"},
      {MakeLstmMosaicConfig(/*seq_len=*/513, /*batch=*/32, /*hidden=*/64,
                            /*out_h=*/64, kHighPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_fwd_pipe_cached(
         CHECK-SAME:    memref<513x32x512xf32, #tpu.memory_space<hbm>>
         CHECK-SAME:    memref<128x512xf32, #tpu.memory_space<vmem>>
         CHECK:         tpu.enqueue_dma
         CHECK:         tpu.matmul
       )"},
      {MakeLstmMosaicConfig(/*seq_len=*/16, /*batch=*/2048, /*hidden=*/256,
                            /*out_h=*/128, kDefaultPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_fwd_pipe_cached(
         CHECK:         tpu.enqueue_dma
         CHECK:         tpu.matmul
       )"},
      {MakeLstmMosaicConfig(/*seq_len=*/8, /*batch=*/32, /*hidden=*/2048,
                            /*out_h=*/2048, kHighestPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_fwd_htiled_cached(
         CHECK:         tpu.enqueue_dma
         CHECK:         tpu.matmul
       )"},
      {MakeLstmMosaicConfig(/*seq_len=*/8, /*batch=*/32, /*hidden=*/2048,
                            /*out_h=*/1024, kHighestPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_fwd_htiled_cached(
         CHECK:         tpu.enqueue_dma
         CHECK:         tpu.matmul
       )"},
  };

  // Act & Assert
  for (const ForwardCase& tc : cases) {
    TT_ASSERT_OK_AND_ASSIGN(kiln::Kernel kernel,
                            CreateLstmForwardKernel(tc.cfg));
    ASSERT_THAT(kernel.Verify(), IsOk());
    EXPECT_THAT(xla::RunFileCheck(kernel.ToString(), tc.filecheck),
                IsOkAndHolds(true));
    EXPECT_THAT(std::move(kernel).Serialize(), IsOk());
  }
}

TEST(LstmMosaicKernelsTest, BackwardKernelsVerifyAndMatchIr) {
  // Arrange
  struct BackwardCase {
    LstmMosaicConfig cfg;
    std::string filecheck;
  };
  const BackwardCase cases[] = {
      {MakeLstmMosaicConfig(/*seq_len=*/100, /*batch=*/32, /*hidden=*/64,
                            /*out_h=*/64, kDefaultPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_bwd_direct(
         CHECK-SAME:    memref<100x32x128xf32, #tpu.memory_space<vmem>>
         CHECK-SAME:    memref<512x128xbf16, #tpu.memory_space<vmem>>
         CHECK:         scf.for
         CHECK:           math.tanh
         CHECK:           arith.select
         CHECK:           tpu.matmul
       )"},
      {MakeLstmMosaicConfig(/*seq_len=*/32, /*batch=*/32, /*hidden=*/128,
                            /*out_h=*/64, kDefaultPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_bwd_direct(
         CHECK:         scf.for
         CHECK:           tpu.matmul
         CHECK:           tpu.matmul
       )"},
      {MakeLstmMosaicConfig(/*seq_len=*/513, /*batch=*/32, /*hidden=*/64,
                            /*out_h=*/64, kHighestPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_bwd_pipe(
         CHECK-SAME:    memref<513x32x128xf32, #tpu.memory_space<hbm>>
         CHECK-SAME:    memref<512x128xf32, #tpu.memory_space<vmem>>
         CHECK:         tpu.enqueue_dma
         CHECK:         tpu.matmul
       )"},
      {MakeLstmMosaicConfig(/*seq_len=*/8, /*batch=*/32, /*hidden=*/2048,
                            /*out_h=*/2048, kHighestPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_bwd_htiled(
         CHECK:         tpu.enqueue_dma
         CHECK:         tpu.matmul
       )"},
      {MakeLstmMosaicConfig(/*seq_len=*/8, /*batch=*/32, /*hidden=*/2048,
                            /*out_h=*/1024, kHighestPrec,
                            LstmCacheMode::kSaveForBackward, kTpuHalfVmem32MiB),
       R"(
         CHECK-LABEL: func.func @lstm_bwd_htiled(
         CHECK:         tpu.enqueue_dma
         CHECK:         tpu.matmul
       )"},
  };

  // Act & Assert
  for (const BackwardCase& tc : cases) {
    TT_ASSERT_OK_AND_ASSIGN(kiln::Kernel bwd, CreateLstmBackwardKernel(tc.cfg));
    ASSERT_THAT(bwd.Verify(), IsOk());
    EXPECT_THAT(xla::RunFileCheck(bwd.ToString(), tc.filecheck),
                IsOkAndHolds(true));
    EXPECT_THAT(std::move(bwd).Serialize(), IsOk());
  }
}

}  // namespace
}  // namespace torch_tpu
