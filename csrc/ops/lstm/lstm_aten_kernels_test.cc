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

#include "csrc/ops/lstm/lstm_aten_kernels.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/log/absl_check.h"
#include "absl/status/statusor.h"
#include "c10/util/Exception.h"
#include "csrc/common/compilation.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/ops/mlir_test_helper.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Types.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"

namespace torch_tpu {
namespace {

using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

constexpr int64_t kSeqLen = 4;
constexpr int64_t kBatch = 3;
constexpr int64_t kInputSize = 8;
constexpr int64_t kHiddenSize = 5;

class LstmAtenKernelsTest : public testing::TestWithParam<bool> {
 protected:
  static at::Tensor MakeF32Placeholder(Dimensions dimensions) {
    absl::StatusOr<at::Tensor> tensor =
        MakePlaceholder(Shape(std::move(dimensions), mlir::ElementType::F32),
                        /*requires_grad=*/false);
    ABSL_CHECK_OK(tensor.status());
    return *std::move(tensor);
  }

  static std::vector<at::Tensor> BuildLstmParams(
      const bool has_biases, const int64_t hidden, const int64_t out_h,
      const int64_t num_layers = 1, const bool bidirectional = false) {
    const int64_t num_directions = bidirectional ? 2 : 1;
    std::vector<at::Tensor> params;
    for (int64_t layer = 0; layer < num_layers; ++layer) {
      const int64_t layer_in =
          (layer == 0) ? kInputSize : out_h * num_directions;
      for (int64_t dir = 0; dir < num_directions; ++dir) {
        params.push_back(MakeF32Placeholder({4 * hidden, layer_in}));
        params.push_back(MakeF32Placeholder({4 * hidden, out_h}));
        if (has_biases) {
          params.push_back(MakeF32Placeholder({4 * hidden}));
          params.push_back(MakeF32Placeholder({4 * hidden}));
        }
        if (out_h != hidden) {
          params.push_back(MakeF32Placeholder({out_h, hidden}));
        }
      }
    }
    return params;
  }

  static absl::StatusOr<std::array<Dimensions, 3>>
  LowerLstmAndExtractResultShapes(const int64_t hidden, const int64_t out_h,
                                  const bool has_biases,
                                  const int64_t seq_len = kSeqLen,
                                  const int64_t num_layers = 1,
                                  const bool bidirectional = false) {
    const int64_t num_dirs = bidirectional ? 2 : 1;
    const at::Tensor input = MakeF32Placeholder({seq_len, kBatch, kInputSize});
    const at::Tensor h0 =
        MakeF32Placeholder({num_layers * num_dirs, kBatch, out_h});
    const at::Tensor c0 =
        MakeF32Placeholder({num_layers * num_dirs, kBatch, hidden});
    const std::vector<at::Tensor> params =
        BuildLstmParams(has_biases, hidden, out_h, num_layers, bidirectional);

    const auto [output, hy, cy] = TpuLstmInput(
        input, {h0, c0}, params, has_biases, num_layers,
        /*dropout=*/0.0, /*train=*/false, bidirectional, /*batch_first=*/false);

    std::vector<at::Tensor> all_inputs = {input, h0, c0};
    all_inputs.insert(all_inputs.end(), params.begin(), params.end());
    TT_ASSIGN_OR_RETURN(ContextedModule ctx_mod,
                        ExtractMlirFromGraph(all_inputs, {output, hy, cy},
                                             /*use_stablehlo_bounds=*/false));
    auto main_func = ctx_mod.get().lookupSymbol<mlir::func::FuncOp>("main");
    TT_RET_CHECK(main_func, error::kInternal)
        << "missing main function in lowered module";
    const llvm::ArrayRef<mlir::Type> result_types = main_func.getResultTypes();
    TT_RET_CHECK(result_types.size() == 3U, error::kInternal)
        << "expected 3 LSTM results in lowered module";
    const auto to_dims = [](const mlir::Type type) -> Dimensions {
      const llvm::ArrayRef<int64_t> shape =
          mlir::cast<mlir::RankedTensorType>(type).getShape();
      return CopyIntVector(shape);
    };
    return std::array<Dimensions, 3>{to_dims(result_types[0]),
                                     to_dims(result_types[1]),
                                     to_dims(result_types[2])};
  }

 private:
  const ScopedEagerMode eager_mode_{EagerMode::kInternalCompileFxGraph};
};

TEST_P(LstmAtenKernelsTest, UnprojectedLstmValidatesAndLowers) {
  const bool has_biases = GetParam();
  TT_ASSERT_OK_AND_ASSIGN(const auto shapes,
                          LowerLstmAndExtractResultShapes(
                              kHiddenSize, /*out_h=*/kHiddenSize, has_biases));
  EXPECT_THAT(shapes[0], ElementsAre(kSeqLen, kBatch, kHiddenSize));
  EXPECT_THAT(shapes[1], ElementsAre(1, kBatch, kHiddenSize));
  EXPECT_THAT(shapes[2], ElementsAre(1, kBatch, kHiddenSize));
}

TEST_P(LstmAtenKernelsTest,
       ZeroHiddenUnprojectedValidatesAsUnprojectedAndLowers) {
  const bool has_biases = GetParam();
  const at::Tensor input = MakeF32Placeholder({kSeqLen, kBatch, kInputSize});
  const at::Tensor h0_zero = MakeF32Placeholder({1, kBatch, 0});
  const at::Tensor c0_zero = MakeF32Placeholder({1, kBatch, 0});

  // When hidden == 0 && out_h == 0, is_projected is false (4/2 params only).
  std::vector<at::Tensor> projected_params =
      BuildLstmParams(has_biases, /*hidden=*/0, /*out_h=*/0);
  projected_params.push_back(MakeF32Placeholder({0, 0}));
  EXPECT_THAT(
      [&] {
        (void)TpuLstmInput(input, {h0_zero, c0_zero}, projected_params,
                           has_biases, /*num_layers=*/1, /*dropout=*/0.0,
                           /*train=*/false, /*bidirectional=*/false,
                           /*batch_first=*/false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr(has_biases ? "expected 4 parameters, got 5"
                               : "expected 2 parameters, got 3")));

  TT_ASSERT_OK_AND_ASSIGN(
      const auto shapes,
      LowerLstmAndExtractResultShapes(/*hidden=*/0, /*out_h=*/0, has_biases));
  EXPECT_THAT(shapes[0], ElementsAre(kSeqLen, kBatch, 0));
  EXPECT_THAT(shapes[1], ElementsAre(1, kBatch, 0));
  EXPECT_THAT(shapes[2], ElementsAre(1, kBatch, 0));
}

TEST_P(LstmAtenKernelsTest,
       ZeroProjectedLstmRequiresProjectionWeightAndLowers) {
  const bool has_biases = GetParam();
  const at::Tensor input = MakeF32Placeholder({kSeqLen, kBatch, kInputSize});
  const at::Tensor h0_zero = MakeF32Placeholder({1, kBatch, 0});
  const at::Tensor c0 = MakeF32Placeholder({1, kBatch, kHiddenSize});

  // Passing unprojected params when out_h == 0 < hidden must be rejected.
  const std::vector<at::Tensor> unprojected_params =
      BuildLstmParams(has_biases, kHiddenSize, /*out_h=*/kHiddenSize);
  EXPECT_THAT(
      [&] {
        (void)TpuLstmInput(input, {h0_zero, c0}, unprojected_params, has_biases,
                           /*num_layers=*/1, /*dropout=*/0.0, /*train=*/false,
                           /*bidirectional=*/false, /*batch_first=*/false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr(has_biases ? "expected 5 parameters, got 4"
                               : "expected 3 parameters, got 2")));

  // Passing projected params with [0, hidden] projection weight lowers cleanly.
  TT_ASSERT_OK_AND_ASSIGN(
      const auto shapes,
      LowerLstmAndExtractResultShapes(kHiddenSize, /*out_h=*/0, has_biases));
  EXPECT_THAT(shapes[0], ElementsAre(kSeqLen, kBatch, 0));
  EXPECT_THAT(shapes[1], ElementsAre(1, kBatch, 0));
  EXPECT_THAT(shapes[2], ElementsAre(1, kBatch, kHiddenSize));

  // Multi-layer bidirectional chunked lowering (seq_len=16) verifies
  // subsequent layer input width in_dim = out_h * num_directions = 0.
  TT_ASSERT_OK_AND_ASSIGN(
      const auto multi_bidir_shapes,
      LowerLstmAndExtractResultShapes(kHiddenSize, /*out_h=*/0, has_biases,
                                      /*seq_len=*/16, /*num_layers=*/2,
                                      /*bidirectional=*/true));
  EXPECT_THAT(multi_bidir_shapes[0], ElementsAre(16, kBatch, 0));
  EXPECT_THAT(multi_bidir_shapes[1], ElementsAre(4, kBatch, 0));
  EXPECT_THAT(multi_bidir_shapes[2], ElementsAre(4, kBatch, kHiddenSize));
}

TEST_P(LstmAtenKernelsTest,
       ProjectedLstmRejectsMismatchedProjectionWeightShape) {
  const bool has_biases = GetParam();
  const at::Tensor input = MakeF32Placeholder({kSeqLen, kBatch, kInputSize});
  const at::Tensor h0_zero = MakeF32Placeholder({1, kBatch, 0});
  const at::Tensor c0 = MakeF32Placeholder({1, kBatch, kHiddenSize});

  std::vector<at::Tensor> params =
      BuildLstmParams(has_biases, kHiddenSize, /*out_h=*/0);
  params.back() = MakeF32Placeholder({2, kHiddenSize});
  EXPECT_THAT(
      [&] {
        (void)TpuLstmInput(input, {h0_zero, c0}, params, has_biases,
                           /*num_layers=*/1, /*dropout=*/0.0, /*train=*/false,
                           /*bidirectional=*/false, /*batch_first=*/false);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected the recurrent projection weight tensor of layer "
                    "0 (forward direction) to have shape [0, 5], got [2, 5]")));
}

INSTANTIATE_TEST_SUITE_P(BiasMode, LstmAtenKernelsTest, testing::Bool(),
                         [](const testing::TestParamInfo<bool>& info) {
                           return info.param ? "WithBias" : "NoBias";
                         });

constexpr int64_t kAllocBatch = 2;
constexpr int64_t kAllocInputSize = 4;
constexpr int64_t kAllocHiddenSize = 5;

struct LoweredModuleWithOutputs {
  ContextedModule module;
  std::vector<at::Tensor> outputs;
};

struct LstmForwardCase {
  std::string name;
  int64_t seq_len;
  int64_t out_h;
  int64_t num_layers;
  bool bidirectional;
  bool cache_activations;
  bool batch_first;
};

struct LstmBackwardCase {
  std::string name;
  int64_t seq_len;
  int64_t out_h;
  int64_t num_layers;
  bool bidirectional;
  bool use_cached_activations;
};

at::Tensor MakeAllocF32Placeholder(Dimensions dimensions) {
  absl::StatusOr<at::Tensor> tensor =
      MakePlaceholder(Shape(std::move(dimensions), mlir::ElementType::F32),
                      /*requires_grad=*/false);
  ABSL_CHECK_OK(tensor.status());
  return *std::move(tensor);
}

std::vector<at::Tensor> BuildAllocLstmParams(const int64_t num_layers,
                                             const bool bidirectional,
                                             const bool has_biases,
                                             const int64_t out_h) {
  const int64_t num_dirs = bidirectional ? 2 : 1;
  const bool is_projected = (out_h != kAllocHiddenSize);
  const size_t params_per_dir =
      has_biases ? (is_projected ? 5 : 4) : (is_projected ? 3 : 2);
  std::vector<at::Tensor> params;
  params.reserve(static_cast<size_t>(num_layers * num_dirs) * params_per_dir);
  for (int64_t l = 0; l < num_layers; ++l) {
    const int64_t in_dim = (l == 0) ? kAllocInputSize : out_h * num_dirs;
    for (int64_t d = 0; d < num_dirs; ++d) {
      params.push_back(MakeAllocF32Placeholder({4 * kAllocHiddenSize, in_dim}));
      params.push_back(MakeAllocF32Placeholder({4 * kAllocHiddenSize, out_h}));
      if (has_biases) {
        params.push_back(MakeAllocF32Placeholder({4 * kAllocHiddenSize}));
        params.push_back(MakeAllocF32Placeholder({4 * kAllocHiddenSize}));
      }
      if (is_projected) {
        params.push_back(MakeAllocF32Placeholder({out_h, kAllocHiddenSize}));
      }
    }
  }
  return params;
}

absl::StatusOr<LoweredModuleWithOutputs> LowerLstmForward(
    const LstmForwardCase& test_case) {
  const int64_t num_dirs = test_case.bidirectional ? 2 : 1;
  const at::Tensor input =
      test_case.batch_first
          ? MakeAllocF32Placeholder(
                {kAllocBatch, test_case.seq_len, kAllocInputSize})
          : MakeAllocF32Placeholder(
                {test_case.seq_len, kAllocBatch, kAllocInputSize});
  const at::Tensor h0 = MakeAllocF32Placeholder(
      {test_case.num_layers * num_dirs, kAllocBatch, test_case.out_h});
  const at::Tensor c0 = MakeAllocF32Placeholder(
      {test_case.num_layers * num_dirs, kAllocBatch, kAllocHiddenSize});
  const std::vector<at::Tensor> params =
      BuildAllocLstmParams(test_case.num_layers, test_case.bidirectional,
                           /*has_biases=*/true, test_case.out_h);

  std::vector<at::Tensor> all_inputs = {input, h0, c0};
  all_inputs.insert(all_inputs.end(), params.begin(), params.end());

  std::vector<at::Tensor> results;
  if (test_case.cache_activations) {
    results = TpuLstmInputForwardCached(
        input, {h0, c0}, params, /*has_biases=*/true, test_case.num_layers,
        /*dropout=*/0.0, /*train=*/true, test_case.bidirectional,
        test_case.batch_first);
  } else {
    const auto [output, hy, cy] =
        TpuLstmInput(input, {h0, c0}, params, /*has_biases=*/true,
                     test_case.num_layers, /*dropout=*/0.0, /*train=*/false,
                     test_case.bidirectional, test_case.batch_first);
    results = {output, hy, cy};
  }

  TT_ASSIGN_OR_RETURN(ContextedModule ctx_mod,
                      ExtractMlirFromGraph(all_inputs, results,
                                           /*use_stablehlo_bounds=*/false));
  return LoweredModuleWithOutputs{std::move(ctx_mod), std::move(results)};
}

absl::StatusOr<LoweredModuleWithOutputs> LowerLstmBackward(
    const LstmBackwardCase& test_case) {
  const int64_t num_dirs = test_case.bidirectional ? 2 : 1;
  const at::Tensor grad_output = MakeAllocF32Placeholder(
      {test_case.seq_len, kAllocBatch, test_case.out_h * num_dirs});
  const at::Tensor grad_hy = MakeAllocF32Placeholder(
      {test_case.num_layers * num_dirs, kAllocBatch, test_case.out_h});
  const at::Tensor grad_cy = MakeAllocF32Placeholder(
      {test_case.num_layers * num_dirs, kAllocBatch, kAllocHiddenSize});
  const at::Tensor input = MakeAllocF32Placeholder(
      {test_case.seq_len, kAllocBatch, kAllocInputSize});
  const at::Tensor h0 = MakeAllocF32Placeholder(
      {test_case.num_layers * num_dirs, kAllocBatch, test_case.out_h});
  const at::Tensor c0 = MakeAllocF32Placeholder(
      {test_case.num_layers * num_dirs, kAllocBatch, kAllocHiddenSize});
  const std::vector<at::Tensor> params =
      BuildAllocLstmParams(test_case.num_layers, test_case.bidirectional,
                           /*has_biases=*/true, test_case.out_h);

  std::vector<at::Tensor> cached_activations;
  if (test_case.use_cached_activations) {
    for (int64_t l = 0; l < test_case.num_layers; ++l) {
      if (l > 0) {
        cached_activations.push_back(MakeAllocF32Placeholder(
            {test_case.seq_len, kAllocBatch, test_case.out_h * num_dirs}));
      }
      for (int64_t d = 0; d < num_dirs; ++d) {
        cached_activations.push_back(MakeAllocF32Placeholder(
            {test_case.seq_len, kAllocBatch, 3 * kAllocHiddenSize}));
        cached_activations.push_back(
            MakeAllocF32Placeholder({test_case.seq_len, kAllocBatch,
                                     3 * kAllocHiddenSize + test_case.out_h}));
      }
    }
  }

  std::vector<at::Tensor> grads = TpuLstmInputBackward(
      grad_output, grad_hy, grad_cy, input, {h0, c0}, params,
      /*has_biases=*/true, test_case.num_layers, /*dropout=*/0.0,
      /*train=*/test_case.use_cached_activations, test_case.bidirectional,
      /*batch_first=*/false, cached_activations);
  TT_RET_CHECK(!grads.empty(), error::kInternal)
      << "expected non-empty LSTM backward gradients";

  std::vector<at::Tensor> all_inputs = {grad_output, grad_hy, grad_cy,
                                        input,       h0,      c0};
  all_inputs.insert(all_inputs.end(), params.begin(), params.end());
  all_inputs.insert(all_inputs.end(), cached_activations.begin(),
                    cached_activations.end());

  TT_ASSIGN_OR_RETURN(ContextedModule ctx_mod,
                      ExtractMlirFromGraph(all_inputs, grads,
                                           /*use_stablehlo_bounds=*/false));
  return LoweredModuleWithOutputs{std::move(ctx_mod), std::move(grads)};
}

template <typename ParamT>
class LstmAllocateBufferTestBase : public testing::TestWithParam<ParamT> {
 private:
  const ScopedEagerMode eager_mode_{EagerMode::kInternalCompileFxGraph};
};

using LstmForwardAllocateBufferTest =
    LstmAllocateBufferTestBase<LstmForwardCase>;
using LstmBackwardAllocateBufferTest =
    LstmAllocateBufferTestBase<LstmBackwardCase>;

TEST_P(LstmForwardAllocateBufferTest, UsesLiveAllocateBuffer) {
  const LstmForwardCase& test_case = GetParam();
  TT_ASSERT_OK_AND_ASSIGN(LoweredModuleWithOutputs lowered,
                          LowerLstmForward(test_case));
  EXPECT_TRUE(VerifyLiveAllocateBuffers(lowered.module.get(), {}));
  EXPECT_TRUE(VerifyMainResultShapes(lowered.module.get(), lowered.outputs));
}

INSTANTIATE_TEST_SUITE_P(
    LstmForwardCases, LstmForwardAllocateBufferTest,
    testing::ValuesIn<LstmForwardCase>({
        {"SingleLayerUnidirNoCache", 16, kAllocHiddenSize, 1, false, false,
         false},
        {"SingleLayerUnidirCached", 16, kAllocHiddenSize, 1, false, true,
         false},
        {"SingleLayerUnidirCachedBatchFirst", 16, kAllocHiddenSize, 1, false,
         true, true},
        {"SingleLayerUnidirProjectedCached", 16, /*out_h=*/3, 1, false, true,
         false},
        {"MultiLayerUnidirWavefront", 16, kAllocHiddenSize, 2, false, false,
         false},
        {"BidirNoCache", 16, kAllocHiddenSize, 1, true, false, false},
        {"BidirCached", 16, kAllocHiddenSize, 1, true, true, false},
        {"BidirCachedRemainderSeq19", 19, kAllocHiddenSize, 1, true, true,
         false},
    }),
    [](const testing::TestParamInfo<LstmForwardCase>& info) {
      return info.param.name;
    });

TEST_P(LstmBackwardAllocateBufferTest, UsesLiveAllocateBuffers) {
  const LstmBackwardCase& test_case = GetParam();
  TT_ASSERT_OK_AND_ASSIGN(LoweredModuleWithOutputs lowered,
                          LowerLstmBackward(test_case));
  llvm::SmallVector<int64_t, 2> param_accum_dim0s = {4 * kAllocHiddenSize};
  if (test_case.out_h != kAllocHiddenSize) {
    param_accum_dim0s.push_back(test_case.out_h);
  }
  EXPECT_TRUE(VerifyLiveAllocateBuffers(
      lowered.module.get(),
      {.check_zero_param_accums = true,
       .param_accum_dim0s = std::move(param_accum_dim0s),
       .require_zero_param_init = test_case.seq_len % 8 == 0}));
  EXPECT_TRUE(VerifyMainResultShapes(lowered.module.get(), lowered.outputs));
}

INSTANTIATE_TEST_SUITE_P(
    LstmBackwardCases, LstmBackwardAllocateBufferTest,
    testing::ValuesIn<LstmBackwardCase>({
        {"SingleLayerUnidirCached", 16, kAllocHiddenSize, 1, false, true},
        {"SingleLayerUnidirRecompute", 16, kAllocHiddenSize, 1, false, false},
        {"SingleLayerUnidirProjectedRecompute", 16, /*out_h=*/3, 1, false,
         false},
        {"MultiLayerUnidirWavefrontCached", 16, kAllocHiddenSize, 2, false,
         true},
        {"MultiLayerUnidirWavefrontRecompute", 16, kAllocHiddenSize, 2, false,
         false},
        {"BidirCached", 16, kAllocHiddenSize, 1, true, true},
        {"BidirRecompute", 16, kAllocHiddenSize, 1, true, false},
        {"BidirRecomputeRemainderSeq19", 19, kAllocHiddenSize, 1, true, false},
    }),
    [](const testing::TestParamInfo<LstmBackwardCase>& info) {
      return info.param.name;
    });

TEST(LstmAllocateBufferTest, ZeroHiddenEmitsEmptyConstants) {
  const ScopedEagerMode eager_mode(EagerMode::kInternalCompileFxGraph);
  const at::Tensor input =
      MakeAllocF32Placeholder({16, kAllocBatch, kAllocInputSize});
  const at::Tensor h0 = MakeAllocF32Placeholder({1, kAllocBatch, 0});
  const at::Tensor c0 = MakeAllocF32Placeholder({1, kAllocBatch, 0});
  const std::vector<at::Tensor> params = {
      MakeAllocF32Placeholder({0, kAllocInputSize}),
      MakeAllocF32Placeholder({0, 0}),
      MakeAllocF32Placeholder({0}),
      MakeAllocF32Placeholder({0}),
  };

  std::vector<at::Tensor> fwd_inputs = {input, h0, c0};
  fwd_inputs.insert(fwd_inputs.end(), params.begin(), params.end());
  const std::vector<at::Tensor> fwd_outputs = TpuLstmInputForwardCached(
      input, {h0, c0}, params, /*has_biases=*/true, /*num_layers=*/1,
      /*dropout=*/0.0, /*train=*/true, /*bidirectional=*/false,
      /*batch_first=*/false);
  TT_ASSERT_OK_AND_ASSIGN(ContextedModule fwd_mod,
                          ExtractMlirFromGraph(fwd_inputs, fwd_outputs,
                                               /*use_stablehlo_bounds=*/false));
  EXPECT_EQ(CountAllocateBuffers(fwd_mod.get()), 0);
  EXPECT_TRUE(VerifyMainResultShapes(fwd_mod.get(), fwd_outputs));

  const at::Tensor grad_output = MakeAllocF32Placeholder({16, kAllocBatch, 0});
  const at::Tensor grad_hy = MakeAllocF32Placeholder({1, kAllocBatch, 0});
  const at::Tensor grad_cy = MakeAllocF32Placeholder({1, kAllocBatch, 0});
  const std::vector<at::Tensor> cached_activations = {
      MakeAllocF32Placeholder({16, kAllocBatch, 0}),
      MakeAllocF32Placeholder({16, kAllocBatch, 0})};
  const std::vector<at::Tensor> bwd_outputs = TpuLstmInputBackward(
      grad_output, grad_hy, grad_cy, input, {h0, c0}, params,
      /*has_biases=*/true, /*num_layers=*/1, /*dropout=*/0.0, /*train=*/true,
      /*bidirectional=*/false, /*batch_first=*/false, cached_activations);
  std::vector<at::Tensor> bwd_inputs = {grad_output, grad_hy, grad_cy,
                                        input,       h0,      c0};
  bwd_inputs.insert(bwd_inputs.end(), params.begin(), params.end());
  bwd_inputs.insert(bwd_inputs.end(), cached_activations.begin(),
                    cached_activations.end());
  TT_ASSERT_OK_AND_ASSIGN(ContextedModule bwd_mod,
                          ExtractMlirFromGraph(bwd_inputs, bwd_outputs,
                                               /*use_stablehlo_bounds=*/false));
  // grad_input ([16, kAllocBatch, kAllocInputSize]) is non-empty; zero-hidden
  // buffers emit empty constants instead of AllocateBuffer.
  EXPECT_GE(CountAllocateBuffers(bwd_mod.get()), 1);
  EXPECT_TRUE(VerifyMainResultShapes(bwd_mod.get(), bwd_outputs));
}

TEST(LstmAllocateBufferTest, ShortUncachedRecomputeEmitsNoAllocateBuffers) {
  const ScopedEagerMode eager_mode(EagerMode::kInternalCompileFxGraph);
  const LstmBackwardCase test_case{"ShortSeq3", 3,     kAllocHiddenSize,
                                   1,           false, false};
  TT_ASSERT_OK_AND_ASSIGN(LoweredModuleWithOutputs lowered,
                          LowerLstmBackward(test_case));
  EXPECT_EQ(CountAllocateBuffers(lowered.module.get()), 0);
  EXPECT_TRUE(VerifyMainResultShapes(lowered.module.get(), lowered.outputs));
}

}  // namespace
}  // namespace torch_tpu
