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

#include "csrc/ops/gru/gru_aten_kernels.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "absl/log/absl_check.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "csrc/common/compilation.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/ops/mlir_test_helper.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"

namespace torch_tpu {
namespace {

constexpr int64_t kBatch = 2;
constexpr int64_t kInputSize = 4;
constexpr int64_t kHiddenSize = 5;

struct LoweredModuleWithOutputs {
  ContextedModule module;
  std::vector<at::Tensor> outputs;
};

struct GruForwardCase {
  std::string name;
  int64_t seq_len;
  int64_t num_layers;
  bool bidirectional;
  bool cache_activations;
  bool batch_first;
};

struct GruBackwardCase {
  std::string name;
  int64_t seq_len;
  int64_t num_layers;
  bool bidirectional;
  bool use_cached_activations;
};

at::Tensor MakeF32Placeholder(Dimensions dimensions) {
  absl::StatusOr<at::Tensor> tensor =
      MakePlaceholder(Shape(std::move(dimensions), mlir::ElementType::F32),
                      /*requires_grad=*/false);
  ABSL_CHECK_OK(tensor.status());
  return *std::move(tensor);
}

std::vector<at::Tensor> BuildGruParams(const int64_t num_layers,
                                       const bool bidirectional,
                                       const bool has_biases) {
  const int64_t num_dirs = bidirectional ? 2 : 1;
  const size_t params_per_dir = has_biases ? 4 : 2;
  std::vector<at::Tensor> params;
  params.reserve(static_cast<size_t>(num_layers * num_dirs) * params_per_dir);
  for (int64_t l = 0; l < num_layers; ++l) {
    const int64_t in_dim = (l == 0) ? kInputSize : kHiddenSize * num_dirs;
    for (int64_t d = 0; d < num_dirs; ++d) {
      params.push_back(MakeF32Placeholder({3 * kHiddenSize, in_dim}));
      params.push_back(MakeF32Placeholder({3 * kHiddenSize, kHiddenSize}));
      if (has_biases) {
        params.push_back(MakeF32Placeholder({3 * kHiddenSize}));
        params.push_back(MakeF32Placeholder({3 * kHiddenSize}));
      }
    }
  }
  return params;
}

absl::StatusOr<LoweredModuleWithOutputs> LowerGruForward(
    const GruForwardCase& test_case) {
  const int64_t num_dirs = test_case.bidirectional ? 2 : 1;
  const at::Tensor input =
      test_case.batch_first
          ? MakeF32Placeholder({kBatch, test_case.seq_len, kInputSize})
          : MakeF32Placeholder({test_case.seq_len, kBatch, kInputSize});
  const at::Tensor hx = MakeF32Placeholder(
      {test_case.num_layers * num_dirs, kBatch, kHiddenSize});
  const std::vector<at::Tensor> params = BuildGruParams(
      test_case.num_layers, test_case.bidirectional, /*has_biases=*/true);

  std::vector<at::Tensor> all_inputs = {input, hx};
  all_inputs.insert(all_inputs.end(), params.begin(), params.end());

  std::vector<at::Tensor> results;
  if (test_case.cache_activations) {
    results = TpuGruInputForwardCached(
        input, hx, params, /*has_biases=*/true, test_case.num_layers,
        /*dropout=*/0.0, /*train=*/true, test_case.bidirectional,
        test_case.batch_first);
  } else {
    const auto [output, hy] = TpuGruInput(
        input, hx, params, /*has_biases=*/true, test_case.num_layers,
        /*dropout=*/0.0, /*train=*/false, test_case.bidirectional,
        test_case.batch_first);
    results = {output, hy};
  }

  TT_ASSIGN_OR_RETURN(ContextedModule ctx_mod,
                      ExtractMlirFromGraph(all_inputs, results,
                                           /*use_stablehlo_bounds=*/false));
  return LoweredModuleWithOutputs{std::move(ctx_mod), std::move(results)};
}

absl::StatusOr<LoweredModuleWithOutputs> LowerGruBackward(
    const GruBackwardCase& test_case) {
  const int64_t num_dirs = test_case.bidirectional ? 2 : 1;
  const at::Tensor grad_output =
      MakeF32Placeholder({test_case.seq_len, kBatch, kHiddenSize * num_dirs});
  const at::Tensor grad_hy = MakeF32Placeholder(
      {test_case.num_layers * num_dirs, kBatch, kHiddenSize});
  const at::Tensor input =
      MakeF32Placeholder({test_case.seq_len, kBatch, kInputSize});
  const at::Tensor hx = MakeF32Placeholder(
      {test_case.num_layers * num_dirs, kBatch, kHiddenSize});
  const std::vector<at::Tensor> params = BuildGruParams(
      test_case.num_layers, test_case.bidirectional, /*has_biases=*/true);

  std::vector<at::Tensor> cached_activations;
  if (test_case.use_cached_activations) {
    cached_activations.reserve(
        static_cast<size_t>(test_case.num_layers * num_dirs));
    for (int64_t i = 0; i < test_case.num_layers * num_dirs; ++i) {
      cached_activations.push_back(
          MakeF32Placeholder({test_case.seq_len, kBatch, 4 * kHiddenSize}));
    }
  }

  std::vector<at::Tensor> grads = TpuGruInputBackward(
      grad_output, grad_hy, input, hx, params, /*has_biases=*/true,
      test_case.num_layers, /*dropout=*/0.0,
      /*train=*/test_case.use_cached_activations, test_case.bidirectional,
      /*batch_first=*/false, cached_activations);
  TT_RET_CHECK(!grads.empty(), error::kInternal)
      << "expected non-empty GRU backward gradients";

  std::vector<at::Tensor> all_inputs = {grad_output, grad_hy, input, hx};
  all_inputs.insert(all_inputs.end(), params.begin(), params.end());
  all_inputs.insert(all_inputs.end(), cached_activations.begin(),
                    cached_activations.end());

  TT_ASSIGN_OR_RETURN(ContextedModule ctx_mod,
                      ExtractMlirFromGraph(all_inputs, grads,
                                           /*use_stablehlo_bounds=*/false));
  return LoweredModuleWithOutputs{std::move(ctx_mod), std::move(grads)};
}

template <typename ParamT>
class GruAllocateBufferTestBase : public testing::TestWithParam<ParamT> {
 private:
  const ScopedEagerMode eager_mode_{EagerMode::kInternalCompileFxGraph};
};

using GruForwardAllocateBufferTest = GruAllocateBufferTestBase<GruForwardCase>;
using GruBackwardAllocateBufferTest =
    GruAllocateBufferTestBase<GruBackwardCase>;

TEST_P(GruForwardAllocateBufferTest, UsesLiveAllocateBuffer) {
  const GruForwardCase& test_case = GetParam();
  TT_ASSERT_OK_AND_ASSIGN(LoweredModuleWithOutputs lowered,
                          LowerGruForward(test_case));
  EXPECT_TRUE(VerifyLiveAllocateBuffers(lowered.module.get(), {}));
  EXPECT_TRUE(VerifyMainResultShapes(lowered.module.get(), lowered.outputs));
}

INSTANTIATE_TEST_SUITE_P(
    GruForwardCases, GruForwardAllocateBufferTest,
    testing::ValuesIn<GruForwardCase>({
        {"SingleLayerUnidirNoCache", 16, 1, false, false, false},
        {"SingleLayerUnidirCachedSeqFirst", 16, 1, false, true, false},
        {"SingleLayerUnidirCachedBatchFirst", 16, 1, false, true, true},
        {"MultiLayerUnidirWavefront", 16, 2, false, false, false},
        {"BidirNoCache", 16, 1, true, false, false},
        {"BidirCachedSeqFirst", 16, 1, true, true, false},
        {"BidirCachedBatchFirst", 16, 1, true, true, true},
        {"BidirCachedRemainderSeq19", 19, 1, true, true, false},
    }),
    [](const testing::TestParamInfo<GruForwardCase>& info) {
      return info.param.name;
    });

TEST_P(GruBackwardAllocateBufferTest, UsesLiveAllocateBuffers) {
  const GruBackwardCase& test_case = GetParam();
  TT_ASSERT_OK_AND_ASSIGN(LoweredModuleWithOutputs lowered,
                          LowerGruBackward(test_case));
  EXPECT_TRUE(VerifyLiveAllocateBuffers(
      lowered.module.get(),
      {.check_zero_param_accums = true,
       .param_accum_dim0s = {3 * kHiddenSize},
       .require_zero_param_init = test_case.seq_len % 8 == 0}));
  EXPECT_TRUE(VerifyMainResultShapes(lowered.module.get(), lowered.outputs));
}

INSTANTIATE_TEST_SUITE_P(
    GruBackwardCases, GruBackwardAllocateBufferTest,
    testing::ValuesIn<GruBackwardCase>({
        {"SingleLayerUnidirCached", 16, 1, false, true},
        {"SingleLayerUnidirRecompute", 16, 1, false, false},
        {"BidirCached", 16, 1, true, true},
        {"BidirRecompute", 16, 1, true, false},
        {"MultiLayerUnidirWavefrontCached", 16, 2, false, true},
        {"MultiLayerUnidirWavefrontRecompute", 16, 2, false, false},
        {"BidirRecomputeRemainderSeq19", 19, 1, true, false},
    }),
    [](const testing::TestParamInfo<GruBackwardCase>& info) {
      return info.param.name;
    });

TEST(GruAllocateBufferTest, ZeroHiddenEmitsEmptyConstants) {
  const ScopedEagerMode eager_mode(EagerMode::kInternalCompileFxGraph);
  const at::Tensor input = MakeF32Placeholder({16, kBatch, kInputSize});
  const at::Tensor hx = MakeF32Placeholder({1, kBatch, 0});
  const std::vector<at::Tensor> params = {
      MakeF32Placeholder({0, kInputSize}),
      MakeF32Placeholder({0, 0}),
      MakeF32Placeholder({0}),
      MakeF32Placeholder({0}),
  };

  std::vector<at::Tensor> fwd_inputs = {input, hx};
  fwd_inputs.insert(fwd_inputs.end(), params.begin(), params.end());
  const std::vector<at::Tensor> fwd_outputs = TpuGruInputForwardCached(
      input, hx, params, /*has_biases=*/true, /*num_layers=*/1,
      /*dropout=*/0.0, /*train=*/true, /*bidirectional=*/false,
      /*batch_first=*/false);
  TT_ASSERT_OK_AND_ASSIGN(ContextedModule fwd_mod,
                          ExtractMlirFromGraph(fwd_inputs, fwd_outputs,
                                               /*use_stablehlo_bounds=*/false));
  EXPECT_EQ(CountAllocateBuffers(fwd_mod.get()), 0);
  EXPECT_TRUE(VerifyMainResultShapes(fwd_mod.get(), fwd_outputs));

  const at::Tensor grad_output = MakeF32Placeholder({16, kBatch, 0});
  const at::Tensor grad_hy = MakeF32Placeholder({1, kBatch, 0});
  const std::vector<at::Tensor> cached_activations = {
      MakeF32Placeholder({16, kBatch, 0})};
  const std::vector<at::Tensor> bwd_outputs = TpuGruInputBackward(
      grad_output, grad_hy, input, hx, params, /*has_biases=*/true,
      /*num_layers=*/1, /*dropout=*/0.0, /*train=*/true,
      /*bidirectional=*/false, /*batch_first=*/false, cached_activations);
  std::vector<at::Tensor> bwd_inputs = {grad_output, grad_hy, input, hx};
  bwd_inputs.insert(bwd_inputs.end(), params.begin(), params.end());
  bwd_inputs.insert(bwd_inputs.end(), cached_activations.begin(),
                    cached_activations.end());
  TT_ASSERT_OK_AND_ASSIGN(ContextedModule bwd_mod,
                          ExtractMlirFromGraph(bwd_inputs, bwd_outputs,
                                               /*use_stablehlo_bounds=*/false));
  // grad_input ([16, kBatch, kInputSize]) is non-empty; zero-hidden buffers
  // emit empty constants instead of AllocateBuffer.
  EXPECT_GE(CountAllocateBuffers(bwd_mod.get()), 1);
  EXPECT_TRUE(VerifyMainResultShapes(bwd_mod.get(), bwd_outputs));
}

TEST(GruAllocateBufferTest, DropoutCachedBackwardUsesLiveBuffers) {
  const ScopedEagerMode eager_mode(EagerMode::kInternalCompileFxGraph);
  constexpr int64_t kNumLayers = 2;
  constexpr int64_t kSeqLen = 16;
  const at::Tensor grad_output =
      MakeF32Placeholder({kSeqLen, kBatch, kHiddenSize});
  const at::Tensor grad_hy =
      MakeF32Placeholder({kNumLayers, kBatch, kHiddenSize});
  const at::Tensor input = MakeF32Placeholder({kSeqLen, kBatch, kInputSize});
  const at::Tensor hx = MakeF32Placeholder({kNumLayers, kBatch, kHiddenSize});
  const std::vector<at::Tensor> params =
      BuildGruParams(kNumLayers, /*bidirectional=*/false, /*has_biases=*/true);
  std::vector<at::Tensor> cached_activations = {
      MakeF32Placeholder({kSeqLen, kBatch, 4 * kHiddenSize}),
      MakeF32Placeholder({kSeqLen, kBatch, 4 * kHiddenSize}),
  };
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor rng_state,
                          MakePlaceholder(Shape({2}, mlir::ElementType::UI64),
                                          /*requires_grad=*/false));
  cached_activations.push_back(rng_state);

  const std::vector<at::Tensor> grads = TpuGruInputBackward(
      grad_output, grad_hy, input, hx, params, /*has_biases=*/true, kNumLayers,
      /*dropout=*/0.2, /*train=*/true, /*bidirectional=*/false,
      /*batch_first=*/false, cached_activations);

  std::vector<at::Tensor> all_inputs = {grad_output, grad_hy, input, hx};
  all_inputs.insert(all_inputs.end(), params.begin(), params.end());
  all_inputs.insert(all_inputs.end(), cached_activations.begin(),
                    cached_activations.end());
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule ctx_mod,
      ExtractMlirFromGraph(all_inputs, grads, /*use_stablehlo_bounds=*/false));
  EXPECT_TRUE(VerifyLiveAllocateBuffers(ctx_mod.get(),
                                        {.check_zero_param_accums = true,
                                         .param_accum_dim0s = {3 * kHiddenSize},
                                         .require_zero_param_init = true}));
  EXPECT_TRUE(VerifyMainResultShapes(ctx_mod.get(), grads));
  auto main_func = ctx_mod.get().lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(main_func);
  const unsigned cached_offset = 4 + static_cast<unsigned>(params.size());
  EXPECT_FALSE(main_func.getArgument(cached_offset).use_empty());
  EXPECT_FALSE(main_func.getArgument(cached_offset + 1).use_empty());
}

TEST(GruAllocateBufferTest, RejectsMalformedCachedActivationCounts) {
  const ScopedEagerMode eager_mode(EagerMode::kInternalCompileFxGraph);
  constexpr int64_t kNumLayers = 2;
  constexpr int64_t kSeqLen = 16;
  const at::Tensor grad_output =
      MakeF32Placeholder({kSeqLen, kBatch, kHiddenSize});
  const at::Tensor grad_hy =
      MakeF32Placeholder({kNumLayers, kBatch, kHiddenSize});
  const at::Tensor input = MakeF32Placeholder({kSeqLen, kBatch, kInputSize});
  const at::Tensor hx = MakeF32Placeholder({kNumLayers, kBatch, kHiddenSize});
  const std::vector<at::Tensor> params =
      BuildGruParams(kNumLayers, /*bidirectional=*/false, /*has_biases=*/true);

  // Partial cache without dropout (1 of 2 layer caches).
  {
    const std::vector<at::Tensor> partial_cache = {
        MakeF32Placeholder({kSeqLen, kBatch, 4 * kHiddenSize})};
    const std::vector<at::Tensor> grads = TpuGruInputBackward(
        grad_output, grad_hy, input, hx, params, /*has_biases=*/true,
        kNumLayers, /*dropout=*/0.0, /*train=*/true, /*bidirectional=*/false,
        /*batch_first=*/false, partial_cache);
    std::vector<at::Tensor> all_inputs = {grad_output, grad_hy, input, hx};
    all_inputs.insert(all_inputs.end(), params.begin(), params.end());
    all_inputs.insert(all_inputs.end(), partial_cache.begin(),
                      partial_cache.end());
    EXPECT_THAT(
        ExtractMlirFromGraph(all_inputs, grads, /*use_stablehlo_bounds=*/false)
            .status(),
        absl_testing::StatusIs(error::kInvalidArgument,
                               testing::HasSubstr("cached activation inputs")));
  }

  // RNG state alone with dropout enabled (missing both layer caches).
  {
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor rng_state,
                            MakePlaceholder(Shape({2}, mlir::ElementType::UI64),
                                            /*requires_grad=*/false));
    const std::vector<at::Tensor> rng_only = {rng_state};
    const std::vector<at::Tensor> grads = TpuGruInputBackward(
        grad_output, grad_hy, input, hx, params, /*has_biases=*/true,
        kNumLayers, /*dropout=*/0.2, /*train=*/true, /*bidirectional=*/false,
        /*batch_first=*/false, rng_only);
    std::vector<at::Tensor> all_inputs = {grad_output, grad_hy, input, hx};
    all_inputs.insert(all_inputs.end(), params.begin(), params.end());
    all_inputs.insert(all_inputs.end(), rng_only.begin(), rng_only.end());
    EXPECT_THAT(
        ExtractMlirFromGraph(all_inputs, grads, /*use_stablehlo_bounds=*/false)
            .status(),
        absl_testing::StatusIs(error::kInvalidArgument,
                               testing::HasSubstr("cached activation inputs")));
  }
}

}  // namespace
}  // namespace torch_tpu
