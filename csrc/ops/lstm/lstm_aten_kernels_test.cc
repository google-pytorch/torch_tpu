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
#include <cstdint>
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
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/ArrayRef.h"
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
  LstmAtenKernelsTest() : prev_mode_(GetEagerMode()) {
    SetEagerMode(EagerMode::kInternalCompileFxGraph);
  }

  ~LstmAtenKernelsTest() override { SetEagerMode(prev_mode_); }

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
  const EagerMode prev_mode_;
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

}  // namespace
}  // namespace torch_tpu
