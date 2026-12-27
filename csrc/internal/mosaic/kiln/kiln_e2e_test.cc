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

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "absl/base/casts.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/utils.h"
#include "csrc/experimental/precompiled_kernels/kernel_test_utils.h"
#include "csrc/internal/mosaic/kiln/kiln.h"
#include "csrc/internal/mosaic/kiln/mlir/stablehlo_splice.h"
#include "csrc/ops/binary.h"
#include "csrc/ops/unary.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "xla/error_spec.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/literal.h"
#include "xla/literal_util.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/service/hlo_module_config.h"
#include "xla/service/hlo_runner.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/tests/literal_test_util.h"
#include "xla/types.h"

namespace torch_tpu::kiln {
namespace {

using absl_testing::IsOk;

// Test fixture that compiles and executes Kiln kernels end-to-end on TPU via
// XLA's `tpu_custom_call` and compares the output against expected literals.
class KilnE2eTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    TT_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtClient> client,
                            CreateKernelTestClient());
    runner_ = new xla::HloRunner(std::move(client));
  }

  static void TearDownTestSuite() {
    delete runner_;
    runner_ = nullptr;
  }

  void SetUp() override { ASSERT_NE(runner_, nullptr); }

  // Compiles and executes a serialized Kiln `kernel` end-to-end on TPU via a
  // single `tpu_custom_call`.
  absl::StatusOr<xla::Literal> RunKernel(
      std::string_view serialized, absl::Span<const xla::Literal* const> inputs,
      const xla::Shape& result_shape, bool needs_hlo_passes = false) {
    xla::HloComputation::Builder builder("main");
    std::vector<xla::HloInstruction*> operands;
    operands.reserve(inputs.size());
    for (int i = 0; i < inputs.size(); ++i) {
      operands.push_back(
          builder.AddInstruction(xla::HloInstruction::CreateParameter(
              i, inputs[i]->shape(), absl::StrCat("p", i))));
    }
    xla::HloInstruction* call =
        builder.AddInstruction(xla::HloInstruction::CreateCustomCall(
            result_shape, operands, "tpu_custom_call"));
    call->set_raw_backend_config_string(absl::StrCat(
        R"({"device_type":"DEVICE_TYPE_TENSORCORE","custom_call_config":{"body":")",
        absl::Base64Escape(serialized),
        R"(","serialization_format":1,"needs_layout_passes":true,"needs_hlo_passes":)",
        needs_hlo_passes ? "true" : "false", "}}"));

    auto hlo = std::make_unique<xla::HloModule>("kiln_e2e_kernel",
                                                xla::HloModuleConfig());
    hlo->AddEntryComputationWithLayouts(builder.Build());
    return WrapXlaError(
        runner_->Execute(std::move(hlo), inputs, /*run_hlo_passes=*/true),
        "failed to execute Kiln kernel on TPU");
  }

  // Runs a serialized Kiln kernel on TPU with `inputs` and compares the result
  // against `expected`.
  void RunAndCompare(std::string_view serialized,
                     absl::Span<const xla::Literal* const> inputs,
                     const xla::Literal& expected,
                     std::optional<xla::ErrorSpec> error_spec = std::nullopt,
                     bool needs_hlo_passes = false) {
    TT_ASSERT_OK_AND_ASSIGN(
        xla::Literal actual,
        RunKernel(serialized, inputs, expected.shape(), needs_hlo_passes));
    EXPECT_TRUE(
        xla::LiteralTestUtil::NearOrEqual(expected, actual, error_spec));
  }

  // Verifies `kernel`, runs it on TPU with `inputs`, and compares the result
  // against `expected`.
  void RunAndCompare(Kernel&& kernel,
                     absl::Span<const xla::Literal* const> inputs,
                     const xla::Literal& expected,
                     std::optional<xla::ErrorSpec> error_spec = std::nullopt,
                     bool needs_hlo_passes = false) {
    EXPECT_THAT(kernel.Verify(), IsOk());
    TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                            std::move(kernel).Serialize());
    RunAndCompare(serialized, inputs, expected, error_spec, needs_hlo_passes);
  }

  template <typename Fn>
  static xla::Literal Make2dF32(int64_t rows, int64_t cols, Fn&& fn) {
    xla::Literal lit(xla::ShapeUtil::MakeShape(xla::F32, {rows, cols}));
    for (int64_t r = 0; r < rows; ++r) {
      for (int64_t c = 0; c < cols; ++c) {
        lit.Set<float>({r, c}, fn(r, c));
      }
    }
    return lit;
  }

  template <typename Fn>
  static xla::Literal Make1dF32(int64_t n, Fn&& fn) {
    xla::Literal lit(xla::ShapeUtil::MakeShape(xla::F32, {n}));
    for (int64_t i = 0; i < n; ++i) {
      lit.Set<float>({i}, fn(i));
    }
    return lit;
  }

  // Verifies and serializes `kernel`, to run it on several inputs.
  static absl::StatusOr<std::string> VerifyAndSerialize(Kernel&& kernel) {
    TT_RETURN_IF_ERROR(kernel.Verify());
    return std::move(kernel).Serialize();
  }

  static inline xla::HloRunner* runner_ = nullptr;
};

TEST_F(KilnE2eTest, BlockwiseMatmulWithScratchAccumulator) {
  constexpr int64_t kM = 256, kN = 256, kK = 256;
  constexpr int64_t kTm = 128, kTn = 128, kTk = 128;

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{
              .name = "matmul_e2e",
              .grid = {kM / kTm, kN / kTn, kK / kTk},
              .dimension_semantics = {DimensionSemantics::kParallel,
                                      DimensionSemantics::kParallel,
                                      DimensionSemantics::kArbitrary},
          },
          InSpec{f32(kTm, kTk), IndexMap([] {
                   return IndexIndices{ProgramId(0), ProgramId(2)};
                 })},
          InSpec{f32(kTk, kTn), IndexMap([] {
                   return IndexIndices{ProgramId(2), ProgramId(1)};
                 })},
          OutSpec{f32(kTm, kTn), IndexMap([] {
                    return IndexIndices{ProgramId(0), ProgramId(1)};
                  })},
          ScratchSpec::Vmem(f32(kTm, kTn)),
          [](VmemRef a, VmemRef b, VmemRef out, VmemRef acc) {
            Scalar kk = ProgramId(2);
            If(kk == 0, [&] { Store(acc, Zeros(acc.shape())); });
            Store(acc,
                  Load(acc) + Dot(Load(a), Load(b),
                                  {.precision = ContractPrecision::kFP32}));
            If(kk == NumPrograms(2) - 1, [&] { Store(out, Load(acc)); });
          }));

  xla::Literal a_lit = Make2dF32(kM, kK, [](int64_t m, int64_t k) {
    return static_cast<float>((m + k) % 7 - 3) * 0.33f;
  });
  xla::Literal b_lit = Make2dF32(kK, kN, [](int64_t k, int64_t n) {
    return static_cast<float>((k * 2 + n) % 5 - 2) * 0.54321f;
  });
  xla::Literal expected = Make2dF32(kM, kN, [&](int64_t m, int64_t n) {
    float sum = 0.0f;
    for (int64_t k = 0; k < kK; ++k) {
      sum += a_lit.Get<float>({m, k}) * b_lit.Get<float>({k, n});
    }
    return sum;
  });

  RunAndCompare(std::move(kernel), {&a_lit, &b_lit}, expected,
                xla::ErrorSpec(1e-5, 1e-5));
}

TEST_F(KilnE2eTest, ScalarPrefetchGatherAndReduce) {
  constexpr int64_t kRows = 4, kTileRows = 8, kCols = 256, kChunk = 128;

  IndexMap gathered = IndexMap(
      [] { return IndexIndices{Load(ScalarPrefetch(0)(ProgramId(0))), 0}; });

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "gather_rows_e2e", .grid = {kRows}},
                   ScalarPrefetchSpec{i32(kRows)},
                   InSpec{f32(kTileRows, kCols), gathered},
                   OutSpec{f32(kTileRows, kChunk), IndexMap([] {
                             return IndexIndices{ProgramId(0), 0};
                           })},
                   [](SmemRef /*indices*/, VmemRef rows, VmemRef out) {
                     Tile total = Zeros(out.shape());
                     for (int64_t c = 0; c < kCols; c += kChunk) {
                       total = total + Load(rows(all, Slice(c, kChunk)));
                     }
                     Store(out, total);
                   }));

  std::array<int32_t, kRows> idx_values = {3, 1, 2, 0};
  xla::Literal indices = xla::LiteralUtil::CreateR1<int32_t>(idx_values);
  xla::Literal table = Make2dF32(
      kRows * kTileRows, kCols,
      [](int64_t r, int64_t c) { return static_cast<float>(r * 1000 + c); });
  xla::Literal expected =
      Make2dF32(kRows * kTileRows, kChunk, [&](int64_t out_r, int64_t c) {
        int64_t src_r =
            idx_values[out_r / kTileRows] * kTileRows + (out_r % kTileRows);
        float sum = 0.0f;
        for (int64_t base = 0; base < kCols; base += kChunk) {
          sum += table.Get<float>({src_r, base + c});
        }
        return sum;
      });

  RunAndCompare(std::move(kernel), {&indices, &table}, expected);
}

// Splices a StableHLO module computing (a + b) * a into the body. The add is
// done in f64, the way TorchTPU lowers Python-scalar arithmetic, to exercise
// the demotion to f32.
TEST_F(KilnE2eTest, SpliceStablehloIntoKernelBody) {
  constexpr int64_t kRows = 8, kCols = 128;
  constexpr char kModule[] = R"mlir(
    module {
      func.func @main(%a: tensor<8x128xf32>, %b: tensor<8x128xf32>) -> tensor<8x128xf32> {
        %a64 = stablehlo.convert %a : (tensor<8x128xf32>) -> tensor<8x128xf64>
        %b64 = stablehlo.convert %b : (tensor<8x128xf32>) -> tensor<8x128xf64>
        %sum64 = stablehlo.add %a64, %b64 : tensor<8x128xf64>
        %sum = stablehlo.convert %sum64 : (tensor<8x128xf64>) -> tensor<8x128xf32>
        %out = stablehlo.multiply %sum, %a : tensor<8x128xf32>
        return %out : tensor<8x128xf32>
      }
    })mlir";

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "splice_e2e", .grid = {1}},
          InSpec{f32(kRows, kCols)}, InSpec{f32(kRows, kCols)},
          OutSpec{f32(kRows, kCols)}, [&](VmemRef a, VmemRef b, VmemRef out) {
            TT_ASSERT_OK_AND_ASSIGN(
                Tile result, SpliceStablehlo(kModule, {Load(a), Load(b)}));
            Store(out, result);
          }));

  // Small exact values of both signs, so the comparison can be bit-exact.
  xla::Literal a = Make2dF32(kRows, kCols, [](int64_t r, int64_t c) {
    return static_cast<float>(r - 4) * 0.5f;
  });
  xla::Literal b = Make2dF32(kRows, kCols, [](int64_t r, int64_t c) {
    return static_cast<float>(c % 8) * 0.25f;
  });
  xla::Literal expected = Make2dF32(kRows, kCols, [&](int64_t r, int64_t c) {
    const float x = a.Get<float>({r, c});
    return (x + b.Get<float>({r, c})) * x;
  });

  RunAndCompare(std::move(kernel), {&a, &b}, expected,
                /*error_spec=*/std::nullopt, /*needs_hlo_passes=*/true);
}

// CHLO is legalized before splicing; the scalar broadcast it adds folds away.
TEST_F(KilnE2eTest, SpliceStablehloLegalizesChlo) {
  constexpr int64_t kRows = 8, kCols = 128;
  constexpr char kModule[] = R"mlir(
    module {
      func.func @main(%a: tensor<8x128xf32>) -> tensor<8x128xf32> {
        %two = stablehlo.constant dense<2.0> : tensor<f32>
        %out = chlo.broadcast_multiply %a, %two : (tensor<8x128xf32>, tensor<f32>) -> tensor<8x128xf32>
        return %out : tensor<8x128xf32>
      }
    })mlir";

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "splice_chlo_e2e", .grid = {1}},
                   InSpec{f32(kRows, kCols)}, OutSpec{f32(kRows, kCols)},
                   [&](VmemRef a, VmemRef out) {
                     TT_ASSERT_OK_AND_ASSIGN(
                         Tile result, SpliceStablehlo(kModule, {Load(a)}));
                     Store(out, result);
                   }));

  xla::Literal a = Make2dF32(kRows, kCols, [](int64_t r, int64_t c) {
    return static_cast<float>(r - 4) * 0.5f;
  });
  xla::Literal expected = Make2dF32(kRows, kCols, [&](int64_t r, int64_t c) {
    return 2.0f * a.Get<float>({r, c});
  });

  RunAndCompare(std::move(kernel), {&a}, expected,
                /*error_spec=*/std::nullopt, /*needs_hlo_passes=*/true);
}

// Mosaic cannot compile expm1 for TPU, so SpliceStablehlo builds it from a
// Taylor series for |x| < 0.2 and from exp(x) - 1 otherwise. The inputs go from
// 1e-7 to 10 in both signs, plus +0 and -0. The result for -0 must be -0.
TEST_F(KilnE2eTest, SpliceStablehloRewritesExpm1) {
  constexpr int64_t kRows = 8, kCols = 128;
  constexpr char kModule[] = R"mlir(
    module {
      func.func @main(%a: tensor<8x128xf32>) -> tensor<8x128xf32> {
        %out = stablehlo.exponential_minus_one %a : tensor<8x128xf32>
        return %out : tensor<8x128xf32>
      }
    })mlir";
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "splice_expm1_e2e", .grid = {1}},
                   InSpec{f32(kRows, kCols)}, OutSpec{f32(kRows, kCols)},
                   [&](VmemRef a, VmemRef out) {
                     TT_ASSERT_OK_AND_ASSIGN(
                         Tile result, SpliceStablehlo(kModule, {Load(a)}));
                     Store(out, result);
                   }));
  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  // Element 0 is +0 and element 1 is -0. The other elements have magnitudes
  // spaced evenly on a log scale, with alternating signs.
  xla::Literal input = Make2dF32(kRows, kCols, [](int64_t row, int64_t col) {
    const int64_t index = row * kCols + col;
    if (index < 2) return index == 0 ? 0.0f : -0.0f;
    const float magnitude =
        std::pow(10.0f, -7.0f + 8.0f * index / (kRows * kCols));
    return index % 2 ? -magnitude : magnitude;
  });
  xla::Literal expected =
      Make2dF32(kRows, kCols, [&](int64_t row, int64_t col) {
        return static_cast<float>(
            std::expm1(static_cast<double>(input.Get<float>({row, col}))));
      });
  TT_ASSERT_OK_AND_ASSIGN(xla::Literal actual,
                          RunKernel(serialized, {&input}, input.shape(),
                                    /*needs_hlo_passes=*/true));

  // The largest relative error is 1.3e-5, at |x| = 0.2, where Expm1 changes
  // from the series to exp(x) - 1.
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      expected, actual, xla::ErrorSpec(/*aabs=*/0, /*arel=*/2e-5)));
  // Near treats +0 and -0 as equal, so compare their signs here.
  EXPECT_FALSE(std::signbit(actual.Get<float>({0, 0})));
  EXPECT_TRUE(std::signbit(actual.Get<float>({0, 1})));
}

// For bf16 inputs, SpliceStablehlo computes expm1 in f32. In bf16, exp(x) near
// 1 rounds to a multiple of 2^-7, so exp(x) - 1 would be 22% off at x = 0.01.
TEST_F(KilnE2eTest, SpliceStablehloRewritesBf16Expm1InF32) {
  constexpr int64_t kRows = 8, kCols = 128;
  constexpr char kModule[] = R"mlir(
    module {
      func.func @main(%a: tensor<8x128xbf16>) -> tensor<8x128xbf16> {
        %out = stablehlo.exponential_minus_one %a : tensor<8x128xbf16>
        return %out : tensor<8x128xbf16>
      }
    })mlir";
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "splice_bf16_expm1_e2e", .grid = {1}},
                   InSpec{bf16(kRows, kCols)}, OutSpec{bf16(kRows, kCols)},
                   [&](VmemRef a, VmemRef out) {
                     TT_ASSERT_OK_AND_ASSIGN(
                         Tile result, SpliceStablehlo(kModule, {Load(a)}));
                     Store(out, result);
                   }));
  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  // Magnitudes from 1e-3 to 1, with alternating signs.
  xla::Literal input(xla::ShapeUtil::MakeShape(xla::BF16, {kRows, kCols}));
  xla::Literal expected(xla::ShapeUtil::MakeShape(xla::BF16, {kRows, kCols}));
  for (int64_t row = 0; row < kRows; ++row) {
    for (int64_t col = 0; col < kCols; ++col) {
      const int64_t index = row * kCols + col;
      const float magnitude =
          std::pow(10.0f, -3.0f + 3.0f * index / (kRows * kCols));
      const auto x =
          static_cast<xla::bfloat16>(index % 2 ? -magnitude : magnitude);
      input.Set<xla::bfloat16>({row, col}, x);
      expected.Set<xla::bfloat16>(
          {row, col}, static_cast<xla::bfloat16>(std::expm1(
                          static_cast<double>(static_cast<float>(x)))));
    }
  }
  TT_ASSERT_OK_AND_ASSIGN(xla::Literal actual,
                          RunKernel(serialized, {&input}, input.shape(),
                                    /*needs_hlo_passes=*/true));

  // The f32 result can round to the bf16 value next to the rounded expm1, so
  // allow one bf16 step: 2^-7 relative.
  EXPECT_TRUE(xla::LiteralTestUtil::Near(
      expected, actual, xla::ErrorSpec(/*aabs=*/0, /*arel=*/8e-3)));
}

// Mosaic cannot compile sign for floats, so SpliceStablehlo builds it from
// selects. The result is +1 or -1 for nonzero inputs, and the input itself for
// +0, -0, and NaN.
TEST_F(KilnE2eTest, SpliceStablehloRewritesFloatSign) {
  constexpr int64_t kRows = 8, kCols = 128;
  constexpr char kModule[] = R"mlir(
    module {
      func.func @main(%a: tensor<8x128xf32>) -> tensor<8x128xf32> {
        %out = stablehlo.sign %a : tensor<8x128xf32>
        return %out : tensor<8x128xf32>
      }
    })mlir";
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "splice_sign_e2e", .grid = {1}},
                   InSpec{f32(kRows, kCols)}, OutSpec{f32(kRows, kCols)},
                   [&](VmemRef a, VmemRef out) {
                     TT_ASSERT_OK_AND_ASSIGN(
                         Tile result, SpliceStablehlo(kModule, {Load(a)}));
                     Store(out, result);
                   }));
  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  constexpr float kInf = std::numeric_limits<float>::infinity();
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  constexpr std::array<float, 8> kInputs = {-2.0f,  -0.0f, 0.0f, 3.0f,
                                            1e-30f, -kInf, kInf, kNan};
  constexpr std::array<float, 8> kSigns = {-1.0f, -0.0f, 0.0f, 1.0f,
                                           1.0f,  -1.0f, 1.0f, kNan};
  xla::Literal input = Make2dF32(kRows, kCols, [&](int64_t row, int64_t col) {
    return kInputs[col % kInputs.size()];
  });
  xla::Literal expected = Make2dF32(
      kRows, kCols,
      [&](int64_t row, int64_t col) { return kSigns[col % kSigns.size()]; });

  // Equal compares bits, so it tells +0 from -0 and needs NaN to stay NaN.
  RunAndCompare(serialized, {&input}, expected, /*error_spec=*/std::nullopt,
                /*needs_hlo_passes=*/true);
}

// Compares bits, so NaN, +-inf, and -0.0 must match exactly.
TEST_F(KilnE2eTest, SpliceStablehloBuilder) {
  constexpr int64_t kRows = 8, kCols = 128;
  const auto check_splice = [&](DType dtype, StablehloBuilderFn tile_builder,
                                const xla::Literal& lhs,
                                const xla::Literal& rhs,
                                const xla::Literal& expected) {
    TT_ASSERT_OK_AND_ASSIGN(
        Kernel kernel,
        CreateKernel(GridSpec{.name = "splice_builder_e2e", .grid = {1}},
                     InSpec{dtype(kRows, kCols)}, InSpec{dtype(kRows, kCols)},
                     OutSpec{dtype(kRows, kCols)},
                     [&](VmemRef lhs_ref, VmemRef rhs_ref, VmemRef output_ref) {
                       TT_ASSERT_OK_AND_ASSIGN(
                           Tile result,
                           SpliceStablehlo(tile_builder,
                                           {Load(lhs_ref), Load(rhs_ref)}));
                       EXPECT_EQ(result.dtype(), dtype);
                       Store(output_ref, result);
                     }));
    RunAndCompare(std::move(kernel), {&lhs, &rhs}, expected,
                  /*error_spec=*/std::nullopt, /*needs_hlo_passes=*/true);
  };

  constexpr float kInf = std::numeric_limits<float>::infinity();
  constexpr float kNan = std::numeric_limits<float>::quiet_NaN();
  constexpr std::array<float, 8> kAddLhs = {1.5f,  -0.0f, 0.0f,  kInf,
                                            -kInf, kNan,  -2.5f, 4.0f};
  constexpr std::array<float, 8> kAddRhs = {2.25f, -0.0f, -0.0f, 1.0f,
                                            -1.0f, 1.0f,  2.5f,  -1.5f};
  check_splice(
      f32,
      [](absl::Span<mlir::MlirOp> args) {
        return BuildAddShlo(args[0], args[1]);
      },
      Make2dF32(kRows, kCols,
                [&](int64_t row, int64_t col) { return kAddLhs[col % 8]; }),
      Make2dF32(kRows, kCols,
                [&](int64_t row, int64_t col) { return kAddRhs[col % 8]; }),
      Make2dF32(kRows, kCols, [&](int64_t row, int64_t col) {
        return kAddLhs[col % 8] + kAddRhs[col % 8];
      }));

  // The products are exact in bf16.
  const auto mul_lhs = [](int64_t row) { return (row - 4) * 0.5f; };
  const auto mul_rhs = [](int64_t col) { return col % 5 - 2.0f; };
  check_splice(
      bf16,
      [](absl::Span<mlir::MlirOp> args) -> absl::StatusOr<mlir::MlirOp> {
        TT_ASSIGN_OR_RETURN(mlir::MlirOp product,
                            BuildMulShlo(args[0], args[1]));
        return BuildReluShlo(product);
      },
      xla::LiteralUtil::ConvertF32ToBF16(
          Make2dF32(kRows, kCols,
                    [&](int64_t row, int64_t col) { return mul_lhs(row); })),
      xla::LiteralUtil::ConvertF32ToBF16(
          Make2dF32(kRows, kCols,
                    [&](int64_t row, int64_t col) { return mul_rhs(col); })),
      xla::LiteralUtil::ConvertF32ToBF16(
          Make2dF32(kRows, kCols, [&](int64_t row, int64_t col) {
            return mul_lhs(row) * mul_rhs(col) > 0.0f
                       ? mul_lhs(row) * mul_rhs(col)
                       : 0.0f;
          })));

  // The top bit of lhs is set, so a signed shift or minimum differs.
  const auto full = [&](uint32_t value) {
    return xla::LiteralUtil::CreateFull<uint32_t>({kRows, kCols}, value);
  };
  check_splice(
      u32,
      [](absl::Span<mlir::MlirOp> args) -> absl::StatusOr<mlir::MlirOp> {
        TT_ASSIGN_OR_RETURN(mlir::MlirOp shifted,
                            BuildBitwiseRightShiftShlo(args[0], args[1]));
        return BuildMinimumShlo(args[0], shifted);
      },
      full(0xF0000000), full(4), full(0x0F000000));
}

TEST_F(KilnE2eTest, TileAndScalarControlFlowOperations) {
  constexpr int64_t kRows = 8, kCols = 128;

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "tile_scalar_e2e", .grid = {1}},
                   InSpec{f32(kRows, kCols)}, OutSpec{f32(kRows, kCols)},
                   [](VmemRef in, VmemRef out) {
                     Store(out, Load(in));
                     For(0, 4, [&](Scalar i) {
                       Store(out, Load(out) + i.AsType(f32));
                     });
                     Tile acc = Load(out);
                     Tile col_iota = Iota(i32(kRows, kCols), /*axis=*/1);
                     Tile even_mask = (col_iota % 2) == 0;
                     Store(out, Select(even_mask, acc * 2.0, acc - 1.0));
                   }));

  xla::Literal input = Make2dF32(kRows, kCols, [](int64_t r, int64_t c) {
    return static_cast<float>(r * kCols + c) * 0.5f;
  });
  xla::Literal expected = Make2dF32(kRows, kCols, [&](int64_t r, int64_t c) {
    float after_loop = input.Get<float>({r, c}) + (0.0f + 1.0f + 2.0f + 3.0f);
    return (c % 2 == 0) ? after_loop * 2.0f : after_loop - 1.0f;
  });

  RunAndCompare(std::move(kernel), {&input}, expected);
}

// Compares two bool masks elementwise. The masks come from runtime data so
// that the comparison cannot be constant-folded away before Mosaic sees it.
TEST_F(KilnE2eTest, EqualityOfBoolMasks) {
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "bool_mask_eq_e2e", .grid = {1}},
                   InSpec{f32(8, 128)}, OutSpec{f32(8, 128)},
                   [](VmemRef in, VmemRef out) {
                     Tile x = Load(in);
                     Store(out, Select((x > 0.0) == (x > 1.0), x.Full(1.0),
                                       x.Full(0.0)));
                   }));

  xla::Literal input = Make2dF32(8, 128, [](int64_t r, int64_t c) {
    return static_cast<float>(c % 3);  // 0, 1, 2: masks disagree only on 1.
  });
  xla::Literal expected = Make2dF32(
      8, 128, [](int64_t r, int64_t c) { return c % 3 == 1 ? 0.0f : 1.0f; });

  RunAndCompare(std::move(kernel), {&input}, expected);
}

// Like EqualityOfBoolMasks, for `!=`.
TEST_F(KilnE2eTest, InequalityOfBoolMasks) {
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "bool_mask_ne_e2e", .grid = {1}},
                   InSpec{f32(8, 128)}, OutSpec{f32(8, 128)},
                   [](VmemRef in, VmemRef out) {
                     Tile x = Load(in);
                     Store(out, Select((x > 0.0) != (x > 1.0), x.Full(1.0),
                                       x.Full(0.0)));
                   }));

  xla::Literal input = Make2dF32(8, 128, [](int64_t r, int64_t c) {
    return static_cast<float>(c % 3);  // 0, 1, 2: masks disagree only on 1.
  });
  xla::Literal expected = Make2dF32(
      8, 128, [](int64_t r, int64_t c) { return c % 3 == 1 ? 1.0f : 0.0f; });

  RunAndCompare(std::move(kernel), {&input}, expected);
}

TEST_F(KilnE2eTest, BoolAndOnes) {
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "bool_and_ones_e2e", .grid = {1}},
                   OutSpec{f32(8, 128)}, [](VmemRef out) {
                     Store(out, Select(Splat(Bool(true), {8, 128}),
                                       Ones(f32(8, 128)), 0.0));
                   }));

  RunAndCompare(std::move(kernel), {},
                Make2dF32(8, 128, [](int64_t, int64_t) { return 1.0f; }));
}

TEST_F(KilnE2eTest, BoolAndZeros) {
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "bool_and_zeros_e2e", .grid = {1}},
                   OutSpec{f32(8, 128)}, [](VmemRef out) {
                     Store(out, Select(Splat(Bool(false), {8, 128}),
                                       Ones(f32(8, 128)), Zeros(f32(8, 128))));
                   }));

  RunAndCompare(std::move(kernel), {},
                Make2dF32(8, 128, [](int64_t, int64_t) { return 0.0f; }));
}

// Without a grid, XLA copies VMEM operands in and out whole.
TEST_F(KilnE2eTest, GridFreeKernelWithVmemOperands) {
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "grid_free_vmem_e2e"}, InSpec::Vmem(f32(8, 128)),
          OutSpec::Vmem(f32(8, 128)),
          [](VmemRef in, VmemRef out) { Store(out, Load(in) * 2.0); }));
  xla::Literal input = Make2dF32(8, 128, [](int64_t r, int64_t c) {
    return static_cast<float>(r * 128 + c);
  });
  xla::Literal expected = Make2dF32(8, 128, [](int64_t r, int64_t c) {
    return 2.0f * static_cast<float>(r * 128 + c);
  });
  RunAndCompare(std::move(kernel), {&input}, expected);
}

// Row g of the i32 view of a u8 ref packs rows 4g to 4g+3, the lowest row in
// the least significant byte. Each word row is loaded and stored alone.
TEST_F(KilnE2eTest, BitcastU8RowsToI32Words) {
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "bitcast_u8_e2e"}, InSpec::Vmem(u8(8, 128)),
                   OutSpec::Vmem(i32(2, 128)), [](VmemRef in, VmemRef out) {
                     const VmemRef words = in.Bitcast(i32);
                     for (int64_t g = 0; g < 2; ++g) {
                       Store(out(Slice(g, 1), all),
                             Load(words(Slice(g, 1), all)));
                     }
                   }));
  const auto byte_at = [](int64_t row, int64_t col) {
    return static_cast<uint8_t>((row + 1) * 19 + col);
  };
  const auto pack_word = [&](absl::Span<const int64_t> index) {
    uint32_t word = 0;
    for (int64_t byte_idx = 0; byte_idx < 4; ++byte_idx) {
      word |= static_cast<uint32_t>(byte_at(index[0] * 4 + byte_idx, index[1]))
              << (8 * byte_idx);
    }
    return static_cast<int32_t>(word);
  };
  xla::Literal input(xla::ShapeUtil::MakeShape(xla::U8, {8, 128}));
  xla::Literal expected(xla::ShapeUtil::MakeShape(xla::S32, {2, 128}));
  ASSERT_THAT(input.Populate<uint8_t>([&](absl::Span<const int64_t> index) {
    return byte_at(index[0], index[1]);
  }),
              IsOk());
  ASSERT_THAT(expected.Populate<int32_t>(pack_word), IsOk());
  RunAndCompare(std::move(kernel), {&input}, expected);
}

TEST_F(KilnE2eTest, GridKernelWithHbmAndDma) {
  constexpr int64_t kSteps = 4, kTileRows = 8, kCols = 128;

  // Exercises dynamic 2-slot VMEM scratch and semaphore array indexing
  // (`step % 2`) alongside explicit HBM-VMEM DMA priority attributes.
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "grid_hbm_dma_e2e", .grid = {kSteps}},
                   InSpec::Hbm(f32(kSteps * kTileRows, kCols)),
                   InSpec::Vmem(f32(kTileRows, kCols)),
                   OutSpec::Hbm(f32(kSteps * kTileRows, kCols)),
                   ScratchSpec::Vmem(f32(2, kTileRows, kCols)),
                   [](HbmRef hbm_in, VmemRef vmem_bias, HbmRef hbm_out,
                      VmemRef vmem_bufs) {
                     SemaphoreArray sems = AllocaDmaSemaphore({2});
                     Scalar step = ProgramId(0);
                     Scalar slot = step % 2;
                     Scalar row = MultipleOf(step * kTileRows, kTileRows);

                     VmemRef buf = vmem_bufs(slot);
                     Semaphore sem = sems(slot);

                     AsyncCopyDescriptor in_copy =
                         MakeAsyncCopy(hbm_in(Slice(row, kTileRows), all), buf,
                                       sem, {.priority = 1});
                     in_copy.Start();
                     in_copy.Wait();

                     Store(buf, Load(buf) + Load(vmem_bias));

                     AsyncCopy(buf, hbm_out(Slice(row, kTileRows), all), sem,
                               {.priority = 0})
                         .Wait();
                   }));

  xla::Literal vmem_bias =
      Make2dF32(kTileRows, kCols, [](int64_t r, int64_t c) {
        return static_cast<float>(r * 10 + c) * 0.25f;
      });
  xla::Literal hbm_in = Make2dF32(
      kSteps * kTileRows, kCols,
      [](int64_t r, int64_t c) { return static_cast<float>(r * kCols + c); });
  xla::Literal expected =
      Make2dF32(kSteps * kTileRows, kCols, [&](int64_t r, int64_t c) {
        return hbm_in.Get<float>({r, c}) +
               vmem_bias.Get<float>({r % kTileRows, c});
      });

  RunAndCompare(std::move(kernel), {&hbm_in, &vmem_bias}, expected);
}

TEST_F(KilnE2eTest, DynamicHbmTiledLoopWithDma) {
  constexpr int64_t kTileRows = 8, kCols = 128;

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "dynamic_hbm_scale_e2e"},
          InSpec::Hbm(f32(kDynamic, kCols)), OutSpec::Hbm(f32(kDynamic, kCols)),
          [](HbmRef hbm_in, HbmRef hbm_out) {
            VmemRef vmem_tile = AllocaVmem(f32(kTileRows, kCols));
            Semaphore sem = AllocaDmaSemaphore();

            Scalar rows = hbm_in.Dim(0);
            For(0, rows, kTileRows, [&](Scalar row_offset) {
              Scalar aligned = MultipleOf(row_offset, kTileRows);
              HbmRef in_slice = hbm_in(Slice(aligned, kTileRows), all);
              HbmRef out_slice = hbm_out(Slice(aligned, kTileRows), all);

              AsyncCopy(in_slice, vmem_tile, sem).Wait();
              Store(vmem_tile, Load(vmem_tile) * 2.0);
              AsyncCopy(vmem_tile, out_slice, sem).Wait();
            });
          }));

  EXPECT_THAT(kernel.Verify(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          std::move(kernel).Serialize());

  for (int64_t num_rows : {8, 16, 32}) {
    SCOPED_TRACE(absl::StrCat("num_rows=", num_rows));
    xla::Literal input = Make2dF32(num_rows, kCols, [](int64_t r, int64_t c) {
      return static_cast<float>((r * kCols + c) % 23 - 11);
    });
    xla::Literal expected = Make2dF32(
        num_rows, kCols,
        [&](int64_t r, int64_t c) { return input.Get<float>({r, c}) * 2.0f; });
    RunAndCompare(serialized, {&input}, expected);
  }
}

// One compiled kernel sums the 128-element chunks of an HBM vector: the chunks
// are streamed with EmitPipeline into a VMEM accumulator, which is copied to
// the HBM output at the end.
TEST_F(KilnE2eTest, PipelinedSum) {
  constexpr int64_t kChunk = 128;

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "pipelined_sum_e2e"}, InSpec::Hbm(f32(kDynamic)),
          OutSpec::Hbm(f32(kChunk)), ScratchSpec::Vmem(f32(kChunk)),
          [&](HbmRef in, HbmRef out, VmemRef acc) {
            PipelineOperand input{
                .hbm = in, .block_shape = {kChunk}, .region = [](Scalar step) {
                  return BlockRegion{.offsets = {step * kChunk},
                                     .sizes = {kChunk}};
                }};
            Store(acc, Zeros(acc.shape()));
            EmitPipeline(0, in.Dim(0) / kChunk, {std::move(input)},
                         /*outputs=*/{}, [&](const PipelineStep& s) {
                           Store(acc, Load(acc) + Load(s.inputs[0].ref));
                         });
            AsyncCopy(acc, out, AllocaDmaSemaphore()).Wait();
          }));

  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  // A single chunk never prefetches.
  for (int64_t num_chunks : {1, 5}) {
    const int64_t n = num_chunks * kChunk;
    SCOPED_TRACE(absl::StrCat("n=", n));
    xla::Literal input =
        Make1dF32(n, [](int64_t i) { return static_cast<float>(i % 17 - 8); });
    xla::Literal expected = Make1dF32(kChunk, [&](int64_t i) {
      float sum = 0.0f;
      for (int64_t chunk = 0; chunk < num_chunks; ++chunk) {
        sum += input.Get<float>({chunk * kChunk + i});
      }
      return sum;
    });
    RunAndCompare(serialized, {&input}, expected);
  }
}

// One compiled kernel sums the elementwise products of the 8-row bands of two
// HBM matrices, streaming both inputs with one EmitPipeline.
TEST_F(KilnE2eTest, PipelinedSumOfProducts) {
  constexpr int64_t kRows = 8, kCols = 128;
  auto band = [](Scalar step) {
    return BlockRegion{.offsets = {step * kRows, 0}, .sizes = {kRows, kCols}};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "pipelined_sum_of_products_e2e"},
          InSpec::Hbm(f32(kDynamic, kCols)), InSpec::Hbm(f32(kDynamic, kCols)),
          OutSpec::Hbm(f32(kRows, kCols)), ScratchSpec::Vmem(f32(kRows, kCols)),
          [&](HbmRef a, HbmRef b, HbmRef out, VmemRef acc) {
            Store(acc, Zeros(acc.shape()));
            EmitPipeline(
                0, a.Dim(0) / kRows,
                {{.hbm = a, .block_shape = {kRows, kCols}, .region = band},
                 {.hbm = b, .block_shape = {kRows, kCols}, .region = band}},
                /*outputs=*/{}, [&](const PipelineStep& s) {
                  Store(acc, Load(acc) +
                                 Load(s.inputs[0].ref) * Load(s.inputs[1].ref));
                });
            AsyncCopy(acc, out, AllocaDmaSemaphore()).Wait();
          }));

  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  for (int64_t num_bands : {1, 5}) {
    SCOPED_TRACE(absl::StrCat("num_bands=", num_bands));
    const int64_t rows = num_bands * kRows;
    xla::Literal a = Make2dF32(rows, kCols, [](int64_t r, int64_t c) {
      return static_cast<float>((r + c) % 7 - 3);
    });
    xla::Literal b = Make2dF32(rows, kCols, [](int64_t r, int64_t c) {
      return static_cast<float>((3 * r + c) % 5 - 2);
    });
    xla::Literal expected = Make2dF32(kRows, kCols, [&](int64_t r, int64_t c) {
      float sum = 0.0f;
      for (int64_t band = 0; band < num_bands; ++band) {
        sum += a.Get<float>({band * kRows + r, c}) *
               b.Get<float>({band * kRows + r, c});
      }
      return sum;
    });
    RunAndCompare(serialized, {&a, &b}, expected);
  }
}

// One compiled kernel sums the [8, 128] slices of an HBM array, streaming one
// slice per step with the leading dimension squeezed out of the VMEM blocks.
TEST_F(KilnE2eTest, PipelinedSumOfSqueezedSlices) {
  constexpr int64_t kRows = 8, kCols = 128;

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "pipelined_sum_of_squeezed_slices_e2e"},
          InSpec::Hbm(f32(kDynamic, kRows, kCols)),
          OutSpec::Hbm(f32(kRows, kCols)), ScratchSpec::Vmem(f32(kRows, kCols)),
          [&](HbmRef in, HbmRef out, VmemRef acc) {
            PipelineOperand input{.hbm = in,
                                  .block_shape = {squeezed, kRows, kCols},
                                  .region = [](Scalar slice) {
                                    return BlockRegion{
                                        .offsets = {slice, 0, 0},
                                        .sizes = {1, kRows, kCols}};
                                  }};
            Store(acc, Zeros(acc.shape()));
            EmitPipeline(0, in.Dim(0), {std::move(input)},
                         /*outputs=*/{}, [&](const PipelineStep& s) {
                           Store(acc, Load(acc) + Load(s.inputs[0].ref));
                         });
            AsyncCopy(acc, out, AllocaDmaSemaphore()).Wait();
          }));

  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  for (int64_t num_slices : {1, 5}) {
    SCOPED_TRACE(absl::StrCat("num_slices=", num_slices));
    xla::Literal input(
        xla::ShapeUtil::MakeShape(xla::F32, {num_slices, kRows, kCols}));
    for (int64_t i = 0; i < num_slices; ++i) {
      for (int64_t r = 0; r < kRows; ++r) {
        for (int64_t c = 0; c < kCols; ++c) {
          input.Set<float>({i, r, c}, static_cast<float>((i + r + c) % 9 - 4));
        }
      }
    }
    xla::Literal expected = Make2dF32(kRows, kCols, [&](int64_t r, int64_t c) {
      float sum = 0.0f;
      for (int64_t i = 0; i < num_slices; ++i) {
        sum += input.Get<float>({i, r, c});
      }
      return sum;
    });
    RunAndCompare(serialized, {&input}, expected);
  }
}

// One compiled kernel doubles the [8, 128] slices of an HBM array, streaming
// both the input and the output slices with the leading dimension squeezed out
// of the VMEM blocks.
TEST_F(KilnE2eTest, PipelinedSqueezedInputOutputStreaming) {
  constexpr int64_t kRows = 8, kCols = 128;
  auto slice = [](Scalar i) {
    return BlockRegion{.offsets = {i, 0, 0}, .sizes = {1, kRows, kCols}};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "pipelined_squeezed_io_streaming_e2e"},
          InSpec::Hbm(f32(kDynamic, kRows, kCols)),
          OutSpec::Hbm(f32(kDynamic, kRows, kCols)),
          [&](HbmRef in, HbmRef out) {
            const BlockShape block_shape = {squeezed, kRows, kCols};
            EmitPipeline(
                0, in.Dim(0),
                {{.hbm = in, .block_shape = block_shape, .region = slice}},
                {{.hbm = out, .block_shape = block_shape, .region = slice}},
                [&](const PipelineStep& s) {
                  Store(s.outputs[0].ref, Load(s.inputs[0].ref) * 2.0);
                });
          }));

  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  // A single slice never waits for a slot to be copied out before reusing it.
  for (int64_t num_slices : {1, 5}) {
    SCOPED_TRACE(absl::StrCat("num_slices=", num_slices));
    const xla::Shape shape =
        xla::ShapeUtil::MakeShape(xla::F32, {num_slices, kRows, kCols});
    xla::Literal input(shape);
    xla::Literal expected(shape);
    for (int64_t i = 0; i < num_slices; ++i) {
      for (int64_t r = 0; r < kRows; ++r) {
        for (int64_t c = 0; c < kCols; ++c) {
          const float x = static_cast<float>((i + r + c) % 9 - 4);
          input.Set<float>({i, r, c}, x);
          expected.Set<float>({i, r, c}, x * 2.0f);
        }
      }
    }
    RunAndCompare(serialized, {&input}, expected);
  }
}

// One compiled kernel doubles an HBM vector chunk by chunk, streaming both the
// input and the output chunks.
TEST_F(KilnE2eTest, PipelinedInputOutputStreaming) {
  constexpr int64_t kChunk = 128;
  auto chunk = [](Scalar step) {
    return BlockRegion{.offsets = {step * kChunk}, .sizes = {kChunk}};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "pipelined_io_streaming_e2e"},
          InSpec::Hbm(f32(kDynamic)), OutSpec::Hbm(f32(kDynamic)),
          [&](HbmRef in, HbmRef out) {
            EmitPipeline(
                0, in.Dim(0) / kChunk,
                {{.hbm = in, .block_shape = {kChunk}, .region = chunk}},
                {{.hbm = out, .block_shape = {kChunk}, .region = chunk}},
                [&](const PipelineStep& s) {
                  Store(s.outputs[0].ref, Load(s.inputs[0].ref) * 2.0);
                });
          }));

  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  // A single chunk never waits for a slot to be copied out before reusing it.
  for (int64_t num_chunks : {1, 5}) {
    const int64_t n = num_chunks * kChunk;
    SCOPED_TRACE(absl::StrCat("n=", n));
    xla::Literal input =
        Make1dF32(n, [](int64_t i) { return static_cast<float>(i % 17 - 8); });
    xla::Literal expected =
        Make1dF32(n, [&](int64_t i) { return input.Get<float>({i}) * 2.0f; });
    RunAndCompare(serialized, {&input}, expected);
  }
}

// Streams two 2D outputs computed from one input, band by band.
TEST_F(KilnE2eTest, PipelinedTwo2dOutputs) {
  constexpr int64_t kRows = 8, kCols = 128;
  auto band = [](Scalar step) {
    return BlockRegion{.offsets = {step * kRows, 0}, .sizes = {kRows, kCols}};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "pipelined_two_2d_outputs_e2e"},
          InSpec::Hbm(f32(kDynamic, kCols)), OutSpec::Hbm(f32(kDynamic, kCols)),
          OutSpec::Hbm(f32(kDynamic, kCols)),
          [&](HbmRef in, HbmRef out0, HbmRef out1) {
            EmitPipeline(
                0, in.Dim(0) / kRows,
                {{.hbm = in, .block_shape = {kRows, kCols}, .region = band}},
                {{.hbm = out0, .block_shape = {kRows, kCols}, .region = band},
                 {.hbm = out1, .block_shape = {kRows, kCols}, .region = band}},
                [&](const PipelineStep& s) {
                  Store(s.outputs[0].ref, Load(s.inputs[0].ref) * 2.0);
                  Store(s.outputs[1].ref, Load(s.inputs[0].ref) + 1.0);
                });
          }));

  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  for (int64_t num_bands : {1, 5}) {
    SCOPED_TRACE(absl::StrCat("num_bands=", num_bands));
    const int64_t rows = num_bands * kRows;
    auto x = [](int64_t r, int64_t c) {
      return static_cast<float>((r + c) % 7 - 3);
    };
    xla::Literal input = Make2dF32(rows, kCols, x);
    xla::Literal expected = xla::LiteralUtil::MakeTupleOwned(
        Make2dF32(rows, kCols,
                  [&](int64_t r, int64_t c) { return x(r, c) * 2.0f; }),
        Make2dF32(rows, kCols,
                  [&](int64_t r, int64_t c) { return x(r, c) + 1.0f; }));
    RunAndCompare(serialized, {&input}, expected);
  }
}

// One compiled kernel sums consecutive pairs of chunks of an HBM vector: each
// output block accumulates over two steps.
TEST_F(KilnE2eTest, PipelinedBlockPairSums) {
  constexpr int64_t kChunk = 128;
  auto chunk = [](Scalar i) {
    return BlockRegion{.offsets = {i * kChunk}, .sizes = {kChunk}};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "pipelined_block_pairs_e2e"},
          InSpec::Hbm(f32(kDynamic)), OutSpec::Hbm(f32(kDynamic)),
          [&](HbmRef in, HbmRef out) {
            EmitPipeline(
                0, in.Dim(0) / kChunk,
                {{.hbm = in, .block_shape = {kChunk}, .region = chunk}},
                {{.hbm = out,
                  .block_shape = {kChunk},
                  .block_index = [](Scalar step) { return step / 2; },
                  .region = chunk}},
                [&](const PipelineStep& s) {
                  VmemRef acc = s.outputs[0].ref;
                  If(s.outputs[0].is_first_step,
                     [&] { Store(acc, Zeros(acc.shape())); });
                  Store(acc, Load(acc) + Load(s.inputs[0].ref));
                });
          }));

  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  for (int64_t num_pairs : {1, 3}) {
    SCOPED_TRACE(absl::StrCat("num_pairs=", num_pairs));
    xla::Literal input = Make1dF32(2 * num_pairs * kChunk, [](int64_t i) {
      return static_cast<float>(i % 17 - 8);
    });
    xla::Literal expected = Make1dF32(num_pairs * kChunk, [&](int64_t i) {
      const int64_t pair = i / kChunk, lane = i % kChunk;
      return input.Get<float>({2 * pair * kChunk + lane}) +
             input.Get<float>({(2 * pair + 1) * kChunk + lane});
    });
    RunAndCompare(serialized, {&input}, expected);
  }
}

// Output block indices need not increase by one: `reversed` visits pairs of
// chunks from last to first, and `uneven` has a one-step first and last block
// (`(step + 1) / 2`), so its blocks straddle the pairs.
TEST_F(KilnE2eTest, PipelinedBlocksInAnyOrder) {
  constexpr int64_t kChunk = 128;
  auto chunk = [](Scalar i) {
    return BlockRegion{.offsets = {i * kChunk}, .sizes = {kChunk}};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "pipelined_blocks_any_order_e2e"},
          InSpec::Hbm(f32(kDynamic)), OutSpec::Hbm(f32(kDynamic)),
          OutSpec::Hbm(f32(kDynamic)),
          [&](HbmRef in, HbmRef reversed, HbmRef uneven) {
            const Scalar num_steps = in.Dim(0) / kChunk;
            const Scalar last_pair = num_steps / 2 - 1;
            EmitPipeline(
                0, num_steps,
                {{.hbm = in, .block_shape = {kChunk}, .region = chunk}},
                {{.hbm = reversed,
                  .block_shape = {kChunk},
                  .block_index = [last_pair](Scalar step) {
                    return last_pair - step / 2;
                  },
                  .region = chunk},
                 {.hbm = uneven,
                  .block_shape = {kChunk},
                  .block_index = [](Scalar step) { return (step + 1) / 2; },
                  .region = chunk}},
                [&](const PipelineStep& s) {
                  for (int o = 0; o < 2; ++o) {
                    VmemRef acc = s.outputs[o].ref;
                    If(s.outputs[o].is_first_step,
                       [&] { Store(acc, Zeros(acc.shape())); });
                    Store(acc, Load(acc) + Load(s.inputs[0].ref));
                  }
                });
          }));

  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  for (int64_t num_pairs : {1, 3}) {
    SCOPED_TRACE(absl::StrCat("num_pairs=", num_pairs));
    const int64_t num_steps = 2 * num_pairs;
    xla::Literal input = Make1dF32(num_steps * kChunk, [](int64_t i) {
      return static_cast<float>(i % 17 - 8);
    });
    // Element `lane` of input chunk `c`, or 0 outside the input.
    auto in = [&](int64_t c, int64_t lane) {
      return c >= 0 && c < num_steps ? input.Get<float>({c * kChunk + lane})
                                     : 0.0f;
    };
    xla::Literal expected = xla::LiteralUtil::MakeTupleOwned(
        Make1dF32(num_pairs * kChunk,
                  [&](int64_t i) {
                    const int64_t pair = num_pairs - 1 - i / kChunk;
                    return in(2 * pair, i % kChunk) +
                           in(2 * pair + 1, i % kChunk);
                  }),
        Make1dF32((num_pairs + 1) * kChunk, [&](int64_t i) {
          const int64_t block = i / kChunk;
          return in(2 * block - 1, i % kChunk) + in(2 * block, i % kChunk);
        }));
    RunAndCompare(serialized, {&input}, expected);
  }
}

// Multi-slot (>2) pipelined inputs with default per-step blocks across step
// counts smaller than, equal to, and larger than `num_slots`.
TEST_F(KilnE2eTest, PipelinedMultiSlotInput) {
  constexpr int64_t kRows = 8;
  constexpr int64_t kCols = 128;
  auto rows = [](Scalar i) {
    return BlockRegion{.offsets = {i * kRows, 0}, .sizes = {kRows, kCols}};
  };

  for (const int64_t num_slots : {3, 4}) {
    SCOPED_TRACE(absl::StrCat("num_slots=", num_slots));
    TT_ASSERT_OK_AND_ASSIGN(
        Kernel kernel,
        CreateKernel(
            GridSpec{.name = absl::StrCat("pipelined_multislot_", num_slots)},
            InSpec::Hbm(f32(kDynamic, kCols)),
            OutSpec::Hbm(f32(kDynamic, kCols)), [&](HbmRef in, HbmRef out) {
              EmitPipeline(
                  0, in.Dim(0) / kRows,
                  {{.hbm = in,
                    .block_shape = {kRows, kCols},
                    .region = rows,
                    .num_slots = num_slots}},
                  {{.hbm = out, .block_shape = {kRows, kCols}, .region = rows}},
                  [&](const PipelineStep& s) {
                    Store(s.outputs[0].ref,
                          Load(s.inputs[0].ref) * 3.0f + 1.0f);
                  });
            }));

    TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                            VerifyAndSerialize(std::move(kernel)));

    for (const int64_t num_steps : {1, 2, 3, 4, 7}) {
      SCOPED_TRACE(absl::StrCat("num_steps=", num_steps));
      xla::Literal input =
          Make2dF32(num_steps * kRows, kCols, [](int64_t r, int64_t c) {
            return static_cast<float>((r * 7 + c) % 19 - 9);
          });
      xla::Literal expected =
          Make2dF32(num_steps * kRows, kCols, [&](int64_t r, int64_t c) {
            return input.Get<float>({r, c}) * 3.0f + 1.0f;
          });
      RunAndCompare(serialized, {&input}, expected);
    }
  }
}

// Mixed 2-slot + 3-slot 1D inputs with a non-zero `begin` step, covering both
// the flat 1D multi-slot allocation and per-`num_slots` prefetch guards.
TEST_F(KilnE2eTest, PipelinedMixedSlots1dWithNonZeroBegin) {
  constexpr int64_t kChunk = 128;
  auto chunk = [](Scalar i) {
    return BlockRegion{.offsets = {i * kChunk}, .sizes = {kChunk}};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "pipelined_mixed_1d_nonzero_begin"},
          InSpec::Hbm(f32(kDynamic)), InSpec::Hbm(f32(kDynamic)),
          OutSpec::Hbm(f32(kDynamic)), [&](HbmRef a, HbmRef b, HbmRef out) {
            const Scalar begin = I32(1);
            const Scalar end = a.Dim(0) / kChunk;
            EmitPipeline(
                begin, end,
                {{.hbm = a,
                  .block_shape = {kChunk},
                  .region = chunk,
                  .num_slots = 2},
                 {.hbm = b,
                  .block_shape = {kChunk},
                  .region = chunk,
                  .num_slots = 3}},
                {{.hbm = out,
                  .block_shape = {kChunk},
                  .block_index = [begin](Scalar step) { return step - begin; },
                  .region = chunk}},
                [&](const PipelineStep& s) {
                  Store(s.outputs[0].ref,
                        Load(s.inputs[0].ref) + Load(s.inputs[1].ref) * 2.0f);
                });
          }));

  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          VerifyAndSerialize(std::move(kernel)));

  for (const int64_t total_chunks : {2, 3, 4, 6}) {
    SCOPED_TRACE(absl::StrCat("total_chunks=", total_chunks));
    xla::Literal a = Make1dF32(total_chunks * kChunk, [](int64_t i) {
      return static_cast<float>((i * 5) % 17 - 8);
    });
    xla::Literal b = Make1dF32(total_chunks * kChunk, [](int64_t i) {
      return static_cast<float>((i * 3) % 13 - 6);
    });
    xla::Literal expected =
        Make1dF32((total_chunks - 1) * kChunk, [&](int64_t i) {
          const int64_t src = i + kChunk;
          return a.Get<float>({src}) + b.Get<float>({src}) * 2.0f;
        });
    RunAndCompare(serialized, {&a, &b}, expected);
  }
}

TEST_F(KilnE2eTest, DynamicMemrefSliceSizesAndScopedDma) {
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "dynamic_slices_e2e"},
                   InSpec::Hbm(f32(kDynamic, kDynamic)),
                   OutSpec::Hbm(f32(kDynamic, kDynamic)),
                   [](HbmRef hbm_in, HbmRef hbm_out) {
                     Scalar r = hbm_in.Dim(0);
                     Scalar c = hbm_in.Dim(1);
                     Scalar half_rows = MultipleOf((r >> 1), 8);
                     Scalar aligned_cols = MultipleOf(c, 128);

                     HbmRef in_top =
                         hbm_in(Slice(0, half_rows), Slice(0, aligned_cols));
                     HbmRef in_bottom = hbm_in(Slice(half_rows, half_rows),
                                               Slice(0, aligned_cols));
                     HbmRef out_top =
                         hbm_out(Slice(0, half_rows), Slice(0, aligned_cols));
                     HbmRef out_bottom = hbm_out(Slice(half_rows, half_rows),
                                                 Slice(0, aligned_cols));

                     RunScoped([&] {
                       Semaphore sem = AllocaDmaSemaphore();
                       AsyncCopy(in_bottom, out_top, sem).Wait();
                       AsyncCopy(in_top, out_bottom, sem).Wait();
                     });
                   }));

  EXPECT_THAT(kernel.Verify(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(std::string serialized,
                          std::move(kernel).Serialize());

  // Swaps the top and bottom halves of a dynamic 2D HBM tensor using dynamic
  // slice sizes and `RunScoped`.
  for (std::array<int64_t, 2> dims :
       {std::array<int64_t, 2>{16, 128}, {32, 256}}) {
    const int64_t rows = dims[0];
    const int64_t cols = dims[1];
    SCOPED_TRACE(absl::StrCat("rows=", rows, ", cols=", cols));

    xla::Literal input = Make2dF32(rows, cols, [](int64_t r, int64_t c) {
      return static_cast<float>(r * 1000 + c);
    });
    xla::Literal expected = Make2dF32(rows, cols, [&](int64_t r, int64_t c) {
      int64_t src_r = (r < rows / 2) ? (r + rows / 2) : (r - rows / 2);
      return input.Get<float>({src_r, c});
    });
    RunAndCompare(serialized, {&input}, expected);
  }
}

TEST_F(KilnE2eTest, WindowedLoadConcatAndValueIf) {
  // Tests partial non-tile-aligned `Load`, `Concat` along both sublane and lane
  // axes, and value-returning `If` (a tuple of a `Scalar` and a `Tile`) on BF16
  // and F32 tiles.
  constexpr int64_t kRows = 128;
  constexpr int64_t kCols = 256;
  constexpr int64_t kValidRows = 19;
  constexpr int64_t kValidCols = 144;

  IndexMap row_block_map([] { return IndexIndices{ProgramId(0), 0}; });
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "clamped_load_e2e", .grid = {2}},
          InSpec{bf16(kRows, kCols), row_block_map},
          InSpec{bf16(1, kCols), IndexMap([] { return IndexIndices{0, 0}; })},
          OutSpec{f32(kRows, kCols), row_block_map},
          [&](VmemRef x_ref, VmemRef bias_ref, VmemRef out_ref) {
            Scalar pid = ProgramId(0);
            auto [scale, x] = If(
                pid == 1,
                [&] {
                  Tile head = Load(x_ref, {0, 0}, {kValidRows, kCols});
                  return std::tuple{
                      F32(2.0f),
                      Concat({head, Zeros(bf16(kRows - kValidRows, kCols))},
                             0)};
                },
                [&] { return std::tuple{F32(1.0f), Load(x_ref)}; });
            Tile b = Load(bias_ref, {0, 0}, {1, kValidCols})
                         .AsType(f32)
                         .BroadcastTo({kRows, kValidCols});
            Tile b_padded =
                Concat({b, Zeros(f32(kRows, kCols - kValidCols))}, 1);
            Store(out_ref, x.AsType(f32) * scale + b_padded);
          }));

  xla::Literal x_in(xla::ShapeUtil::MakeShape(xla::BF16, {2 * kRows, kCols}));
  for (int64_t r = 0; r < 2 * kRows; ++r) {
    for (int64_t c = 0; c < kCols; ++c) {
      x_in.Set<xla::bfloat16>(
          {r, c}, static_cast<xla::bfloat16>(static_cast<float>((r + c) % 13)));
    }
  }
  xla::Literal bias_in(xla::ShapeUtil::MakeShape(xla::BF16, {1, kCols}));
  for (int64_t c = 0; c < kCols; ++c) {
    // Put a poison-like sentinel in the tail [kValidCols, kCols) to verify
    // that the clamped load + zero concat masks it out.
    const float v = (c < kValidCols) ? static_cast<float>(c % 7 + 1) : 1000.0f;
    bias_in.Set<xla::bfloat16>({0, c}, static_cast<xla::bfloat16>(v));
  }

  xla::Literal expected =
      Make2dF32(2 * kRows, kCols, [&](int64_t r, int64_t c) {
        const bool in_ragged_tail = (r >= kRows + kValidRows);
        const float xv =
            in_ragged_tail
                ? 0.0f
                : static_cast<float>(x_in.Get<xla::bfloat16>({r, c}));
        const float scale = (r >= kRows) ? 2.0f : 1.0f;
        const float bv =
            (c < kValidCols)
                ? static_cast<float>(bias_in.Get<xla::bfloat16>({0, c}))
                : 0.0f;
        return xv * scale + bv;
      });

  RunAndCompare(std::move(kernel), {&x_in, &bias_in}, expected);
}

TEST_F(KilnE2eTest, MemRefCollapseAndExpandDynamicStridedBandDma) {
  // TODO(b/578862046): Remove once the OSS libtpu pin advances past
  // 0.0.55.dev20261216.
  if constexpr (!TT_IS_INTERNAL_TORCH_TPU) {
    GTEST_SKIP() << "Requires libtpu >= 0.0.55.dev20261216 for dynamic memref "
                    "collapse/expand.";
  }

  constexpr int64_t kHbmRows = 64;
  constexpr int64_t kCols = 128;

  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(
          GridSpec{.name = "collapse_expand_strided_band_dma_e2e"},
          ScalarPrefetchSpec{i32(4)}, InSpec::Hbm(u32(kHbmRows, 1, kCols)),
          OutSpec::Hbm(u32(kHbmRows, 1, kCols)),
          [](SmemRef meta, HbmRef in, HbmRef out) {
            const Scalar bands = Load(meta(0));
            const Scalar width = Load(meta(1));
            const Scalar in_stride = Load(meta(2));
            const Scalar out_stride = Load(meta(3));

            VmemRef stage = AllocaVmem(u32(kHbmRows, 1, kCols));
            Store(stage, Zeros(stage.shape()));
            SyncCopy(stage, out);

            HbmRef in_bands =
                in(Slice(0, bands * in_stride), all, all)
                    .Collapse(0, 2)
                    .Expand(0, {bands, in_stride})(
                        Slice(0, bands), Slice(0, width), Slice(0, kCols));
            VmemRef stage_bands = stage(Slice(0, bands * width), all, all)
                                      .Collapse(0, 2)
                                      .Expand(0, {bands, width});
            SyncCopy(in_bands, stage_bands);

            HbmRef out_bands =
                out(Slice(0, bands * out_stride), all, all)
                    .Collapse(0, 2)
                    .Expand(0, {bands, out_stride})(
                        Slice(0, bands), Slice(0, width), Slice(0, kCols));
            SyncCopy(stage_bands, out_bands);
          }));

  const xla::Literal meta_lit =
      xla::LiteralUtil::CreateR1<int32_t>({3, 8, 16, 20});
  xla::Literal in_lit(
      xla::ShapeUtil::MakeShape(xla::U32, {kHbmRows, 1, kCols}));
  xla::Literal expected(
      xla::ShapeUtil::MakeShape(xla::U32, {kHbmRows, 1, kCols}));
  for (int64_t r = 0; r < kHbmRows; ++r) {
    for (int64_t c = 0; c < kCols; ++c) {
      in_lit.Set<uint32_t>({r, 0, c}, static_cast<uint32_t>(r * 1000 + c + 1));
      expected.Set<uint32_t>({r, 0, c}, 0u);
    }
  }
  for (int64_t b = 0; b < 3; ++b) {
    for (int64_t w = 0; w < 8; ++w) {
      for (int64_t c = 0; c < kCols; ++c) {
        expected.Set<uint32_t>({b * 20 + w, 0, c},
                               in_lit.Get<uint32_t>({b * 16 + w, 0, c}));
      }
    }
  }
  RunAndCompare(std::move(kernel), {&meta_lit, &in_lit}, expected);
}

TEST_F(KilnE2eTest, CrossBitwidthTileBitcast) {
  constexpr int64_t kWordRows = 8;
  constexpr int64_t kBf16Rows = kWordRows * 2;
  constexpr int64_t kCols = 128;

  // Unpacks u32 words to bf16 rows, adds distinct even/odd row biases so the
  // bitcasts cannot fold and halfword order is checked, then repacks to u32.
  TT_ASSERT_OK_AND_ASSIGN(
      Kernel kernel,
      CreateKernel(GridSpec{.name = "cross_bitwidth_tile_bitcast_e2e"},
                   InSpec::Vmem(u32(kWordRows, kCols)),
                   InSpec::Vmem(bf16(kBf16Rows, kCols)),
                   OutSpec::Vmem(u32(kWordRows, kCols)),
                   [](VmemRef words_in, VmemRef bias, VmemRef words_out) {
                     Tile unpacked = Load(words_in).Bitcast(bf16);
                     Tile shifted = unpacked + Load(bias);
                     Store(words_out, shifted.Bitcast(u32));
                   }));

  const auto pack_bf16 = [](float lo, float hi) -> uint32_t {
    const uint32_t lo_bits =
        absl::bit_cast<uint16_t>(static_cast<xla::bfloat16>(lo));
    const uint32_t hi_bits =
        absl::bit_cast<uint16_t>(static_cast<xla::bfloat16>(hi));
    return lo_bits | (hi_bits << 16);
  };

  xla::Literal words_in(
      xla::ShapeUtil::MakeShape(xla::U32, {kWordRows, kCols}));
  xla::Literal bias(xla::ShapeUtil::MakeShape(xla::BF16, {kBf16Rows, kCols}));
  xla::Literal expected(
      xla::ShapeUtil::MakeShape(xla::U32, {kWordRows, kCols}));
  for (int64_t r = 0; r < kWordRows; ++r) {
    for (int64_t c = 0; c < kCols; ++c) {
      const float lo = static_cast<float>((r * 3 + c) % 16);
      const float hi = static_cast<float>((r * 5 + c + 1) % 16);
      words_in.Set<uint32_t>({r, c}, pack_bf16(lo, hi));
      bias.Set<xla::bfloat16>({2 * r, c}, static_cast<xla::bfloat16>(1.0f));
      bias.Set<xla::bfloat16>({2 * r + 1, c}, static_cast<xla::bfloat16>(2.0f));
      expected.Set<uint32_t>({r, c}, pack_bf16(lo + 1.0f, hi + 2.0f));
    }
  }
  RunAndCompare(std::move(kernel), {&words_in, &bias}, expected);
}

}  // namespace
}  // namespace torch_tpu::kiln
