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

#include "csrc/experimental/precompiled_kernels/nonzero_indices.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "absl/status/statusor.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/experimental/precompiled_kernels/kernel_utils.h"
#include "csrc/ops/op_names.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"

namespace torch_tpu {
namespace {

using ::mlir::ElementType;

constexpr int64_t kMaxInt32 = std::numeric_limits<int32_t>::max();
constexpr int64_t kMaxDim = kMaxInt32 - 1023;

Shape WithLayout(Shape shape, const Indices& order, const Indices& tile) {
  shape.set_layout({.minor_to_major = order, .tiles = {tile}});
  return shape;
}

struct TestCase {
  std::vector<Shape> inputs = {Shape({17, 257}, ElementType::F32)};
  std::vector<Shape> outputs = {Shape({5, 2}, ElementType::I64)};
  bool expected = false;
};

using NonzeroIndicesTest = ::testing::TestWithParam<TestCase>;

// Execution, caching and compatibility with default layouts are tested through
// torch.nonzero in tests/dynamic_ops_test.py; this covers the compatibility
// checks that it can't reach.
TEST_P(NonzeroIndicesTest, IsCompatible) {
  EXPECT_EQ(GetNonzeroUnboundedDynamicKernel().is_compatible(
                {.op_name = OpName::kNonzero,
                 .input_shapes = GetParam().inputs,
                 .output_shapes = GetParam().outputs}),
            GetParam().expected);
}

INSTANTIATE_TEST_SUITE_P(
    NonzeroIndicesTests, NonzeroIndicesTest,
    testing::ValuesIn<TestCase>({
        // Default layouts differ from the kernels', overridden to match.
        {.inputs = {
             WithLayout(Shape({4, 4}, ElementType::F32), {1, 0}, {8, 128})},
         .outputs = {
             WithLayout(Shape({3, 2}, ElementType::I64), {0, 1}, {2, 128})},
         .expected = true},
        // K <= TileRows(rank) needs the row-major {1,0:T(B,128)} output the
        // kernel writes (B = K rounded up to a power of two), not the
        // coordinate-major layout of K > TileRows(rank) or a different B.
        {.outputs = {
             WithLayout(Shape({2, 2}, ElementType::I64), {1, 0}, {2, 128})},
         .expected = true},
        {.outputs = {
             WithLayout(Shape({2, 2}, ElementType::I64), {0, 1}, {2, 128})}},
        {.inputs = {WithLayout(Shape({2, 8, 129}, ElementType::F32), {2, 1, 0},
                               {8, 128})},
         .outputs = {
             WithLayout(Shape({3, 3}, ElementType::I64), {1, 0}, {4, 128})},
         .expected = true},
        {.inputs = {WithLayout(Shape({2, 8, 129}, ElementType::F32), {2, 1, 0},
                               {8, 128})},
         .outputs = {
             WithLayout(Shape({3, 3}, ElementType::I64), {1, 0}, {2, 128})}},
        {.outputs = {Shape({5, 3}, ElementType::I64)}},
        {.outputs = {
             WithLayout(Shape({5, 2}, ElementType::I64), {0, 1}, {4, 128})}},
        // 1-D: custom input tiling, custom output tiling, and a [K, 2] output.
        {.inputs = {WithLayout(Shape({3000}, ElementType::F32), {0}, {2048})},
         .outputs = {
             WithLayout(Shape({5, 1}, ElementType::I64), {0, 1}, {1, 128})}},
        {.inputs = {WithLayout(Shape({3000}, ElementType::F32), {0}, {1024})},
         .outputs = {
             WithLayout(Shape({5, 1}, ElementType::I64), {0, 1}, {2, 128})}},
        {.inputs = {WithLayout(Shape({3000}, ElementType::F32), {0}, {1024})},
         .outputs = {
             WithLayout(Shape({5, 2}, ElementType::I64), {0, 1}, {1, 128})}},
        // Uniform input dimension bounds: [1, INT32_MAX - 1023].
        {.inputs = {
             WithLayout(Shape({kMaxDim}, ElementType::F32), {0}, {1024})},
         .outputs = {Shape({5, 1}, ElementType::I64)},
         .expected = true},
        {.inputs = {
             WithLayout(Shape({kMaxDim + 1}, ElementType::F32), {0}, {1024})},
         .outputs = {Shape({5, 1}, ElementType::I64)}},
        {.inputs = {WithLayout(Shape({0}, ElementType::F32), {0}, {1024})},
         .outputs = {Shape({5, 1}, ElementType::I64)}},
        {.inputs = {WithLayout(Shape({kMaxDim, 128}, ElementType::F32), {1, 0},
                               {8, 128})},
         .expected = true},
        {.inputs = {WithLayout(Shape({kMaxDim + 1, 128}, ElementType::F32),
                               {1, 0}, {8, 128})}},
        {.inputs = {
             WithLayout(Shape({0, 128}, ElementType::F32), {1, 0}, {8, 128})}},
        {.inputs = {WithLayout(Shape({16, kMaxDim}, ElementType::F32), {1, 0},
                               {8, 128})},
         .expected = true},
        {.inputs = {WithLayout(Shape({16, kMaxDim + 1}, ElementType::F32),
                               {1, 0}, {8, 128})}},
        {.inputs = {
             WithLayout(Shape({16, 0}, ElementType::F32), {1, 0}, {8, 128})}},
        // K bounds: [1, INT32_MAX].
        {.outputs = {WithLayout(Shape({kMaxInt32, 2}, ElementType::I64), {0, 1},
                                {2, 128})},
         .expected = true},
        {.outputs = {WithLayout(Shape({kMaxInt32 + 1, 2}, ElementType::I64),
                                {0, 1}, {2, 128})}},
        {.outputs = {
             WithLayout(Shape({0, 2}, ElementType::I64), {0, 1}, {2, 128})}},
        // N-D leading-dimension product (`slices`) bounds: [1, INT32_MAX].
        {.inputs = {WithLayout(Shape({kMaxDim, 16, 128}, ElementType::F32),
                               {2, 1, 0}, {8, 128})},
         .outputs = {
             WithLayout(Shape({5, 3}, ElementType::I64), {0, 1}, {4, 128})},
         .expected = true},
        {.inputs = {WithLayout(Shape({kMaxDim + 1, 16, 128}, ElementType::F32),
                               {2, 1, 0}, {8, 128})},
         .outputs = {
             WithLayout(Shape({5, 3}, ElementType::I64), {0, 1}, {4, 128})}},
        {.inputs = {WithLayout(Shape({65536, 32767, 16, 128}, ElementType::F32),
                               {3, 2, 1, 0}, {8, 128})},
         .outputs = {
             WithLayout(Shape({5, 4}, ElementType::I64), {0, 1}, {4, 128})},
         .expected = true},
        {.inputs = {WithLayout(Shape({65536, 32768, 16, 128}, ElementType::F32),
                               {3, 2, 1, 0}, {8, 128})},
         .outputs = {
             WithLayout(Shape({5, 4}, ElementType::I64), {0, 1}, {4, 128})}},
        {.inputs = {
             WithLayout(Shape({kMaxDim, kMaxDim, 16, 128}, ElementType::F32),
                        {3, 2, 1, 0}, {8, 128})},
         .outputs = {
             WithLayout(Shape({5, 4}, ElementType::I64), {0, 1}, {4, 128})}},
        // Leading product overflows int64_t (2^64) if multiplied unchecked.
        {.inputs = {WithLayout(Shape({1 << 22, 1 << 22, 1 << 20, 16, 128},
                                     ElementType::F32),
                               {4, 3, 2, 1, 0}, {8, 128})},
         .outputs = {
             WithLayout(Shape({5, 5}, ElementType::I64), {0, 1}, {8, 128})}},
    }));

// torch.nonzero traces no op params and one input and one rank-2 S64 output,
// and skips the index graph for 0-d inputs, so Python can't reach these.
TEST(NonzeroIndicesTest, RejectsRequestsThatTorchNonzeroCannotTrace) {
  const KernelBuilderRegistration registration =
      GetNonzeroUnboundedDynamicKernel();
  const auto is_compatible = [&](const std::vector<Shape>& inputs,
                                 const std::vector<Shape>& outputs,
                                 const OpParamCacheKeys* params = nullptr) {
    return registration.is_compatible({.op_name = OpName::kNonzero,
                                       .input_shapes = inputs,
                                       .output_shapes = outputs,
                                       .op_param_cache_keys = params});
  };
  const Shape input =
      WithLayout(Shape({4, 4}, ElementType::F32), {1, 0}, {8, 128});
  const Shape output =
      WithLayout(Shape({3, 2}, ElementType::I64), {0, 1}, {2, 128});
  ASSERT_TRUE(is_compatible({input}, {output}));

  const absl::StatusOr<OpParamCacheKeys> params =
      *OpParamCacheKeysBuilder().SetParam("dim", int64_t{0});
  ASSERT_TRUE(params.ok());
  EXPECT_FALSE(is_compatible({input}, {output}, &*params));
  EXPECT_FALSE(is_compatible({}, {output}));
  EXPECT_FALSE(is_compatible({input, input}, {output}));
  EXPECT_FALSE(is_compatible({input}, {output, output}));
  EXPECT_FALSE(is_compatible({Shape({}, ElementType::F32)},
                             {Shape({1, 0}, ElementType::I64)}));
  EXPECT_FALSE(is_compatible(
      {input},
      {WithLayout(Shape({3, 2}, ElementType::I32), {0, 1}, {2, 128})}));
  EXPECT_FALSE(is_compatible({input}, {Shape({3, 2, 1}, ElementType::I64)}));
}

// Tier-2 caches persist the storage keys, which no Python API exposes.
TEST(NonzeroIndicesTest, BuilderReturnsTheStorageKeys) {
  const KernelBuilderRegistration registration =
      GetNonzeroUnboundedDynamicKernel();
  const auto key =
      [&](const Shape& input,
          const Shape& output) -> std::optional<CompilationCacheKey> {
    const std::vector<Shape> inputs = {input};
    const std::vector<Shape> outputs = {output};
    const UnboundedDynamicKernelRequest request{.op_name = OpName::kNonzero,
                                                .input_shapes = inputs,
                                                .output_shapes = outputs};
    if (!registration.is_compatible(request)) {
      return std::nullopt;
    }
    std::optional<UnboundedDynamicKernel> kernel =
        registration.builder(request);
    if (!kernel.has_value()) {
      return std::nullopt;
    }
    return kernel->key;
  };
  const auto expected_key = [](const int64_t rank, const int id) {
    return MakeUnboundedDynamicKernelCacheKey(
        ExtentlessKey(FingerprintCat(OpName::kNonzero, ElementType::F32, rank)),
        id);
  };

  // IDs: 2 for T(1024), 3 for T(512) and 5 for T(8,128); see NonzeroKernelId.
  EXPECT_EQ(key(WithLayout(Shape({4, 4}, ElementType::F32), {1, 0}, {8, 128}),
                WithLayout(Shape({3, 2}, ElementType::I64), {0, 1}, {2, 128})),
            expected_key(/*rank=*/2, /*id=*/5));
  EXPECT_EQ(key(WithLayout(Shape({3000}, ElementType::F32), {0}, {1024}),
                Shape({5, 1}, ElementType::I64)),
            expected_key(/*rank=*/1, /*id=*/2));
  EXPECT_EQ(key(WithLayout(Shape({300}, ElementType::F32), {0}, {512}),
                WithLayout(Shape({5, 1}, ElementType::I64), {0, 1}, {1, 128})),
            expected_key(/*rank=*/1, /*id=*/3));
}

}  // namespace
}  // namespace torch_tpu
