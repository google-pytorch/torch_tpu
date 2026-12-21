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

#include "csrc/experimental/precompiled_kernels/unique.h"

#include <cstdint>
#include <limits>
#include <optional>
#include <vector>

#include "absl/status/statusor.h"
#include "csrc/common/cache_key.h"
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

constexpr int64_t kMaxSupportedN = std::numeric_limits<int32_t>::max() - 1024;

Shape WithTile(Shape shape, const int64_t tile) {
  shape.set_layout({.minor_to_major = {0}, .tiles = {{tile}}});
  return shape;
}

Shape I32(const int64_t n) { return Shape({n}, ElementType::I32); }
Shape I64(const int64_t n) { return Shape({n}, ElementType::I64); }

// Indices of the kernel builders in `GetUniqueUnboundedDynamicKernels()`.
constexpr int kValues = 0;
constexpr int kCounts = 1;

struct TestCase {
  int registration_idx = kValues;
  std::vector<Shape> inputs = {I32(3000)};
  std::vector<Shape> outputs = {I32(700)};
  bool expected = false;
};

using UniqueTest = ::testing::TestWithParam<TestCase>;

// Execution, caching and default-layout serving are tested through
// torch.unique in tests/dynamic_ops_test.py; this covers the size bound and
// non-default layout checks that Python tests can't reach.
TEST_P(UniqueTest, IsCompatible) {
  const std::vector<KernelBuilderRegistration> registrations =
      GetUniqueUnboundedDynamicKernels();
  const KernelBuilderRegistration& registration =
      registrations[GetParam().registration_idx];
  EXPECT_EQ(registration.is_compatible({.op_name = registration.op_name,
                                        .input_shapes = GetParam().inputs,
                                        .output_shapes = GetParam().outputs}),
            GetParam().expected);
}

INSTANTIATE_TEST_SUITE_P(
    UniqueTests, UniqueTest,
    testing::ValuesIn<TestCase>({
        // Default layouts, implicit or explicit.
        {.expected = true},
        {.inputs = {WithTile(I32(3000), 1024)},
         .outputs = {WithTile(I32(700), 1024)},
         .expected = true},
        {.inputs = {I32(kMaxSupportedN)},
         .outputs = {I32(1)},
         .expected = true},
        {.inputs = {I32(300)}, .outputs = {I32(200)}, .expected = true},
        // Too large for the kernel's int32 indexing.
        {.inputs = {I32(kMaxSupportedN + 1)}, .outputs = {I32(1)}},
        // Non-default input or output layouts.
        {.inputs = {WithTile(I32(3000), 2048)}},
        {.outputs = {WithTile(I32(700), 512)}},
        {.outputs = {WithTile(I32(100), 256)}},
        // Counts: S64[U] outputs with default layouts.
        {.registration_idx = kCounts, .outputs = {I64(700)}, .expected = true},
        {.registration_idx = kCounts,
         .inputs = {I32(kMaxSupportedN)},
         .outputs = {I64(1)},
         .expected = true},
        {.registration_idx = kCounts,
         .inputs = {I32(300)},
         .outputs = {I64(200)},
         .expected = true},
        {.registration_idx = kCounts,
         .inputs = {I32(kMaxSupportedN + 1)},
         .outputs = {I64(1)}},
        {.registration_idx = kCounts,
         .inputs = {WithTile(I32(3000), 2048)},
         .outputs = {I64(700)}},
        {.registration_idx = kCounts, .outputs = {WithTile(I64(700), 512)}},
    }));

// The unique graphs trace no op params, one input flattened to 1-D, and one
// 1-D output of the input dtype (values) or S64 (counts), and XLA tiles 8-bit
// inputs by T(512) or T(1024), so Python can't reach these.
TEST(UniqueTest, RejectsRequestsThatTorchUniqueCannotTrace) {
  const std::vector<KernelBuilderRegistration> registrations =
      GetUniqueUnboundedDynamicKernels();
  ASSERT_EQ(registrations.size(), 2);
  const auto is_compatible = [&](const int registration_idx,
                                 const std::vector<Shape>& inputs,
                                 const std::vector<Shape>& outputs,
                                 const OpParamCacheKeys* params = nullptr) {
    const KernelBuilderRegistration& registration =
        registrations[registration_idx];
    return registration.is_compatible({.op_name = registration.op_name,
                                       .input_shapes = inputs,
                                       .output_shapes = outputs,
                                       .op_param_cache_keys = params});
  };
  ASSERT_TRUE(is_compatible(kValues, {I32(3000)}, {I32(700)}));

  const absl::StatusOr<OpParamCacheKeys> params =
      *OpParamCacheKeysBuilder().SetParam("dim", int64_t{0});
  ASSERT_TRUE(params.ok());
  EXPECT_FALSE(is_compatible(kValues, {I32(3000)}, {I32(700)}, &*params));
  EXPECT_FALSE(is_compatible(kValues, {}, {I32(700)}));
  EXPECT_FALSE(is_compatible(kValues, {I32(3000), I32(3000)}, {I32(700)}));
  EXPECT_FALSE(is_compatible(kValues, {I32(3000)}, {I32(700), I32(700)}));
  EXPECT_FALSE(
      is_compatible(kValues, {Shape({30, 100}, ElementType::I32)}, {I32(700)}));
  EXPECT_FALSE(
      is_compatible(kValues, {I32(3000)}, {Shape({}, ElementType::I32)}));
  EXPECT_FALSE(
      is_compatible(kValues, {I32(3000)}, {Shape({700}, ElementType::F32)}));
  EXPECT_FALSE(is_compatible(kCounts, {I32(3000)}, {I32(700)}));

  // 8-bit inputs pack 4 rows to a word, so their smallest kernel tile is
  // T(512): T(256) gets no kernel.
  const auto i8_input = [](const int64_t tile) {
    Shape shape({300}, ElementType::I8);
    shape.set_layout({.minor_to_major = {0}, .tiles = {{tile}, {128}, {4, 1}}});
    return shape;
  };
  const Shape i8_output({200}, ElementType::I8);
  EXPECT_TRUE(is_compatible(kValues, {i8_input(512)}, {i8_output}));
  EXPECT_FALSE(is_compatible(kValues, {i8_input(256)}, {i8_output}));
}

// Tier-2 caches persist the storage keys, which no Python API exposes.
TEST(UniqueTest, BuilderReturnsTheStorageKeys) {
  const std::vector<KernelBuilderRegistration> registrations =
      GetUniqueUnboundedDynamicKernels();
  ASSERT_EQ(registrations.size(), 2);
  const auto key =
      [&](const int registration_idx, const Shape& input,
          const Shape& output) -> std::optional<CompilationCacheKey> {
    const KernelBuilderRegistration& registration =
        registrations[registration_idx];
    const std::vector<Shape> inputs = {input};
    const std::vector<Shape> outputs = {output};
    const UnboundedDynamicKernelRequest request{.op_name = registration.op_name,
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
  const auto expected_key = [](const OpName op_name,
                               const ElementType out_dtype, const int id) {
    return MakeUnboundedDynamicKernelCacheKey(
        ExtentlessKey(FingerprintCat(op_name, ElementType::I32, out_dtype)),
        id);
  };

  // IDs: 1 for T(1024) and 2 for T(512); see UniqueKernelId.
  EXPECT_EQ(key(kValues, I32(3000), I32(700)),
            expected_key(OpName::kUniqueValuesFromSorted, ElementType::I32, 1));
  EXPECT_EQ(key(kCounts, I32(3000), I64(700)),
            expected_key(OpName::kUniqueCountsFromSorted, ElementType::I64, 1));
  EXPECT_EQ(key(kValues, WithTile(I32(3000), 512), I32(700)),
            expected_key(OpName::kUniqueValuesFromSorted, ElementType::I32, 2));
}

}  // namespace
}  // namespace torch_tpu
