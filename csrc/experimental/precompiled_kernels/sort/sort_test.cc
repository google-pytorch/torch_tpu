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

#include "csrc/experimental/precompiled_kernels/sort/sort.h"

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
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

Shape WithTile(Shape shape, int64_t tile) {
  shape.set_layout({.minor_to_major = {0}, .tiles = {{tile}}});
  return shape;
}

Shape Keys() { return Shape({1024}, ElementType::I32); }
Shape Indices() { return Shape({1024}, ElementType::I64); }

OpParamCacheKeys MakeSortParams(std::optional<bool> stable_opt, int64_t dim,
                                bool descending) {
  absl::StatusOr<OpParamCacheKeys> params =
      *OpParamCacheKeysBuilder()
           .SetParam("stable_opt", stable_opt)
           .SetParam("dim", dim)
           .SetParam("descending", descending);
  ABSL_CHECK_OK(params);  // CRASH_OK=test setup
  return *std::move(params);
}

struct TestCase {
  std::vector<Shape> inputs = {Keys()};
  std::vector<Shape> outputs = {Keys(), Indices()};
  bool expected = false;
};

using SortTest = ::testing::TestWithParam<TestCase>;

// Serving and dtypes are tested through torch.sort in
// tests/dynamic_ops_test.py; this covers the size and layout checks that Python
// can't reach.
TEST_P(SortTest, IsCompatible) {
  const OpParamCacheKeys params =
      MakeSortParams(/*stable_opt=*/true, /*dim=*/-1, /*descending=*/false);
  EXPECT_EQ(GetSortUnboundedDynamicKernel().is_compatible(
                {.op_name = OpName::kSortValuesStable,
                 .input_shapes = GetParam().inputs,
                 .output_shapes = GetParam().outputs,
                 .op_param_cache_keys = &params}),
            GetParam().expected);
}

INSTANTIATE_TEST_SUITE_P(SortTests, SortTest,
                         testing::ValuesIn<TestCase>({
                             // Default layouts, given implicitly or explicitly.
                             {.expected = true},
                             {.inputs = {WithTile(Keys(), 1024)},
                              .outputs = {WithTile(Keys(), 1024),
                                          WithTile(Indices(), 1024)},
                              .expected = true},
                             // Other sizes.
                             {.inputs = {Shape({1023}, ElementType::I32)},
                              .outputs = {Shape({1023}, ElementType::I32),
                                          Shape({1023}, ElementType::I64)}},
                             {.inputs = {Shape({2048}, ElementType::I32)},
                              .outputs = {Shape({2048}, ElementType::I32),
                                          Shape({2048}, ElementType::I64)}},
                             // Layouts other than the kernel's.
                             {.inputs = {WithTile(Keys(), 512)}},
                             {.outputs = {WithTile(Keys(), 512), Indices()}},
                             {.outputs = {Keys(), WithTile(Indices(), 512)}},
                         }));

// torch.sort always traces its op params, one input and two outputs whose
// dtypes and ranks follow the input, so Python can't reach these.
TEST(SortTest, RejectsRequestsThatTorchSortCannotTrace) {
  const KernelBuilderRegistration registration =
      GetSortUnboundedDynamicKernel();
  const auto is_compatible = [&](const std::vector<Shape>& inputs,
                                 const std::vector<Shape>& outputs,
                                 const OpParamCacheKeys* params) {
    return registration.is_compatible({.op_name = OpName::kSortValuesStable,
                                       .input_shapes = inputs,
                                       .output_shapes = outputs,
                                       .op_param_cache_keys = params});
  };
  const OpParamCacheKeys params =
      MakeSortParams(/*stable_opt=*/true, /*dim=*/-1, /*descending=*/false);
  ASSERT_TRUE(is_compatible({Keys()}, {Keys(), Indices()}, &params));

  EXPECT_FALSE(is_compatible({Keys()}, {Keys(), Indices()}, nullptr));
  EXPECT_FALSE(is_compatible({}, {Keys(), Indices()}, &params));
  EXPECT_FALSE(is_compatible({Keys(), Keys()}, {Keys(), Indices()}, &params));
  EXPECT_FALSE(is_compatible({Keys()}, {Keys()}, &params));
  EXPECT_FALSE(
      is_compatible({Keys()}, {Keys(), Indices(), Indices()}, &params));

  absl::StatusOr<OpParamCacheKeys> extra_params =
      *OpParamCacheKeysBuilder()
           .SetParam("stable_opt", std::optional<bool>(true))
           .SetParam("dim", int64_t{-1})
           .SetParam("descending", false)
           .SetParam("extra", false);
  ABSL_CHECK_OK(extra_params);  // CRASH_OK=test setup
  EXPECT_FALSE(is_compatible({Keys()}, {Keys(), Indices()}, &*extra_params));

  const Shape keys_2d({1, 1024}, ElementType::I32);
  const Shape indices_2d({1, 1024}, ElementType::I64);
  EXPECT_FALSE(is_compatible({Keys()}, {Indices(), Indices()}, &params));
  EXPECT_FALSE(is_compatible({Keys()}, {keys_2d, Indices()}, &params));
  EXPECT_FALSE(is_compatible({Keys()}, {Keys(), Keys()}, &params));
  EXPECT_FALSE(is_compatible({Keys()}, {Keys(), indices_2d}, &params));
}

// Tier-2 caches persist the storage key, which no Python API exposes.
TEST(SortTest, BuilderReturnsTheStorageKey) {
  const KernelBuilderRegistration registration =
      GetSortUnboundedDynamicKernel();
  const std::vector<Shape> inputs = {Keys()};
  const std::vector<Shape> outputs = {Keys(), Indices()};
  // ID 2 is SortKernelId::kSort1024. Unstable sorts share the stable key.
  for (const bool stable : {true, false}) {
    SCOPED_TRACE(stable);
    const OpParamCacheKeys params =
        MakeSortParams(stable, /*dim=*/-1, /*descending=*/false);
    const UnboundedDynamicKernelRequest request{
        .op_name = OpName::kSortValuesStable,
        .input_shapes = inputs,
        .output_shapes = outputs,
        .op_param_cache_keys = &params};
    ASSERT_TRUE(registration.is_compatible(request));
    const std::optional<UnboundedDynamicKernel> kernel =
        registration.builder(request);
    ASSERT_TRUE(kernel.has_value());
    EXPECT_EQ(kernel->key,
              MakeUnboundedDynamicKernelCacheKey(
                  ExtentlessKey(Fingerprint(OpName::kSortValuesStable)),
                  /*id_key=*/2));
  }
}

}  // namespace
}  // namespace torch_tpu
