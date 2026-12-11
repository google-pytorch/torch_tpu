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

#include "csrc/common/unbounded_dynamic_kernel_registry.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/shape.h"
#include "csrc/experimental/precompiled_kernels/kernel_utils.h"
#include "csrc/ops/op_names.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu {
namespace {

using absl_testing::IsOk;
using absl_testing::StatusIs;
using testing::HasSubstr;

// The legacy registry is a process-wide, append-only singleton, so each legacy
// test registers dummy kernels under its own extentless key to stay independent
// of the other tests.

// Never called: the tests only exercise the registry's bookkeeping.
absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>> BuildDummyKernel(
    xla::PjRtClient&, UniqueCompileOptions) {
  return TT_ERROR(error::kInternal) << "the dummy kernel must not be built";
}

int64_t InputRank(absl::Span<const Shape> input_shapes) {
  return input_shapes.size() == 1 ? input_shapes[0].dimensions().size() : -1;
}

bool AcceptsRank1Input(absl::Span<const Shape> input_shapes,
                       absl::Span<const Shape> /*output_shapes*/) {
  return InputRank(input_shapes) == 1;
}

bool AcceptsRank2Input(absl::Span<const Shape> input_shapes,
                       absl::Span<const Shape> /*output_shapes*/) {
  return InputRank(input_shapes) == 2;
}

bool AcceptsAnyInput(absl::Span<const Shape> /*input_shapes*/,
                     absl::Span<const Shape> /*output_shapes*/) {
  return true;
}

ExtentlessKey DummyExtentlessKey(std::string_view name) {
  return ExtentlessKey(Fingerprint(name));
}

// Returns a cache key under `extentless_key`. Kernels sharing an extentless key
// are told apart by `variant`, which goes into the dimensions key.
CompilationCacheKey DummyKey(const ExtentlessKey& extentless_key,
                             int64_t variant = 0) {
  return CompilationCacheKey(GraphKey(extentless_key, DimensionsKey({variant})),
                             CompileOptionsKey({}));
}

// Returns a registration of a dummy kernel under `key`, for graphs with `key`'s
// extentless key or any of `additional_search_keys` whose shapes
// `is_compatible` accepts.
LegacyUnboundedDynamicKernelRegistration DummyRegistration(
    const CompilationCacheKey& key,
    const UnboundedDynamicExecutionMetadata::CompatibilityFunc is_compatible,
    std::vector<ExtentlessKey> additional_search_keys = {}) {
  return {
      .kernel = LegacyUnboundedDynamicKernel{
          .build = &BuildDummyKernel,
          .metadata =
              UnboundedDynamicExecutionMetadata{.is_compatible = is_compatible},
          .key = key,
      },
      .additional_search_keys = std::move(additional_search_keys),
  };
}

UnboundedDynamicKernel MakeDummyKernel(CompilationCacheKey key,
                                       const bool enabled_by_default = false,
                                       int* metadata_calls = nullptr) {
  return UnboundedDynamicKernel{
      .key = std::move(key),
      .build = BuildDummyKernel,
      .make_metadata = [metadata_calls]() {
        if (metadata_calls != nullptr) {
          ++(*metadata_calls);
        }
        return UnboundedDynamicExecutionMetadata{};
      },
      .enabled_by_default = enabled_by_default,
  };
}

Shape Rank1Input() { return Shape(Dimensions({4}), mlir::ElementType::F32); }
Shape Rank2Input() { return Shape(Dimensions({4, 4}), mlir::ElementType::F32); }
Shape Rank3Input() {
  return Shape(Dimensions({2, 4, 4}), mlir::ElementType::F32);
}
Shape Output() { return Shape(Dimensions({5, 2}), mlir::ElementType::I64); }

TEST(LegacyUnboundedDynamicKernelRegistryTest,
     FindUnboundedDynamicKernelSkipsIncompatibleKernels) {
  LegacyUnboundedDynamicKernelRegistry& registry =
      LegacyUnboundedDynamicKernelRegistry::GetInstance();
  const ExtentlessKey extentless_key = DummyExtentlessKey("skips_incompatible");
  const CompilationCacheKey rank1_key = DummyKey(extentless_key, 1);
  const CompilationCacheKey rank2_key = DummyKey(extentless_key, 2);
  const CompilationCacheKey any_key = DummyKey(extentless_key, 3);
  ASSERT_THAT(
      registry.RegisterKernel(DummyRegistration(rank1_key, AcceptsRank1Input)),
      IsOk());
  ASSERT_THAT(
      registry.RegisterKernel(DummyRegistration(rank2_key, AcceptsRank2Input)),
      IsOk());
  ASSERT_THAT(
      registry.RegisterKernel(DummyRegistration(any_key, AcceptsAnyInput)),
      IsOk());

  // The incompatible rank-1 kernel is skipped, and the rank-2 kernel is
  // returned rather than the later, also compatible, catch-all kernel.
  const LegacyUnboundedDynamicKernel* kernel =
      registry.FindUnboundedDynamicKernel(extentless_key, {Rank2Input()},
                                          {Output()});
  ASSERT_NE(kernel, nullptr);
  EXPECT_EQ(kernel->key, rank2_key);
  EXPECT_EQ(kernel->build, &BuildDummyKernel);

  // Only the catch-all kernel accepts a rank-3 input.
  kernel = registry.FindUnboundedDynamicKernel(extentless_key, {Rank3Input()},
                                               {Output()});
  ASSERT_NE(kernel, nullptr);
  EXPECT_EQ(kernel->key, any_key);
}

TEST(LegacyUnboundedDynamicKernelRegistryTest,
     FindUnboundedDynamicKernelReturnsNullIfNoMatch) {
  LegacyUnboundedDynamicKernelRegistry& registry =
      LegacyUnboundedDynamicKernelRegistry::GetInstance();
  const ExtentlessKey extentless_key = DummyExtentlessKey("no_match");
  ASSERT_THAT(registry.RegisterKernel(DummyRegistration(
                  DummyKey(extentless_key), AcceptsRank1Input)),
              IsOk());

  // No kernel is registered under the extentless key.
  EXPECT_EQ(registry.FindUnboundedDynamicKernel(
                DummyExtentlessKey("no_match_unregistered"), {Rank2Input()},
                {Output()}),
            nullptr);
  // The only kernel under the extentless key rejects the shapes.
  EXPECT_EQ(registry.FindUnboundedDynamicKernel(extentless_key, {Rank2Input()},
                                                {Output()}),
            nullptr);
}

TEST(LegacyUnboundedDynamicKernelRegistryTest,
     RegisterKernelRejectsDuplicateKey) {
  LegacyUnboundedDynamicKernelRegistry& registry =
      LegacyUnboundedDynamicKernelRegistry::GetInstance();
  const ExtentlessKey extentless_key = DummyExtentlessKey("duplicate_key");
  const CompilationCacheKey key = DummyKey(extentless_key);
  ASSERT_THAT(
      registry.RegisterKernel(DummyRegistration(key, AcceptsRank1Input)),
      IsOk());

  EXPECT_THAT(
      registry.RegisterKernel(DummyRegistration(key, AcceptsRank2Input)),
      StatusIs(error::kAlreadyExists,
               HasSubstr("an unbounded dynamic kernel is already registered "
                         "for key")));
  // The duplicate is not registered.
  EXPECT_EQ(registry.FindUnboundedDynamicKernel(extentless_key, {Rank2Input()},
                                                {Output()}),
            nullptr);
  // The first registration is kept.
  const LegacyUnboundedDynamicKernel* first =
      registry.FindUnboundedDynamicKernel(extentless_key, {Rank1Input()},
                                          {Output()});
  ASSERT_NE(first, nullptr);
  EXPECT_EQ(first->metadata.is_compatible, &AcceptsRank1Input);
}

TEST(LegacyUnboundedDynamicKernelRegistryTest,
     FindUnboundedDynamicKernelFindsAKernelThroughEachOfItsExtentlessKeys) {
  LegacyUnboundedDynamicKernelRegistry& registry =
      LegacyUnboundedDynamicKernelRegistry::GetInstance();
  const ExtentlessKey own_key = DummyExtentlessKey("several_keys_kernel");
  const ExtentlessKey other_key = DummyExtentlessKey("several_keys_other");
  const CompilationCacheKey key = DummyKey(own_key);
  ASSERT_THAT(registry.RegisterKernel(
                  DummyRegistration(key, AcceptsRank1Input, {other_key})),
              IsOk());

  // The extentless key of the kernel's own key finds it.
  const LegacyUnboundedDynamicKernel* found =
      registry.FindUnboundedDynamicKernel(own_key, {Rank1Input()}, {Output()});
  ASSERT_NE(found, nullptr);
  EXPECT_EQ(found->key, key);
  // The other extentless key finds the same kernel, if its compatibility
  // predicate accepts the shapes.
  EXPECT_EQ(registry.FindUnboundedDynamicKernel(other_key, {Rank1Input()},
                                                {Output()}),
            found);
  EXPECT_EQ(registry.FindUnboundedDynamicKernel(other_key, {Rank2Input()},
                                                {Output()}),
            nullptr);
}

TEST(UnboundedDynamicKernelRegistryTest,
     FindUnboundedDynamicKernelSkipsIncompatibleKernels) {
  int builder_calls = 0;
  int metadata_calls = 0;
  UnboundedDynamicKernelRegistry registry;

  ASSERT_THAT(
      registry.RegisterKernel(KernelBuilderRegistration{
          .op_name = OpName::kNonzero,
          .is_compatible = [](const UnboundedDynamicKernelRequest& request) {
            if (request.input_shapes.size() != 1) {
              return false;
            }
            const int64_t rank = request.input_shapes[0].dimensions().size();
            return rank == 1 || rank == 2;
          },
          .builder = [&builder_calls, &metadata_calls](
                         const UnboundedDynamicKernelRequest& request)
              -> std::optional<UnboundedDynamicKernel> {
            builder_calls++;
            const int64_t rank = request.input_shapes[0].dimensions().size();
            return MakeDummyKernel(
                MakeUnboundedDynamicKernelCacheKey(
                    ExtentlessKey(FingerprintCat(request.op_name, rank)),
                    /*id_key=*/1),
                /*enabled_by_default=*/rank == 2, &metadata_calls);
          },
      }),
      IsOk());

  const std::vector<Shape> rank1_in = {Rank1Input()};
  const std::vector<Shape> rank2_in = {Rank2Input()};
  const std::vector<Shape> rank3_in = {Rank3Input()};
  const std::vector<Shape> out = {Output()};

  const std::optional<UnboundedDynamicKernel> rank1 =
      registry.FindUnboundedDynamicKernel({.op_name = OpName::kNonzero,
                                           .input_shapes = rank1_in,
                                           .output_shapes = out});
  ASSERT_TRUE(rank1.has_value());
  EXPECT_FALSE(rank1->enabled_by_default);

  const std::optional<UnboundedDynamicKernel> rank2 =
      registry.FindUnboundedDynamicKernel({.op_name = OpName::kNonzero,
                                           .input_shapes = rank2_in,
                                           .output_shapes = out});
  ASSERT_TRUE(rank2.has_value());
  EXPECT_TRUE(rank2->enabled_by_default);
  EXPECT_NE(rank1->key, rank2->key);
  EXPECT_EQ(builder_calls, 2);

  // Building produces the storage key without running `make_metadata`.
  EXPECT_EQ(metadata_calls, 0);

  // Incompatible requests are rejected before invoking `builder`, and
  // unregistered ops return nullopt.
  EXPECT_EQ(registry.FindUnboundedDynamicKernel({.op_name = OpName::kNonzero,
                                                 .input_shapes = rank3_in,
                                                 .output_shapes = out}),
            std::nullopt);
  EXPECT_EQ(registry.FindUnboundedDynamicKernel({.op_name = OpName::kMmOut,
                                                 .input_shapes = rank2_in,
                                                 .output_shapes = out}),
            std::nullopt);
  EXPECT_EQ(builder_calls, 2);

  // Invoking `make_metadata` materializes execution metadata on demand.
  EXPECT_NE(rank2->build, nullptr);
  rank2->make_metadata();
  EXPECT_EQ(metadata_calls, 1);
}

TEST(UnboundedDynamicKernelRegistryTest,
     FindUnboundedDynamicKernelReturnsNullIfNoMatch) {
  UnboundedDynamicKernelRegistry registry;
  EXPECT_EQ(registry.FindUnboundedDynamicKernel({.op_name = OpName::kMmOut}),
            std::nullopt);
}

TEST(UnboundedDynamicKernelRegistryTest, RegisterKernelRejectsDuplicateKey) {
  UnboundedDynamicKernelRegistry registry;

  const auto always_compatible = [](const UnboundedDynamicKernelRequest&) {
    return true;
  };
  const auto make_builder = [](const int id_key) {
    return [id_key](const UnboundedDynamicKernelRequest& request)
               -> std::optional<UnboundedDynamicKernel> {
      return MakeDummyKernel(MakeUnboundedDynamicKernelCacheKey(
          ExtentlessKey(FingerprintCat(request.op_name, 0)), id_key));
    };
  };

  EXPECT_THAT(registry.RegisterKernel(KernelBuilderRegistration{
                  .op_name = OpName::kNonzero,
                  .is_compatible = nullptr,
                  .builder = make_builder(1),
              }),
              StatusIs(error::kInvalidArgument, HasSubstr("must not be null")));
  EXPECT_THAT(registry.RegisterKernel(KernelBuilderRegistration{
                  .op_name = OpName::kNonzero,
                  .is_compatible = always_compatible,
                  .builder = nullptr,
              }),
              StatusIs(error::kInvalidArgument, HasSubstr("must not be null")));

  ASSERT_THAT(registry.RegisterKernel({.op_name = OpName::kNonzero,
                                       .is_compatible = always_compatible,
                                       .builder = make_builder(1)}),
              IsOk());
  EXPECT_THAT(
      registry.RegisterKernel({.op_name = OpName::kNonzero,
                               .is_compatible = always_compatible,
                               .builder = make_builder(2)}),
      StatusIs(error::kAlreadyExists,
               HasSubstr("an unbounded dynamic kernel builder is already "
                         "registered for op")));

  // The first registration is preserved.
  const std::optional<UnboundedDynamicKernel> kernel =
      registry.FindUnboundedDynamicKernel({.op_name = OpName::kNonzero});
  ASSERT_TRUE(kernel.has_value());
  EXPECT_EQ(kernel->key.id_key(), 1);
}

TEST(UnboundedDynamicKernelRegistryTest,
     FindUnboundedDynamicKernelReturnsNullIfBuilderReturnsNullopt) {
  int builder_calls = 0;
  UnboundedDynamicKernelRegistry registry;
  ASSERT_THAT(
      registry.RegisterKernel(KernelBuilderRegistration{
          .op_name = OpName::kNonzero,
          .is_compatible = [](const UnboundedDynamicKernelRequest&) {
            return true;
          },
          .builder = [&builder_calls](const UnboundedDynamicKernelRequest&)
              -> std::optional<UnboundedDynamicKernel> {
            builder_calls++;
            return std::nullopt;
          },
      }),
      IsOk());

  EXPECT_EQ(registry.FindUnboundedDynamicKernel({.op_name = OpName::kNonzero}),
            std::nullopt);
  EXPECT_EQ(builder_calls, 1);
}

}  // namespace
}  // namespace torch_tpu
