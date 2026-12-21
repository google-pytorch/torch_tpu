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

#include "csrc/eager/traversal.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/compilation_cache_test_utils.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/experimental/precompiled_kernels/kernel_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/ops/python_context_testing.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/ValueRange.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "xla/pjrt/pjrt_executable.h"

namespace torch_tpu {
namespace {

using absl_testing::IsOk;
using absl_testing::StatusIs;
using testing::HasSubstr;
using testing::Not;

// A dummy MLIR op builder for testing purposes.
absl::StatusOr<DynamicMlirOpResults> DummyBuilder(
    mlir::MlirBuilder& /*builder*/, absl::Span<mlir::MlirOp> /*inputs*/) {
  return DynamicMlirOpResults{};
}

// An MLIR op builder that negates its single input.
absl::StatusOr<DynamicMlirOpResults> NegBuilder(
    mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> inputs) {
  return DynamicMlirOpResults{
      builder.create<mlir::stablehlo::NegOp>(inputs[0].getValue())};
}

class TraversalTest : public testing::Test {
 protected:
  void SetUp() override {
    CompilationCache::GetInstance().SetAllowCacheMode(false);
    // Ensure each test invocation receives a globally unique CompileOptionsKey
    // to avoid inter-test collisions in the process-global CompilationCache.
    static std::atomic<int> key_counter = 10000;
    compile_options_key_ = CompileOptionsKey(++key_counter);
  }

  void TearDown() override {
    CompilationCache::GetInstance().EvictAll();
    CompilationCache::GetInstance().SetAllowCacheMode(true);
  }

  // Automatically handles Python context for every test.
  ScopedPythonContextCapturer capturer_{OpName::kEmpty};
  // Common shape used for creating deferred buffers.
  Shape shape_{Dimensions{8}, mlir::ElementType::F32};
  // Unique CompileOptionsKey per test invocation.
  CompileOptionsKey compile_options_key_{0};
};

TEST_F(TraversalTest, ReadableString) {
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_a,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape_}));
  auto ref_a = refs_a[0];

  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_b,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {ref_a},
                                       OpParamCacheKeys::Empty(), {shape_}));
  auto ref_b = refs_b[0];

  TT_ASSERT_OK_AND_ASSIGN(
      auto traversal,
      Traversal::Create({ref_b}, {ref_a.device_buffer_list().get()}));
  traversal->SortByCreationOrder();

  std::string readable =
      traversal->ReadableString(MaterializationReason::kUnknown);

  EXPECT_EQ(readable,
            "# Graph: 1 ops, 1 inputs, reason: unknown\n"
            "%0: f32[8] = input\n"
            "%1: f32[8] = add(%0)\n"
            "return %1\n");
}

TEST_F(TraversalTest, ReadableStringMultiOutput) {
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs, DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder,
                                                  {}, OpParamCacheKeys::Empty(),
                                                  {shape_, shape_}));

  TT_ASSERT_OK_AND_ASSIGN(auto traversal,
                          Traversal::Create({refs[0], refs[1]}));
  traversal->SortByCreationOrder();

  std::string readable =
      traversal->ReadableString(MaterializationReason::kUnknown);

  EXPECT_EQ(readable,
            "# Graph: 1 ops, 0 inputs, reason: unknown\n"
            "%0, %1: f32[8], f32[8] = add()\n"
            "return %0, %1\n");
}

TEST_F(TraversalTest, ReadableStringReasons) {
  TT_ASSERT_OK_AND_ASSIGN(auto refs, DeviceBufferList::CreateDeferred(
                                         OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape_}));
  auto ref = refs[0];

  TT_ASSERT_OK_AND_ASSIGN(auto traversal, Traversal::Create({ref}));

  std::string readable =
      traversal->ReadableString(MaterializationReason::kCpuTransfer);

  EXPECT_EQ(readable,
            "# Graph: 1 ops, 0 inputs, reason: .cpu()\n"
            "%0: f32[8] = add()\n"
            "return %0\n");
}

TEST_F(TraversalTest, ReadableStringComplexGraph) {
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_a,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape_}));
  auto ref_a = refs_a[0];

  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_b,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {ref_a},
                                       OpParamCacheKeys::Empty(), {shape_}));
  auto ref_b = refs_b[0];

  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_c,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {ref_a},
                                       OpParamCacheKeys::Empty(), {shape_}));
  auto ref_c = refs_c[0];

  TT_ASSERT_OK_AND_ASSIGN(auto refs_d,
                          DeviceBufferList::CreateDeferred(
                              OpName::kAdd, DummyBuilder, {ref_b, ref_c},
                              OpParamCacheKeys::Empty(), {shape_}));
  auto ref_d = refs_d[0];

  TT_ASSERT_OK_AND_ASSIGN(
      auto traversal,
      Traversal::Create({ref_d}, {ref_a.device_buffer_list().get()}));
  traversal->SortByCreationOrder();

  std::string readable =
      traversal->ReadableString(MaterializationReason::kUnknown);

  EXPECT_EQ(readable,
            "# Graph: 3 ops, 1 inputs, reason: unknown\n"
            "%0: f32[8] = input\n"
            "%1: f32[8] = add(%0)\n"
            "%2: f32[8] = add(%0)\n"
            "%3: f32[8] = add(%1, %2)\n"
            "return %3\n");
}

TEST_F(TraversalTest, TopLevelDonationChangesCacheKey) {
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_a,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape_}));
  DeviceBufferRef ref_a = refs_a[0];
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_b,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape_}));
  DeviceBufferRef ref_b = refs_b[0];
  TT_ASSERT_OK_AND_ASSIGN(std::vector<DeviceBufferRef> refs_c,
                          DeviceBufferList::CreateDeferred(
                              OpName::kAdd, DummyBuilder, {ref_a, ref_b},
                              OpParamCacheKeys::Empty(), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Traversal> traversal,
      Traversal::Create({refs_c[0]}, {ref_a.device_buffer_list().get(),
                                      ref_b.device_buffer_list().get()}));

  const CompileOptionsKey kCompileOptionsKey(0);
  const CompilationCacheKey no_donation = traversal->GetCacheKey(
      kCompileOptionsKey, /*argument_layouts=*/{}, /*donated_inputs=*/{});
  const CompilationCacheKey donate_0 = traversal->GetCacheKey(
      kCompileOptionsKey, /*argument_layouts=*/{}, /*donated_inputs=*/{0});
  const CompilationCacheKey donate_1 = traversal->GetCacheKey(
      kCompileOptionsKey, /*argument_layouts=*/{}, /*donated_inputs=*/{1});
  const CompilationCacheKey donate_0_1 = traversal->GetCacheKey(
      kCompileOptionsKey, /*argument_layouts=*/{}, /*donated_inputs=*/{0, 1});

  EXPECT_NE(no_donation, donate_0);
  EXPECT_NE(donate_0, donate_1);
  EXPECT_EQ(donate_0_1, traversal->GetCacheKey(kCompileOptionsKey,
                                               /*argument_layouts=*/{},
                                               /*donated_inputs=*/{1, 0, 1}));

  EXPECT_EQ(no_donation.CompactFormat(),
            "c111837714da5d00_0d51927151d176ea_0000000000000000");
  EXPECT_EQ(donate_0.CompactFormat(),
            "f696a73c2abe5a40_0d51927151d176ea_0000000000000000");
  EXPECT_EQ(donate_1.CompactFormat(),
            "1d516e396e48000c_0d51927151d176ea_0000000000000000");
  EXPECT_EQ(donate_0_1.CompactFormat(),
            "6edccdc229483441_0d51927151d176ea_0000000000000000");
}

TEST_F(TraversalTest, ReadableStringWithTraceback) {
  auto traceback = std::make_shared<PythonTraceback>();
  traceback->frames.push_back({"/path/to/user_code.py", "my_function", 42});

  const ScopedTracebackForTesting traceback_override(traceback);

  TT_ASSERT_OK_AND_ASSIGN(auto refs, DeviceBufferList::CreateDeferred(
                                         OpName::kAdd, DummyBuilder, {},
                                         OpParamCacheKeys::Empty(), {shape_}));

  TT_ASSERT_OK_AND_ASSIGN(auto traversal, Traversal::Create({refs[0]}));

  std::string readable =
      traversal->ReadableString(MaterializationReason::kUnknown);
  EXPECT_THAT(readable,
              testing::HasSubstr("# /path/to/user_code.py:42 in my_function"));
}

TEST_F(TraversalTest, CompileAnnotatesArgumentLayouts) {
  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_a,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape_}));
  auto ref_a = refs_a[0];  // NOLINT

  auto identity_builder = [](mlir::MlirBuilder& /*builder*/,
                             absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{inputs[0]};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      auto refs_b,
      DeviceBufferList::CreateDeferred(OpName::kAdd, identity_builder, {ref_a},
                                       OpParamCacheKeys::Empty(), {shape_}));
  auto ref_b = refs_b[0];  // NOLINT

  TT_ASSERT_OK_AND_ASSIGN(
      auto traversal,
      Traversal::Create({ref_b}, {ref_a.device_buffer_list().get()}));

  CompilationSpec spec(std::make_unique<xla::CompileOptions>(),
                       compile_options_key_);
  std::string mlir_text;
  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      traversal->Compile(
          std::move(spec), UnboundedKernelPolicy::kDisallow, &mlir_text,
          /*use_stablehlo_bounds=*/false,
          /*argument_layouts=*/{CustomLayout{.minor_to_major = {1, 0}}}));
  kernel.fixed_shape_kernel.wait();
  EXPECT_THAT(mlir_text, testing::HasSubstr("mhlo.layout_mode = \"{1,0}\""));
}

TEST_F(TraversalTest, CompileAnnotatesArgumentLayoutsWithTilingAndCaching) {
  Shape shape_2d(Dimensions{128, 64}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_a,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape_2d}));
  DeviceBufferRef ref_a = refs_a[0];

  MlirOpBuilder identity_builder = [](mlir::MlirBuilder& /*builder*/,
                                      absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{inputs[0]};
  };

  TT_ASSERT_OK_AND_ASSIGN(std::vector<DeviceBufferRef> refs_b,
                          DeviceBufferList::CreateDeferred(
                              OpName::kAdd, std::move(identity_builder),
                              {ref_a}, OpParamCacheKeys::Empty(), {shape_2d}));
  DeviceBufferRef ref_b = refs_b[0];

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Traversal> tr,
      Traversal::Create({ref_b}, {ref_a.device_buffer_list().get()}));

  CustomLayout tiled_layout{.minor_to_major = {1, 0}, .tiles = {{8}}};
  ref_b.set_layout(tiled_layout);
  CompilationSpec spec(std::make_unique<xla::CompileOptions>(),
                       compile_options_key_);
  std::string mlir_text;
  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(std::move(spec), UnboundedKernelPolicy::kDisallow, &mlir_text,
                  /*use_stablehlo_bounds=*/false,
                  /*argument_layouts=*/{tiled_layout}));
  kernel.fixed_shape_kernel.wait();
  EXPECT_THAT(
      mlir_text,
      testing::HasSubstr(
          "func.func @main(%arg0: tensor<128x64xf32> {mhlo.layout_mode = "
          "\"{1,0:T(8)}\"}) -> (tensor<128x64xf32> {mhlo.layout_mode = "
          "\"{1,0:T(8)}\"})"));

  CustomLayout different_tile_layout{.minor_to_major = {1, 0}, .tiles = {{16}}};
  CompilationCacheKey key_untiled = tr->GetCacheKey(
      compile_options_key_, {CustomLayout{.minor_to_major = {1, 0}}},
      /*donated_inputs=*/{});
  CompilationCacheKey key_tiled8 = tr->GetCacheKey(
      compile_options_key_, {tiled_layout}, /*donated_inputs=*/{});
  CompilationCacheKey key_tiled16 =
      tr->GetCacheKey(compile_options_key_, {different_tile_layout},
                      /*donated_inputs=*/{});
  EXPECT_NE(key_untiled, key_tiled8);
  EXPECT_NE(key_tiled8, key_tiled16);
}

TEST_F(TraversalTest, BuildMlirModuleAnnotatesArgumentAndOutputLayouts) {
  const Shape shape_2d(Dimensions{128, 64}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref_a,
                          DeviceBufferList::CreatePlaceholder(
                              shape_2d.dimensions(), shape_2d.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs_b,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {ref_a},
                                       OpParamCacheKeys::Empty(), {shape_2d}));
  const CustomLayout arg_layout{.minor_to_major = {0, 1}, .tiles = {{8}}};
  const CustomLayout output_layout{.minor_to_major = {1, 0}, .tiles = {{16}}};
  refs_b[0].set_layout(output_layout);
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs_b[0]}));

  const std::unique_ptr<mlir::MLIRContext> mlir_context = MakeMlirContext();
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> module,
      tr->BuildMlirModule(*mlir_context, /*use_stablehlo_bounds=*/false,
                          /*donated_inputs=*/{}, /*module_name=*/std::nullopt,
                          /*argument_layouts=*/{arg_layout}));
  EXPECT_THAT(
      DebugString(module.get(), DebugStringOptions::kDisableDebugInfo),
      HasSubstr("func.func @main(%arg0: tensor<128x64xf32> {mhlo.layout_mode = "
                "\"{0,1:T(8)}\"}) -> (tensor<128x64xf32> {mhlo.layout_mode = "
                "\"{1,0:T(16)}\"})"));

  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> default_arg_module,
      tr->BuildMlirModule(*mlir_context));
  EXPECT_THAT(
      DebugString(default_arg_module.get(),
                  DebugStringOptions::kDisableDebugInfo),
      HasSubstr("func.func @main(%arg0: tensor<128x64xf32>) -> "
                "(tensor<128x64xf32> {mhlo.layout_mode = \"{1,0:T(16)}\"})"));

  EXPECT_THAT(
      tr->BuildMlirModule(*mlir_context, /*use_stablehlo_bounds=*/false,
                          /*donated_inputs=*/{}, /*module_name=*/std::nullopt,
                          /*argument_layouts=*/{arg_layout, arg_layout}),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected the size of argument layouts to be equal "
                         "to 1 (number of arguments), got 2")));
}

// Returns an MLIR op builder that reshapes its single input to `dimensions`.
MlirOpBuilder MakeReshapeBuilder(Dimensions dimensions) {
  return [dimensions = std::move(dimensions)](mlir::MlirBuilder& builder,
                                              absl::Span<mlir::MlirOp> inputs)
             -> absl::StatusOr<DynamicMlirOpResults> {
    const auto input_type =
        mlir::cast<mlir::RankedTensorType>(inputs[0].getValue().getType());
    return DynamicMlirOpResults{builder.create<mlir::stablehlo::ReshapeOp>(
        input_type.clone(
            llvm::SmallVector<int64_t>(dimensions.begin(), dimensions.end())),
        inputs[0].getValue())};
  };
}

TEST_F(TraversalTest, BuildMlirModuleAnnotatesComputeFriendlyOutputLayouts) {
  const Shape hidden_in_shape(Dimensions{4, 16, 8, 128},
                              mlir::ElementType::BF16);
  const Shape logits_in_shape(Dimensions{4, 16, 2, 500},
                              mlir::ElementType::BF16);
  const Shape cache_in_shape(Dimensions{4, 32, 64}, mlir::ElementType::BF16);
  const Shape hidden_shape(Dimensions{4, 16, 1024}, mlir::ElementType::BF16);
  const Shape logits_shape(Dimensions{4, 16, 1000}, mlir::ElementType::BF16);
  const Shape cache_shape(Dimensions{4, 2, 16, 64}, mlir::ElementType::BF16);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef hidden_in,
      DeviceBufferList::CreatePlaceholder(hidden_in_shape.dimensions(),
                                          hidden_in_shape.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef logits_in,
      DeviceBufferList::CreatePlaceholder(logits_in_shape.dimensions(),
                                          logits_in_shape.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef cache_in,
      DeviceBufferList::CreatePlaceholder(cache_in_shape.dimensions(),
                                          cache_in_shape.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> hidden_out,
      DeviceBufferList::CreateDeferred(
          OpName::kView, MakeReshapeBuilder({4, 16, 1024}), {hidden_in},
          OpParamCacheKeys::Empty(), {hidden_shape}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> logits_out,
      DeviceBufferList::CreateDeferred(
          OpName::kView, MakeReshapeBuilder({4, 16, 1000}), {logits_in},
          OpParamCacheKeys::Empty(), {logits_shape}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> cache_out,
      DeviceBufferList::CreateDeferred(
          OpName::kView, MakeReshapeBuilder({4, 2, 16, 64}), {cache_in},
          OpParamCacheKeys::Empty(), {cache_shape}));
  // An output with the dimensions of an argument, e.g. an updated parameter.
  TT_ASSERT_OK_AND_ASSIGN(const std::vector<DeviceBufferRef> updated_out,
                          DeviceBufferList::CreateDeferred(
                              OpName::kNeg, NegBuilder, {cache_in},
                              OpParamCacheKeys::Empty(), {cache_in_shape}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({hidden_out[0], logits_out[0],
                                             cache_out[0], updated_out[0]}));
  ASSERT_THAT(tr->ValidateAndReorderArguments({hidden_in, logits_in, cache_in}),
              IsOk());
  const std::unique_ptr<mlir::MLIRContext> mlir_context = MakeMlirContext();

  // The device default policy leaves the output layouts to PJRT.
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> default_module,
      tr->BuildMlirModule(*mlir_context));
  EXPECT_THAT(
      DebugString(default_module.get(), DebugStringOptions::kDisableDebugInfo),
      Not(HasSubstr("mhlo.layout_mode")));

  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> friendly_module,
      tr->BuildMlirModule(*mlir_context, /*use_stablehlo_bounds=*/false,
                          /*donated_inputs=*/{}, /*module_name=*/std::nullopt,
                          /*argument_layouts=*/{},
                          OutputLayoutPolicy::kComputeFriendly));
  EXPECT_THAT(
      DebugString(friendly_module.get(), DebugStringOptions::kDisableDebugInfo),
      HasSubstr("-> (tensor<4x16x1024xbf16> {mhlo.layout_mode = \"auto\"}, "
                "tensor<4x16x1000xbf16> {mhlo.layout_mode = \"auto\"}, "
                "tensor<4x2x16x64xbf16> {mhlo.layout_mode = \"auto\"}, "
                "tensor<4x32x64xbf16>)"));

  // Executables of different output layout policies do not share a cache
  // entry.
  EXPECT_NE(tr->GetCacheKey(compile_options_key_, /*argument_layouts=*/{},
                            /*donated_inputs=*/{},
                            OutputLayoutPolicy::kDeviceDefault),
            tr->GetCacheKey(compile_options_key_, /*argument_layouts=*/{},
                            /*donated_inputs=*/{},
                            OutputLayoutPolicy::kComputeFriendly));
}

TEST_F(TraversalTest, BuildMlirModuleKeepsRequestedOutputLayouts) {
  const Shape shape_2d(Dimensions{128, 1000}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref_a,
                          DeviceBufferList::CreatePlaceholder(
                              shape_2d.dimensions(), shape_2d.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs_b,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {ref_a},
                                       OpParamCacheKeys::Empty(), {shape_2d}));
  refs_b[0].set_layout(CustomLayout{.minor_to_major = {0, 1}});
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs_b[0]}));
  const std::unique_ptr<mlir::MLIRContext> mlir_context = MakeMlirContext();
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> module,
      tr->BuildMlirModule(*mlir_context, /*use_stablehlo_bounds=*/false,
                          /*donated_inputs=*/{}, /*module_name=*/std::nullopt,
                          /*argument_layouts=*/{},
                          OutputLayoutPolicy::kComputeFriendly));
  EXPECT_THAT(
      DebugString(module.get(), DebugStringOptions::kDisableDebugInfo),
      HasSubstr("-> (tensor<128x1000xf32> {mhlo.layout_mode = \"{0,1}\"})"));
}

TEST_F(TraversalTest,
       BuildMlirModuleSkipsComputeFriendlyLayoutsForGuardrailedOutputs) {
  const Shape dyn_in_shape(Dimensions{64, 64}, mlir::ElementType::F32);
  const Shape dyn_out_shape(Dimensions{64, 64}, mlir::ElementType::BF16);
  const Shape dyn_static_mlir_out_shape(Dimensions{16, 32},
                                        mlir::ElementType::BF16);
  const Shape static_in_shape(Dimensions{4, 16, 8, 128},
                              mlir::ElementType::BF16);
  const Shape static_out_shape(Dimensions{4, 16, 1024},
                               mlir::ElementType::BF16);
  const Shape fp4_in_shape(Dimensions{4, 256}, mlir::ElementType::F4E2M1FN);
  const Shape fp4_out_shape(Dimensions{8, 128}, mlir::ElementType::F4E2M1FN);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef dyn_in,
                          DeviceBufferList::CreatePlaceholder(
                              dyn_in_shape.dimensions(), dyn_in_shape.dtype()));
  ASSERT_THAT(dyn_in.MarkDynamic(/*dimension=*/0, /*lower_bound=*/2,
                                 /*upper_bound=*/128),
              IsOk());
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef pinned_in,
      DeviceBufferList::CreatePlaceholder(static_in_shape.dimensions(),
                                          static_in_shape.dtype(),
                                          /*is_pinned_host=*/true));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef fp4_in,
                          DeviceBufferList::CreatePlaceholder(
                              fp4_in_shape.dimensions(), fp4_in_shape.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef static_in,
      DeviceBufferList::CreatePlaceholder(static_in_shape.dimensions(),
                                          static_in_shape.dtype()));

  // Deferred dynamic-dimension output: `dynamic_dimensions()` is empty, while
  // `may_have_dynamic_on_device_shape()` is propagated from `dyn_in` and the
  // MLIR result type is bounded-dynamic.
  MlirOpBuilder cast_to_bf16_builder = [](mlir::MlirBuilder& builder,
                                          absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    const auto input_type =
        mlir::cast<mlir::RankedTensorType>(inputs[0].getValue().getType());
    const auto output_type = mlir::RankedTensorType::get(
        input_type.getShape(),
        mlir::getElementType(builder.getContext(), mlir::ElementType::BF16),
        input_type.getEncoding());
    return DynamicMlirOpResults{builder.create<mlir::stablehlo::ConvertOp>(
        output_type, inputs[0].getValue())};
  };
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> deferred_dyn_out,
      DeviceBufferList::CreateDeferred(
          OpName::kToCopy, std::move(cast_to_bf16_builder), {dyn_in},
          OpParamCacheKeys::Empty(), {dyn_out_shape}));
  ASSERT_TRUE(deferred_dyn_out[0].dynamic_dimensions().empty());
  ASSERT_TRUE(deferred_dyn_out[0].may_have_dynamic_on_device_shape());

  // Deferred output whose MLIR result type is static while
  // `may_have_dynamic_on_device_shape()` is true (propagated from `dyn_in`).
  MlirOpBuilder static_const_builder = [](mlir::MlirBuilder& builder,
                                          absl::Span<mlir::MlirOp> /*inputs*/)
      -> absl::StatusOr<DynamicMlirOpResults> {
    const auto output_type = mlir::RankedTensorType::get(
        {16, 32},
        mlir::getElementType(builder.getContext(), mlir::ElementType::BF16));
    const auto zero_attr = mlir::DenseElementsAttr::get(
        output_type,
        builder.getOpBuilder().getFloatAttr(output_type.getElementType(), 0.0));
    return DynamicMlirOpResults{
        builder.create<mlir::stablehlo::ConstantOp>(zero_attr)};
  };
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> deferred_dyn_static_mlir_out,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, std::move(static_const_builder), {dyn_in},
          OpParamCacheKeys::Empty(), {dyn_static_mlir_out_shape}));
  ASSERT_TRUE(deferred_dyn_static_mlir_out[0].dynamic_dimensions().empty());
  ASSERT_TRUE(
      deferred_dyn_static_mlir_out[0].may_have_dynamic_on_device_shape());

  // Pinned-host output.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> pinned_out,
      DeviceBufferList::CreateDeferred(
          OpName::kView, MakeReshapeBuilder({4, 16, 1024}), {pinned_in},
          OpParamCacheKeys::Empty(), {static_out_shape}));
  pinned_out[0].set_is_pinned_host();

  // Packed sub-byte output (`f4E2M1FN`).
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> fp4_out,
      DeviceBufferList::CreateDeferred(
          OpName::kView, MakeReshapeBuilder({8, 128}), {fp4_in},
          OpParamCacheKeys::Empty(), {fp4_out_shape}));

  // Static control output that should receive `mhlo.layout_mode = "auto"`.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> static_out,
      DeviceBufferList::CreateDeferred(
          OpName::kView, MakeReshapeBuilder({4, 16, 1024}), {static_in},
          OpParamCacheKeys::Empty(), {static_out_shape}));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> tr,
      Traversal::Create({deferred_dyn_out[0], deferred_dyn_static_mlir_out[0],
                         pinned_out[0], fp4_out[0], static_out[0]}));
  ASSERT_THAT(
      tr->ValidateAndReorderArguments({dyn_in, pinned_in, fp4_in, static_in}),
      IsOk());

  const std::unique_ptr<mlir::MLIRContext> mlir_context = MakeMlirContext();
  for (const bool use_stablehlo_bounds : {false, true}) {
    TT_ASSERT_OK_AND_ASSIGN(
        const mlir::OwningOpRef<mlir::ModuleOp> module,
        tr->BuildMlirModule(*mlir_context, use_stablehlo_bounds,
                            /*donated_inputs=*/{}, /*module_name=*/std::nullopt,
                            /*argument_layouts=*/{},
                            OutputLayoutPolicy::kComputeFriendly));
    EXPECT_THAT(
        DebugString(module.get(), DebugStringOptions::kDisableDebugInfo),
        HasSubstr(
            "-> (tensor<?x64xbf16, #stablehlo.bounds<128, ?>>, "
            "tensor<16x32xbf16>, "
            "tensor<4x16x1024xbf16> {mhlo.memory_kind = \"pinned_host\"}, "
            "tensor<8x128xf4E2M1FN>, "
            "tensor<4x16x1024xbf16> {mhlo.layout_mode = \"auto\"})"));
  }
}

TEST_F(TraversalTest,
       BuildMlirModuleMapsArgumentLayoutsPastBoundedDynamicDims) {
  const Shape dyn_shape(Dimensions{64, 64}, mlir::ElementType::F32);
  const Shape static_shape(Dimensions{128, 64}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef dyn_arg,
                          DeviceBufferList::CreatePlaceholder(
                              dyn_shape.dimensions(), dyn_shape.dtype()));
  ASSERT_THAT(dyn_arg.MarkDynamic(/*dimension=*/0, /*lower_bound=*/2,
                                  /*upper_bound=*/128),
              IsOk());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef static_arg,
                          DeviceBufferList::CreatePlaceholder(
                              static_shape.dimensions(), static_shape.dtype()));
  MlirOpBuilder second_neg_builder = [](mlir::MlirBuilder& builder,
                                        absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{
        builder.create<mlir::stablehlo::NegOp>(inputs[1].getValue())};
  };
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs_out,
      DeviceBufferList::CreateDeferred(
          OpName::kNeg, std::move(second_neg_builder), {dyn_arg, static_arg},
          OpParamCacheKeys::Empty(), {static_shape}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs_out[0]}));
  ASSERT_THAT(tr->ValidateAndReorderArguments({dyn_arg, static_arg}), IsOk());

  const CustomLayout arg_layout{.minor_to_major = {0, 1}, .tiles = {{8}}};
  const std::unique_ptr<mlir::MLIRContext> mlir_context = MakeMlirContext();
  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> padded_module,
      tr->BuildMlirModule(*mlir_context, /*use_stablehlo_bounds=*/false,
                          /*donated_inputs=*/{}, /*module_name=*/std::nullopt,
                          /*argument_layouts=*/{CustomLayout{}, arg_layout}));
  EXPECT_THAT(
      DebugString(padded_module.get(), DebugStringOptions::kDisableDebugInfo),
      HasSubstr(
          "func.func @main(%arg0: tensor<128x64xf32>, %arg1: tensor<i32>, "
          "%arg2: tensor<128x64xf32> {mhlo.layout_mode = \"{0,1:T(8)}\"})"));

  TT_ASSERT_OK_AND_ASSIGN(
      const mlir::OwningOpRef<mlir::ModuleOp> bounded_module,
      tr->BuildMlirModule(*mlir_context, /*use_stablehlo_bounds=*/true,
                          /*donated_inputs=*/{}, /*module_name=*/std::nullopt,
                          /*argument_layouts=*/{CustomLayout{}, arg_layout}));
  EXPECT_THAT(
      DebugString(bounded_module.get(), DebugStringOptions::kDisableDebugInfo),
      HasSubstr(
          "%arg1: tensor<128x64xf32> {mhlo.layout_mode = \"{0,1:T(8)}\"}"));
}

TEST_F(TraversalTest, ValidateAndReorderArgumentsErrorCases) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef ref_a,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef ref_b,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(const std::vector<DeviceBufferRef> refs_out,
                          DeviceBufferList::CreateDeferred(
                              OpName::kAdd, DummyBuilder, {ref_a, ref_b},
                              OpParamCacheKeys::Empty(), {shape_}));
  const DeviceBufferRef ref_out = refs_out[0];

  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({ref_out}));

  // Case 1: Duplicate input buffer should return kInvalidArgument with shape
  // string.
  const absl::Status duplicate_status =
      tr->ValidateAndReorderArguments({ref_a, ref_a});
  EXPECT_EQ(duplicate_status.code(), error::kInvalidArgument);
  EXPECT_THAT(duplicate_status.message(),
              testing::HasSubstr("identified a duplicate input: 8xfloat32"));

  // Case 2: Missing input buffer should return kInvalidArgument with shape
  // string.
  const absl::Status missing_status = tr->ValidateAndReorderArguments({ref_a});
  EXPECT_EQ(missing_status.code(), error::kInvalidArgument);
  EXPECT_THAT(missing_status.message(),
              testing::HasSubstr(
                  "identified an argument that was not provided: 8xfloat32"));

  // Case 3: Deferred input buffer should return kInvalidArgument with shape
  // string.
  const absl::Status deferred_status =
      tr->ValidateAndReorderArguments({ref_a, ref_out});
  EXPECT_EQ(deferred_status.code(), error::kInvalidArgument);
  EXPECT_THAT(
      deferred_status.message(),
      testing::HasSubstr(
          "found a deferred argument, which is not allowed: 8xfloat32"));

  // Case 4: Valid reordered input buffers should succeed.
  EXPECT_TRUE(tr->ValidateAndReorderArguments({ref_b, ref_a}).ok());
}

TEST_F(TraversalTest, CompilePopulatesAndResetsOutCacheKey) {
  Shape shape_2d(Dimensions{128, 64}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs_a,
      DeviceBufferList::CreateDeferred(OpName::kAdd, DummyBuilder, {},
                                       OpParamCacheKeys::Empty(), {shape_2d}));
  DeviceBufferRef ref_a = refs_a[0];

  MlirOpBuilder identity_builder = [](mlir::MlirBuilder& /*builder*/,
                                      absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{inputs[0]};
  };

  TT_ASSERT_OK_AND_ASSIGN(std::vector<DeviceBufferRef> refs_b,
                          DeviceBufferList::CreateDeferred(
                              OpName::kAdd, std::move(identity_builder),
                              {ref_a}, OpParamCacheKeys::Empty(), {shape_2d}));
  DeviceBufferRef ref_b = refs_b[0];

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<Traversal> tr,
      Traversal::Create({ref_b}, {ref_a.device_buffer_list().get()}));

  CustomLayout tiled_layout{.minor_to_major = {1, 0}, .tiles = {{8}}};
  CompilationSpec spec(std::make_unique<xla::CompileOptions>(),
                       compile_options_key_);
  std::optional<CompilationCacheKey> out_cache_key;
  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(spec, UnboundedKernelPolicy::kDisallow,
                  /*out_mlir_text=*/nullptr,
                  /*use_stablehlo_bounds=*/false,
                  /*argument_layouts=*/{tiled_layout},
                  /*donated_inputs=*/{},
                  /*module_name=*/std::nullopt, &out_cache_key));
  kernel.fixed_shape_kernel.wait();
  ASSERT_TRUE(out_cache_key.has_value());
  EXPECT_EQ(*out_cache_key,
            tr->GetCacheKey(compile_options_key_, {tiled_layout},
                            /*donated_inputs=*/{}));

  // Verify that an early validation failure resets out_cache_key to nullopt.
  EXPECT_FALSE(tr->Compile(spec, UnboundedKernelPolicy::kDisallow,
                           /*out_mlir_text=*/nullptr,
                           /*use_stablehlo_bounds=*/false,
                           /*argument_layouts=*/{tiled_layout, tiled_layout},
                           /*donated_inputs=*/{},
                           /*module_name=*/std::nullopt, &out_cache_key)
                   .ok());
  EXPECT_FALSE(out_cache_key.has_value());
}

TEST_F(TraversalTest, DifferentDeviceAssignmentChangesCacheKey) {
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs_a,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, DummyBuilder, {}, OpParamCacheKeys::Empty(), {shape_},
          OpSplitMode::kNone, /*donated_indices=*/{},
          /*device_assignment=*/{0, 1}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs_b,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, DummyBuilder, {}, OpParamCacheKeys::Empty(), {shape_},
          OpSplitMode::kNone, /*donated_indices=*/{},
          /*device_assignment=*/{2, 3}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs_c,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, DummyBuilder, {}, OpParamCacheKeys::Empty(), {shape_},
          OpSplitMode::kNone, /*donated_indices=*/{},
          /*device_assignment=*/{0, 1, 2, 3}));

  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> traversal_a,
                          Traversal::Create({refs_a[0]}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> traversal_b,
                          Traversal::Create({refs_b[0]}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> traversal_c,
                          Traversal::Create({refs_c[0]}));

  const CompileOptionsKey compile_options_key(12345);
  const CompilationCacheKey key_a =
      traversal_a->GetCacheKey(compile_options_key, {}, {});
  const CompilationCacheKey key_b =
      traversal_b->GetCacheKey(compile_options_key, {}, {});
  const CompilationCacheKey key_c =
      traversal_c->GetCacheKey(compile_options_key, {}, {});

  EXPECT_NE(key_a, key_b);
  EXPECT_NE(key_a, key_c);
  EXPECT_NE(key_b, key_c);
}

TEST_F(TraversalTest, ApplyDeviceAssignmentToCompileSpecUpdatesSpec) {
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, DummyBuilder, {}, OpParamCacheKeys::Empty(), {shape_},
          OpSplitMode::kNone, /*donated_indices=*/{},
          /*device_assignment=*/{2, 3}));

  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> traversal,
                          Traversal::Create({refs[0]}));

  CompilationSpec spec(std::make_unique<xla::CompileOptions>(),
                       CompileOptionsKey(12345));
  spec.xla_compile_options->executable_build_options.mutable_debug_options();
  const CompileOptionsKey initial_key = spec.compile_options_key;

  EXPECT_FALSE(spec.xla_compile_options->executable_build_options
                   .has_device_assignment());

  EXPECT_TRUE(traversal->ApplyDeviceAssignmentToCompileSpec(spec).ok());

  const auto& exec_options = spec.xla_compile_options->executable_build_options;
  EXPECT_TRUE(exec_options.has_device_assignment());
  EXPECT_EQ(exec_options.num_replicas(), 1);
  EXPECT_EQ(exec_options.num_partitions(), 2);
  const auto& da = exec_options.device_assignment();
  EXPECT_EQ(da(0, 0), 2);
  EXPECT_EQ(da(0, 1), 3);
  EXPECT_NE(spec.compile_options_key, initial_key);
}

TEST_F(TraversalTest, PreCompileAndCompileCacheKeyMatch) {
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, DummyBuilder, {}, OpParamCacheKeys::Empty(), {shape_},
          OpSplitMode::kNone, /*donated_indices=*/{},
          /*device_assignment=*/{2, 3}));

  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> traversal,
                          Traversal::Create({refs[0]}));

  CompilationSpec spec(std::make_unique<xla::CompileOptions>(),
                       CompileOptionsKey(12345));
  spec.xla_compile_options->executable_build_options.mutable_debug_options();
  const CompilationCacheKey key_before_da =
      traversal->GetCacheKey(spec.compile_options_key, {}, {});

  EXPECT_TRUE(traversal->ApplyDeviceAssignmentToCompileSpec(spec).ok());

  const CompilationCacheKey key_after_da =
      traversal->GetCacheKey(spec.compile_options_key, {}, {});

  EXPECT_NE(key_before_da, key_after_da);
}

TEST_F(TraversalTest, OpWithPreExistingDeviceAssignmentParamDoesNotCrash) {
  OpParamCacheKeys op_param_keys = OpParamCacheKeys::Empty();
  ASSERT_TRUE(op_param_keys
                  .SetParam("device_assignment",
                            std::vector<int64_t>{2, 3})  // INT_VEC_OK
                  .ok());

  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs_pre_existing,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, DummyBuilder, {}, std::move(op_param_keys), {shape_},
          OpSplitMode::kNone, /*donated_indices=*/{},
          /*device_assignment=*/{2, 3}));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> traversal_pre_existing,
      Traversal::Create({refs_pre_existing[0]}));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs_empty,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, DummyBuilder, {}, OpParamCacheKeys::Empty(), {shape_},
          OpSplitMode::kNone, /*donated_indices=*/{},
          /*device_assignment=*/{2, 3}));

  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> traversal_empty,
                          Traversal::Create({refs_empty[0]}));

  const CompileOptionsKey kCompileOptionsKey(12345);
  const CompilationCacheKey key_pre_existing =
      traversal_pre_existing->GetCacheKey(kCompileOptionsKey, {}, {});
  const CompilationCacheKey key_empty =
      traversal_empty->GetCacheKey(kCompileOptionsKey, {}, {});

  EXPECT_EQ(key_pre_existing, key_empty);
}

TEST_F(TraversalTest,
       BuildMlirModuleRegistersFuncInlinerExtensionAndInlinesHelpers) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef ref_a,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));

  auto call_helper_builder = [](mlir::MlirBuilder& builder,
                                absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    mlir::ModuleOp module_op = GetModuleOp(builder);
    mlir::OpBuilder module_builder(module_op.getBodyRegion());
    const mlir::Type input_type = inputs[0].getValue().getType();
    auto helper_func = mlir::func::FuncOp::create(
        module_builder, builder.getLoc(), "private_helper",
        mlir::FunctionType::get(&builder.getContext(), {input_type},
                                {input_type}));
    helper_func.setPrivate();
    mlir::Block* entry_block = helper_func.addEntryBlock();
    mlir::OpBuilder helper_builder = mlir::OpBuilder::atBlockBegin(entry_block);
    auto negated = mlir::stablehlo::NegOp::create(
        helper_builder, builder.getLoc(), entry_block->getArgument(0));
    mlir::func::ReturnOp::create(helper_builder, builder.getLoc(),
                                 mlir::ValueRange{negated.getResult()});

    llvm::SmallVector<mlir::MlirOp> call_results =
        mlir::func::Call(builder, helper_func, inputs);
    return DynamicMlirOpResults(call_results.begin(), call_results.end());
  };

  TT_ASSERT_OK_AND_ASSIGN(const std::vector<DeviceBufferRef> refs_b,
                          DeviceBufferList::CreateDeferred(
                              OpName::kNeg, std::move(call_helper_builder),
                              {ref_a}, OpParamCacheKeys::Empty(), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> traversal,
                          Traversal::Create({refs_b[0]}));

  // Construct an MLIRContext with only StableHLO dialects registered (matching
  // callers like GetTraversalOutputDimensions in dynamism_utils_test that do
  // not call MakeMlirContext). BuildMlirModule must register the func inliner
  // extension itself rather than aborting inside mlir::createInlinerPass().
  mlir::MLIRContext mlir_context;
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir_context.appendDialectRegistry(registry);
  mlir_context.loadAllAvailableDialects();

  TT_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          traversal->BuildMlirModule(mlir_context));
  EXPECT_EQ(module->lookupSymbol<mlir::func::FuncOp>("private_helper"),
            nullptr);
  mlir::func::FuncOp main_func =
      module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_NE(main_func, nullptr);
  EXPECT_TRUE(main_func.getOps<mlir::func::CallOp>().empty());
  EXPECT_FALSE(main_func.getOps<mlir::stablehlo::NegOp>().empty());
}

TEST_F(TraversalTest, NameScopesAttachToMlirLocationsWithoutChangingCacheKey) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input_ref,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> unscoped_refs,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {input_ref},
                                       OpParamCacheKeys::Empty(), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> unscoped_traversal,
                          Traversal::Create({unscoped_refs[0]}));

  std::vector<DeviceBufferRef> layer0_refs;
  {
    const NameScopeHierarchyGuard layer0_scope({"layers.0[Block]"});
    TT_ASSERT_OK_AND_ASSIGN(
        layer0_refs,
        DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {input_ref},
                                         OpParamCacheKeys::Empty(), {shape_}));
  }
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> layer0_traversal,
                          Traversal::Create({layer0_refs[0]}));

  std::vector<DeviceBufferRef> layer1_refs;
  {
    const NameScopeHierarchyGuard layer1_scope({"layers.1[Block]"});
    TT_ASSERT_OK_AND_ASSIGN(
        layer1_refs,
        DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {input_ref},
                                         OpParamCacheKeys::Empty(), {shape_}));
  }
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> layer1_traversal,
                          Traversal::Create({layer1_refs[0]}));

  const CompileOptionsKey kCompileOptionsKey(0);
  const CompilationCacheKey unscoped_key =
      unscoped_traversal->GetCacheKey(kCompileOptionsKey, {}, {});
  const CompilationCacheKey layer0_key =
      layer0_traversal->GetCacheKey(kCompileOptionsKey, {}, {});
  const CompilationCacheKey layer1_key =
      layer1_traversal->GetCacheKey(kCompileOptionsKey, {}, {});

  EXPECT_EQ(unscoped_key, layer0_key);
  EXPECT_EQ(layer0_key, layer1_key);

  mlir::MLIRContext mlir_context;
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir_context.appendDialectRegistry(registry);
  mlir_context.loadAllAvailableDialects();

  TT_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> layer0_module,
                          layer0_traversal->BuildMlirModule(mlir_context));
  const std::string mlir_text =
      DebugString(layer0_module.get(), DebugStringOptions::kEnableDebugInfo);
  EXPECT_THAT(mlir_text,
              testing::HasSubstr("loc(\"layers.0[Block]/empty/empty\""));
}

absl::StatusOr<DynamicMlirOpResults> AddBuilder(
    mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp> inputs) {
  return DynamicMlirOpResults{builder.create<mlir::stablehlo::AddOp>(
      inputs[0].getValue(), inputs[1].getValue())};
}

absl::StatusOr<DynamicMlirOpResults> TwoOutputBuilder(
    mlir::MlirBuilder& /*builder*/, absl::Span<mlir::MlirOp> inputs) {
  return DynamicMlirOpResults{inputs[0], inputs[0]};
}

class TraversalUnboundedDynamicTest : public TraversalTest {
 protected:
  struct LookupRecorder {
    int call_count = 0;
    std::optional<OpName> op_name;
    const OpParamCacheKeys* op_param_cache_keys = nullptr;
  };

  void SetUp() override {
    TraversalTest::SetUp();
    CompilationCacheTestHelper::RestartWithRegistry(&registry_);
    CompilationCache::GetInstance().SetAllowCacheMode(true);
  }

  void TearDown() override {
    CompilationCache::Restart();
    TraversalTest::TearDown();
  }

  CompilationSpec MakeCompileSpec() const {
    CompilationSpec spec(std::make_unique<xla::CompileOptions>(),
                         compile_options_key_);
    spec.xla_compile_options->executable_build_options.mutable_debug_options();
    return spec;
  }

  static absl::StatusOr<OpParamCacheKeys> MakeUniqueParams(
      const std::string_view test_name) {
    OpParamCacheKeys params = OpParamCacheKeys::Empty();
    TT_RETURN_IF_ERROR(params.SetParam("test_case", test_name));
    return params;
  }

  absl::Status RegisterKernelForOp(const OpName op_name,
                                   const std::string_view test_name) {
    const CompilationCacheKey storage_key = MakeUnboundedDynamicKernelCacheKey(
        ExtentlessKey(FingerprintCat(op_name, Fingerprint(test_name))),
        /*id_key=*/0);
    return registry_.RegisterKernel(KernelBuilderRegistration{
        .op_name = op_name,
        .is_compatible = [recorder = &recorder_](
                             const UnboundedDynamicKernelRequest& request) {
          ++recorder->call_count;
          recorder->op_name = request.op_name;
          recorder->op_param_cache_keys = request.op_param_cache_keys;
          return true;
        },
        .builder = [storage_key](const UnboundedDynamicKernelRequest&)
            -> std::optional<UnboundedDynamicKernel> {
          return UnboundedDynamicKernel{
              .key = storage_key,
              .build = CreateFailingExecutable,
              .make_metadata = MakeDummyDynamicMetadata,
              .enabled_by_default = true,
          };
        },
    });
  }

  // Declared before `registry_` so recorded state outlives registered lambdas.
  LookupRecorder recorder_;
  UnboundedDynamicKernelRegistry registry_;
};

TEST_F(TraversalUnboundedDynamicTest,
       EligibleSingleOpHitsUnboundedDynamicKernel) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("eligible"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {input},
                                       std::move(params), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  ASSERT_THAT(RegisterKernelForOp(OpName::kNeg, "eligible"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_TRUE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 1);
  EXPECT_EQ(recorder_.op_name, OpName::kNeg);
  EXPECT_EQ(recorder_.op_param_cache_keys,
            &refs[0].deferred_op()->op_param_cache_keys());
}

TEST_F(TraversalUnboundedDynamicTest, DisallowedPolicyFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("disallowed"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {input},
                                       std::move(params), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  ASSERT_THAT(RegisterKernelForOp(OpName::kNeg, "disallowed"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kDisallow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

TEST_F(TraversalUnboundedDynamicTest, DonatedIndicesFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  input.device_buffer_list()->IncrementLiveDataPtrs(input.index());
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("donated_indices"));
  TT_ASSERT_OK_AND_ASSIGN(const std::vector<DeviceBufferRef> refs,
                          DeviceBufferList::CreateDeferred(
                              OpName::kNeg, NegBuilder, {input},
                              std::move(params), {shape_}, OpSplitMode::kNone,
                              /*donated_indices=*/{0}));
  ASSERT_FALSE(refs[0].deferred_op()->donated_indices().empty());
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  ASSERT_THAT(RegisterKernelForOp(OpName::kNeg, "donated_indices"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

TEST_F(TraversalUnboundedDynamicTest, DonatedInputsFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("donated_inputs"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {input},
                                       std::move(params), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  const Indices donated_inputs = {0};
  ASSERT_THAT(RegisterKernelForOp(OpName::kNeg, "donated_inputs"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow,
                  /*out_mlir_text=*/nullptr, /*use_stablehlo_bounds=*/false,
                  /*argument_layouts=*/{}, donated_inputs));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

TEST_F(TraversalUnboundedDynamicTest, DuplicatedInputsFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("duplicated_inputs"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, AddBuilder, {input, input},
                                       std::move(params), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  ASSERT_THAT(RegisterKernelForOp(OpName::kAdd, "duplicated_inputs"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

TEST_F(TraversalUnboundedDynamicTest, ReorderedInputsFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input_a,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input_b,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("reordered_inputs"));
  TT_ASSERT_OK_AND_ASSIGN(const std::vector<DeviceBufferRef> refs,
                          DeviceBufferList::CreateDeferred(
                              OpName::kAdd, AddBuilder, {input_b, input_a},
                              std::move(params), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  ASSERT_THAT(tr->ValidateAndReorderArguments({input_a, input_b}), IsOk());
  ASSERT_THAT(RegisterKernelForOp(OpName::kAdd, "reordered_inputs"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

TEST_F(TraversalUnboundedDynamicTest, MultiOpTraversalFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params_1,
                          MakeUniqueParams("multi_op_1"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> mid,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {input},
                                       std::move(params_1), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params_2,
                          MakeUniqueParams("multi_op_2"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> out,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {mid[0]},
                                       std::move(params_2), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({out[0]}));
  ASSERT_THAT(RegisterKernelForOp(OpName::kNeg, "multi_op"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

TEST_F(TraversalUnboundedDynamicTest, NonSimpleTraversalFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("non_simple"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(OpName::kNeg, TwoOutputBuilder, {input},
                                       std::move(params), {shape_, shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  ASSERT_THAT(RegisterKernelForOp(OpName::kNeg, "non_simple"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

TEST_F(TraversalUnboundedDynamicTest, PinnedCoreModeFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("pinned_core"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {input},
                                       std::move(params), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  tr->SetCorePinningMode(CorePinningMode::kTensorCore);
  ASSERT_THAT(RegisterKernelForOp(OpName::kNeg, "pinned_core"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

TEST_F(TraversalUnboundedDynamicTest, DeviceAssignmentFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype()));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("device_assignment"));
  TT_ASSERT_OK_AND_ASSIGN(const std::vector<DeviceBufferRef> refs,
                          DeviceBufferList::CreateDeferred(
                              OpName::kNeg, NegBuilder, {input},
                              std::move(params), {shape_}, OpSplitMode::kNone,
                              /*donated_indices=*/{},
                              /*device_assignment=*/{0, 1}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  ASSERT_THAT(RegisterKernelForOp(OpName::kNeg, "device_assignment"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

TEST_F(TraversalUnboundedDynamicTest, PinnedHostInputFallsBackToTracing) {
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef input,
      DeviceBufferList::CreatePlaceholder(shape_.dimensions(), shape_.dtype(),
                                          /*is_pinned_host=*/true));
  TT_ASSERT_OK_AND_ASSIGN(OpParamCacheKeys params,
                          MakeUniqueParams("pinned_host"));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(OpName::kNeg, NegBuilder, {input},
                                       std::move(params), {shape_}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> tr,
                          Traversal::Create({refs[0]}));
  ASSERT_THAT(RegisterKernelForOp(OpName::kNeg, "pinned_host"), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const CompiledKernel kernel,
      tr->Compile(MakeCompileSpec(), UnboundedKernelPolicy::kAllow));
  kernel.fixed_shape_kernel.wait();
  EXPECT_FALSE(kernel.is_unbounded_dynamic);
  EXPECT_EQ(recorder_.call_count, 0);
}

}  // namespace
}  // namespace torch_tpu
