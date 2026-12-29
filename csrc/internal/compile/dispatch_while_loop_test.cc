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

#include "csrc/internal/compile/dispatch_while_loop.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "ATen/ops/zeros.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/DispatchKey.h"
#include "c10/core/DispatchKeySet.h"
#include "c10/core/Storage.h"
#include "c10/core/TensorImpl.h"
#include "c10/util/ArrayRef.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "c10/util/typeid.h"
#include "csrc/common/api_error_utils.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/device_type.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_assignment.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/traversal.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::ElementsAreArray;
using ::testing::HasSubstr;
using ::testing::IsEmpty;
using ::testing::Not;
using ::testing::ThrowsMessage;

constexpr std::string_view kBasicCondMlir = R"mlir(
  module {
    func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
      %limit = stablehlo.constant dense<3> : tensor<i32>
      %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
      return %pred : tensor<i1>
    }
  }
)mlir";

constexpr std::string_view kBasicBodyMlir = R"mlir(
  module {
    func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
      %one_i = stablehlo.constant dense<1> : tensor<i32>
      %one_f = stablehlo.constant dense<1.0> : tensor<2x3xf32>
      %next_i = stablehlo.add %i, %one_i : tensor<i32>
      %next_x = stablehlo.add %x, %one_f : tensor<2x3xf32>
      return %next_i, %next_x : tensor<i32>, tensor<2x3xf32>
    }
  }
)mlir";

class DispatchWhileLoopTest : public testing::Test {
 protected:
  struct LoweringResults {
    absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> results;
    std::unique_ptr<mlir::MLIRContext> context;
    mlir::OwningOpRef<mlir::ModuleOp> module;
  };

  DispatchWhileLoopTest() {
    prev_mode_ = GetEagerMode();
    SetEagerMode(EagerMode::kInternalCompileFxGraph);
  }

  ~DispatchWhileLoopTest() override { SetEagerMode(prev_mode_); }

  std::shared_ptr<ContextedModule> CreateModule(const std::string_view src) {
    std::unique_ptr<mlir::MLIRContext> context = MakeMlirContext();
    mlir::OwningOpRef<mlir::ModuleOp> module_op =
        mlir::parseSourceString<mlir::ModuleOp>(src, context.get());
    ABSL_CHECK(module_op);
    return std::make_shared<ContextedModule>(std::move(context),
                                             std::move(module_op));
  }

  at::Tensor MakePlaceholder(Dimensions dimensions,
                             const mlir::ElementType dtype) {
    absl::StatusOr<DeviceBufferRef> placeholder =
        DeviceBufferList::CreatePlaceholder(std::move(dimensions), dtype);
    ABSL_CHECK_OK(placeholder);
    return MakeTensor(std::move(*placeholder));
  }

  // Wraps `PyCreateWhileLoopOp` through `RunWithApiErrorHandling` so
  // `ErrorFormatChecker::Check` verifies every thrown message on the same
  // path exposed to Python.
  static void CallWhileLoopWithErrorHandling(
      const std::vector<at::Tensor>& carries,
      const std::vector<at::Tensor>& additional,
      const std::shared_ptr<ContextedModule>& cond,
      const std::shared_ptr<ContextedModule>& body) {
    RunWithApiErrorHandling("create_while_loop_op", &PyCreateWhileLoopOp,
                            carries, additional, cond, body);
  }

  LoweringResults LowerToModule(
      const absl::Span<const at::Tensor> inputs, DeferredOp* const op,
      const std::string_view pre_existing_helper_src = "",
      const std::string_view op_loc_filename = "") {
    std::unique_ptr<mlir::MLIRContext> context = MakeMlirContext();
    mlir::ModuleBuilder builder(*context);

    if (!pre_existing_helper_src.empty()) {
      mlir::OwningOpRef<mlir::ModuleOp> helper_mod =
          mlir::parseSourceString<mlir::ModuleOp>(pre_existing_helper_src,
                                                  &builder.getContext());
      ABSL_CHECK(helper_mod);
      mlir::ModuleOp dst_module = GetModuleOp(builder);
      for (mlir::SymbolOpInterface sym :
           helper_mod->getOps<mlir::SymbolOpInterface>()) {
        dst_module.push_back(sym->clone());
      }
    }

    llvm::SmallVector<mlir::MlirOp> mlir_inputs;
    mlir_inputs.reserve(inputs.size());
    for (const at::Tensor& t : inputs) {
      absl::StatusOr<DeviceBufferRef> buf = GetBuffer(t);
      ABSL_CHECK_OK(buf);
      mlir_inputs.push_back(MakeConstant(
          builder, 0,
          mlir::getElementType(builder.getContext(), buf->shape().dtype()),
          buf->shape().dimensions()));
    }

    if (!op_loc_filename.empty()) {
      builder.setLoc(
          mlir::FileLineColLoc::get(context.get(), op_loc_filename, 1, 1));
    }

    absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> results =
        op->op_builder()(builder, absl::MakeSpan(mlir_inputs));
    return LoweringResults{
        .results = std::move(results),
        .context = std::move(context),
        .module = builder.build(),
    };
  }

  OpParamCacheKeys GetCacheKeys(const at::Tensor& t) {
    absl::StatusOr<DeviceBufferRef> buf = GetBuffer(t);
    ABSL_CHECK_OK(buf);
    ABSL_CHECK(buf->deferred_op() != nullptr);
    return buf->deferred_op()->op_param_cache_keys().Clone();
  }

  // Materializes `ElementsAttrRange` into a `std::vector<int64_t>` so older
  // OSS gmock `ElementsAre` matchers (which require `Container::value_type`)
  // compile cleanly. Replica groups hold device IDs, not tensor dimensions.
  [[nodiscard]] static std::vector<int64_t>  // INT_VEC_OK
  ReplicaGroupValues(mlir::DenseIntElementsAttr rg) {
    const auto vals = rg.getValues<int64_t>();
    return std::vector<int64_t>(vals.begin(), vals.end());  // INT_VEC_OK
  }

 private:
  EagerMode prev_mode_;
};

TEST_F(DispatchWhileLoopTest, BasicScalarAndTensorCarry) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);

  const std::vector<at::Tensor> results =
      PyCreateWhileLoopOp({i, x}, /*additional_inputs=*/{}, cond, body);
  ASSERT_EQ(results.size(), 2);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(results[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b1, GetBuffer(results[1]));
  EXPECT_THAT(b0.shape().dimensions(), IsEmpty());
  EXPECT_EQ(b0.shape().dtype(), mlir::ElementType::I32);
  EXPECT_THAT(b1.shape().dimensions(), ElementsAre(2, 3));
  EXPECT_EQ(b1.shape().dtype(), mlir::ElementType::F32);

  const LoweringResults lowered = LowerToModule({i, x}, b0.deferred_op().get());
  ASSERT_THAT(lowered.results, IsOk());
  ASSERT_EQ(lowered.results->size(), 2);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));
  EXPECT_THAT(DebugString(*lowered.module), HasSubstr("stablehlo.while"));
}

TEST_F(DispatchWhileLoopTest, AdditionalInputsCapturedDirectly) {
  constexpr std::string_view kCondWithAdditional = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>,
                      %limit: tensor<i32>, %w: tensor<3x3xf32>) -> tensor<i1> {
        %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kBodyWithAdditional = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>,
                      %limit: tensor<i32>, %w: tensor<3x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %next_i = stablehlo.add %i, %one : tensor<i32>
        %next_x = stablehlo.dot %x, %w : (tensor<2x3xf32>, tensor<3x3xf32>) -> tensor<2x3xf32>
        return %next_i, %next_x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";

  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor limit = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor w = MakePlaceholder({3, 3}, mlir::ElementType::F32);

  const std::vector<at::Tensor> results =
      PyCreateWhileLoopOp({i, x}, {limit, w}, CreateModule(kCondWithAdditional),
                          CreateModule(kBodyWithAdditional));
  ASSERT_EQ(results.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(results[0]));

  const LoweringResults lowered =
      LowerToModule({i, x, limit, w}, b0.deferred_op().get());
  ASSERT_THAT(lowered.results, IsOk());
  ASSERT_EQ(lowered.results->size(), 2);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));

  int while_count = 0;
  mlir::ModuleOp mod = *lowered.module;
  mod.walk([&while_count](mlir::stablehlo::WhileOp op) {
    ++while_count;
    // Loop carries only (i, x); additional inputs (limit, w) are captured from
    // enclosing scope rather than carried through the loop tuple.
    EXPECT_EQ(op.getNumOperands(), 2);
    EXPECT_EQ(op.getNumResults(), 2);
  });
  EXPECT_EQ(while_count, 1);
}

TEST_F(DispatchWhileLoopTest, ImportsPrivateHelperCalleesAndNestedChains) {
  // Distinct signature from body's `@helper` so a stale pre-rename `call`
  // would fail MLIR verification rather than silently binding to this helper.
  constexpr std::string_view kPreExistingHelper = R"mlir(
    module {
      func.func private @helper(%a: tensor<4xf32>) -> tensor<4xf32> {
        return %a : tensor<4xf32>
      }
    }
  )mlir";
  constexpr std::string_view kCondWithHelper = R"mlir(
    module {
      func.func private @helper(%a: tensor<i32>) -> tensor<i1> {
        %limit = stablehlo.constant dense<3> : tensor<i32>
        %pred = stablehlo.compare LT, %a, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %pred = func.call @helper(%i) : (tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";
  // Declare `@outer` without `private` so we verify `PopulateWhileRegion`
  // demotes cloned helpers to private visibility.
  constexpr std::string_view kBodyWithNestedHelpers = R"mlir(
    module {
      func.func @outer(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %r = func.call @helper(%a) : (tensor<2x3xf32>) -> tensor<2x3xf32>
        return %r : tensor<2x3xf32>
      }
      func.func private @helper(%a: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %two = stablehlo.constant dense<2.0> : tensor<2x3xf32>
        %r = stablehlo.multiply %a, %two : tensor<2x3xf32>
        return %r : tensor<2x3xf32>
      }
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %next_i = stablehlo.add %i, %one : tensor<i32>
        %next_x = func.call @outer(%x) : (tensor<2x3xf32>) -> tensor<2x3xf32>
        return %next_i, %next_x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";

  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::vector<at::Tensor> results = PyCreateWhileLoopOp(
      {i, x}, /*additional_inputs=*/{}, CreateModule(kCondWithHelper),
      CreateModule(kBodyWithNestedHelpers));
  ASSERT_EQ(results.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(results[0]));

  const LoweringResults lowered =
      LowerToModule({i, x}, b0.deferred_op().get(), kPreExistingHelper);
  ASSERT_THAT(lowered.results, IsOk());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));

  int private_helper_count = 0;
  mlir::ModuleOp mod = *lowered.module;
  mlir::func::FuncOp cloned_outer =
      mod.lookupSymbol<mlir::func::FuncOp>("outer");
  ASSERT_NE(cloned_outer, nullptr);
  mlir::func::CallOp outer_call = nullptr;
  cloned_outer.walk(
      [&outer_call](mlir::func::CallOp call_op) { outer_call = call_op; });
  ASSERT_NE(outer_call, nullptr);
  mlir::func::FuncOp resolved_inner =
      mod.lookupSymbol<mlir::func::FuncOp>(outer_call.getCallee());
  ASSERT_NE(resolved_inner, nullptr);
  bool has_multiply = false;
  resolved_inner.walk(
      [&has_multiply](mlir::stablehlo::MulOp) { has_multiply = true; });
  EXPECT_TRUE(has_multiply);

  for (mlir::func::FuncOp func : mod.getOps<mlir::func::FuncOp>()) {
    if (func.isPrivate()) {
      ++private_helper_count;
    }
  }
  // Pre-existing @helper + renamed cond @helper + body @helper + body @outer.
  EXPECT_TRUE(cloned_outer.isPrivate());
  EXPECT_EQ(private_helper_count, 4);
}

TEST_F(DispatchWhileLoopTest, PreservesLocationsAndIgnoresLocationsInCacheKey) {
  constexpr std::string_view kCondLocA = R"mlir(
    module @tt_jit_cond_a_L10C1 {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %limit = stablehlo.constant dense<3> : tensor<i32>
        %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1> loc("cond_a.py":10:1)
        return %pred : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kBodyLocA = R"mlir(
    module @tt_jit_body_a_L20C2 {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %next_i = stablehlo.add %i, %one : tensor<i32>
        %next_x = stablehlo.add %x, %x : tensor<2x3xf32> loc("body_a.py":20:2)
        return %next_i, %next_x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";
  constexpr std::string_view kBodyLocB = R"mlir(
    module @tt_jit_body_b_L99C7 {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %next_i = stablehlo.add %i, %one : tensor<i32>
        %next_x = stablehlo.add %x, %x : tensor<2x3xf32> loc("body_b.py":99:7)
        return %next_i, %next_x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";

  constexpr std::string_view kCondDiff = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %limit = stablehlo.constant dense<5> : tensor<i32>
        %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";

  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);

  const std::vector<at::Tensor> r_a = PyCreateWhileLoopOp(
      {i, x}, {}, CreateModule(kCondLocA), CreateModule(kBodyLocA));
  const std::vector<at::Tensor> r_b = PyCreateWhileLoopOp(
      {i, x}, {}, CreateModule(kBasicCondMlir), CreateModule(kBodyLocB));
  const std::vector<at::Tensor> r_diff_body = PyCreateWhileLoopOp(
      {i, x}, {}, CreateModule(kBasicCondMlir), CreateModule(kBasicBodyMlir));
  const std::vector<at::Tensor> r_diff_cond = PyCreateWhileLoopOp(
      {i, x}, {}, CreateModule(kCondDiff), CreateModule(kBodyLocA));

  const OpParamCacheKeys key_a = GetCacheKeys(r_a[0]);
  const OpParamCacheKeys key_b = GetCacheKeys(r_b[0]);
  const OpParamCacheKeys key_diff_body = GetCacheKeys(r_diff_body[0]);
  const OpParamCacheKeys key_diff_cond = GetCacheKeys(r_diff_cond[0]);
  EXPECT_THAT(key_b, ElementsAreArray(key_a.begin(), key_a.end()));
  EXPECT_THAT(key_diff_body, Not(ElementsAreArray(key_a.begin(), key_a.end())));
  EXPECT_THAT(key_diff_cond, Not(ElementsAreArray(key_a.begin(), key_a.end())));

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(r_a[0]));
  const LoweringResults lowered = LowerToModule(
      {i, x}, b0.deferred_op().get(), /*pre_existing_helper_src=*/"",
      /*op_loc_filename=*/"while_call_site.py");
  ASSERT_THAT(lowered.results, IsOk());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));
  const std::string mlir_with_locs =
      DebugString(*lowered.module, DebugStringOptions::kEnableDebugInfo);
  EXPECT_THAT(mlir_with_locs, HasSubstr("cond_a.py"));
  EXPECT_THAT(mlir_with_locs, HasSubstr("body_a.py"));

  // WhileOp itself must inherit builder.getLoc(), not carry_operands[0].
  llvm::SmallVector<mlir::stablehlo::WhileOp> while_ops;
  mlir::ModuleOp mod = *lowered.module;
  mod.walk([&while_ops](mlir::stablehlo::WhileOp while_op) {
    while_ops.push_back(while_op);
  });
  ASSERT_EQ(while_ops.size(), 1);
  const auto file_loc =
      mlir::dyn_cast<mlir::FileLineColLoc>(while_ops[0].getLoc());
  ASSERT_NE(file_loc, nullptr);
  EXPECT_EQ(file_loc.getFilename().str(), "while_call_site.py");
}

TEST_F(DispatchWhileLoopTest, TraversalBuildMlirModuleAndGraphKey) {
  constexpr std::string_view kCondNamedA = R"mlir(
    module @tt_jit_site_a_L10C1 {
      func.func private @helper(%a: tensor<i32>) -> tensor<i1> {
        %limit = stablehlo.constant dense<3> : tensor<i32>
        %pred = stablehlo.compare LT, %a, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1> loc("a.py":10:1)
        return %pred : tensor<i1>
      }
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, %scale: tensor<2x3xf32>) -> tensor<i1> {
        %pred = func.call @helper(%i) : (tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kCondNamedB = R"mlir(
    module @tt_jit_site_b_L99C5 {
      func.func private @helper(%a: tensor<i32>) -> tensor<i1> {
        %limit = stablehlo.constant dense<3> : tensor<i32>
        %pred = stablehlo.compare LT, %a, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1> loc("b.py":99:5)
        return %pred : tensor<i1>
      }
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, %scale: tensor<2x3xf32>) -> tensor<i1> {
        %pred = func.call @helper(%i) : (tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kBodyNamedA = R"mlir(
    module @tt_jit_body_a_L20C1 {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, %scale: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %next_i = stablehlo.add %i, %one : tensor<i32>
        %next_x = stablehlo.multiply %x, %scale : tensor<2x3xf32> loc("a.py":20:1)
        return %next_i, %next_x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";
  constexpr std::string_view kBodyNamedB = R"mlir(
    module @tt_jit_body_b_L88C3 {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, %scale: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %next_i = stablehlo.add %i, %one : tensor<i32>
        %next_x = stablehlo.multiply %x, %scale : tensor<2x3xf32> loc("b.py":88:3)
        return %next_i, %next_x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";
  constexpr std::string_view kBodyDiff = R"mlir(
    module @tt_jit_body_c_L30C1 {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, %scale: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %next_i = stablehlo.add %i, %one : tensor<i32>
        %next_x = stablehlo.add %x, %scale : tensor<2x3xf32>
        return %next_i, %next_x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";

  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor scale = MakePlaceholder({2, 3}, mlir::ElementType::F32);

  const std::vector<at::Tensor> out_a = PyCreateWhileLoopOp(
      {i, x}, {scale}, CreateModule(kCondNamedA), CreateModule(kBodyNamedA));
  const std::vector<at::Tensor> out_b = PyCreateWhileLoopOp(
      {i, x}, {scale}, CreateModule(kCondNamedB), CreateModule(kBodyNamedB));
  const std::vector<at::Tensor> out_diff = PyCreateWhileLoopOp(
      {i, x}, {scale}, CreateModule(kCondNamedA), CreateModule(kBodyDiff));

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef a0, GetBuffer(out_a[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef a1, GetBuffer(out_a[1]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(out_b[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b1, GetBuffer(out_b[1]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef d0, GetBuffer(out_diff[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef d1, GetBuffer(out_diff[1]));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> t_a,
      Traversal::Create(std::vector<DeviceBufferRef>{a0, a1}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> t_b,
      Traversal::Create(std::vector<DeviceBufferRef>{b0, b1}));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> t_diff,
      Traversal::Create(std::vector<DeviceBufferRef>{d0, d1}));

  // Same semantics across different ModuleOp sym_names and locations must
  // share a GraphKey; different body IR must miss.
  EXPECT_EQ(t_a->GetCacheKey(CompileOptionsKey(0), {}, {}).graph_key(),
            t_b->GetCacheKey(CompileOptionsKey(0), {}, {}).graph_key());
  EXPECT_NE(t_a->GetCacheKey(CompileOptionsKey(0), {}, {}).graph_key(),
            t_diff->GetCacheKey(CompileOptionsKey(0), {}, {}).graph_key());

  // Full Traversal::BuildMlirModule exercises ScopedPythonContextProvider and
  // mlir::createInlinerPass() on the lowered while_loop with helpers.
  std::unique_ptr<mlir::MLIRContext> context = MakeMlirContext();
  TT_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> built_mod,
                          t_a->BuildMlirModule(*context));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*built_mod)));
  const std::string mlir_text =
      DebugString(*built_mod, DebugStringOptions::kEnableDebugInfo);
  EXPECT_THAT(mlir_text, HasSubstr("stablehlo.while"));
  EXPECT_THAT(mlir_text, HasSubstr("a.py"));

  // Exercise streaming multi-block (>8192 bytes without locations)
  // fingerprinting in FingerprintOstream with an edit past two 4KB chunks.
  auto make_large_body = [&](const std::string_view sym_name,
                             const std::string_view loc_file,
                             const bool flip_tail_op) {
    std::string body = absl::StrCat(
        "module @", sym_name,
        " {\n  func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, "
        "%scale: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {\n"
        "    %one = stablehlo.constant dense<1> : tensor<i32>\n"
        "    %next_i = stablehlo.add %i, %one : tensor<i32>\n"
        "    %v0 = stablehlo.multiply %x, %scale : tensor<2x3xf32> loc(\"",
        loc_file, "\":1:1)\n");
    constexpr int kSteps = 160;
    for (int step = 1; step <= kSteps; ++step) {
      const char* op_name = (flip_tail_op && step == kSteps)
                                ? "stablehlo.add"
                                : "stablehlo.multiply";
      absl::StrAppend(&body, "    %v", step, " = ", op_name, " %v", step - 1,
                      ", %scale : tensor<2x3xf32> loc(\"", loc_file,
                      "\":", step + 1, ":1)\n");
    }
    absl::StrAppend(&body, "    return %next_i, %v", kSteps,
                    " : tensor<i32>, tensor<2x3xf32>\n  }\n}\n");
    return body;
  };

  const std::shared_ptr<ContextedModule> large_mod_a =
      CreateModule(make_large_body("tt_jit_large_a", "la.py", false));
  EXPECT_GT(
      DebugString(large_mod_a->get(), DebugStringOptions::kDisableDebugInfo)
          .size(),
      8192U);
  const std::vector<at::Tensor> large_a = PyCreateWhileLoopOp(
      {i, x}, {scale}, CreateModule(kCondNamedA), large_mod_a);
  const std::vector<at::Tensor> large_b = PyCreateWhileLoopOp(
      {i, x}, {scale}, CreateModule(kCondNamedB),
      CreateModule(make_large_body("tt_jit_large_b", "lb.py", false)));
  const std::vector<at::Tensor> large_diff = PyCreateWhileLoopOp(
      {i, x}, {scale}, CreateModule(kCondNamedA),
      CreateModule(make_large_body("tt_jit_large_a", "la.py", true)));

  const OpParamCacheKeys large_key_a = GetCacheKeys(large_a[0]);
  const OpParamCacheKeys large_key_b = GetCacheKeys(large_b[0]);
  const OpParamCacheKeys large_key_diff = GetCacheKeys(large_diff[0]);
  EXPECT_THAT(large_key_b,
              ElementsAreArray(large_key_a.begin(), large_key_a.end()));
  EXPECT_THAT(large_key_diff,
              Not(ElementsAreArray(large_key_a.begin(), large_key_a.end())));

  // Large dense constants must not be elided when fingerprinting.
  auto make_dense_body = [](const float last_value) {
    std::string vals;
    vals.reserve(1024 * 6);
    for (int k = 0; k < 1023; ++k) {
      absl::StrAppend(&vals, k, ".0, ");
    }
    absl::StrAppend(&vals, last_value, ".0");
    return absl::StrCat(
        "module {\n  func.func @main(%i: tensor<i32>, %x: tensor<1024xf32>) -> "
        "(tensor<i32>, tensor<1024xf32>) {\n"
        "    %c = stablehlo.constant dense<[",
        vals,
        "]> : tensor<1024xf32>\n"
        "    %nx = stablehlo.add %x, %c : tensor<1024xf32>\n"
        "    return %i, %nx : tensor<i32>, tensor<1024xf32>\n  }\n}\n");
  };
  const at::Tensor big_x = MakePlaceholder({1024}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> big_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<1024xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::vector<at::Tensor> dense_a = PyCreateWhileLoopOp(
      {i, big_x}, {}, big_cond, CreateModule(make_dense_body(1023.0f)));
  const std::vector<at::Tensor> dense_b = PyCreateWhileLoopOp(
      {i, big_x}, {}, big_cond, CreateModule(make_dense_body(2048.0f)));
  const OpParamCacheKeys dense_key_a = GetCacheKeys(dense_a[0]);
  const OpParamCacheKeys dense_key_b = GetCacheKeys(dense_b[0]);
  EXPECT_THAT(dense_key_b,
              Not(ElementsAreArray(dense_key_a.begin(), dense_key_a.end())));
}

TEST_F(DispatchWhileLoopTest, RestoresInsertionPointAfterWhileOp) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  for (const bool stack_chunk : {false, true}) {
    SCOPED_TRACE(stack_chunk ? "stack_chunk" : "plain");
    const std::vector<at::Tensor> results =
        stack_chunk
            ? PyCreateWhileLoopStackChunkOp({i, x}, {},
                                            CreateModule(kBasicCondMlir),
                                            CreateModule(kBasicBodyMlir),
                                            /*max_steps=*/4,
                                            /*num_stacked_carries=*/2)
            : PyCreateWhileLoopOp({i, x}, {}, CreateModule(kBasicCondMlir),
                                  CreateModule(kBasicBodyMlir));
    const size_t expected_size = stack_chunk ? 6 : 2;
    ASSERT_EQ(results.size(), expected_size);
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(results[0]));

    std::unique_ptr<mlir::MLIRContext> context = MakeMlirContext();
    mlir::ModuleBuilder builder(*context);
    mlir::MlirOp i_op = MakeConstant(
        builder, 0, mlir::getElementType(*context, mlir::ElementType::I32), {});
    mlir::MlirOp x_op = MakeConstant(
        builder, 0, mlir::getElementType(*context, mlir::ElementType::F32),
        {2, 3});
    llvm::SmallVector<mlir::MlirOp> mlir_inputs{i_op, x_op};
    TT_ASSERT_OK_AND_ASSIGN(
        mlir::SmallVector<mlir::MlirOp> op_results,
        b0.deferred_op()->op_builder()(builder, absl::MakeSpan(mlir_inputs)));
    ASSERT_EQ(op_results.size(), expected_size);

    // Emitting a trailing op must place it in the enclosing block after the
    // emitted while/if op, not inside a nested region.
    const size_t carry_idx = stack_chunk ? 3 : 1;
    mlir::MlirOp trailing =
        mlir::stablehlo::Add(op_results[carry_idx], op_results[carry_idx]);
    mlir::Operation* const anchor_op = op_results[1].getValue().getDefiningOp();
    ASSERT_NE(anchor_op, nullptr);
    EXPECT_EQ(trailing.getValue().getDefiningOp()->getBlock(),
              anchor_op->getBlock());
    EXPECT_EQ(builder.getOpBuilder().getInsertionBlock(),
              anchor_op->getBlock());

    mlir::OwningOpRef<mlir::ModuleOp> built = builder.build();
    EXPECT_TRUE(mlir::succeeded(mlir::verify(*built)));
  }
}

TEST_F(DispatchWhileLoopTest, EdgeCaseCarriesPassthroughDuplicateAliasedZero) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor empty = MakePlaceholder({0, 3}, mlir::ElementType::F32);

  // Passthrough carry (body returns block args directly without new ops).
  constexpr std::string_view kPassthroughBody = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";
  {
    const std::vector<at::Tensor> res =
        PyCreateWhileLoopOp({i, x}, {}, CreateModule(kBasicCondMlir),
                            CreateModule(kPassthroughBody));
    ASSERT_EQ(res.size(), 2);
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(res[0]));
    const LoweringResults lowered =
        LowerToModule({i, x}, b0.deferred_op().get());
    ASSERT_THAT(lowered.results, IsOk());
    EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));
  }

  // Duplicate carries ({x, x}) and carry aliased with additional_input ({x}).
  constexpr std::string_view kThreeF32Cond = R"mlir(
    module {
      func.func @main(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>, %c: tensor<2x3xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kThreeF32Body = R"mlir(
    module {
      func.func @main(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>, %c: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
        %na = stablehlo.add %a, %c : tensor<2x3xf32>
        %nb = stablehlo.add %b, %c : tensor<2x3xf32>
        return %na, %nb : tensor<2x3xf32>, tensor<2x3xf32>
      }
    }
  )mlir";
  {
    const std::vector<at::Tensor> res = PyCreateWhileLoopOp(
        {x, x}, {x}, CreateModule(kThreeF32Cond), CreateModule(kThreeF32Body));
    ASSERT_EQ(res.size(), 2);
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(res[0]));
    const LoweringResults lowered =
        LowerToModule({x, x, x}, b0.deferred_op().get());
    ASSERT_THAT(lowered.results, IsOk());
    EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));
  }

  // Zero-size carry tensor (shape [0, 3]).
  constexpr std::string_view kZeroSizeCond = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %z: tensor<0x3xf32>) -> tensor<i1> {
        %limit = stablehlo.constant dense<2> : tensor<i32>
        %p = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kZeroSizeBody = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %z: tensor<0x3xf32>) -> (tensor<i32>, tensor<0x3xf32>) {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %ni = stablehlo.add %i, %one : tensor<i32>
        %nz = stablehlo.add %z, %z : tensor<0x3xf32>
        return %ni, %nz : tensor<i32>, tensor<0x3xf32>
      }
    }
  )mlir";
  {
    const std::vector<at::Tensor> res =
        PyCreateWhileLoopOp({i, empty}, {}, CreateModule(kZeroSizeCond),
                            CreateModule(kZeroSizeBody));
    ASSERT_EQ(res.size(), 2);
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b1, GetBuffer(res[1]));
    EXPECT_THAT(b1.shape().dimensions(), ElementsAre(0, 3));
    const LoweringResults lowered =
        LowerToModule({i, empty}, b1.deferred_op().get());
    ASSERT_THAT(lowered.results, IsOk());
    EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));
  }
}

TEST_F(DispatchWhileLoopTest, StripsPhysicalLayoutFromOutputShapes) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  Shape x_shape({2, 3}, mlir::ElementType::F32);
  x_shape.set_layout(CustomLayout{.minor_to_major = {0, 1}});
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef x_buf,
      DeviceBufferList::CreatePendingExecution(std::move(x_shape),
                                               /*device_index=*/0,
                                               /*stream_id=*/0));
  const at::Tensor x = MakeTensor(std::move(x_buf));

  const std::vector<at::Tensor> results = PyCreateWhileLoopOp(
      {i, x}, {}, CreateModule(kBasicCondMlir), CreateModule(kBasicBodyMlir));
  ASSERT_EQ(results.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_x, GetBuffer(results[1]));
  EXPECT_THAT(out_x.shape().dimensions(), ElementsAre(2, 3));
  EXPECT_EQ(out_x.shape().dtype(), mlir::ElementType::F32);
  EXPECT_FALSE(out_x.shape().layout().has_value());
}

TEST_F(DispatchWhileLoopTest, PropagatesNonZeroDeviceIndexAndRestoresCurrent) {
  ASSERT_EQ(GetCurrentDeviceIndex(), 0);
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef i_buf,
                          DeviceBufferList::CreatePendingExecution(
                              Shape({}, mlir::ElementType::I32),
                              /*device_index=*/1, /*stream_id=*/0));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef x_buf,
                          DeviceBufferList::CreatePendingExecution(
                              Shape({2, 3}, mlir::ElementType::F32),
                              /*device_index=*/1, /*stream_id=*/0));

  const at::Tensor dev1_i = MakeTensor(std::move(i_buf));
  const at::Tensor dev1_x = MakeTensor(std::move(x_buf));
  const std::vector<at::Tensor> results =
      PyCreateWhileLoopOp({dev1_i, dev1_x}, {}, CreateModule(kBasicCondMlir),
                          CreateModule(kBasicBodyMlir));
  ASSERT_EQ(results.size(), 2);
  EXPECT_EQ(GetCurrentDeviceIndex(), 0);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out0, GetBuffer(results[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out1, GetBuffer(results[1]));
  EXPECT_EQ(out0.device_index(), 1);
  EXPECT_EQ(out1.device_index(), 1);

  // Non-contiguous view inputs on tpu:1 while current device is tpu:0 must
  // materialize their view buffers on tpu:1 rather than tpu:0.
  const std::shared_ptr<ContextedModule> transposed_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<3x2xf32>) -> tensor<i1> {
        %limit = stablehlo.constant dense<3> : tensor<i32>
        %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> transposed_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<3x2xf32>) -> (tensor<i32>, tensor<3x2xf32>) {
        return %i, %x : tensor<i32>, tensor<3x2xf32>
      }
    }
  )mlir");
  at::Tensor dev1_x_view(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(dev1_x.storage()),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), dev1_x.dtype()));
  dev1_x_view.unsafeGetTensorImpl()->set_sizes_and_strides(
      c10::IntArrayRef{3, 2}, c10::IntArrayRef{1, 3});
  ASSERT_FALSE(dev1_x_view.is_contiguous());
  const std::vector<at::Tensor> view_results = PyCreateWhileLoopOp(
      {dev1_i, dev1_x_view}, {}, transposed_cond, transposed_body);
  ASSERT_EQ(view_results.size(), 2);
  EXPECT_EQ(GetCurrentDeviceIndex(), 0);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef v_out0,
                          GetBuffer(view_results[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef v_out1,
                          GetBuffer(view_results[1]));
  EXPECT_EQ(v_out0.device_index(), 1);
  EXPECT_EQ(v_out1.device_index(), 1);
  EXPECT_THAT(v_out1.shape().dimensions(), ElementsAre(3, 2));
}

TEST_F(DispatchWhileLoopTest, ForwardsCarryBufferDonationToOuterMainAndKey) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor add_in = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor pool = MakePlaceholder({4, 3}, mlir::ElementType::F32);
  at::Tensor partial_x(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(pool.storage()),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), pool.dtype()));
  partial_x.unsafeGetTensorImpl()->set_sizes_and_strides(
      c10::IntArrayRef{2, 3}, c10::IntArrayRef{3, 1}, /*storage_offset=*/0);

  const std::shared_ptr<ContextedModule> cond_2 = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> donor_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>,
                      %x: tensor<2x3xf32> {jax.buffer_donor = true})
          -> (tensor<i32>, tensor<2x3xf32>) {
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> false_donor_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>,
                      %x: tensor<2x3xf32> {jax.buffer_donor = false})
          -> (tensor<i32>, tensor<2x3xf32>) {
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");

  // Disjoint trivial carry with jax.buffer_donor = true donates index 1 and
  // propagates jax.buffer_donor = true to outer @main.
  const std::vector<at::Tensor> donated_out =
      PyCreateWhileLoopOp({i, x}, {}, cond_2, donor_body);
  ASSERT_EQ(donated_out.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef d0, GetBuffer(donated_out[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef d1, GetBuffer(donated_out[1]));
  EXPECT_THAT(d0.deferred_op()->donated_indices(), ElementsAre(1));

  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> t_donated,
                          Traversal::Create({d0, d1}));
  std::unique_ptr<mlir::MLIRContext> outer_ctx = MakeMlirContext();
  TT_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> outer_mod,
                          t_donated->BuildMlirModule(*outer_ctx));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*outer_mod)));
  mlir::func::FuncOp outer_main =
      outer_mod->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_NE(outer_main, nullptr);
  const mlir::BoolAttr outer_donor0 =
      outer_main.getArgAttrOfType<mlir::BoolAttr>(0, "jax.buffer_donor");
  const mlir::BoolAttr outer_donor1 =
      outer_main.getArgAttrOfType<mlir::BoolAttr>(1, "jax.buffer_donor");
  EXPECT_FALSE(outer_donor0 && outer_donor0.getValue());
  ASSERT_NE(outer_donor1, nullptr);
  EXPECT_TRUE(outer_donor1.getValue());

  // Compare traversals with identical arguments and module (`{i, x}`,
  // `donor_body`), toggling only donation via an extra live storage alias in
  // `kInternalDeferAll`, to prove donation itself distinguishes GraphKey.
  const EagerMode saved_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const std::vector<at::Tensor> eager_donated =
      PyCreateWhileLoopOp({i, x}, {}, cond_2, donor_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ed0,
                          GetBuffer(eager_donated[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ed1,
                          GetBuffer(eager_donated[1]));
  EXPECT_THAT(ed0.deferred_op()->donated_indices(), ElementsAre(1));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> t_eager_donated,
                          Traversal::Create({ed0, ed1}));

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef x_ref_hold, GetBuffer(x));
  const at::Tensor x_clone_holder = MakeTensor(x_ref_hold);
  const std::vector<at::Tensor> eager_elided =
      PyCreateWhileLoopOp({i, x}, {}, cond_2, donor_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ee0,
                          GetBuffer(eager_elided[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ee1,
                          GetBuffer(eager_elided[1]));
  EXPECT_TRUE(ee0.deferred_op()->donated_indices().empty());
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> t_eager_elided,
                          Traversal::Create({ee0, ee1}));
  SetEagerMode(saved_mode);
  (void)x_clone_holder;
  EXPECT_NE(
      t_eager_donated->GetCacheKey(CompileOptionsKey(0), {}, {}).graph_key(),
      t_eager_elided->GetCacheKey(CompileOptionsKey(0), {}, {}).graph_key());

  // Partial slice elides donation.
  const std::vector<at::Tensor> elided_out =
      PyCreateWhileLoopOp({i, partial_x}, {}, cond_2, donor_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef e0, GetBuffer(elided_out[0]));
  EXPECT_TRUE(e0.deferred_op()->donated_indices().empty());

  // Multiple eligible donated carries preserve both indices.
  const at::Tensor y = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond_xy = CreateModule(R"mlir(
    module {
      func.func @main(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> body_xy_donor = CreateModule(R"mlir(
    module {
      func.func @main(%a: tensor<2x3xf32> {jax.buffer_donor = true},
                      %b: tensor<2x3xf32> {jax.buffer_donor = true})
          -> (tensor<2x3xf32>, tensor<2x3xf32>) {
        return %a, %b : tensor<2x3xf32>, tensor<2x3xf32>
      }
    }
  )mlir");
  const std::vector<at::Tensor> both_donated =
      PyCreateWhileLoopOp({x, y}, {}, cond_xy, body_xy_donor);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef both_buf,
                          GetBuffer(both_donated[0]));
  EXPECT_THAT(both_buf.deferred_op()->donated_indices(), ElementsAre(0, 1));

  // jax.buffer_donor = false does not donate.
  const std::vector<at::Tensor> false_donor_out =
      PyCreateWhileLoopOp({i, x}, {}, cond_2, false_donor_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef fd0,
                          GetBuffer(false_donor_out[0]));
  EXPECT_TRUE(fd0.deferred_op()->donated_indices().empty());

  // jax.buffer_donor = true on an additional_input is never donated.
  const std::shared_ptr<ContextedModule> cond_3 = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, %a: tensor<2x3xf32>)
          -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> add_donor_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>,
                      %x: tensor<2x3xf32> {jax.buffer_donor = true},
                      %a: tensor<2x3xf32> {jax.buffer_donor = true})
          -> (tensor<i32>, tensor<2x3xf32>) {
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");
  const std::vector<at::Tensor> add_res =
      PyCreateWhileLoopOp({i, x}, {add_in}, cond_3, add_donor_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef add_buf, GetBuffer(add_res[0]));
  EXPECT_THAT(add_buf.deferred_op()->donated_indices(), ElementsAre(1));
}

TEST_F(DispatchWhileLoopTest, ElidesCarryDonationWhenCarryAliasesAnotherInput) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond_3 = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, %a: tensor<2x3xf32>)
          -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> add_donor_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>,
                      %x: tensor<2x3xf32> {jax.buffer_donor = true},
                      %a: tensor<2x3xf32> {jax.buffer_donor = true})
          -> (tensor<i32>, tensor<2x3xf32>) {
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> cond_xy = CreateModule(R"mlir(
    module {
      func.func @main(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> body_xy_donor = CreateModule(R"mlir(
    module {
      func.func @main(%a: tensor<2x3xf32> {jax.buffer_donor = true},
                      %b: tensor<2x3xf32> {jax.buffer_donor = true})
          -> (tensor<2x3xf32>, tensor<2x3xf32>) {
        return %a, %b : tensor<2x3xf32>, tensor<2x3xf32>
      }
    }
  )mlir");

  // Carry aliasing an additional_input (same tensor or distinct StorageImpl
  // sharing the same DeviceBufferRef) elides donation.
  const std::vector<at::Tensor> alias_add_res =
      PyCreateWhileLoopOp({i, x}, {x}, cond_3, add_donor_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef alias_add_buf,
                          GetBuffer(alias_add_res[0]));
  EXPECT_TRUE(alias_add_buf.deferred_op()->donated_indices().empty());

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef x_ref, GetBuffer(x));
  const at::Tensor x_same_ref = MakeTensor(x_ref);
  ASSERT_NE(x.storage().unsafeGetStorageImpl(),
            x_same_ref.storage().unsafeGetStorageImpl());
  const std::vector<at::Tensor> alias_ref_res =
      PyCreateWhileLoopOp({i, x}, {x_same_ref}, cond_3, add_donor_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef alias_ref_buf,
                          GetBuffer(alias_ref_res[0]));
  EXPECT_TRUE(alias_ref_buf.deferred_op()->donated_indices().empty());

  // Carry aliasing another carry elides donation.
  const std::vector<at::Tensor> alias_carry_res =
      PyCreateWhileLoopOp({x, x}, {}, cond_xy, body_xy_donor);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef alias_carry_buf,
                          GetBuffer(alias_carry_res[0]));
  EXPECT_TRUE(alias_carry_buf.deferred_op()->donated_indices().empty());

  // Full-storage carry paired with a view of the same storage (which
  // materializes a distinct DeviceBufferRef while sharing StorageImpl) elides
  // donation on the full-storage carry -- both across carries and when the view
  // is passed as an additional_input.
  at::Tensor transposed_x(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(x.storage()),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), x.dtype()));
  transposed_x.unsafeGetTensorImpl()->set_sizes_and_strides(
      c10::IntArrayRef{2, 3}, c10::IntArrayRef{1, 2}, /*storage_offset=*/0);
  ASSERT_FALSE(transposed_x.is_contiguous());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef x_view_check, GetBuffer(x));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef xt_ref,
                          GetBuffer(transposed_x));
  ASSERT_NE(x_view_check, xt_ref);
  const std::vector<at::Tensor> full_and_view_res =
      PyCreateWhileLoopOp({x, transposed_x}, {}, cond_xy, body_xy_donor);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef full_and_view_buf,
                          GetBuffer(full_and_view_res[0]));
  EXPECT_TRUE(full_and_view_buf.deferred_op()->donated_indices().empty());

  const std::vector<at::Tensor> carry_and_add_view_res =
      PyCreateWhileLoopOp({i, x}, {transposed_x}, cond_3, add_donor_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef carry_and_add_view_buf,
                          GetBuffer(carry_and_add_view_res[0]));
  EXPECT_TRUE(carry_and_add_view_buf.deferred_op()->donated_indices().empty());

  // Non-owning TPU DataPtr carry (simulating a COW / lazily-cloned alias whose
  // underlying live_data_ptrs remains 1) must be filtered by
  // FilterCowDonatedIndices.
  c10::Storage non_owning_storage(
      c10::Storage::use_byte_size_t(), x.nbytes(),
      c10::DataPtr(x.storage().data_ptr().get(), x.device()),
      /*allocator=*/nullptr, /*resizable=*/false);
  at::Tensor non_owning_x(c10::make_intrusive<c10::TensorImpl>(
      std::move(non_owning_storage),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), x.dtype()));
  non_owning_x.unsafeGetTensorImpl()->set_sizes_and_strides(
      c10::IntArrayRef{2, 3}, c10::IntArrayRef{3, 1}, /*storage_offset=*/0);
  ASSERT_NE(non_owning_x.storage().data_ptr().get_deleter(),
            x.storage().data_ptr().get_deleter());
  const std::vector<at::Tensor> cow_res = PyCreateWhileLoopOp(
      {i, non_owning_x}, {}, CreateModule(kBasicCondMlir), CreateModule(R"mlir(
        module {
          func.func @main(%i: tensor<i32>,
                          %x: tensor<2x3xf32> {jax.buffer_donor = true})
              -> (tensor<i32>, tensor<2x3xf32>) {
            return %i, %x : tensor<i32>, tensor<2x3xf32>
          }
        }
      )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef cow_buf, GetBuffer(cow_res[0]));
  EXPECT_TRUE(cow_buf.deferred_op()->donated_indices().empty());
}

TEST_F(DispatchWhileLoopTest,
       ElidesCarryDonationForPartialSlicesNonContiguousAndEmptyCarries) {
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor y = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor pool = MakePlaceholder({4, 3}, mlir::ElementType::F32);
  auto make_view = [](const at::Tensor& base, c10::IntArrayRef sizes,
                      c10::IntArrayRef strides, int64_t offset) {
    at::Tensor view(c10::make_intrusive<c10::TensorImpl>(
        c10::Storage(base.storage()),
        c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), base.dtype()));
    view.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides, offset);
    return view;
  };
  const std::shared_ptr<ContextedModule> cond_xy = CreateModule(R"mlir(
    module {
      func.func @main(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> body_xy_donor = CreateModule(R"mlir(
    module {
      func.func @main(%a: tensor<2x3xf32> {jax.buffer_donor = true},
                      %b: tensor<2x3xf32> {jax.buffer_donor = true})
          -> (tensor<2x3xf32>, tensor<2x3xf32>) {
        return %a, %b : tensor<2x3xf32>, tensor<2x3xf32>
      }
    }
  )mlir");

  // Disjoint partial slices of a shared storage elide donation.
  const at::Tensor slice_first = make_view(pool, {2, 3}, {3, 1}, /*offset=*/0);
  const at::Tensor slice_second = make_view(pool, {2, 3}, {3, 1}, /*offset=*/6);
  const std::vector<at::Tensor> slice_pair_res = PyCreateWhileLoopOp(
      {slice_first, slice_second}, {}, cond_xy, body_xy_donor);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef slice_pair_buf,
                          GetBuffer(slice_pair_res[0]));
  EXPECT_TRUE(slice_pair_buf.deferred_op()->donated_indices().empty());

  // A single partial slice paired with an unrelated full-storage carry elides
  // donation only for the partial slice.
  const std::vector<at::Tensor> partial_res =
      PyCreateWhileLoopOp({slice_first, y}, {}, cond_xy, body_xy_donor);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef partial_buf,
                          GetBuffer(partial_res[0]));
  EXPECT_THAT(partial_buf.deferred_op()->donated_indices(), ElementsAre(1));

  // A non-contiguous carry paired with a trivial carry donates only the trivial
  // carry.
  const at::Tensor transposed_x = make_view(x, {2, 3}, {1, 2}, /*offset=*/0);
  ASSERT_FALSE(transposed_x.is_contiguous());
  const std::vector<at::Tensor> noncontig_res =
      PyCreateWhileLoopOp({transposed_x, y}, {}, cond_xy, body_xy_donor);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef noncontig_buf,
                          GetBuffer(noncontig_res[0]));
  EXPECT_THAT(noncontig_buf.deferred_op()->donated_indices(), ElementsAre(1));

  // A negated view (`is_neg() == true`) or conjugated complex view
  // (`is_conj() == true`) elides donation for that carry.
  at::Tensor neg_x = make_view(x, {2, 3}, {3, 1}, /*offset=*/0);
  neg_x._set_neg(true);
  ASSERT_TRUE(neg_x.is_neg());
  const std::vector<at::Tensor> neg_res =
      PyCreateWhileLoopOp({neg_x, y}, {}, cond_xy, body_xy_donor);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef neg_buf, GetBuffer(neg_res[0]));
  EXPECT_THAT(neg_buf.deferred_op()->donated_indices(), ElementsAre(1));

  const at::Tensor c64_base =
      MakePlaceholder({2, 3}, mlir::ElementType::COMPLEXF32);
  at::Tensor conj_x = make_view(c64_base, {2, 3}, {3, 1}, /*offset=*/0);
  conj_x._set_conj(true);
  ASSERT_TRUE(conj_x.is_conj());
  const std::shared_ptr<ContextedModule> cond_cy = CreateModule(R"mlir(
    module {
      func.func @main(%a: tensor<2x3xcomplex<f32>>, %b: tensor<2x3xf32>)
          -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> body_cy_donor = CreateModule(R"mlir(
    module {
      func.func @main(
          %a: tensor<2x3xcomplex<f32>> {jax.buffer_donor = true},
          %b: tensor<2x3xf32> {jax.buffer_donor = true})
          -> (tensor<2x3xcomplex<f32>>, tensor<2x3xf32>) {
        return %a, %b : tensor<2x3xcomplex<f32>>, tensor<2x3xf32>
      }
    }
  )mlir");
  const std::vector<at::Tensor> conj_res =
      PyCreateWhileLoopOp({conj_x, y}, {}, cond_cy, body_cy_donor);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef conj_buf,
                          GetBuffer(conj_res[0]));
  EXPECT_THAT(conj_buf.deferred_op()->donated_indices(), ElementsAre(1));

  // Zero-element carry elides donation.
  const at::Tensor empty_x = MakePlaceholder({0, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> empty_cond = CreateModule(R"mlir(
    module {
      func.func @main(%e: tensor<0x3xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> empty_body = CreateModule(R"mlir(
    module {
      func.func @main(%e: tensor<0x3xf32> {jax.buffer_donor = true})
          -> tensor<0x3xf32> {
        return %e : tensor<0x3xf32>
      }
    }
  )mlir");
  const std::vector<at::Tensor> empty_res =
      PyCreateWhileLoopOp({empty_x}, {}, empty_cond, empty_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef empty_buf,
                          GetBuffer(empty_res[0]));
  EXPECT_TRUE(empty_buf.deferred_op()->donated_indices().empty());
}

TEST_F(DispatchWhileLoopTest,
       DonatesPackedSubByteCarryAndElidesFullStorageViewCarries) {
  // A full-storage `float4_e2m1fn_x2` carry `(2, 3)` is backed directly by its
  // `{2, 6}` buffer, whose storage is twice the carry's logical `nbytes()`.
  const at::Tensor fp4 = MakePlaceholder({2, 6}, mlir::ElementType::F4E2M1FN);
  ASSERT_THAT(fp4.sizes(), ElementsAre(2, 3));
  ASSERT_EQ(fp4.storage().nbytes(), 2 * fp4.nbytes());
  const std::vector<at::Tensor> fp4_res =
      PyCreateWhileLoopOp({fp4}, {}, CreateModule(R"mlir(
        module {
          func.func @main(%a: tensor<2x6xf4E2M1FN>) -> tensor<i1> {
            %p = stablehlo.constant dense<false> : tensor<i1>
            return %p : tensor<i1>
          }
        }
      )mlir"),
                          CreateModule(R"mlir(
        module {
          func.func @main(%a: tensor<2x6xf4E2M1FN> {jax.buffer_donor = true})
              -> tensor<2x6xf4E2M1FN> {
            return %a : tensor<2x6xf4E2M1FN>
          }
        }
      )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef fp4_buf, GetBuffer(fp4_res[0]));
  EXPECT_THAT(fp4_buf.deferred_op()->donated_indices(), ElementsAre(0));

  // Full-storage views whose shape or dtype differs from their base buffer
  // reach the loop through a view op, so they elide donation even though their
  // `nbytes()` equals their storage size.
  auto make_view = [](const at::Tensor& base, const caffe2::TypeMeta dtype,
                      c10::IntArrayRef sizes, c10::IntArrayRef strides) {
    at::Tensor view(c10::make_intrusive<c10::TensorImpl>(
        c10::Storage(base.storage()),
        c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), dtype));
    view.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides);
    return view;
  };
  const at::Tensor flat = MakePlaceholder({6}, mlir::ElementType::F32);
  const at::Tensor y = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor reshaped = make_view(
      flat, flat.dtype(), c10::IntArrayRef({2, 3}), c10::IntArrayRef({3, 1}));
  ASSERT_EQ(reshaped.storage().nbytes(), reshaped.nbytes());
  const std::vector<at::Tensor> reshaped_res =
      PyCreateWhileLoopOp({reshaped, y}, {}, CreateModule(R"mlir(
        module {
          func.func @main(%a: tensor<2x3xf32>, %b: tensor<2x3xf32>)
              -> tensor<i1> {
            %p = stablehlo.constant dense<false> : tensor<i1>
            return %p : tensor<i1>
          }
        }
      )mlir"),
                          CreateModule(R"mlir(
        module {
          func.func @main(%a: tensor<2x3xf32> {jax.buffer_donor = true},
                          %b: tensor<2x3xf32> {jax.buffer_donor = true})
              -> (tensor<2x3xf32>, tensor<2x3xf32>) {
            return %a, %b : tensor<2x3xf32>, tensor<2x3xf32>
          }
        }
      )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef reshaped_buf,
                          GetBuffer(reshaped_res[0]));
  EXPECT_THAT(reshaped_buf.deferred_op()->donated_indices(), ElementsAre(1));

  const at::Tensor f32_base = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor reinterpreted =
      make_view(f32_base, caffe2::TypeMeta::Make<int32_t>(),
                c10::IntArrayRef({2, 3}), c10::IntArrayRef({3, 1}));
  ASSERT_EQ(reinterpreted.storage().nbytes(), reinterpreted.nbytes());
  const std::vector<at::Tensor> reinterpreted_res =
      PyCreateWhileLoopOp({reinterpreted, y}, {}, CreateModule(R"mlir(
        module {
          func.func @main(%a: tensor<2x3xi32>, %b: tensor<2x3xf32>)
              -> tensor<i1> {
            %p = stablehlo.constant dense<false> : tensor<i1>
            return %p : tensor<i1>
          }
        }
      )mlir"),
                          CreateModule(R"mlir(
        module {
          func.func @main(%a: tensor<2x3xi32> {jax.buffer_donor = true},
                          %b: tensor<2x3xf32> {jax.buffer_donor = true})
              -> (tensor<2x3xi32>, tensor<2x3xf32>) {
            return %a, %b : tensor<2x3xi32>, tensor<2x3xf32>
          }
        }
      )mlir"));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef reinterpreted_buf,
                          GetBuffer(reinterpreted_res[0]));
  EXPECT_THAT(reinterpreted_buf.deferred_op()->donated_indices(),
              ElementsAre(1));
}

TEST_F(DispatchWhileLoopTest, RepeatedDispatchReusesCachedModuleBytecode) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);

  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> cond_bc_before,
      cond->GetSerializedBytecode());
  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> body_bc_before,
      body->GetSerializedBytecode());
  const int64_t cond_use_count_before = cond_bc_before.use_count();
  const int64_t body_use_count_before = body_bc_before.use_count();

  const std::vector<at::Tensor> first_out =
      PyCreateWhileLoopOp({i, x}, {}, cond, body);
  ASSERT_EQ(first_out.size(), 2);
  EXPECT_GT(cond_bc_before.use_count(), cond_use_count_before);
  EXPECT_GT(body_bc_before.use_count(), body_use_count_before);

  const std::vector<at::Tensor> repeat_out =
      PyCreateWhileLoopOp({i, x}, {}, cond, body);
  ASSERT_EQ(repeat_out.size(), 2);
  EXPECT_GT(cond_bc_before.use_count(), cond_use_count_before + 1);
  EXPECT_GT(body_bc_before.use_count(), body_use_count_before + 1);

  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> cond_bc_after,
      cond->GetSerializedBytecode());
  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> body_bc_after,
      body->GetSerializedBytecode());
  EXPECT_EQ(cond_bc_before.get(), cond_bc_after.get());
  EXPECT_EQ(body_bc_before.get(), body_bc_after.get());
}

TEST_F(DispatchWhileLoopTest, ForwardsExtractedDeviceAssignmentAndGlobalCoset) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef i_buf, GetBuffer(i));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef x_buf, GetBuffer(x));

  auto build_extracted_body = [&](DeviceAssignment da)
      -> absl::StatusOr<std::shared_ptr<ContextedModule>> {
    ScopedPythonContextCapturer capturer(OpName::kCustomKernel);
    auto op_builder = [](mlir::MlirBuilder& builder,
                         absl::Span<mlir::MlirOp> op_inputs)
        -> absl::StatusOr<DynamicMlirOpResults> {
      return DynamicMlirOpResults{op_inputs[0], op_inputs[1]};
    };
    TT_ASSIGN_OR_RETURN(
        const std::vector<DeviceBufferRef> out_refs,
        internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
            .op_name = OpName::kCustomKernel,
            .op_builder = std::move(op_builder),
            .op_param_cache_keys = OpParamCacheKeys::Empty(),
            .inputs = {i_buf, x_buf},
            .output_shapes = {Shape({}, mlir::ElementType::I32),
                              Shape({2, 3}, mlir::ElementType::F32)},
            .device_assignment = std::move(da),
        }));
    const std::vector<at::Tensor> result_tensors = {MakeTensor(out_refs[0]),
                                                    MakeTensor(out_refs[1])};
    TT_ASSIGN_OR_RETURN(
        ContextedModule extracted,
        ExtractMlirFromGraph(/*arg_tensors=*/{i, x}, result_tensors,
                             /*use_stablehlo_bounds=*/false));
    return std::make_shared<ContextedModule>(std::move(extracted));
  };

  // Collective DeviceAssignment (with wider global layout) propagated by
  // ExtractMlirFromGraph is forwarded onto the while_loop deferred op and
  // preserved through outer ExtractMlirFromGraph.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<ContextedModule> collective_body,
      build_extracted_body(
          DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 2, 3})));
  EXPECT_THAT(collective_body->device_assignment().local, ElementsAre(0, 1));
  EXPECT_THAT(collective_body->device_assignment().global,
              ElementsAre(0, 1, 2, 3));
  EXPECT_FALSE(collective_body->device_assignment().contains_pallas_kernel);

  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::vector<at::Tensor> collective_results =
      PyCreateWhileLoopOp({i, x}, {}, cond, collective_body);
  ASSERT_EQ(collective_results.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef col_buf,
                          GetBuffer(collective_results[0]));
  EXPECT_THAT(col_buf.deferred_op()->device_assignment(), ElementsAre(0, 1));
  EXPECT_THAT(col_buf.deferred_op()->global_device_assignment(),
              ElementsAre(0, 1, 2, 3));
  EXPECT_FALSE(col_buf.deferred_op()->contains_pallas_kernel());

  TT_ASSERT_OK_AND_ASSIGN(const ContextedModule outer_col_mod,
                          ExtractMlirFromGraph({i, x}, collective_results,
                                               /*use_stablehlo_bounds=*/false));
  EXPECT_THAT(outer_col_mod.device_assignment().local, ElementsAre(0, 1));
  EXPECT_THAT(outer_col_mod.device_assignment().global,
              ElementsAre(0, 1, 2, 3));
  EXPECT_FALSE(outer_col_mod.device_assignment().contains_pallas_kernel);

  // Cond-only DeviceAssignment is also forwarded when body has empty DA.
  const std::shared_ptr<ContextedModule> cond_with_da =
      CreateModule(kBasicCondMlir);
  cond_with_da->set_device_assignment(
      DeviceAssignment(/*local=*/{2, 3}, /*global=*/{0, 1, 2, 3}));
  const std::vector<at::Tensor> cond_da_results = PyCreateWhileLoopOp(
      {i, x}, {}, cond_with_da, CreateModule(kBasicBodyMlir));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef cond_da_buf,
                          GetBuffer(cond_da_results[0]));
  EXPECT_THAT(cond_da_buf.deferred_op()->device_assignment(),
              ElementsAre(2, 3));
  EXPECT_THAT(cond_da_buf.deferred_op()->global_device_assignment(),
              ElementsAre(0, 1, 2, 3));
  EXPECT_FALSE(cond_da_buf.deferred_op()->contains_pallas_kernel());

  // Pallas DeviceAssignment propagated by ExtractMlirFromGraph is forwarded
  // with contains_pallas_kernel=true and empty global layout.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<ContextedModule> pallas_body,
      build_extracted_body(DeviceAssignment(/*local=*/{0, 2, 1, 3},
                                            /*global=*/{},
                                            /*contains_pallas_kernel=*/true)));
  const std::vector<at::Tensor> pallas_results =
      PyCreateWhileLoopOp({i, x}, {}, cond, pallas_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef pal_buf,
                          GetBuffer(pallas_results[0]));
  EXPECT_THAT(pal_buf.deferred_op()->device_assignment(),
              ElementsAre(0, 2, 1, 3));
  EXPECT_TRUE(pal_buf.deferred_op()->global_device_assignment().empty());
  EXPECT_TRUE(pal_buf.deferred_op()->contains_pallas_kernel());
}

TEST_F(DispatchWhileLoopTest,
       RewritesCollectivesInCondAndBodyWhenPallasAnchorsPermutedAssignment) {
  constexpr std::string_view kCondWithCollectivesMlir = R"mlir(
    module {
      func.func private @helper(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        %p = "stablehlo.collective_permute"(%x) {
          source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>
        } : (tensor<2x3xf32>) -> tensor<2x3xf32>
        %c = stablehlo.custom_call @collective_helper(%p) {
          api_version = 4 : i32,
          backend_config = {replica_groups = dense<[[0, 1], [2, 3]]> : tensor<2x2xi64>}
        } : (tensor<2x3xf32>) -> tensor<2x3xf32>
        return %c : tensor<2x3xf32>
      }
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %h = func.call @helper(%x) : (tensor<2x3xf32>) -> tensor<2x3xf32>
        %g = "stablehlo.all_gather"(%h) {
          all_gather_dim = 0 : i64,
          replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>
        } : (tensor<2x3xf32>) -> tensor<8x3xf32>
        %limit = stablehlo.constant dense<3> : tensor<i32>
        %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kBodyWithCollectiveMlir = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %p = "stablehlo.collective_permute"(%x) {
          source_target_pairs = dense<[[0, 1], [1, 2], [2, 3], [3, 0]]> : tensor<4x2xi64>
        } : (tensor<2x3xf32>) -> tensor<2x3xf32>
        return %i, %p : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";

  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);

  // Case 1: Pallas anchor in body ({0, 2, 1, 3}) rewrites cond collectives
  // (rank 0->0, 1->2, 2->1, 3->3) in both @main and private helper.
  const std::shared_ptr<ContextedModule> cond_mod =
      CreateModule(kCondWithCollectivesMlir);
  cond_mod->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{0, 1, 2, 3}));
  const std::shared_ptr<ContextedModule> pallas_body =
      CreateModule(kBasicBodyMlir);
  pallas_body->set_device_assignment(DeviceAssignment(
      /*local=*/{0, 2, 1, 3}, /*global=*/{}, /*contains_pallas_kernel=*/true));

  const std::vector<at::Tensor> res1 =
      PyCreateWhileLoopOp({i, x}, {}, cond_mod, pallas_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf1, GetBuffer(res1[0]));
  EXPECT_THAT(buf1.deferred_op()->device_assignment(), ElementsAre(0, 2, 1, 3));
  EXPECT_TRUE(buf1.deferred_op()->contains_pallas_kernel());

  const LoweringResults lowered1 =
      LowerToModule({i, x}, buf1.deferred_op().get());
  ASSERT_THAT(lowered1.results, IsOk());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered1.module)));
  const std::string ir1 = DebugString(*lowered1.module);
  EXPECT_THAT(ir1, HasSubstr("replica_groups = dense<[[0, 2, 1, 3]]>"));
  EXPECT_THAT(
      ir1,
      HasSubstr(
          "source_target_pairs = dense<[[0, 2], [2, 1], [1, 3], [3, 0]]>"));
  EXPECT_THAT(ir1, HasSubstr("replica_groups = dense<[[0, 2], [1, 3]]>"));

  // Case 2: Pallas anchor in cond ({0, 2, 1, 3}) rewrites body collectives.
  const std::shared_ptr<ContextedModule> pallas_cond =
      CreateModule(kBasicCondMlir);
  pallas_cond->set_device_assignment(DeviceAssignment(
      /*local=*/{0, 2, 1, 3}, /*global=*/{}, /*contains_pallas_kernel=*/true));
  const std::shared_ptr<ContextedModule> body_mod =
      CreateModule(kBodyWithCollectiveMlir);
  body_mod->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{0, 1, 2, 3}));

  const std::vector<at::Tensor> res2 =
      PyCreateWhileLoopOp({i, x}, {}, pallas_cond, body_mod);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf2, GetBuffer(res2[0]));
  EXPECT_THAT(buf2.deferred_op()->device_assignment(), ElementsAre(0, 2, 1, 3));
  EXPECT_TRUE(buf2.deferred_op()->contains_pallas_kernel());

  const LoweringResults lowered2 =
      LowerToModule({i, x}, buf2.deferred_op().get());
  ASSERT_THAT(lowered2.results, IsOk());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered2.module)));
  EXPECT_THAT(
      DebugString(*lowered2.module),
      HasSubstr(
          "source_target_pairs = dense<[[0, 2], [2, 1], [1, 3], [3, 0]]>"));

  // Case 3: Matching Pallas anchors on BOTH cond and body preserve the shared
  // anchor and Pallas flag without rewriting either region.
  const std::vector<at::Tensor> res3 =
      PyCreateWhileLoopOp({i, x}, {}, pallas_cond, pallas_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf3, GetBuffer(res3[0]));
  EXPECT_THAT(buf3.deferred_op()->device_assignment(), ElementsAre(0, 2, 1, 3));
  EXPECT_TRUE(buf3.deferred_op()->global_device_assignment().empty());
  EXPECT_TRUE(buf3.deferred_op()->contains_pallas_kernel());
  const LoweringResults lowered3 =
      LowerToModule({i, x}, buf3.deferred_op().get());
  ASSERT_THAT(lowered3.results, IsOk());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered3.module)));
}

TEST_F(DispatchWhileLoopTest, TilesSubgroupsAcrossCondBodyAndOuterTraversal) {
  constexpr std::string_view kSubgroupCondMlir = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %g = "stablehlo.all_gather"(%x) {
          all_gather_dim = 0 : i64,
          replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
        } : (tensor<2x3xf32>) -> tensor<4x3xf32>
        %limit = stablehlo.constant dense<3> : tensor<i32>
        %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kSubgroupBodyMlir = R"mlir(
    module {
      func.func private @sub_helper(%x: tensor<2x3xf32>) -> tensor<4x3xf32> {
        %g = "stablehlo.all_gather"(%x) {
          all_gather_dim = 0 : i64,
          replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
        } : (tensor<2x3xf32>) -> tensor<4x3xf32>
        return %g : tensor<4x3xf32>
      }
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %h = func.call @sub_helper(%x) : (tensor<2x3xf32>) -> tensor<4x3xf32>
        %g = "stablehlo.all_gather"(%x) {
          all_gather_dim = 0 : i64,
          replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
        } : (tensor<2x3xf32>) -> tensor<4x3xf32>
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";

  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);

  // Case 1: Orthogonal subgroups in cond ({0, 1}) and body ({0, 2}) resolve to
  // {0, 1, 2, 3} and tile both regions.
  const std::shared_ptr<ContextedModule> cond_sub =
      CreateModule(kSubgroupCondMlir);
  cond_sub->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 2, 3}));
  const std::shared_ptr<ContextedModule> body_sub =
      CreateModule(kSubgroupBodyMlir);
  body_sub->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 2}, /*global=*/{0, 2, 1, 3}));

  const std::vector<at::Tensor> intra_results =
      PyCreateWhileLoopOp({i, x}, {}, cond_sub, body_sub);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef intra_buf,
                          GetBuffer(intra_results[0]));
  EXPECT_THAT(intra_buf.deferred_op()->device_assignment(),
              ElementsAre(0, 1, 2, 3));
  EXPECT_TRUE(intra_buf.deferred_op()->global_device_assignment().empty());
  EXPECT_FALSE(intra_buf.deferred_op()->contains_pallas_kernel());

  const LoweringResults lowered_intra =
      LowerToModule({i, x}, intra_buf.deferred_op().get());
  ASSERT_THAT(lowered_intra.results, IsOk());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered_intra.module)));
  int intra_cond_ag = 0;
  int intra_body_ag = 0;
  mlir::ModuleOp intra_mod = *lowered_intra.module;
  intra_mod.walk([&](mlir::stablehlo::AllGatherOp ag) {
    const auto rg =
        mlir::cast<mlir::DenseIntElementsAttr>(ag.getReplicaGroups());
    EXPECT_THAT(rg.getType().getShape(), ElementsAre(2, 2));
    const auto vals = rg.getValues<int64_t>();
    const llvm::SmallVector<int64_t> rg_vals(vals.begin(), vals.end());
    if (rg_vals == llvm::SmallVector<int64_t>{0, 1, 2, 3}) {
      ++intra_cond_ag;
    } else if (rg_vals == llvm::SmallVector<int64_t>{0, 2, 1, 3}) {
      ++intra_body_ag;
    } else {
      ADD_FAILURE() << "Unexpected tiled replica_groups on AllGatherOp";
    }
  });
  EXPECT_EQ(intra_cond_ag, 1);
  EXPECT_EQ(intra_body_ag, 2);

  // Also test composing a region rewrite with an outer Traversal rewrite:
  // feed the intra-loop-tiled output into an outer op carrying Pallas
  // permutation {0, 3, 2, 1} so the outer traversal also rewrites the loop.
  ScopedPythonContextCapturer pallas_outer_capturer(OpName::kCustomKernel);
  auto passthrough_builder = [](mlir::MlirBuilder&,
                                absl::Span<mlir::MlirOp> op_inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{op_inputs[0]};
  };
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef intra_x_buf,
                          GetBuffer(intra_results[1]));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> composed_refs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kCustomKernel,
          .op_builder = std::move(passthrough_builder),
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {intra_x_buf},
          .output_shapes = {Shape({2, 3}, mlir::ElementType::F32)},
          .device_assignment =
              DeviceAssignment(/*local=*/{0, 3, 2, 1}, /*global=*/{},
                               /*contains_pallas_kernel=*/true),
      }));
  TT_ASSERT_OK_AND_ASSIGN(
      const ContextedModule composed_mod,
      ExtractMlirFromGraph(/*arg_tensors=*/{i, x},
                           /*result_tensors=*/{MakeTensor(composed_refs[0])},
                           /*use_stablehlo_bounds=*/false));
  EXPECT_THAT(composed_mod.device_assignment().local, ElementsAre(0, 3, 2, 1));
  EXPECT_TRUE(composed_mod.device_assignment().contains_pallas_kernel);
  int outer_cond_ag = 0;
  int outer_body_ag = 0;
  composed_mod.get().walk([&](mlir::stablehlo::AllGatherOp ag) {
    const auto rg =
        mlir::cast<mlir::DenseIntElementsAttr>(ag.getReplicaGroups());
    EXPECT_THAT(rg.getType().getShape(), ElementsAre(2, 2));
    const auto vals = rg.getValues<int64_t>();
    const llvm::SmallVector<int64_t> rg_vals(vals.begin(), vals.end());
    if (rg_vals == llvm::SmallVector<int64_t>{0, 3, 2, 1}) {
      ++outer_cond_ag;
    } else if (rg_vals == llvm::SmallVector<int64_t>{0, 2, 3, 1}) {
      ++outer_body_ag;
    } else {
      ADD_FAILURE() << "Unexpected rewritten replica_groups on AllGatherOp";
    }
  });
  EXPECT_EQ(outer_cond_ag, 1);
  EXPECT_EQ(outer_body_ag, 2);

  // Case 2: Subgroup-only while_loop ({0, 1}, global={0, 1, 2, 3}) tiled by an
  // outer traversal that also contains an orthogonal subgroup op ({0, 2},
  // global={0, 2, 1, 3}). Both the while body and its cloned helper are tiled.
  const std::shared_ptr<ContextedModule> body_row =
      CreateModule(kSubgroupBodyMlir);
  body_row->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 2, 3}));
  const std::vector<at::Tensor> loop_out =
      PyCreateWhileLoopOp({i, x}, {}, CreateModule(kBasicCondMlir), body_row);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef loop_x_buf,
                          GetBuffer(loop_out[1]));

  ScopedPythonContextCapturer capturer(OpName::kDistributedAllGather);
  auto outer_col_builder = [](mlir::MlirBuilder& builder,
                              absl::Span<mlir::MlirOp> op_inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{op_inputs[0]};
  };
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> outer_out_refs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kDistributedAllGather,
          .op_builder = std::move(outer_col_builder),
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {loop_x_buf},
          .output_shapes = {Shape({2, 3}, mlir::ElementType::F32)},
          .device_assignment =
              DeviceAssignment(/*local=*/{0, 2}, /*global=*/{0, 2, 1, 3}),
      }));
  TT_ASSERT_OK_AND_ASSIGN(
      const ContextedModule outer_mod,
      ExtractMlirFromGraph({i, x}, {MakeTensor(outer_out_refs[0])},
                           /*use_stablehlo_bounds=*/false));
  EXPECT_THAT(outer_mod.device_assignment().local, ElementsAre(0, 1, 2, 3));
  EXPECT_TRUE(outer_mod.device_assignment().global.empty());
  const std::string outer_ir = DebugString(outer_mod.get());
  EXPECT_THAT(outer_ir, Not(HasSubstr("replica_groups = dense<[[0, 1]]>")));
  // Expect both the inline all_gather in the while body and the cloned helper
  // to have been tiled to [[0, 1], [2, 3]].
  int tiled_count = 0;
  outer_mod.get().walk([&tiled_count](mlir::stablehlo::AllGatherOp ag) {
    const auto rg =
        mlir::cast<mlir::DenseIntElementsAttr>(ag.getReplicaGroups());
    EXPECT_THAT(rg.getType().getShape(), ElementsAre(2, 2));
    EXPECT_THAT(ReplicaGroupValues(rg), ElementsAre(0, 1, 2, 3));
    ++tiled_count;
  });
  EXPECT_EQ(tiled_count, 2);
}

TEST_F(DispatchWhileLoopTest, TilesSubgroupCollectivesToPermutedPallasAnchor) {
  constexpr std::string_view kSubgroupCondMlir = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %reduced = "stablehlo.all_reduce"(%i) <{
          channel_handle = #stablehlo.channel_handle<handle = 1, type = 1>,
          replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
          use_global_device_ids
        }> ({
        ^bb0(%lhs: tensor<i32>, %rhs: tensor<i32>):
          %m = stablehlo.maximum %lhs, %rhs : tensor<i32>
          stablehlo.return %m : tensor<i32>
        }) : (tensor<i32>) -> tensor<i32>
        %limit = stablehlo.constant dense<3> : tensor<i32>
        %pred = stablehlo.compare LT, %reduced, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";

  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond = CreateModule(kSubgroupCondMlir);
  cond->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 2, 3, 4, 5, 6, 7}));
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);
  body->set_device_assignment(DeviceAssignment(
      /*local=*/{0, 1, 2, 3, 7, 6, 5, 4}, /*global=*/{},
      /*contains_pallas_kernel=*/true));

  const std::vector<at::Tensor> results =
      PyCreateWhileLoopOp({i, x}, {}, cond, body);
  ASSERT_EQ(results.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(results[0]));
  EXPECT_THAT(b0.deferred_op()->device_assignment(),
              ElementsAre(0, 1, 2, 3, 7, 6, 5, 4));
  EXPECT_TRUE(b0.deferred_op()->global_device_assignment().empty());
  EXPECT_TRUE(b0.deferred_op()->contains_pallas_kernel());

  const LoweringResults lowered = LowerToModule({i, x}, b0.deferred_op().get());
  ASSERT_THAT(lowered.results, IsOk());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));

  // Subgroup cosets {0,1}, {2,3}, {4,5}, {6,7} mapped to partition indices in
  // [0, 1, 2, 3, 7, 6, 5, 4] and sorted by row yield
  // [[0, 1], [2, 3], [5, 4], [7, 6]].
  int ar_count = 0;
  mlir::ModuleOp lowered_mod = *lowered.module;
  lowered_mod.walk([&ar_count](mlir::stablehlo::AllReduceOp ar) {
    const auto rg =
        mlir::cast<mlir::DenseIntElementsAttr>(ar.getReplicaGroups());
    EXPECT_THAT(rg.getType().getShape(), ElementsAre(4, 2));
    EXPECT_THAT(ReplicaGroupValues(rg), ElementsAre(0, 1, 2, 3, 5, 4, 7, 6));
    ++ar_count;
  });
  EXPECT_EQ(ar_count, 1);
}

TEST_F(DispatchWhileLoopTest,
       DeviceAssignmentCacheKeyDistinguishesPallasFlagAndPreRewriteRegions) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);

  auto graph_key_for =
      [&](DeviceAssignment cond_da,
          DeviceAssignment body_da) -> absl::StatusOr<GraphKey> {
    const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
    cond->set_device_assignment(std::move(cond_da));
    const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);
    body->set_device_assignment(std::move(body_da));
    const std::vector<at::Tensor> out =
        PyCreateWhileLoopOp({i, x}, {}, cond, body);
    TT_ASSIGN_OR_RETURN(const DeviceBufferRef b0, GetBuffer(out[0]));
    TT_ASSIGN_OR_RETURN(const DeviceBufferRef b1, GetBuffer(out[1]));
    TT_ASSIGN_OR_RETURN(const std::unique_ptr<Traversal> t,
                        Traversal::Create({b0, b1}));
    return t->GetCacheKey(CompileOptionsKey(0), {}, {}).graph_key();
  };

  // Same resolved local DA ({0, 1, 2, 3}) with different contains_pallas_kernel
  // flags must produce distinct graph keys; identical assignments must match.
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_non_pallas,
      graph_key_for(DeviceAssignment(),
                    DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{},
                                     /*contains_pallas_kernel=*/false)));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_pallas,
      graph_key_for(DeviceAssignment(),
                    DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{},
                                     /*contains_pallas_kernel=*/true)));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_pallas_repeat,
      graph_key_for(DeviceAssignment(),
                    DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{},
                                     /*contains_pallas_kernel=*/true)));
  EXPECT_EQ(key_pallas, key_pallas_repeat);
  EXPECT_NE(key_non_pallas, key_pallas);

  // Same resolved Pallas anchor in body ({0, 2, 1, 3}): empty cond_da and
  // already-aligned cond_da.local == resolved produce identical keys (neither
  // triggers a cond rewrite), while different pre-rewrite cond_das differ.
  const DeviceAssignment pallas_anchor(/*local=*/{0, 2, 1, 3}, /*global=*/{},
                                       /*contains_pallas_kernel=*/true);
  TT_ASSERT_OK_AND_ASSIGN(const GraphKey key_cond_empty,
                          graph_key_for(DeviceAssignment(), pallas_anchor));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_cond_already_aligned,
      graph_key_for(
          DeviceAssignment(/*local=*/{0, 2, 1, 3}, /*global=*/{0, 1, 2, 3}),
          pallas_anchor));
  EXPECT_EQ(key_cond_empty, key_cond_already_aligned);

  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_cond_perm1,
      graph_key_for(
          DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{0, 1, 2, 3}),
          pallas_anchor));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_cond_perm2,
      graph_key_for(
          DeviceAssignment(/*local=*/{3, 2, 1, 0}, /*global=*/{3, 2, 1, 0}),
          pallas_anchor));
  EXPECT_NE(key_cond_empty, key_cond_perm1);
  EXPECT_NE(key_cond_empty, key_cond_perm2);
  EXPECT_NE(key_cond_perm1, key_cond_perm2);

  // When a rewrite applies, omitting global when global == local matches empty
  // global, while distinct wider globals produce distinct graph keys.
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_cond_no_global,
      graph_key_for(DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{}),
                    pallas_anchor));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_cond_eq_global,
      graph_key_for(
          DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{0, 1, 2, 3}),
          pallas_anchor));
  EXPECT_EQ(key_cond_no_global, key_cond_eq_global);

  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_cond_global1,
      graph_key_for(DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 2, 3}),
                    pallas_anchor));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_cond_global2,
      graph_key_for(DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 3, 2}),
                    pallas_anchor));
  EXPECT_NE(key_cond_global1, key_cond_global2);

  // Mirror: Pallas anchor in cond with different pre-rewrite body_da and
  // body_da.global must produce distinct graph keys, while already-aligned or
  // global == local body_da matches the canonical form.
  TT_ASSERT_OK_AND_ASSIGN(const GraphKey key_body_empty,
                          graph_key_for(pallas_anchor, DeviceAssignment()));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_body_already_aligned,
      graph_key_for(pallas_anchor, DeviceAssignment(/*local=*/{0, 2, 1, 3},
                                                    /*global=*/{0, 1, 2, 3})));
  EXPECT_EQ(key_body_empty, key_body_already_aligned);
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_body_perm,
      graph_key_for(pallas_anchor, DeviceAssignment(/*local=*/{0, 1, 2, 3},
                                                    /*global=*/{0, 1, 2, 3})));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_body_no_global,
      graph_key_for(pallas_anchor,
                    DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{})));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_body_perm2,
      graph_key_for(pallas_anchor, DeviceAssignment(/*local=*/{3, 2, 1, 0},
                                                    /*global=*/{3, 2, 1, 0})));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_body_global1,
      graph_key_for(pallas_anchor, DeviceAssignment(/*local=*/{0, 1},
                                                    /*global=*/{0, 1, 2, 3})));
  TT_ASSERT_OK_AND_ASSIGN(
      const GraphKey key_body_global2,
      graph_key_for(pallas_anchor, DeviceAssignment(/*local=*/{0, 1},
                                                    /*global=*/{0, 1, 3, 2})));
  EXPECT_EQ(key_body_no_global, key_body_perm);
  EXPECT_NE(key_body_empty, key_body_perm);
  EXPECT_NE(key_body_empty, key_body_perm2);
  EXPECT_NE(key_body_perm, key_body_perm2);
  EXPECT_NE(key_body_global1, key_body_global2);
}

TEST_F(DispatchWhileLoopTest,
       WidenedMixedGroupWhileLoopProducesIdenticalCacheKeyAcrossRanks) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::vector<int64_t> tp_global = {0, 1, 2, 3,  // INT_VEC_OK
                                          4, 5, 6, 7};
  const std::vector<int64_t> cp_global = {0, 2, 1, 3,  // INT_VEC_OK
                                          4, 6, 5, 7};
  const std::vector<int64_t> dp_global = {0, 4, 1, 5,  // INT_VEC_OK
                                          2, 6, 3, 7};

  auto key_for =
      [&](const std::vector<int64_t>& cond_local,        // INT_VEC_OK
          const std::vector<int64_t>& body_local,        // INT_VEC_OK
          const std::vector<int64_t>& outer_local = {})  // INT_VEC_OK
      -> absl::StatusOr<GraphKey> {
    const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
    cond->set_device_assignment(DeviceAssignment(cond_local, tp_global));
    const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);
    body->set_device_assignment(DeviceAssignment(body_local, cp_global));
    const std::vector<at::Tensor> out =
        PyCreateWhileLoopOp({i, x}, {}, cond, body);
    TT_ASSIGN_OR_RETURN(const DeviceBufferRef b0, GetBuffer(out[0]));
    TT_ASSIGN_OR_RETURN(const DeviceBufferRef b1, GetBuffer(out[1]));
    std::vector<DeviceBufferRef> outputs = {b0, b1};
    if (!outer_local.empty()) {
      ScopedPythonContextCapturer capturer(OpName::kDistributedAllGather);
      TT_ASSIGN_OR_RETURN(
          outputs,
          DeviceBufferList::CreateDeferred(
              OpName::kDistributedAllGather, /*op_builder=*/nullptr, {b1},
              OpParamCacheKeys::Empty(),
              {Shape({2, 3}, mlir::ElementType::F32)}, OpSplitMode::kNone,
              /*donated_indices=*/{},
              DeviceAssignment(outer_local, dp_global)));
    }
    TT_ASSIGN_OR_RETURN(const std::unique_ptr<Traversal> t,
                        Traversal::Create(std::move(outputs)));
    return t->GetCacheKey(CompileOptionsKey(0), {}, {}).graph_key();
  };

  // All ranks within the same closed-union stage share a GraphKey; distinct
  // stages still differ.
  TT_ASSERT_OK_AND_ASSIGN(const GraphKey stage0_rank0, key_for({0, 1}, {0, 2}));
  TT_ASSERT_OK_AND_ASSIGN(const GraphKey stage0_rank3, key_for({2, 3}, {1, 3}));
  TT_ASSERT_OK_AND_ASSIGN(const GraphKey stage1_rank4, key_for({4, 5}, {4, 6}));
  EXPECT_EQ(stage0_rank0, stage0_rank3);
  EXPECT_NE(stage0_rank0, stage1_rank4);

  // When an outer traversal widens the closed-union while_loop across stages,
  // ranks in different stages also share one GraphKey.
  TT_ASSERT_OK_AND_ASSIGN(const GraphKey nested_rank0,
                          key_for({0, 1}, {0, 2}, {0, 4}));
  TT_ASSERT_OK_AND_ASSIGN(const GraphKey nested_rank7,
                          key_for({6, 7}, {5, 7}, {3, 7}));
  EXPECT_EQ(nested_rank0, nested_rank7);
}

TEST_F(DispatchWhileLoopTest,
       PropagatesRewriteFailureAndAnchorsEarlierOuterOp) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);

  // A 3-replica group cannot be tiled over a 2->4 subgroup resolution; the
  // rewrite failure must propagate cleanly from BuildWhileLoop.
  const std::shared_ptr<ContextedModule> bad_rg_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %g = "stablehlo.all_gather"(%x) {
          all_gather_dim = 0 : i64,
          replica_groups = dense<[[0, 1, 2]]> : tensor<1x3xi64>
        } : (tensor<2x3xf32>) -> tensor<6x3xf32>
        %limit = stablehlo.constant dense<3> : tensor<i32>
        %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir");
  bad_rg_cond->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 2, 3}));
  const std::shared_ptr<ContextedModule> ortho_body =
      CreateModule(kBasicBodyMlir);
  ortho_body->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 2}, /*global=*/{0, 2, 1, 3}));
  const std::vector<at::Tensor> fail_out =
      PyCreateWhileLoopOp({i, x}, {}, bad_rg_cond, ortho_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef fail_buf,
                          GetBuffer(fail_out[0]));
  const LoweringResults failed_lower =
      LowerToModule({i, x}, fail_buf.deferred_op().get());
  EXPECT_THAT(
      failed_lower.results,
      StatusIs(error::kInternal, HasSubstr("cannot tile replica_groups")));

  // Mirror: tiling failure inside body_module also propagates cleanly.
  const std::shared_ptr<ContextedModule> ortho_cond =
      CreateModule(kBasicCondMlir);
  ortho_cond->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 2}, /*global=*/{0, 2, 1, 3}));
  const std::shared_ptr<ContextedModule> bad_rg_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>)
          -> (tensor<i32>, tensor<2x3xf32>) {
        %g = "stablehlo.all_gather"(%x) {
          all_gather_dim = 0 : i64,
          replica_groups = dense<[[0, 1, 2]]> : tensor<1x3xi64>
        } : (tensor<2x3xf32>) -> tensor<6x3xf32>
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");
  bad_rg_body->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 2, 3}));
  const std::vector<at::Tensor> fail_body_out =
      PyCreateWhileLoopOp({i, x}, {}, ortho_cond, bad_rg_body);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef fail_body_buf,
                          GetBuffer(fail_body_out[0]));
  const LoweringResults failed_body_lower =
      LowerToModule({i, x}, fail_body_buf.deferred_op().get());
  EXPECT_THAT(
      failed_body_lower.results,
      StatusIs(error::kInternal, HasSubstr("cannot tile replica_groups")));

  // Earlier outer collective with canonical world order {0, 1, 2, 3} followed
  // by a Pallas-anchored while_loop {0, 2, 1, 3} that itself contains an
  // already-anchored collective: the enclosing traversal adopts {0, 2, 1, 3} as
  // anchor and rewrites the earlier outer collective while leaving the while
  // body's collective untouched.
  ScopedPythonContextCapturer capturer(OpName::kDistributedAllReduce);
  auto earlier_ar_builder = [](mlir::MlirBuilder& builder,
                               absl::Span<mlir::MlirOp> op_inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    mlir::OpBuilder& ob = builder.getOpBuilder();
    const mlir::Value val = op_inputs[0].getValue();
    const mlir::Location loc = val.getLoc();
    auto rg_type = mlir::RankedTensorType::get({1, 4}, ob.getI64Type());
    auto rg_attr = mlir::DenseIntElementsAttr::get(
        rg_type, llvm::ArrayRef<int64_t>{0, 1, 2, 3});
    auto channel = mlir::stablehlo::ChannelHandleAttr::get(
        ob.getContext(), /*handle=*/1, /*type=*/1);
    auto ar = mlir::stablehlo::AllReduceOp::create(
        ob, loc, val.getType(), val, rg_attr, channel,
        /*use_global_device_ids=*/true);
    mlir::Block* const reducer = &ar.getComputation().emplaceBlock();
    const mlir::Type elem_type = mlir::RankedTensorType::get(
        {}, mlir::cast<mlir::RankedTensorType>(val.getType()).getElementType());
    const mlir::Value lhs = reducer->addArgument(elem_type, loc);
    const mlir::Value rhs = reducer->addArgument(elem_type, loc);
    mlir::OpBuilder::InsertionGuard guard(ob);
    ob.setInsertionPointToEnd(reducer);
    auto sum = mlir::stablehlo::AddOp::create(ob, loc, lhs, rhs);
    mlir::stablehlo::ReturnOp::create(ob, loc, sum.getResult());
    return DynamicMlirOpResults{mlir::MlirOp(builder, ar.getResult(0))};
  };
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef x_buf, GetBuffer(x));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> ar_outs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kDistributedAllReduce,
          .op_builder = std::move(earlier_ar_builder),
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {x_buf},
          .output_shapes = {Shape({2, 3}, mlir::ElementType::F32)},
          .device_assignment =
              DeviceAssignment(/*local=*/{0, 1, 2, 3}, /*global=*/{}),
      }));
  const std::shared_ptr<ContextedModule> pallas_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>)
          -> (tensor<i32>, tensor<2x3xf32>) {
        %r = "stablehlo.all_reduce"(%x) <{
          channel_handle = #stablehlo.channel_handle<handle = 2, type = 1>,
          replica_groups = dense<[[0, 1, 2, 3]]> : tensor<1x4xi64>,
          use_global_device_ids
        }> ({
        ^bb0(%lhs: tensor<f32>, %rhs: tensor<f32>):
          %sum = stablehlo.add %lhs, %rhs : tensor<f32>
          stablehlo.return %sum : tensor<f32>
        }) : (tensor<2x3xf32>) -> tensor<2x3xf32>
        %one = stablehlo.constant dense<1> : tensor<i32>
        %next_i = stablehlo.add %i, %one : tensor<i32>
        return %next_i, %r : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");
  pallas_body->set_device_assignment(DeviceAssignment(
      /*local=*/{0, 2, 1, 3}, /*global=*/{}, /*contains_pallas_kernel=*/true));
  const std::vector<at::Tensor> anchored_out =
      PyCreateWhileLoopOp({i, MakeTensor(ar_outs[0])}, {},
                          CreateModule(kBasicCondMlir), pallas_body);
  TT_ASSERT_OK_AND_ASSIGN(
      const ContextedModule outer_mod,
      ExtractMlirFromGraph(/*arg_tensors=*/{i, x},
                           /*result_tensors=*/{anchored_out[1]},
                           /*use_stablehlo_bounds=*/false));
  EXPECT_THAT(outer_mod.device_assignment().local, ElementsAre(0, 2, 1, 3));
  EXPECT_TRUE(outer_mod.device_assignment().contains_pallas_kernel);
  int outer_rewritten_ar = 0;
  int body_untouched_ar = 0;
  outer_mod.get().walk([&](mlir::stablehlo::AllReduceOp ar) {
    const auto rg =
        mlir::cast<mlir::DenseIntElementsAttr>(ar.getReplicaGroups());
    const bool inside_while = ar->getParentOfType<mlir::stablehlo::WhileOp>();
    if (inside_while) {
      EXPECT_THAT(ReplicaGroupValues(rg), ElementsAre(0, 1, 2, 3));
      ++body_untouched_ar;
    } else {
      EXPECT_THAT(ReplicaGroupValues(rg), ElementsAre(0, 2, 1, 3));
      ++outer_rewritten_ar;
    }
  });
  EXPECT_EQ(outer_rewritten_ar, 1);
  EXPECT_EQ(body_untouched_ar, 1);
}

TEST_F(DispatchWhileLoopTest, RejectsMalformedOrIncompatibleDeviceAssignments) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);

  // Malformed DeviceAssignment (empty local with non-empty global or Pallas
  // flag).
  const std::shared_ptr<ContextedModule> bad_global_body =
      CreateModule(kBasicBodyMlir);
  bad_global_body->set_device_assignment(
      DeviceAssignment(/*local=*/{}, /*global=*/{0, 1}));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, cond, bad_global_body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "body_module cannot set global device_assignment or Pallas kernel "
          "flag when local device_assignment is empty")));

  const std::shared_ptr<ContextedModule> bad_pallas_cond =
      CreateModule(kBasicCondMlir);
  bad_pallas_cond->set_device_assignment(DeviceAssignment(
      /*local=*/{}, /*global=*/{}, /*contains_pallas_kernel=*/true));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, bad_pallas_cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "cond_module cannot set global device_assignment or Pallas kernel "
          "flag when local device_assignment is empty")));

  // Conflicting Pallas assignments name both regions and assignments.
  const std::shared_ptr<ContextedModule> pallas_cond_01 =
      CreateModule(kBasicCondMlir);
  pallas_cond_01->set_device_assignment(DeviceAssignment(
      /*local=*/{0, 1}, /*global=*/{}, /*contains_pallas_kernel=*/true));
  const std::shared_ptr<ContextedModule> pallas_body_10 =
      CreateModule(kBasicBodyMlir);
  pallas_body_10->set_device_assignment(DeviceAssignment(
      /*local=*/{1, 0}, /*global=*/{}, /*contains_pallas_kernel=*/true));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, pallas_cond_01,
                                       pallas_body_10);
      },
      ThrowsMessage<c10::Error>(AllOf(
          HasSubstr("failed to reconcile cond_fn device assignment [0, 1] "
                    "with body_fn device assignment [1, 0]"),
          HasSubstr("expected Pallas kernels and scans in the same program to "
                    "have the same device assignment"),
          HasSubstr("got [0, 1] and [1, 0]"))));

  // Incompatible subgroup assignments name both regions and assignments.
  const std::shared_ptr<ContextedModule> mismatch_cond =
      CreateModule(kBasicCondMlir);
  mismatch_cond->set_device_assignment(DeviceAssignment(/*local=*/{0, 1}));
  const std::shared_ptr<ContextedModule> mismatch_body =
      CreateModule(kBasicBodyMlir);
  mismatch_body->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 1, 2, 3}));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, mismatch_cond,
                                       mismatch_body);
      },
      ThrowsMessage<c10::Error>(AllOf(
          HasSubstr("failed to reconcile cond_fn device assignment [0, 1] "
                    "with body_fn device assignment [0, 1, 2, 3]"),
          HasSubstr("device assignment mismatch across operations"))));
}

TEST_F(DispatchWhileLoopTest, NestedWhileLoopRegion) {
  constexpr std::string_view kNestedBodyMlir = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %zero = stablehlo.constant dense<0> : tensor<i32>
        %one = stablehlo.constant dense<1> : tensor<i32>
        %two = stablehlo.constant dense<2> : tensor<i32>
        %inner:2 = stablehlo.while(%j = %zero, %acc = %x) : tensor<i32>, tensor<2x3xf32>
          cond {
            %p = stablehlo.compare LT, %j, %two : (tensor<i32>, tensor<i32>) -> tensor<i1>
            stablehlo.return %p : tensor<i1>
          } do {
            %nj = stablehlo.add %j, %one : tensor<i32>
            %nacc = stablehlo.add %acc, %x : tensor<2x3xf32>
            stablehlo.return %nj, %nacc : tensor<i32>, tensor<2x3xf32>
          }
        %next_i = stablehlo.add %i, %one : tensor<i32>
        return %next_i, %inner#1 : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";

  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::vector<at::Tensor> results = PyCreateWhileLoopOp(
      {i, x}, {}, CreateModule(kBasicCondMlir), CreateModule(kNestedBodyMlir));
  ASSERT_EQ(results.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(results[0]));

  const LoweringResults lowered = LowerToModule({i, x}, b0.deferred_op().get());
  ASSERT_THAT(lowered.results, IsOk());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));

  int while_count = 0;
  mlir::ModuleOp mod = *lowered.module;
  mod.walk([&while_count](mlir::stablehlo::WhileOp) { ++while_count; });
  EXPECT_EQ(while_count, 2);
}

TEST_F(DispatchWhileLoopTest, RejectsInvalidModuleStructure) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);

  // Empty carries.
  EXPECT_THAT([&] { CallWhileLoopWithErrorHandling({}, {}, cond, body); },
              ThrowsMessage<c10::Error>(
                  HasSubstr("expected at least 1 carry tensor, got 0")));

  // Module structure is validated before extracting input buffers (so a null
  // module fails before GetBuffers rejects a non-TPU tensor).
  // Null modules are rejected before checking input device placement.
  const at::Tensor cpu_t = at::zeros({2, 3});
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({cpu_t}, {}, nullptr, body); },
      ThrowsMessage<c10::Error>(HasSubstr("cond_module must not be null")));

  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, cond, nullptr); },
      ThrowsMessage<c10::Error>(HasSubstr("body_module must not be null")));
  auto empty_op_mod = std::make_shared<ContextedModule>(
      MakeMlirContext(), mlir::OwningOpRef<mlir::ModuleOp>());
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, empty_op_mod, body); },
      ThrowsMessage<c10::Error>(HasSubstr("cond_module must not be null")));

  // Unsupported module attributes (discardable and inherent DLTI), non-func
  // top-level ops, bodiless helper declarations, and self-reference to @main.
  const std::shared_ptr<ContextedModule> attr_cond = CreateModule(R"mlir(
    module attributes {mhlo.frontend_attributes = {}} {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, attr_cond, body); },
      ThrowsMessage<c10::NotImplementedError>(HasSubstr(
          "cond_module with module attributes is not yet supported")));
  const std::shared_ptr<ContextedModule> dlti_cond =
      CreateModule(kBasicCondMlir);
  dlti_cond->get().setDltiAttr(mlir::UnitAttr::get(&dlti_cond->context()));
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, dlti_cond, body); },
      ThrowsMessage<c10::NotImplementedError>(HasSubstr(
          "cond_module with module attributes is not yet supported")));

  const std::shared_ptr<ContextedModule> nested_mod = CreateModule(R"mlir(
    module {
      module @meta {}
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, nested_mod, body); },
      ThrowsMessage<c10::Error>(
          HasSubstr("cond_module top-level helper operations must be defined "
                    "functions")));

  const std::shared_ptr<ContextedModule> helper_decl_cond = CreateModule(R"mlir(
    module {
      func.func private @decl() -> tensor<i1>
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %p = func.call @decl() : () -> tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, helper_decl_cond, body);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("cond_module top-level helper operations must be defined "
                    "functions")));

  const std::shared_ptr<ContextedModule> self_ref_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %p = func.call @main(%i, %x) : (tensor<i32>, tensor<2x3xf32>) -> tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, self_ref_cond, body); },
      ThrowsMessage<c10::Error>(HasSubstr("cond_module must not reference")));

  // Missing, declaration-only, multi-block, and non-return terminator @main.
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, CreateModule("module {}"),
                                       body);
      },
      ThrowsMessage<c10::Error>(HasSubstr("cond_module must define a @main")));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling(
            {i, x}, {},
            CreateModule("module { func.func private @main(%i: tensor<i32>, "
                         "%x: tensor<2x3xf32>) -> tensor<i1> }"),
            body);
      },
      ThrowsMessage<c10::Error>(HasSubstr("cond_module must define a @main")));
  const std::shared_ptr<ContextedModule> multi_block_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      ^bb1:
        %q = stablehlo.constant dense<true> : tensor<i1>
        return %q : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, multi_block_cond, body);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected cond_module @main to have 1 block, got 2")));

  const std::shared_ptr<ContextedModule> non_return_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1> {
        ub.unreachable
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, non_return_cond, body);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("cond_module @main must end with a return terminator")));
}

TEST_F(DispatchWhileLoopTest, RejectsInvalidMainSignatures) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);

  // Unsupported @main function, argument, and result attributes.
  const std::shared_ptr<ContextedModule> func_attr_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i1>
          attributes {mhlo.frontend_attributes = {}} {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, func_attr_cond, body); },
      ThrowsMessage<c10::NotImplementedError>(
          HasSubstr("cond_module @main attributes are not yet supported")));
  const std::shared_ptr<ContextedModule> func_dlti_cond =
      CreateModule(kBasicCondMlir);
  func_dlti_cond->get().lookupSymbol<mlir::func::FuncOp>("main").setDltiAttr(
      mlir::UnitAttr::get(&func_dlti_cond->context()));
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, func_dlti_cond, body); },
      ThrowsMessage<c10::NotImplementedError>(
          HasSubstr("cond_module @main attributes are not yet supported")));

  const std::shared_ptr<ContextedModule> arg_attr_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>,
                      %x: tensor<2x3xf32> {mhlo.memory_kind = "pinned_host"})
          -> (tensor<i32>, tensor<2x3xf32>) {
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, cond, arg_attr_body); },
      ThrowsMessage<c10::NotImplementedError>(HasSubstr(
          "body_module @main argument 1 attributes are not yet supported")));
  const std::shared_ptr<ContextedModule> mixed_arg_attr_body =
      CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>,
                      %x: tensor<2x3xf32> {jax.buffer_donor = true,
                                           mhlo.memory_kind = "pinned_host"})
          -> (tensor<i32>, tensor<2x3xf32>) {
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, cond, mixed_arg_attr_body);
      },
      ThrowsMessage<c10::NotImplementedError>(HasSubstr(
          "body_module @main argument 1 attributes are not yet supported")));

  const std::shared_ptr<ContextedModule> res_attr_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>)
          -> (tensor<i32>, tensor<2x3xf32> {mhlo.memory_kind = "pinned_host"}) {
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, cond, res_attr_body); },
      ThrowsMessage<c10::NotImplementedError>(
          HasSubstr("body_module @main result 1 attributes are not yet "
                    "supported")));

  // Argument count mismatch (singular FormatCount).
  EXPECT_THAT([&] { CallWhileLoopWithErrorHandling({i}, {}, cond, body); },
              ThrowsMessage<c10::Error>(HasSubstr(
                  "expected cond_module @main to take 1 argument, got 2")));

  // Non-0D-bool cond result and wrong cond result count.
  const std::shared_ptr<ContextedModule> non_bool_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i32> {
        return %i : tensor<i32>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, non_bool_cond, body); },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected cond_module @main result to be 0D bool tensor, got 0D "
          "int32 tensor with shape []")));

  const std::shared_ptr<ContextedModule> rank1_bool_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<1xi1> {
        %p = stablehlo.constant dense<[true]> : tensor<1xi1>
        return %p : tensor<1xi1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, rank1_bool_cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected cond_module @main result to be 0D bool tensor, got 1D bool "
          "tensor with shape [1]")));

  const std::shared_ptr<ContextedModule> non_tensor_res_cond =
      CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> i1 {
        %p = arith.constant false
        return %p : i1
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, non_tensor_res_cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected cond_module @main result to be 0D bool tensor, got "
          "non-tensor type")));

  const std::shared_ptr<ContextedModule> unranked_res_cond =
      CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<*xi1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        %u = tensor.cast %p : tensor<i1> to tensor<*xi1>
        return %u : tensor<*xi1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, unranked_res_cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected cond_module @main result to be 0D bool tensor, got "
          "unranked bool tensor")));

  const std::shared_ptr<ContextedModule> encoded_res_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>)
          -> tensor<i1, #stablehlo.type_extensions<bounds = []>> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        %e = builtin.unrealized_conversion_cast %p
            : tensor<i1> to tensor<i1, #stablehlo.type_extensions<bounds = []>>
        return %e : tensor<i1, #stablehlo.type_extensions<bounds = []>>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, encoded_res_cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected cond_module @main result to be 0D bool tensor, got 0D bool "
          "tensor with shape [] and encoding")));

  const std::shared_ptr<ContextedModule> two_res_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i1>, tensor<i1>) {
        %p = stablehlo.constant dense<true> : tensor<i1>
        return %p, %p : tensor<i1>, tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, two_res_cond, body); },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected cond_module @main to return 1 result, got 2")));

  const std::shared_ptr<ContextedModule> index_res_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<index> {
        %c = arith.constant dense<0> : tensor<index>
        return %c : tensor<index>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, index_res_cond, body); },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected cond_module @main result to be 0D bool tensor, "
                    "got 0D unsupported dtype tensor with shape []")));

  const std::shared_ptr<ContextedModule> ui1_result_cond = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<ui1> {
        %p = builtin.unrealized_conversion_cast %i : tensor<i32> to tensor<ui1>
        return %p : tensor<ui1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, ui1_result_cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected cond_module @main result to be 0D bool tensor, got 0D "
          "non-canonical bool tensor with shape []")));

  // Carry result count and type mismatches.
  const std::shared_ptr<ContextedModule> short_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> tensor<i32> {
        return %i : tensor<i32>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, x}, {}, cond, short_body); },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected body_module @main to return 2 results, got 1")));

  const std::shared_ptr<ContextedModule> mismatched_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>) -> (tensor<i32>, tensor<2x3xi32>) {
        %c = stablehlo.constant dense<0> : tensor<2x3xi32>
        return %i, %c : tensor<i32>, tensor<2x3xi32>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, cond, mismatched_body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected body_module @main result 1 to be 2D float32 tensor with "
          "shape [2, 3], got 2D int32 tensor with shape [2, 3]")));

  // Single-carry body result count mismatch (singular FormatCount).
  const std::shared_ptr<ContextedModule> single_arg_cond = CreateModule(R"mlir(
    module {
      func.func @main(%x: tensor<2x3xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> two_res_single_body =
      CreateModule(R"mlir(
    module {
      func.func @main(%x: tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>) {
        return %x, %x : tensor<2x3xf32>, tensor<2x3xf32>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({x}, {}, single_arg_cond,
                                       two_res_single_body);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected body_module @main to return 1 result, got 2")));
}

TEST_F(DispatchWhileLoopTest, RejectsInvalidDeviceAndPinnedHostInputs) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const at::Tensor cpu_t = at::zeros({2, 3});
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);
  const std::shared_ptr<ContextedModule> cond_3arg = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, %extra: tensor<2x3xf32>)
          -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> body_3arg = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<2x3xf32>, %extra: tensor<2x3xf32>)
          -> (tensor<i32>, tensor<2x3xf32>) {
        return %i, %x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir");

  // Undefined, CPU, out-of-range TPU device indices, mixed TPU device indices,
  // and pinned_host inputs across carries and additional_inputs.
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({at::Tensor(), x}, {}, cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr("tensor is undefined")));
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, cpu_t}, {}, cond, body); },
      ThrowsMessage<c10::Error>(HasSubstr("expected tensor to be on tpu")));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {cpu_t}, cond_3arg, body_3arg);
      },
      ThrowsMessage<c10::Error>(HasSubstr("expected tensor to be on tpu")));

  auto make_bad_device_tensor = [&x](const c10::DeviceIndex idx) {
    c10::Storage bad_storage(
        c10::Storage::use_byte_size_t(), /*size_bytes=*/0,
        c10::DataPtr(nullptr, c10::Device(GetPrivateUse1DeviceType(), idx)),
        /*allocator=*/nullptr, /*resizable=*/false);
    return at::Tensor(c10::make_intrusive<c10::TensorImpl>(
        std::move(bad_storage),
        c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), x.dtype()));
  };
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({make_bad_device_tensor(-1), x}, {},
                                       cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(absl::StrCat(
          "expected tensor device index in [0, ", kMaxDevices, "), got -1"))));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, make_bad_device_tensor(kMaxDevices)},
                                       {}, cond, body);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr(absl::StrCat("expected tensor device index in [0, ",
                                 kMaxDevices, "), got ", kMaxDevices))));

  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef dev1_x_buf,
                          DeviceBufferList::CreatePendingExecution(
                              Shape({2, 3}, mlir::ElementType::F32),
                              /*device_index=*/1, /*stream_id=*/0));
  const at::Tensor dev1_x = MakeTensor(std::move(dev1_x_buf));
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, dev1_x}, {}, cond, body); },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected all inputs to be on the same device, got tpu:0 and "
          "tpu:1")));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {dev1_x}, cond_3arg, body_3arg);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected all inputs to be on the same device, got tpu:0 and "
          "tpu:1")));

  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef pinned_x_buf,
      DeviceBufferList::CreatePlaceholder({2, 3}, mlir::ElementType::F32,
                                          /*is_pinned_host=*/true));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, MakeTensor(std::move(pinned_x_buf))},
                                       {}, cond, body);
      },
      ThrowsMessage<c10::NotImplementedError>(HasSubstr(
          "pinned host tensors are not supported as while_loop inputs")));
}

TEST_F(DispatchWhileLoopTest, RejectsInputTypeAndDynamicShapeMismatches) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);

  // Matching 1-arg body for isolating 1-arg cond input validation errors.
  const std::shared_ptr<ContextedModule> single_f32_body = CreateModule(R"mlir(
    module {
      func.func @main(%x: tensor<2x3xf32>) -> tensor<2x3xf32> {
        return %x : tensor<2x3xf32>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> single_i32_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>) -> tensor<i32> {
        return %i : tensor<i32>
      }
    }
  )mlir");

  // Input tensor shape and dtype mismatches on cond_module and body_module.
  const at::Tensor wrong_x = MakePlaceholder({4, 5}, mlir::ElementType::F32);
  EXPECT_THAT(
      [&] { CallWhileLoopWithErrorHandling({i, wrong_x}, {}, cond, body); },
      ThrowsMessage<c10::Error>(
          HasSubstr("failed to validate cond_module input 1: expected 2D "
                    "float32 tensor with shape [2, 3], got 2D float32 tensor "
                    "with shape [4, 5]")));
  const at::Tensor wrong_dtype_x =
      MakePlaceholder({2, 3}, mlir::ElementType::I32);
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, wrong_dtype_x}, {}, cond, body);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("failed to validate cond_module input 1: expected 2D "
                    "float32 tensor with shape [2, 3], got 2D int32 tensor "
                    "with shape [2, 3]")));

  const std::shared_ptr<ContextedModule> wrong_input_body = CreateModule(R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %x: tensor<4x5xf32>)
          -> (tensor<i32>, tensor<4x5xf32>) {
        return %i, %x : tensor<i32>, tensor<4x5xf32>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, x}, {}, cond, wrong_input_body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "failed to validate body_module input 1: expected 2D float32 tensor "
          "with shape [4, 5], got 2D float32 tensor with shape [2, 3]")));

  // Unranked and non-tensor parameter types in MLIR signature rejected.
  const std::shared_ptr<ContextedModule> unranked_cond = CreateModule(R"mlir(
    module {
      func.func @main(%x: tensor<*xf32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({x}, {}, unranked_cond, single_f32_body);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected unranked float32 tensor, got 2D float32 tensor "
                    "with shape [2, 3]")));
  const std::shared_ptr<ContextedModule> non_tensor_cond = CreateModule(R"mlir(
    module {
      func.func @main(%n: i32) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i}, {}, non_tensor_cond,
                                       single_i32_body);
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected non-tensor type, got 0D int32 tensor with "
                    "shape []")));

  // Encoded static tensor in MLIR signature rejected.
  const std::shared_ptr<ContextedModule> encoded_cond = CreateModule(R"mlir(
    module {
      func.func @main(%x: tensor<2x3xf32, #stablehlo.type_extensions<bounds = [?, ?]>>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({x}, {}, encoded_cond, single_f32_body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected 2D float32 tensor with shape [2, 3] and encoding, got 2D "
          "float32 tensor with shape [2, 3]")));

  // FP6 element type without a PyTorch ScalarType mapping formats cleanly
  // instead of aborting.
  const std::shared_ptr<ContextedModule> fp6_cond = CreateModule(R"mlir(
    module {
      func.func @main(%x: tensor<2x3xf6E2M3FN>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({x}, {}, fp6_cond, single_f32_body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "failed to validate cond_module input 0: expected 2D f6E2M3FN "
          "tensor with shape [2, 3], got 2D float32 tensor with shape "
          "[2, 3]")));

  // Unsupported element type (complex<f16>) does not leak raw StableHLO names
  // into ErrorFormatChecker.
  const std::shared_ptr<ContextedModule> unsupported_elem_cond =
      CreateModule(R"mlir(
    module {
      func.func @main(%x: tensor<2x3xcomplex<f16>>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({x}, {}, unsupported_elem_cond,
                                       single_f32_body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "failed to validate cond_module input 0: expected 2D "
          "unsupported dtype tensor with shape [2, 3], got 2D float32 "
          "tensor with shape [2, 3]")));

  // Non-canonical integer element types (si32 input) are rejected at dispatch
  // time.
  const at::Tensor u32 = MakePlaceholder({}, mlir::ElementType::UI32);
  const std::shared_ptr<ContextedModule> signed_int_cond = CreateModule(R"mlir(
    module {
      func.func @main(%u: tensor<si32>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> single_u32_body = CreateModule(R"mlir(
    module {
      func.func @main(%u: tensor<ui32>) -> tensor<ui32> {
        return %u : tensor<ui32>
      }
    }
  )mlir");
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({u32}, {}, signed_int_cond,
                                       single_u32_body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "failed to validate cond_module input 0: expected 0D non-canonical "
          "int32 tensor with shape [], got 0D uint32 tensor with shape []")));

  // Bounded-dynamic MLIR signature and runtime dynamic tensor rejected in v1.
  const std::shared_ptr<ContextedModule> dyn_cond = CreateModule(R"mlir(
    module {
      func.func @main(%x: tensor<?xf32, #stablehlo.type_extensions<bounds = [4]>>) -> tensor<i1> {
        %p = stablehlo.constant dense<false> : tensor<i1>
        return %p : tensor<i1>
      }
    }
  )mlir");
  const std::shared_ptr<ContextedModule> dyn_body = CreateModule(R"mlir(
    module {
      func.func @main(%x: tensor<?xf32, #stablehlo.type_extensions<bounds = [4]>>)
          -> tensor<?xf32, #stablehlo.type_extensions<bounds = [4]>> {
        return %x : tensor<?xf32, #stablehlo.type_extensions<bounds = [4]>>
      }
    }
  )mlir");
  const at::Tensor static_1d_x = MakePlaceholder({2}, mlir::ElementType::F32);
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({static_1d_x}, {}, dyn_cond, dyn_body);
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected 1D float32 tensor with shape [dyn] and encoding, got 1D "
          "float32 tensor with shape [2]")));

  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef dyn_2x3_buf,
      DeviceBufferList::CreatePendingExecution(
          Shape({2, 3}, mlir::ElementType::F32,
                {BoundedDynamicDimension{
                    .dimension = 0, .lower_bound = 2, .upper_bound = 4}}),
          /*device_index=*/0, /*stream_id=*/0));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling({i, MakeTensor(std::move(dyn_2x3_buf))},
                                       {}, cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr("got dynamic shape")));

  Shape on_device_dyn_shape({2, 3}, mlir::ElementType::F32);
  on_device_dyn_shape.set_on_device_shape_is_dynamic(true);
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef on_device_dyn_buf,
      DeviceBufferList::CreatePendingExecution(
          std::move(on_device_dyn_shape), /*device_index=*/0, /*stream_id=*/0));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling(
            {i, MakeTensor(std::move(on_device_dyn_buf))}, {}, cond, body);
      },
      ThrowsMessage<c10::Error>(HasSubstr("got dynamic shape")));
}

TEST_F(DispatchWhileLoopTest,
       HasDynamicShapeWithoutMaterializingChecksBaseAndDeferredGraph) {
  const at::Tensor static_x = MakePlaceholder({4}, mlir::ElementType::F32);
  EXPECT_THAT(HasDynamicShapeWithoutMaterializing(static_x),
              IsOkAndHolds(false));

  // Dynamic dimensions on the base buffer are found through a strided view,
  // and a dynamic on-device shape is found directly.
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef dyn_buf,
      DeviceBufferList::CreatePendingExecution(
          Shape({2, 3}, mlir::ElementType::F32,
                {BoundedDynamicDimension{
                    .dimension = 0, .lower_bound = 2, .upper_bound = 4}}),
          /*device_index=*/0, /*stream_id=*/0));
  const at::Tensor dyn_base = MakeTensor(std::move(dyn_buf));
  at::Tensor dyn_view(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(dyn_base.storage()),
      c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), dyn_base.dtype()));
  dyn_view.unsafeGetTensorImpl()->set_sizes_and_strides(
      c10::IntArrayRef({3, 2}), c10::IntArrayRef({1, 3}));
  EXPECT_THAT(HasDynamicShapeWithoutMaterializing(dyn_view),
              IsOkAndHolds(true));
  Shape on_device_dyn_shape({4}, mlir::ElementType::F32);
  on_device_dyn_shape.set_on_device_shape_is_dynamic(true);
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef on_device_dyn_buf,
      DeviceBufferList::CreatePendingExecution(
          std::move(on_device_dyn_shape), /*device_index=*/0, /*stream_id=*/0));
  EXPECT_THAT(HasDynamicShapeWithoutMaterializing(
                  MakeTensor(std::move(on_device_dyn_buf))),
              IsOkAndHolds(true));

  // Deferred ops that lower to bounded dynamic tensors are found through
  // downstream deferred ops, while static deferred graphs stay static,
  // including `kDynamicSlice`, which lowers to a static
  // `stablehlo.dynamic_slice`.
  const auto make_deferred =
      [](const OpName op_name,
         const at::Tensor& input) -> absl::StatusOr<at::Tensor> {
    ScopedPythonContextCapturer capturer(op_name);
    auto op_builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> inputs)
        -> absl::StatusOr<DynamicMlirOpResults> {
      return DynamicMlirOpResults{inputs[0]};
    };
    TT_ASSIGN_OR_RETURN(DeviceBufferRef input_buf, GetBuffer(input));
    TT_ASSIGN_OR_RETURN(
        const std::vector<DeviceBufferRef> outputs,
        internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
            .op_name = op_name,
            .op_builder = std::move(op_builder),
            .op_param_cache_keys = OpParamCacheKeys::Empty(),
            .inputs = {std::move(input_buf)},
            .output_shapes = {Shape({4}, mlir::ElementType::F32)},
        }));
    return MakeTensor(outputs[0]);
  };
  for (const OpName static_op :
       {OpName::kCustomKernel, OpName::kDynamicSlice}) {
    SCOPED_TRACE(static_op);
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor static_out,
                            make_deferred(static_op, static_x));
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor static_chain,
                            make_deferred(OpName::kCustomKernel, static_out));
    EXPECT_THAT(HasDynamicShapeWithoutMaterializing(static_chain),
                IsOkAndHolds(false));
  }
  for (const OpName dynamic_op :
       {OpName::kDynamicArange, OpName::kDynamicBroadcast,
        OpName::kDynamicReshape, OpName::kPadRealToStatic,
        OpName::kSetDimensionLogicalSize}) {
    SCOPED_TRACE(dynamic_op);
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor dynamic_out,
                            make_deferred(dynamic_op, static_x));
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor consumer,
                            make_deferred(OpName::kCustomKernel, dynamic_out));
    EXPECT_THAT(HasDynamicShapeWithoutMaterializing(consumer),
                IsOkAndHolds(true));
  }
}

TEST_F(DispatchWhileLoopTest,
       RejectsPendingMaterializationBoundedDynamicProducer) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor static_x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);

  auto make_deferred_2x3 =
      [](const OpName op_name,
         const at::Tensor& input) -> absl::StatusOr<at::Tensor> {
    ScopedPythonContextCapturer capturer(op_name);
    auto op_builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> inputs)
        -> absl::StatusOr<DynamicMlirOpResults> {
      return DynamicMlirOpResults{inputs[0]};
    };
    TT_ASSIGN_OR_RETURN(DeviceBufferRef input_buf, GetBuffer(input));
    TT_ASSIGN_OR_RETURN(
        const std::vector<DeviceBufferRef> outputs,
        internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
            .op_name = op_name,
            .op_builder = std::move(op_builder),
            .op_param_cache_keys = OpParamCacheKeys::Empty(),
            .inputs = {std::move(input_buf)},
            .output_shapes = {Shape({2, 3}, mlir::ElementType::F32)},
        }));
    return MakeTensor(outputs[0]);
  };

  for (const OpName dynamic_op :
       {OpName::kSetDimensionLogicalSize, OpName::kPadRealToStatic}) {
    SCOPED_TRACE(dynamic_op);
    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor dyn_out,
                            make_deferred_2x3(dynamic_op, static_x));
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef dyn_buf, GetBuffer(dyn_out));
    ASSERT_EQ(dyn_buf.device_buffer_list()->SetAsPendingMaterialization(),
              absl::OkStatus());
    ASSERT_TRUE(dyn_buf.deferred_op() == nullptr);
    ASSERT_EQ(dyn_buf.known_device_shape(), nullptr);

    EXPECT_THAT(HasDynamicShapeWithoutMaterializing(dyn_out),
                IsOkAndHolds(true));
    EXPECT_THAT(
        [&] { CallWhileLoopWithErrorHandling({i, dyn_out}, {}, cond, body); },
        ThrowsMessage<c10::Error>(HasSubstr("got dynamic shape")));

    TT_ASSERT_OK_AND_ASSIGN(const at::Tensor consumer,
                            make_deferred_2x3(OpName::kCustomKernel, dyn_out));
    EXPECT_THAT(HasDynamicShapeWithoutMaterializing(consumer),
                IsOkAndHolds(true));
    EXPECT_THAT(
        [&] { CallWhileLoopWithErrorHandling({i, consumer}, {}, cond, body); },
        ThrowsMessage<c10::Error>(HasSubstr("got dynamic shape")));
  }
}

TEST_F(DispatchWhileLoopTest, RejectsMismatchedLoweredOperandTypeInOpBuilder) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::vector<at::Tensor> results = PyCreateWhileLoopOp(
      {i, x}, /*additional_inputs=*/{}, CreateModule(kBasicCondMlir),
      CreateModule(kBasicBodyMlir));
  ASSERT_EQ(results.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(results[0]));

  // Simulate an intermediate tensor whose Shape had static dimensions at
  // dispatch time but lowers to a bounded-dynamic RankedTensorType in
  // op_builder.
  std::unique_ptr<mlir::MLIRContext> context = MakeMlirContext();
  mlir::ModuleBuilder builder(*context);
  mlir::MlirOp i_op = MakeConstant(
      builder, 0, mlir::getElementType(*context, mlir::ElementType::I32), {});
  mlir::MlirOp x_static = MakeConstant(
      builder, 0, mlir::getElementType(*context, mlir::ElementType::F32),
      {2, 3});
  mlir::MlirOp dyn_size =
      MakeScalarConstant(builder, 2, builder.getOpBuilder().getI32Type());
  mlir::SmallVector<mlir::MlirOp> barrier =
      mlir::stablehlo::OptimizationBarrier(builder, {dyn_size});
  mlir::MlirOp x_dyn =
      mlir::stablehlo::SetDimensionSize(x_static, barrier[0], /*dimension=*/0);

  llvm::SmallVector<mlir::MlirOp> mlir_inputs{i_op, x_dyn};
  absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> lowered =
      b0.deferred_op()->op_builder()(builder, absl::MakeSpan(mlir_inputs));
  EXPECT_THAT(lowered.status(),
              StatusIs(error::kInternal,
                       HasSubstr("expected cond_module input 1 to be 2D "
                                 "float32 tensor with shape [2, 3], got 2D "
                                 "float32 tensor with shape [dyn, 3] and "
                                 "encoding")));
  // Verify the returned status also passes ErrorFormatChecker.
  EXPECT_THAT(
      [&] {
        RunWithApiErrorHandling("create_while_loop_op", [&lowered]() -> int {
          TT_THROW_IF_ERROR(lowered.status());
          return 0;
        });
      },
      ThrowsMessage<c10::Error>(
          HasSubstr("expected cond_module input 1 to be 2D float32 tensor with "
                    "shape [2, 3], got 2D float32 tensor with shape [dyn, 3] "
                    "and encoding")));
  // No partial WhileOp should be left in the module when lowering fails.
  mlir::OwningOpRef<mlir::ModuleOp> built = builder.build();
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*built)));
  EXPECT_THAT(DebugString(*built), Not(HasSubstr("stablehlo.while")));
}

TEST_F(DispatchWhileLoopTest, RejectsMismatchedBufferDeviceIndex) {
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);

  // `i_dev1` lives on device 1 (both tensor metadata and buffer), while
  // `mismatched_x` reports tensor device `tpu:1` backed by a device-0 buffer.
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef i_buf_dev1,
      DeviceBufferList::CreatePendingExecution(
          Shape({}, mlir::ElementType::I32), /*device_index=*/1,
          /*stream_id=*/0));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef x_buf_dev0,
                          DeviceBufferList::CreatePlaceholder(
                              Dimensions({2, 3}), mlir::ElementType::F32));
  const at::Tensor i_dev1 = MakeTensor(std::move(i_buf_dev1));
  const at::Tensor mismatched_x =
      MakeTensor(std::move(x_buf_dev0), /*device_idx=*/1);
  ASSERT_EQ(i_dev1.device().index(), 1);
  ASSERT_EQ(mismatched_x.device().index(), 1);

  ASSERT_EQ(GetCurrentDeviceIndex(), 0);
  EXPECT_THAT(
      [&] {
        RunWithApiErrorHandling("create_while_loop_op", [&]() {
          return PyCreateWhileLoopOp({i_dev1, mismatched_x},
                                     /*additional_inputs=*/{}, cond, body);
        });
      },
      ThrowsMessage<c10::Error>(HasSubstr(
          "expected input 1 buffer device to match tensor device tpu:1, "
          "got tpu:0")));
  EXPECT_EQ(GetCurrentDeviceIndex(), 0);
}

TEST_F(DispatchWhileLoopTest,
       AcceptsLastDimPackedFloat4CarryAndRejectsNonLastDimPacked) {
  auto make_fp4_cond = [](const std::string_view tensor_type) {
    return absl::StrCat(R"mlir(
      module {
        func.func @main(%i: tensor<i32>, %x: )mlir",
                        tensor_type, R"mlir() -> tensor<i1> {
          %limit = stablehlo.constant dense<3> : tensor<i32>
          %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
          return %pred : tensor<i1>
        }
      }
    )mlir");
  };
  auto make_fp4_body = [](const std::string_view tensor_type) {
    return absl::StrCat(R"mlir(
      module {
        func.func @main(%i: tensor<i32>, %x: )mlir",
                        tensor_type, R"mlir() -> (tensor<i32>, )mlir",
                        tensor_type, R"mlir() {
          %one = stablehlo.constant dense<1> : tensor<i32>
          %next_i = stablehlo.add %i, %one : tensor<i32>
          return %next_i, %x : tensor<i32>, )mlir",
                        tensor_type, R"mlir(
        }
      }
    )mlir");
  };

  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);

  // Positive control: contiguous last-dim-packed FP4 carry `(2, 3)` has
  // buffer dims `{2, 6}` and round-trips to PyTorch shape `(2, 3)`.
  const at::Tensor valid_fp4 =
      MakePlaceholder({2, 6}, mlir::ElementType::F4E2M1FN);
  ASSERT_THAT(valid_fp4.sizes(), ElementsAre(2, 3));
  const std::vector<at::Tensor> ok_results =
      PyCreateWhileLoopOp({i, valid_fp4}, /*additional_inputs=*/{},
                          CreateModule(make_fp4_cond("tensor<2x6xf4E2M1FN>")),
                          CreateModule(make_fp4_body("tensor<2x6xf4E2M1FN>")));
  ASSERT_EQ(ok_results.size(), 2);
  EXPECT_EQ(ok_results[1].scalar_type(), valid_fp4.scalar_type());
  EXPECT_THAT(ok_results[1].sizes(), ElementsAre(2, 3));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ok_buf,
                          GetBuffer(ok_results[1]));
  EXPECT_THAT(ok_buf.shape().dimensions(), ElementsAre(2, 6));
  const LoweringResults lowered_ok =
      LowerToModule({i, valid_fp4}, ok_buf.deferred_op().get());
  ASSERT_THAT(lowered_ok.results, IsOk());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered_ok.module)));

  auto make_strided_view = [](const at::Tensor& base,
                              const c10::IntArrayRef sizes,
                              const c10::IntArrayRef strides) {
    at::Tensor view(c10::make_intrusive<c10::TensorImpl>(
        c10::Storage(base.storage()),
        c10::DispatchKeySet(c10::DispatchKey::PrivateUse1), base.dtype()));
    view.unsafeGetTensorImpl()->set_sizes_and_strides(sizes, strides);
    return view;
  };

  // Odd last dimension: `(3, 2).t()` has PyTorch shape `(2, 3)`, strides
  // `(1, 2)`, and packed dim 0 -> buffer `{4, 3}`; must be rejected rather
  // than aborting in `MakeTensor`.
  const at::Tensor odd_last_fp4 = make_strided_view(
      MakePlaceholder({3, 4}, mlir::ElementType::F4E2M1FN), {2, 3}, {1, 2});
  ASSERT_THAT(odd_last_fp4.sizes(), ElementsAre(2, 3));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling(
            {i, odd_last_fp4}, {},
            CreateModule(make_fp4_cond("tensor<4x3xf4E2M1FN>")),
            CreateModule(make_fp4_body("tensor<4x3xf4E2M1FN>")));
      },
      ThrowsMessage<c10::Error>(HasSubstr("packed along the last dimension")));

  // Contiguous view packed on dim 0: `(3, 1).t()` has PyTorch shape `(1, 3)`,
  // strides `(1, 1)`, and buffer `{2, 3}`; must also be rejected cleanly.
  const at::Tensor contig_dim0_fp4 = make_strided_view(
      MakePlaceholder({3, 2}, mlir::ElementType::F4E2M1FN), {1, 3}, {1, 1});
  ASSERT_TRUE(contig_dim0_fp4.is_contiguous());
  ASSERT_THAT(contig_dim0_fp4.sizes(), ElementsAre(1, 3));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling(
            {i, contig_dim0_fp4}, {},
            CreateModule(make_fp4_cond("tensor<2x3xf4E2M1FN>")),
            CreateModule(make_fp4_body("tensor<2x3xf4E2M1FN>")));
      },
      ThrowsMessage<c10::Error>(HasSubstr("packed along the last dimension")));

  // Even last dimension: `(2, 4).t()` has PyTorch shape `(4, 2)`, strides
  // `(1, 4)`, and packed dim 0 -> buffer `{8, 2}`; must be rejected rather
  // than silently returning `(8, 1)`.
  const at::Tensor even_last_fp4 = make_strided_view(
      MakePlaceholder({2, 8}, mlir::ElementType::F4E2M1FN), {4, 2}, {1, 4});
  ASSERT_THAT(even_last_fp4.sizes(), ElementsAre(4, 2));
  EXPECT_THAT(
      [&] {
        CallWhileLoopWithErrorHandling(
            {i, even_last_fp4}, {},
            CreateModule(make_fp4_cond("tensor<8x2xf4E2M1FN>")),
            CreateModule(make_fp4_body("tensor<8x2xf4E2M1FN>")));
      },
      ThrowsMessage<c10::Error>(HasSubstr("packed along the last dimension")));
}

TEST_F(DispatchWhileLoopTest, StackChunkBasicLoweringAndOutputShapes) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  Shape x_shape({2, 3}, mlir::ElementType::F32);
  x_shape.set_layout(CustomLayout{.minor_to_major = {0, 1}});
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef x_buf,
      DeviceBufferList::CreatePendingExecution(std::move(x_shape),
                                               /*device_index=*/0,
                                               /*stream_id=*/0));
  const at::Tensor x = MakeTensor(std::move(x_buf));
  const at::Tensor limit = MakePlaceholder({}, mlir::ElementType::I32);

  constexpr std::string_view kPreExistingHelper = R"mlir(
    module {
      func.func private @helper(%a: tensor<4xf32>) -> tensor<4xf32> {
        return %a : tensor<4xf32>
      }
    }
  )mlir";
  constexpr std::string_view kCondLoc = R"mlir(
    module {
      func.func private @helper(%a: tensor<i32>, %b: tensor<i32>) -> tensor<i1> {
        %p = stablehlo.compare LT, %a, %b : (tensor<i32>, tensor<i32>) -> tensor<i1> loc("stack_cond.py":12:1)
        return %p : tensor<i1>
      }
      func.func @main(%i: tensor<i32> {jax.buffer_donor = true},
                      %x: tensor<2x3xf32> {jax.buffer_donor = true},
                      %lim: tensor<i32>) -> tensor<i1> {
        %pred = func.call @helper(%i, %lim) : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kBodyLoc = R"mlir(
    module {
      func.func @main(%i: tensor<i32> {jax.buffer_donor = true},
                      %x: tensor<2x3xf32> {jax.buffer_donor = true},
                      %lim: tensor<i32>) -> (tensor<i32>, tensor<2x3xf32>) {
        %one_i = stablehlo.constant dense<1> : tensor<i32>
        %one_f = stablehlo.constant dense<1.0> : tensor<2x3xf32>
        %next_i = stablehlo.add %i, %one_i : tensor<i32>
        %next_x = stablehlo.add %x, %one_f : tensor<2x3xf32> loc("stack_body.py":24:1)
        return %next_i, %next_x : tensor<i32>, tensor<2x3xf32>
      }
    }
  )mlir";

  const std::vector<at::Tensor> results = PyCreateWhileLoopStackChunkOp(
      {i, x}, /*additional_inputs=*/{limit}, CreateModule(kCondLoc),
      CreateModule(kBodyLoc), /*max_steps=*/8, /*num_stacked_carries=*/2);
  // [executed_steps, has_more, final_i, final_x, stack_i, stack_x].
  ASSERT_EQ(results.size(), 6);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef steps_buf,
                          GetBuffer(results[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef has_more_buf,
                          GetBuffer(results[1]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_i_buf,
                          GetBuffer(results[2]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_x_buf,
                          GetBuffer(results[3]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef stack_i_buf,
                          GetBuffer(results[4]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef stack_x_buf,
                          GetBuffer(results[5]));

  // Stack-chunk mode never donates carry buffers.
  EXPECT_TRUE(steps_buf.deferred_op()->donated_indices().empty());
  EXPECT_TRUE(steps_buf.shape().dimensions().empty());
  EXPECT_EQ(steps_buf.shape().dtype(), mlir::ElementType::I32);
  EXPECT_TRUE(has_more_buf.shape().dimensions().empty());
  EXPECT_EQ(has_more_buf.shape().dtype(), mlir::ElementType::PRED);
  EXPECT_TRUE(out_i_buf.shape().dimensions().empty());
  EXPECT_EQ(out_i_buf.shape().dtype(), mlir::ElementType::I32);
  EXPECT_THAT(out_x_buf.shape().dimensions(), ElementsAre(2, 3));
  EXPECT_EQ(out_x_buf.shape().dtype(), mlir::ElementType::F32);
  EXPECT_FALSE(out_x_buf.shape().layout().has_value());
  EXPECT_THAT(stack_i_buf.shape().dimensions(), ElementsAre(8));
  EXPECT_EQ(stack_i_buf.shape().dtype(), mlir::ElementType::I32);
  EXPECT_THAT(stack_x_buf.shape().dimensions(), ElementsAre(8, 2, 3));
  EXPECT_EQ(stack_x_buf.shape().dtype(), mlir::ElementType::F32);
  EXPECT_FALSE(stack_x_buf.shape().layout().has_value());

  const LoweringResults lowered = LowerToModule(
      {i, x, limit}, steps_buf.deferred_op().get(), kPreExistingHelper);
  ASSERT_THAT(lowered.results, IsOk());
  ASSERT_EQ(lowered.results->size(), 6);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));

  int while_count = 0;
  int if_count = 0;
  int dus_count = 0;
  int call_count = 0;
  mlir::ModuleOp mod = *lowered.module;
  mod.walk([&](mlir::Operation* op) {
    if (auto w = mlir::dyn_cast<mlir::stablehlo::WhileOp>(op)) {
      ++while_count;
      // State tuple: (step, i, x, stack_i, stack_x).
      EXPECT_EQ(w.getNumOperands(), 5);
      EXPECT_EQ(w.getNumResults(), 5);
    } else if (mlir::isa<mlir::stablehlo::IfOp>(op)) {
      ++if_count;
    } else if (mlir::isa<mlir::stablehlo::DynamicUpdateSliceOp>(op)) {
      ++dus_count;
    } else if (mlir::isa<mlir::func::CallOp>(op)) {
      ++call_count;
    }
  });
  EXPECT_EQ(while_count, 1);
  // One `stablehlo.if(step < max_steps)` in while.cond + one trailing
  // `stablehlo.if(executed_steps == max_steps)` for `has_more`.
  EXPECT_EQ(if_count, 2);
  EXPECT_EQ(dus_count, 2);
  EXPECT_EQ(call_count, 2);

  // Full Traversal::BuildMlirModule exercises InlinerPass and preserves
  // cond/body locations.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<Traversal> traversal,
      Traversal::Create({steps_buf, has_more_buf, out_i_buf, out_x_buf,
                         stack_i_buf, stack_x_buf}));
  std::unique_ptr<mlir::MLIRContext> ctx = MakeMlirContext();
  TT_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> built_mod,
                          traversal->BuildMlirModule(*ctx));
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*built_mod)));
  const std::string mlir_with_locs =
      DebugString(*built_mod, DebugStringOptions::kEnableDebugInfo);
  EXPECT_THAT(mlir_with_locs, HasSubstr("stablehlo.while"));
  EXPECT_THAT(mlir_with_locs, HasSubstr("stablehlo.if"));
  EXPECT_THAT(mlir_with_locs, HasSubstr("stack_cond.py"));
  EXPECT_THAT(mlir_with_locs, HasSubstr("stack_body.py"));
}

TEST_F(DispatchWhileLoopTest, StackChunkSubsetCarriesAndZeroElementCarry) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor empty = MakePlaceholder({0, 3}, mlir::ElementType::F32);
  const at::Tensor rng = MakePlaceholder({2}, mlir::ElementType::UI32);

  constexpr std::string_view kCond3 = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %z: tensor<0x3xf32>, %rng: tensor<2xui32>) -> tensor<i1> {
        %limit = stablehlo.constant dense<4> : tensor<i32>
        %pred = stablehlo.compare LT, %i, %limit : (tensor<i32>, tensor<i32>) -> tensor<i1>
        return %pred : tensor<i1>
      }
    }
  )mlir";
  constexpr std::string_view kBody3 = R"mlir(
    module {
      func.func @main(%i: tensor<i32>, %z: tensor<0x3xf32>, %rng: tensor<2xui32>)
          -> (tensor<i32>, tensor<0x3xf32>, tensor<2xui32>) {
        %one = stablehlo.constant dense<1> : tensor<i32>
        %ni = stablehlo.add %i, %one : tensor<i32>
        return %ni, %z, %rng : tensor<i32>, tensor<0x3xf32>, tensor<2xui32>
      }
    }
  )mlir";

  // Only the first 2 carries (i, empty) are stacked; tail `rng` carry is not.
  const std::vector<at::Tensor> results = PyCreateWhileLoopStackChunkOp(
      {i, empty, rng}, /*additional_inputs=*/{}, CreateModule(kCond3),
      CreateModule(kBody3), /*max_steps=*/4, /*num_stacked_carries=*/2);
  // [executed_steps, has_more, out_i, out_empty, out_rng, stack_i, stack_empty]
  ASSERT_EQ(results.size(), 7);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef b0, GetBuffer(results[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_rng, GetBuffer(results[4]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef stack_empty,
                          GetBuffer(results[6]));
  EXPECT_THAT(out_rng.shape().dimensions(), ElementsAre(2));
  EXPECT_EQ(out_rng.shape().dtype(), mlir::ElementType::UI32);
  EXPECT_THAT(stack_empty.shape().dimensions(), ElementsAre(4, 0, 3));

  const LoweringResults lowered =
      LowerToModule({i, empty, rng}, b0.deferred_op().get());
  ASSERT_THAT(lowered.results, IsOk());
  ASSERT_EQ(lowered.results->size(), 7);
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));

  int dus_count = 0;
  mlir::ModuleOp mod = *lowered.module;
  mod.walk(
      [&dus_count](mlir::stablehlo::DynamicUpdateSliceOp) { ++dus_count; });
  // Only carry 0 (`i`) gets a `dynamic_update_slice`; zero-element carry 1
  // skips it and unstacked tail carry 2 has no stack buffer.
  EXPECT_EQ(dus_count, 1);
}

TEST_F(DispatchWhileLoopTest,
       StackChunkCacheKeysDifferentiateMaxStepsAndNumStackedCarries) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);

  const std::vector<at::Tensor> r_4_2 = PyCreateWhileLoopStackChunkOp(
      {i, x}, {}, CreateModule(kBasicCondMlir), CreateModule(kBasicBodyMlir),
      /*max_steps=*/4, /*num_stacked_carries=*/2);
  const std::vector<at::Tensor> r_8_2 = PyCreateWhileLoopStackChunkOp(
      {i, x}, {}, CreateModule(kBasicCondMlir), CreateModule(kBasicBodyMlir),
      /*max_steps=*/8, /*num_stacked_carries=*/2);
  const std::vector<at::Tensor> r_4_1 = PyCreateWhileLoopStackChunkOp(
      {i, x}, {}, CreateModule(kBasicCondMlir), CreateModule(kBasicBodyMlir),
      /*max_steps=*/4, /*num_stacked_carries=*/1);
  const std::vector<at::Tensor> r_4_2_repeat = PyCreateWhileLoopStackChunkOp(
      {i, x}, {}, CreateModule(kBasicCondMlir), CreateModule(kBasicBodyMlir),
      /*max_steps=*/4, /*num_stacked_carries=*/2);

  const OpParamCacheKeys k_4_2 = GetCacheKeys(r_4_2[0]);
  const OpParamCacheKeys k_8_2 = GetCacheKeys(r_8_2[0]);
  const OpParamCacheKeys k_4_1 = GetCacheKeys(r_4_1[0]);
  const OpParamCacheKeys k_4_2_repeat = GetCacheKeys(r_4_2_repeat[0]);

  EXPECT_THAT(k_4_2_repeat, ElementsAreArray(k_4_2.begin(), k_4_2.end()));
  EXPECT_THAT(k_8_2, Not(ElementsAreArray(k_4_2.begin(), k_4_2.end())));
  EXPECT_THAT(k_4_1, Not(ElementsAreArray(k_4_2.begin(), k_4_2.end())));
}

TEST_F(DispatchWhileLoopTest, StackChunkRejectsInvalidParameters) {
  const at::Tensor i = MakePlaceholder({}, mlir::ElementType::I32);
  const at::Tensor x = MakePlaceholder({2, 3}, mlir::ElementType::F32);
  const std::shared_ptr<ContextedModule> cond = CreateModule(kBasicCondMlir);
  const std::shared_ptr<ContextedModule> body = CreateModule(kBasicBodyMlir);
  constexpr int64_t kMaxStepsOverflow =
      static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1;

  struct Case {
    int64_t max_steps;
    int64_t num_stacked_carries;
    std::string_view expected_substr;
  };
  for (const Case& c : {
           Case{0, 2, "expected max_steps in [1,"},
           Case{kMaxStepsOverflow, 2, "expected max_steps in [1,"},
           Case{4, 0, "expected num_stacked_carries in [1, 2], got 0"},
           Case{4, 3, "expected num_stacked_carries in [1, 2], got 3"},
       }) {
    EXPECT_THAT(
        [&] {
          RunWithApiErrorHandling("create_while_loop_stack_chunk_op",
                                  &PyCreateWhileLoopStackChunkOp,
                                  std::vector<at::Tensor>{i, x},
                                  std::vector<at::Tensor>{}, cond, body,
                                  c.max_steps, c.num_stacked_carries);
        },
        ThrowsMessage<c10::Error>(HasSubstr(c.expected_substr)));
  }
}

}  // namespace
}  // namespace torch_tpu
