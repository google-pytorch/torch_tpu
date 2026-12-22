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

#include "csrc/internal/compile/dispatch_scan.h"

#include <cstdint>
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
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "c10/util/ArrayRef.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_test_utils.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/device_assignment.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/traversal.h"
#include "csrc/internal/compile/compiled_mode.h"
#include "csrc/ops/mlir_test_helper.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/ops/scan_builder.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/raw_ostream.h"
#include "mlir/Dialect/Func/IR/FuncDialect.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OperationSupport.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "stablehlo/dialect/ChloOps.h"
#include "stablehlo/dialect/StablehloOps.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "xla/mlir/utils/error_util.h"

namespace torch_tpu {
namespace {

using absl_testing::StatusIs;
using testing::ElementsAre;
using ::testing::ElementsAreArray;
using testing::HasSubstr;
using ::testing::Not;

// Basic MLIR step-function: next_carry = carry + x, output = carry + x.
//
// mlir signature:
//   func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>)
//       -> (tensor<1xi32>, tensor<1xi32>)
static constexpr std::string_view kAddStepMlir = R"mlir(
  module {
    func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
      %0 = stablehlo.add %x, %carry : tensor<1xi32>
      return %0, %0 : tensor<1xi32>, tensor<1xi32>
    }
  }
)mlir";

// MLIR step-function that calls a private helper instead of doing the work
// inline. Cloning @main copies the call but not the helper, so this is the
// fixture that fails without ImportStepFunctionCallees.
//
// mlir signature:
//   func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>)
//       -> (tensor<1xi32>, tensor<1xi32>)
static constexpr std::string_view kCalleeStepMlir = R"mlir(
  module {
    func.func private @scan_body_add(%a: tensor<1xi32>, %b: tensor<1xi32>) -> tensor<1xi32> {
      %0 = stablehlo.add %a, %b : tensor<1xi32>
      return %0 : tensor<1xi32>
    }
    func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
      %0 = func.call @scan_body_add(%x, %carry) : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi32>
      return %0, %0 : tensor<1xi32>, tensor<1xi32>
    }
  }
)mlir";

// MLIR step-function with a two-deep helper chain: @main calls
// @scan_body_outer, which calls @scan_body_inner. Both must be renamed before
// either is cloned, or the copy of @scan_body_outer calls the old name.
//
// mlir signature:
//   func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>)
//       -> (tensor<1xi32>, tensor<1xi32>)
static constexpr std::string_view kNestedCalleeStepMlir = R"mlir(
  module {
    func.func private @scan_body_inner(%a: tensor<1xi32>, %b: tensor<1xi32>) -> tensor<1xi32> {
      %0 = stablehlo.add %a, %b : tensor<1xi32>
      return %0 : tensor<1xi32>
    }
    func.func private @scan_body_outer(%a: tensor<1xi32>, %b: tensor<1xi32>) -> tensor<1xi32> {
      %0 = func.call @scan_body_inner(%a, %b) : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi32>
      return %0 : tensor<1xi32>
    }
    func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
      %0 = func.call @scan_body_outer(%x, %carry) : (tensor<1xi32>, tensor<1xi32>) -> tensor<1xi32>
      return %0, %0 : tensor<1xi32>, tensor<1xi32>
    }
  }
)mlir";

// MLIR step-function with multiple carries (%c1, %c2) and a single input slice
// (%x): next_c1 = c1 + x, next_c2 = c2 + x, output = c1 + x.
//
// mlir signature:
//   func.func @main(%c1: tensor<1xi32>, %c2: tensor<1xi32>, %x: tensor<1xi32>)
//       -> (tensor<1xi32>, tensor<1xi32>, tensor<1xi32>)
static constexpr std::string_view kMultiCarryAddStepMlir = R"mlir(
  module {
    func.func @main(%c1: tensor<1xi32>, %c2: tensor<1xi32>, %x: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>, tensor<1xi32>) {
      %0 = stablehlo.add %x, %c1 : tensor<1xi32>
      %1 = stablehlo.add %x, %c2 : tensor<1xi32>
      return %0, %1, %0 : tensor<1xi32>, tensor<1xi32>, tensor<1xi32>
    }
  }
)mlir";

// MLIR step-function with a carry (%carry), a scannable input slice (%x), and a
// loop-invariant static input (%static_v):
// next_carry = carry + x + static_v, output = carry + x + static_v.
//
// mlir signature:
//   func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>, %static_v:
//   tensor<1xi32>)
//       -> (tensor<1xi32>, tensor<1xi32>)
static constexpr std::string_view kStaticInputAddStepMlir = R"mlir(
  module {
    func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>, %static_v: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
      %0 = stablehlo.add %x, %carry : tensor<1xi32>
      %1 = stablehlo.add %0, %static_v : tensor<1xi32>
      return %1, %1 : tensor<1xi32>, tensor<1xi32>
    }
  }
)mlir";

// MLIR step-function with a carry (%carry) and two scannable input slices (%x1,
// %x2): next_carry = carry + x1 + x2, output = carry + x1 + x2.
//
// mlir signature:
//   func.func @main(%carry: tensor<1xi32>, %x1: tensor<1xi32>, %x2:
//   tensor<1xi32>)
//       -> (tensor<1xi32>, tensor<1xi32>)
static constexpr std::string_view kMultiScannedInputsStepMlir = R"mlir(
  module {
    func.func @main(%carry: tensor<1xi32>, %x1: tensor<1xi32>, %x2: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
      %0 = stablehlo.add %carry, %x1 : tensor<1xi32>
      %1 = stablehlo.add %0, %x2 : tensor<1xi32>
      return %1, %1 : tensor<1xi32>, tensor<1xi32>
    }
  }
)mlir";

// Invalid MLIR step-function module that lacks a '@main' function (has
// '@step_fn' instead).
// computation: next_carry = carry + x, output = carry + x.
//
// mlir signature:
//   func.func @step_fn(%carry: tensor<1xi32>, %x: tensor<1xi32>)
//       -> (tensor<1xi32>, tensor<1xi32>)
static constexpr std::string_view kNoMainStepMlir = R"mlir(
  module {
    func.func @step_fn(%carry: tensor<1xi32>, %x: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
      %0 = stablehlo.add %x, %carry : tensor<1xi32>
      return %0, %0 : tensor<1xi32>, tensor<1xi32>
    }
  }
)mlir";

// Step-function module that takes only a carry input and no scannable inputs:
// next_carry = carry.
//
// mlir signature:
//   func.func @main(%carry: tensor<1xi32>) -> (tensor<1xi32>)
static constexpr std::string_view kEmptyInputsStepMlir = R"mlir(
  module {
    func.func @main(%carry: tensor<1xi32>) -> (tensor<1xi32>) {
      return %carry : tensor<1xi32>
    }
  }
)mlir";

// MLIR step-function module that takes a 2D carry and an input slice (both
// shape [3]): next_carry = carry + x, output = carry + x.
//
// mlir signature:
//   func.func @main(%carry: tensor<3xi32>, %x: tensor<3xi32>)
//       -> (tensor<3xi32>, tensor<3xi32>)
static constexpr std::string_view kAddStep2DMlir = R"mlir(
  module {
    func.func @main(%carry: tensor<3xi32>, %x: tensor<3xi32>) -> (tensor<3xi32>, tensor<3xi32>) {
      %0 = stablehlo.add %x, %carry : tensor<3xi32>
      return %0, %0 : tensor<3xi32>, tensor<3xi32>
    }
  }
)mlir";

class DispatchScanTest : public testing::Test {
 protected:
  const ScopedEagerMode eager_mode_{EagerMode::kInternalCompileFxGraph};

  std::shared_ptr<ContextedModule> CreateBodyModule(std::string_view mlir_src) {
    auto context = std::make_unique<mlir::MLIRContext>();
    context->loadDialect<mlir::stablehlo::StablehloDialect>();
    context->loadDialect<mlir::func::FuncDialect>();
    mlir::OwningOpRef<mlir::ModuleOp> module_op =
        mlir::parseSourceString<mlir::ModuleOp>(mlir_src, context.get());
    EXPECT_TRUE(module_op);
    return std::make_shared<ContextedModule>(std::move(context),
                                             std::move(module_op));
  }

  struct Standard1DInputs {
    at::Tensor input;         // UNINITIALIZED_TENSOR_OK
    at::Tensor carry;         // UNINITIALIZED_TENSOR_OK
    at::Tensor dummy_output;  // UNINITIALIZED_TENSOR_OK
    std::shared_ptr<ContextedModule> body_module;
  };

  Standard1DInputs GetStandard1DInputs(
      std::string_view mlir_src = kAddStepMlir) {
    return {.input = MakePlaceholderI32({4, 1}),
            .carry = MakePlaceholderI32({1}),
            .dummy_output = MakePlaceholderI32({4, 1}),
            .body_module = CreateBodyModule(mlir_src)};
  }

  at::Tensor MakePlaceholderI32(Dimensions dimensions) {
    const auto placeholder_or =
        DeviceBufferList::CreatePlaceholder(dimensions, mlir::ElementType::I32);
    ABSL_CHECK(placeholder_or.ok()) << placeholder_or.status();
    return MakeTensor(*placeholder_or);
  }

  mlir::RankedTensorType GetTensorType(const at::Tensor& t,
                                       mlir::MLIRContext& context) {
    const auto buffer_or = GetBuffer(t);
    ABSL_CHECK(buffer_or.ok()) << buffer_or.status();
    const DeviceBufferRef buffer = *buffer_or;
    const mlir::Type element_type =
        mlir::getElementType(context, buffer.shape().dtype());
    return mlir::RankedTensorType::get(buffer.shape().dimensions(),
                                       element_type);
  }

  struct LoweringResults {
    absl::StatusOr<mlir::SmallVector<mlir::MlirOp>> results_or;
    std::unique_ptr<mlir::MLIRContext> context;
    mlir::OwningOpRef<mlir::ModuleOp> module;
  };

  LoweringResults LowerToMlir(DeferredOp* deferred_op,
                              absl::Span<const at::Tensor> inputs) {
    auto context = std::make_unique<mlir::MLIRContext>();
    context->loadDialect<mlir::chlo::ChloDialect>();
    context->loadDialect<mlir::stablehlo::StablehloDialect>();
    context->loadDialect<mlir::func::FuncDialect>();
    mlir::ModuleBuilder builder(*context);

    llvm::SmallVector<mlir::MlirOp> mlir_inputs;
    mlir_inputs.reserve(inputs.size());
    // Lowering only requires shape and type metadata to build the StableHLO
    // loop structure and verify type safety. Therefore, we translate each
    // eager PyTorch tensor into a mock StableHLO ConstantOp initialized with
    // dummy zero values of the exact same shape and type.
    for (const at::Tensor& t : inputs) {
      const mlir::RankedTensorType ranked_tensor_type =
          GetTensorType(t, builder.getContext());
      const mlir::DenseElementsAttr attr =
          mlir::makeConstant(0, ranked_tensor_type);
      mlir_inputs.push_back(builder.create<mlir::stablehlo::ConstantOp>(attr));
    }

    auto results_or =
        deferred_op->op_builder()(builder, absl::MakeSpan(mlir_inputs));

    return LoweringResults{
        .results_or = std::move(results_or),
        .context = std::move(context),
        .module = builder.build(),
    };
  }

  // Expects the deferred ops producing `lhs_results[output_buffer_index]` and
  // `rhs_results[output_buffer_index]` to have identical op param cache keys.
  void ExpectSameCacheKeys(const std::vector<at::Tensor>& lhs_results,
                           const std::vector<at::Tensor>& rhs_results,
                           int64_t output_buffer_index) {
    ASSERT_LT(output_buffer_index, static_cast<int64_t>(lhs_results.size()));
    ASSERT_LT(output_buffer_index, static_cast<int64_t>(rhs_results.size()));
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef lhs_buffer,
                            GetBuffer(lhs_results[output_buffer_index]));
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef rhs_buffer,
                            GetBuffer(rhs_results[output_buffer_index]));
    const std::shared_ptr<DeferredOp> lhs_op = lhs_buffer.deferred_op();
    const std::shared_ptr<DeferredOp> rhs_op = rhs_buffer.deferred_op();
    ASSERT_TRUE(lhs_op != nullptr);
    ASSERT_TRUE(rhs_op != nullptr);
    const OpParamCacheKeys& lhs_keys = lhs_op->op_param_cache_keys();
    EXPECT_THAT(rhs_op->op_param_cache_keys(),
                testing::ElementsAreArray(lhs_keys.begin(), lhs_keys.end()));
  }

  void LowerAndVerify(const std::vector<at::Tensor>& results,
                      absl::Span<const at::Tensor> input_tensors,
                      int64_t expected_results_size,
                      int64_t output_buffer_index = 1,
                      std::string* lowered_mlir_out = nullptr,
                      bool print_locations = false) {
    ASSERT_EQ(results.size(), expected_results_size);
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef outputs_buf,
                            GetBuffer(results[output_buffer_index]));
    const std::shared_ptr<DeferredOp> deferred_op = outputs_buf.deferred_op();
    ASSERT_TRUE(deferred_op != nullptr);

    const LoweringResults lowered =
        LowerToMlir(deferred_op.get(), input_tensors);
    ASSERT_TRUE(lowered.results_or.ok());
    EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));

    if (lowered_mlir_out != nullptr) {
      llvm::raw_string_ostream os(*lowered_mlir_out);
      mlir::OpPrintingFlags flags;
      if (print_locations) flags.enableDebugInfo();
      lowered.module.get().print(os, flags);
    }
  }
};

TEST_F(DispatchScanTest, With1D) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs();

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 2);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef carry_buf,
                          GetBuffer(results[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef outputs_buf,
                          GetBuffer(results[1]));

  EXPECT_THAT(carry_buf.shape().dimensions(), ElementsAre(1));
  EXPECT_THAT(outputs_buf.shape().dimensions(), ElementsAre(4, 1));

  SCOPED_TRACE("With1D");
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule ctx_mod,
      ExtractMlirFromGraph({carry_init, input}, {results[0], results[1]},
                           /*use_stablehlo_bounds=*/false));
  EXPECT_EQ(CountAllocateBuffers(ctx_mod.get()), 0);
  TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                          GetSingleWhileOp(ctx_mod.get()));
  EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(while_op, /*slot=*/2, {4, 1}));
}

TEST_F(DispatchScanTest, WithZeroLengthAndSingleElementAccumulatorAllocation) {
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAddStepMlir);
  const at::Tensor carry_init = MakePlaceholderI32({1});

  {
    const at::Tensor zero_input = MakePlaceholderI32({0, 1});
    const at::Tensor zero_dummy_output = MakePlaceholderI32({0, 1});
    for (const ScanDirection direction :
         {ScanDirection::kForward, ScanDirection::kReverse}) {
      const std::vector<at::Tensor> results =
          PyCreateScanOp({carry_init}, {zero_input}, body_module, direction,
                         {zero_dummy_output}, /*num_scan_inputs=*/1);
      ASSERT_EQ(results.size(), 2);

      TT_ASSERT_OK_AND_ASSIGN(
          ContextedModule ctx_mod,
          ExtractMlirFromGraph({carry_init, zero_input},
                               {results[0], results[1]},
                               /*use_stablehlo_bounds=*/false));
      EXPECT_EQ(CountAllocateBuffers(ctx_mod.get()), 0);
      int while_count = 0;
      ctx_mod.get().walk([&](mlir::stablehlo::WhileOp) { ++while_count; });
      EXPECT_EQ(while_count, 0);

      auto main_func = ctx_mod.get().lookupSymbol<mlir::func::FuncOp>("main");
      ASSERT_TRUE(main_func);
      mlir::Operation* const ret_op = main_func.front().getTerminator();
      ASSERT_EQ(ret_op->getNumOperands(), 2U);
      auto cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
          ret_op->getOperand(1).getDefiningOp());
      ASSERT_TRUE(cst);
      EXPECT_THAT(mlir::cast<mlir::RankedTensorType>(cst.getType()).getShape(),
                  ElementsAre(0, 1));
    }
  }

  {
    const at::Tensor single_input = MakePlaceholderI32({1, 1});
    const at::Tensor single_dummy_output = MakePlaceholderI32({1, 1});
    for (const ScanDirection direction :
         {ScanDirection::kForward, ScanDirection::kReverse}) {
      const std::vector<at::Tensor> results =
          PyCreateScanOp({carry_init}, {single_input}, body_module, direction,
                         {single_dummy_output}, /*num_scan_inputs=*/1);
      ASSERT_EQ(results.size(), 2);

      TT_ASSERT_OK_AND_ASSIGN(
          ContextedModule ctx_mod,
          ExtractMlirFromGraph({carry_init, single_input},
                               {results[0], results[1]},
                               /*use_stablehlo_bounds=*/false));
      TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                              GetSingleWhileOp(ctx_mod.get()));
      if (direction == ScanDirection::kReverse) {
        EXPECT_GE(CountAllocateBuffers(ctx_mod.get()), 1);
        EXPECT_TRUE(
            VerifyWhileSlotUsesAllocateBuffer(while_op, /*slot=*/2, {1, 1}));
      } else {
        EXPECT_EQ(CountAllocateBuffers(ctx_mod.get()), 0);
        EXPECT_TRUE(
            VerifyWhileSlotIsZeroInitialized(while_op, /*slot=*/2, {1, 1}));
      }
    }
  }
}

TEST_F(DispatchScanTest, StepFunctionCalleeIsImported) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs(kCalleeStepMlir);

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 2);

  SCOPED_TRACE("StepFunctionCalleeIsImported");
  std::string lowered_mlir;
  LowerAndVerify(results, {carry_init, input}, /*expected_results_size=*/2,
                 /*output_buffer_index=*/1, &lowered_mlir);

  // Check the definition came with the call, so the call is not a dangling
  // reference.
  EXPECT_THAT(lowered_mlir, HasSubstr("func.call @scan_body_add"));
  EXPECT_THAT(lowered_mlir, HasSubstr("func.func private @scan_body_add"));
}

TEST_F(DispatchScanTest, NestedStepFunctionCalleesAreImported) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs(kNestedCalleeStepMlir);

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 2);

  SCOPED_TRACE("NestedStepFunctionCalleesAreImported");
  std::string lowered_mlir;
  LowerAndVerify(results, {carry_init, input}, /*expected_results_size=*/2,
                 /*output_buffer_index=*/1, &lowered_mlir);

  EXPECT_THAT(lowered_mlir, HasSubstr("func.func private @scan_body_outer"));
  EXPECT_THAT(lowered_mlir, HasSubstr("func.func private @scan_body_inner"));
  // No `func.` prefix: MLIR elides it inside a `func.func` body, where `func`
  // is the default dialect. The `_0` is the rename the import does before
  // cloning, so matching it pins the nested call to the imported callee.
  EXPECT_THAT(lowered_mlir, HasSubstr("call @scan_body_inner_0"));
}

TEST_F(DispatchScanTest, With2D) {
  const at::Tensor input = MakePlaceholderI32({4, 3});
  const at::Tensor carry_init = MakePlaceholderI32({3});
  const at::Tensor dummy_output = MakePlaceholderI32({4, 3});

  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAddStep2DMlir);

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef carry_buf,
                          GetBuffer(results[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef outputs_buf,
                          GetBuffer(results[1]));

  EXPECT_THAT(carry_buf.shape().dimensions(), ElementsAre(3));
  EXPECT_THAT(outputs_buf.shape().dimensions(), ElementsAre(4, 3));

  std::string lowered_mlir;
  SCOPED_TRACE("With2D");
  LowerAndVerify(results, {carry_init, input}, /*expected_results_size=*/2,
                 /*output_buffer_index=*/1, &lowered_mlir);

  // This verifies that slicing occurred unconditionally along dimension 0
  // (seq_len 4) producing slice shapes [3] and output accumulator shape [4, 3].
  EXPECT_THAT(lowered_mlir, HasSubstr("tensor<3xi32>"));
  EXPECT_THAT(lowered_mlir, HasSubstr("tensor<4x3xi32>"));
  // Should not slice features of size 4.
  EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("tensor<4xi32>")));
}

TEST_F(DispatchScanTest, WithMultiCarries) {
  const auto [input, unused_carry, dummy_output, body_module] =
      GetStandard1DInputs(kMultiCarryAddStepMlir);
  (void)unused_carry;
  const at::Tensor carry1 = MakePlaceholderI32({1});
  const at::Tensor carry2 = MakePlaceholderI32({1});

  const std::vector<at::Tensor> results =
      PyCreateScanOp({carry1, carry2}, {input}, body_module,
                     ScanDirection::kForward, {dummy_output},
                     /*num_scan_inputs=*/1);

  SCOPED_TRACE("WithMultiCarries");
  LowerAndVerify(results, {carry1, carry2, input},
                 /*expected_results_size=*/3,
                 /*output_buffer_index=*/2);
}

TEST_F(DispatchScanTest, WithStaticInputs) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs(kStaticInputAddStepMlir);
  const at::Tensor static_val = MakePlaceholderI32({1});

  const std::vector<at::Tensor> results =
      PyCreateScanOp({carry_init}, {input, static_val}, body_module,
                     ScanDirection::kForward, {dummy_output},
                     /*num_scan_inputs=*/1);

  SCOPED_TRACE("WithStaticInputs");
  LowerAndVerify(results, {carry_init, input, static_val},
                 /*expected_results_size=*/2);
}

TEST_F(DispatchScanTest, WithMultiScannedInputs) {
  const auto [input1, carry_init, dummy_output, body_module] =
      GetStandard1DInputs(kMultiScannedInputsStepMlir);
  const at::Tensor input2 = MakePlaceholderI32({4, 1});

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {input1, input2}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/2);

  SCOPED_TRACE("WithMultiScannedInputs");
  LowerAndVerify(results, {carry_init, input1, input2},
                 /*expected_results_size=*/2);
}

TEST_F(DispatchScanTest, WithReverse) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs();

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kReverse,
      {dummy_output}, /*num_scan_inputs=*/1);

  SCOPED_TRACE("WithReverse");
  LowerAndVerify(results, {carry_init, input}, /*expected_results_size=*/2);
}

TEST_F(DispatchScanTest, VerifyCacheKeys) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs();

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 2);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef outputs_buf,
                          GetBuffer(results[1]));
  const std::shared_ptr<DeferredOp> deferred_op = outputs_buf.deferred_op();
  ASSERT_TRUE(deferred_op != nullptr);

  const OpParamCacheKeys& cache_keys = deferred_op->op_param_cache_keys();
  EXPECT_THAT(
      cache_keys,
      testing::UnorderedElementsAre(
          testing::Pair("scan_direction", Fingerprint("forward")),
          testing::Pair("num_scan_inputs", 1), testing::Pair("num_carries", 1),
          testing::Pair("body_mlir", testing::_)));
}

// kAddStepMlir with a named location on the add. XLA names HLO instructions
// after these, so dropping them renames ops (e.g. Pallas kernels) in profiles.
static constexpr std::string_view kNamedAddStepMlir = R"mlir(
  module {
    func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
      %0 = stablehlo.add %x, %carry : tensor<1xi32> loc("my_named_op")
      return %0, %0 : tensor<1xi32>, tensor<1xi32>
    }
  }
)mlir";

TEST_F(DispatchScanTest, BodyOpLocationsArePreserved) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs(kNamedAddStepMlir);

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);

  std::string lowered_mlir;
  LowerAndVerify(results, {carry_init, input}, /*expected_results_size=*/2,
                 /*output_buffer_index=*/1, &lowered_mlir,
                 /*print_locations=*/true);
  EXPECT_THAT(lowered_mlir, HasSubstr("my_named_op"));
}

TEST_F(DispatchScanTest, BodyLocationsDoNotAffectCacheKeys) {
  const auto [input, carry_init, dummy_output, unnamed_body] =
      GetStandard1DInputs(kAddStepMlir);
  const std::shared_ptr<ContextedModule> named_body =
      CreateBodyModule(kNamedAddStepMlir);

  const std::vector<at::Tensor> unnamed_results = PyCreateScanOp(
      {carry_init}, {input}, unnamed_body, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  const std::vector<at::Tensor> named_results =
      PyCreateScanOp({carry_init}, {input}, named_body, ScanDirection::kForward,
                     {dummy_output}, /*num_scan_inputs=*/1);

  ExpectSameCacheKeys(unnamed_results, named_results,
                      /*output_buffer_index=*/1);
}

TEST_F(DispatchScanTest, BodyModuleSymNameDoesNotAffectCacheKeys) {
  constexpr std::string_view kSiteAStepMlir = R"mlir(
    module @tt_jit_site_a {
      func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
        %0 = stablehlo.add %x, %carry : tensor<1xi32>
        return %0, %0 : tensor<1xi32>, tensor<1xi32>
      }
    }
  )mlir";
  constexpr std::string_view kSiteBStepMlir = R"mlir(
    module @tt_jit_site_b {
      func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
        %0 = stablehlo.add %x, %carry : tensor<1xi32>
        return %0, %0 : tensor<1xi32>, tensor<1xi32>
      }
    }
  )mlir";
  const auto [input, carry_init, dummy_output, site_a_body] =
      GetStandard1DInputs(kSiteAStepMlir);
  const std::shared_ptr<ContextedModule> site_b_body =
      CreateBodyModule(kSiteBStepMlir);

  const std::vector<at::Tensor> site_a_results = PyCreateScanOp(
      {carry_init}, {input}, site_a_body, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  const std::vector<at::Tensor> site_b_results = PyCreateScanOp(
      {carry_init}, {input}, site_b_body, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  ExpectSameCacheKeys(site_a_results, site_b_results,
                      /*output_buffer_index=*/1);

  constexpr std::string_view kSiteAAssocMlir = R"mlir(
    module @tt_jit_site_a {
      func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
        %0 = stablehlo.add %lhs, %rhs : tensor<3xi32>
        return %0 : tensor<3xi32>
      }
    }
  )mlir";
  constexpr std::string_view kSiteBAssocMlir = R"mlir(
    module @tt_jit_site_b {
      func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
        %0 = stablehlo.add %lhs, %rhs : tensor<3xi32>
        return %0 : tensor<3xi32>
      }
    }
  )mlir";
  const at::Tensor assoc_input = MakePlaceholderI32({4, 3});
  const std::vector<at::Tensor> assoc_a = PyCreateAssociativeScanOp(
      {assoc_input}, CreateBodyModule(kSiteAAssocMlir), ScanDirection::kForward,
      /*dim=*/0, /*num_scan_inputs=*/1);
  const std::vector<at::Tensor> assoc_b = PyCreateAssociativeScanOp(
      {assoc_input}, CreateBodyModule(kSiteBAssocMlir), ScanDirection::kForward,
      /*dim=*/0, /*num_scan_inputs=*/1);
  ExpectSameCacheKeys(assoc_a, assoc_b, /*output_buffer_index=*/0);
}

TEST_F(DispatchScanTest, BodyContentChangesCacheKeys) {
  constexpr std::string_view kMulStepMlir = R"mlir(
    module {
      func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>) -> (tensor<1xi32>, tensor<1xi32>) {
        %0 = stablehlo.multiply %x, %carry : tensor<1xi32>
        return %0, %0 : tensor<1xi32>, tensor<1xi32>
      }
    }
  )mlir";
  const auto [input, carry_init, dummy_output, add_body] =
      GetStandard1DInputs(kAddStepMlir);
  const std::vector<at::Tensor> add_results =
      PyCreateScanOp({carry_init}, {input}, add_body, ScanDirection::kForward,
                     {dummy_output}, /*num_scan_inputs=*/1);
  const std::vector<at::Tensor> mul_results = PyCreateScanOp(
      {carry_init}, {input}, CreateBodyModule(kMulStepMlir),
      ScanDirection::kForward, {dummy_output}, /*num_scan_inputs=*/1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef add_buf,
                          GetBuffer(add_results[1]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef mul_buf,
                          GetBuffer(mul_results[1]));
  const std::shared_ptr<DeferredOp> add_op = add_buf.deferred_op();
  ASSERT_TRUE(add_op != nullptr);
  const std::shared_ptr<DeferredOp> mul_op = mul_buf.deferred_op();
  ASSERT_TRUE(mul_op != nullptr);
  const OpParamCacheKeys& add_keys = add_op->op_param_cache_keys();
  EXPECT_THAT(mul_op->op_param_cache_keys(),
              Not(ElementsAreArray(add_keys.begin(), add_keys.end())));

  constexpr std::string_view kAddCombineMlir = R"mlir(
    module {
      func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
        %0 = stablehlo.add %lhs, %rhs : tensor<3xi32>
        return %0 : tensor<3xi32>
      }
    }
  )mlir";
  constexpr std::string_view kMulCombineMlir = R"mlir(
    module {
      func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
        %0 = stablehlo.multiply %lhs, %rhs : tensor<3xi32>
        return %0 : tensor<3xi32>
      }
    }
  )mlir";
  const at::Tensor assoc_input = MakePlaceholderI32({4, 3});
  const std::vector<at::Tensor> assoc_add = PyCreateAssociativeScanOp(
      {assoc_input}, CreateBodyModule(kAddCombineMlir), ScanDirection::kForward,
      /*dim=*/0, /*num_scan_inputs=*/1);
  const std::vector<at::Tensor> assoc_mul = PyCreateAssociativeScanOp(
      {assoc_input}, CreateBodyModule(kMulCombineMlir), ScanDirection::kForward,
      /*dim=*/0, /*num_scan_inputs=*/1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef assoc_add_buf,
                          GetBuffer(assoc_add[0]));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef assoc_mul_buf,
                          GetBuffer(assoc_mul[0]));
  const std::shared_ptr<DeferredOp> assoc_add_op = assoc_add_buf.deferred_op();
  ASSERT_TRUE(assoc_add_op != nullptr);
  const std::shared_ptr<DeferredOp> assoc_mul_op = assoc_mul_buf.deferred_op();
  ASSERT_TRUE(assoc_mul_op != nullptr);
  const OpParamCacheKeys& assoc_add_keys = assoc_add_op->op_param_cache_keys();
  EXPECT_THAT(
      assoc_mul_op->op_param_cache_keys(),
      Not(ElementsAreArray(assoc_add_keys.begin(), assoc_add_keys.end())));
}

TEST_F(DispatchScanTest, CpuTensorInputsError) {
  auto params = GetStandard1DInputs();
  params.input = at::zeros({4, 1}, at::kInt);  // CPU tensor.
  const auto [input, carry_init, dummy_output, body_module] = params;

  auto create_scan_op = [carry_init, input, body_module, dummy_output] {
    PyCreateScanOp({carry_init}, {input}, body_module, ScanDirection::kForward,
                   {dummy_output}, /*num_scan_inputs=*/1);
  };
  EXPECT_THAT(create_scan_op,
              ThrowsTtError(HasSubstr("expected tensor to be on")));
}

TEST_F(DispatchScanTest, InvalidMlirModuleError) {
  auto params = GetStandard1DInputs();
  auto context = std::make_unique<mlir::MLIRContext>();
  mlir::OwningOpRef<mlir::ModuleOp> null_module;
  params.body_module = std::make_shared<ContextedModule>(
      std::move(context), std::move(null_module));
  const auto [input, carry_init, dummy_output, body_module] = params;

  auto create_scan_op = [carry_init, input, body_module, dummy_output] {
    PyCreateScanOp({carry_init}, {input}, body_module, ScanDirection::kForward,
                   {dummy_output}, /*num_scan_inputs=*/1);
  };
  EXPECT_THAT(create_scan_op, ThrowsTtError(HasSubstr("invalid body module")));
}

TEST_F(DispatchScanTest, MissingMainError) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs(kNoMainStepMlir);

  auto create_scan_op = [carry_init, input, body_module, dummy_output] {
    PyCreateScanOp({carry_init}, {input}, body_module, ScanDirection::kForward,
                   {dummy_output}, /*num_scan_inputs=*/1);
  };
  EXPECT_THAT(
      create_scan_op,
      ThrowsTtError(HasSubstr("expected 'main' function in body MLIR module")));
}

TEST_F(DispatchScanTest, EmptyInputsError) {
  const auto [unused_input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs(kEmptyInputsStepMlir);
  (void)unused_input;

  auto create_scan_op = [carry_init, body_module, dummy_output] {
    PyCreateScanOp({carry_init}, {}, body_module, ScanDirection::kForward,
                   {dummy_output}, /*num_scan_inputs=*/0);
  };
  EXPECT_THAT(create_scan_op,
              ThrowsTtError(HasSubstr("expected at least 1 input tensor")));
}

TEST_F(DispatchScanTest, MismatchedDummyOutputsError) {
  const auto [input, carry_init, unused_output, body_module] =
      GetStandard1DInputs();
  (void)unused_output;
  const at::Tensor dummy_output1 = MakePlaceholderI32({4, 1});
  const at::Tensor dummy_output2 = MakePlaceholderI32({4, 1});

  auto create_scan_op = [carry_init, input, body_module, dummy_output1,
                         dummy_output2] {
    PyCreateScanOp({carry_init}, {input}, body_module, ScanDirection::kForward,
                   {dummy_output1, dummy_output2}, /*num_scan_inputs=*/1);
  };
  EXPECT_THAT(create_scan_op,
              ThrowsTtError(HasSubstr("expected 1 dummy outputs, got 2")));
}

TEST_F(DispatchScanTest, TooFewResultsError) {
  const auto [input, unused_carry, dummy_output, body_module] =
      GetStandard1DInputs();
  (void)unused_carry;
  const at::Tensor carry1 = MakePlaceholderI32({1});
  const at::Tensor carry2 = MakePlaceholderI32({1});
  const at::Tensor carry3 = MakePlaceholderI32({1});

  auto create_scan_op = [carry1, carry2, carry3, input, body_module,
                         dummy_output] {
    PyCreateScanOp({carry1, carry2, carry3}, {input}, body_module,
                   ScanDirection::kForward, {dummy_output},
                   /*num_scan_inputs=*/1);
  };
  EXPECT_THAT(create_scan_op,
              ThrowsTtError(HasSubstr(
                  "expected step function to have at least 3 result types "
                  "(corresponding to carries), but it only has 2")));
}

TEST_F(DispatchScanTest, MismatchedInputsDuringLowering) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs();

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef outputs_buf,
                          GetBuffer(results[1]));
  const std::shared_ptr<DeferredOp> deferred_op = outputs_buf.deferred_op();

  const LoweringResults lowered = LowerToMlir(deferred_op.get(), {carry_init});
  EXPECT_THAT(
      lowered.results_or,
      StatusIs(error::kInvalidArgument, HasSubstr("expected 2 inputs, got 1")));
}

TEST_F(DispatchScanTest, DtypeMismatchError) {
  const auto [input, unused_carry, dummy_output, body_module] =
      GetStandard1DInputs();
  (void)unused_carry;

  // Create an F32 carry tensor locally to trigger dtype mismatch.
  const auto placeholder_or =
      DeviceBufferList::CreatePlaceholder({1}, mlir::ElementType::F32);
  ABSL_CHECK(placeholder_or.ok()) << placeholder_or.status();
  const at::Tensor carry_init_f32 = MakeTensor(*placeholder_or);

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init_f32}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef outputs_buf,
                          GetBuffer(results[1]));
  const std::shared_ptr<DeferredOp> deferred_op = outputs_buf.deferred_op();

  const LoweringResults lowered =
      LowerToMlir(deferred_op.get(), {carry_init_f32, input});
  EXPECT_THAT(lowered.results_or,
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected step function argument 0 to have "
                                 "type tensor of shape [1] and dtype int32, "
                                 "got tensor of shape [1] and dtype float32")));
  MaybeCheckErrorMessageFormatOrDie(lowered.results_or.status().message(),
                                    __FILE__, __LINE__, __func__);
}

struct NumScanInputsParam {
  int64_t num_scan_inputs;
  std::string_view expected_error;
};

class DispatchScanNumScanInputsTest
    : public DispatchScanTest,
      public testing::WithParamInterface<NumScanInputsParam> {};

TEST_P(DispatchScanNumScanInputsTest, InvalidNumScanInputs) {
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs();
  const NumScanInputsParam& param = GetParam();

  const int64_t num_scan_inputs = param.num_scan_inputs;
  auto create_scan_op = [carry_init, input, body_module, dummy_output,
                         num_scan_inputs] {
    PyCreateScanOp({carry_init}, {input}, body_module, ScanDirection::kForward,
                   {dummy_output}, num_scan_inputs);
  };
  EXPECT_THAT(create_scan_op, ThrowsTtError(HasSubstr(param.expected_error)));
}

INSTANTIATE_TEST_SUITE_P(
    DispatchScanTest, DispatchScanNumScanInputsTest,
    testing::Values(
        NumScanInputsParam{
            .num_scan_inputs = 0,
            .expected_error = "expected num_scan_inputs to be greater than 0"},
        NumScanInputsParam{
            .num_scan_inputs = -1,
            .expected_error = "expected num_scan_inputs to be greater than 0"},
        NumScanInputsParam{
            .num_scan_inputs = 2,
            .expected_error =
                "to be less than or equal to the number of inputs"}));

static constexpr std::string_view kAssociativeAddCombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
      %0 = stablehlo.add %lhs, %rhs : tensor<3xi32>
      return %0 : tensor<3xi32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeMulCombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
      %0 = stablehlo.multiply %lhs, %rhs : tensor<3xi32>
      return %0 : tensor<3xi32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeMaxF32CombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xf32>, %rhs: tensor<3xf32>) -> tensor<3xf32> {
      %0 = stablehlo.maximum %lhs, %rhs : tensor<3xf32>
      return %0 : tensor<3xf32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeMinF32CombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xf32>, %rhs: tensor<3xf32>) -> tensor<3xf32> {
      %0 = stablehlo.minimum %lhs, %rhs : tensor<3xf32>
      return %0 : tensor<3xf32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeMaxF8E4M3FNCombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xf8E4M3FN>, %rhs: tensor<3xf8E4M3FN>) -> tensor<3xf8E4M3FN> {
      %0 = stablehlo.maximum %lhs, %rhs : tensor<3xf8E4M3FN>
      return %0 : tensor<3xf8E4M3FN>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeMinF8E4M3FNCombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xf8E4M3FN>, %rhs: tensor<3xf8E4M3FN>) -> tensor<3xf8E4M3FN> {
      %0 = stablehlo.minimum %lhs, %rhs : tensor<3xf8E4M3FN>
      return %0 : tensor<3xf8E4M3FN>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeXorCombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
      %0 = stablehlo.xor %lhs, %rhs : tensor<3xi32>
      return %0 : tensor<3xi32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeMambaSsmCombineMlir = R"mlir(
  module {
    func.func @main(%a_l: tensor<3xi32>, %b_l: tensor<3xi32>, %a_r: tensor<3xi32>, %b_r: tensor<3xi32>) -> (tensor<3xi32>, tensor<3xi32>) {
      %0 = stablehlo.multiply %a_l, %a_r : tensor<3xi32>
      %1 = stablehlo.multiply %a_r, %b_l : tensor<3xi32>
      %2 = stablehlo.add %1, %b_r : tensor<3xi32>
      return %0, %2 : tensor<3xi32>, tensor<3xi32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeSubtractCombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
      %0 = stablehlo.subtract %lhs, %rhs : tensor<3xi32>
      return %0 : tensor<3xi32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeAffineAddCombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
      %c1 = stablehlo.constant dense<1> : tensor<3xi32>
      %0 = stablehlo.add %lhs, %rhs : tensor<3xi32>
      %1 = stablehlo.add %0, %c1 : tensor<3xi32>
      return %1 : tensor<3xi32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeAddWithStaticInputCombineMlir =
    R"mlir(
  module {
    func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>, %static: tensor<3xi32>) -> tensor<3xi32> {
      %0 = stablehlo.add %lhs, %rhs : tensor<3xi32>
      %1 = stablehlo.add %0, %static : tensor<3xi32>
      return %1 : tensor<3xi32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeAdd4DCombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<2x3x5xi32>, %rhs: tensor<2x3x5xi32>) -> tensor<2x3x5xi32> {
      %0 = stablehlo.add %lhs, %rhs : tensor<2x3x5xi32>
      return %0 : tensor<2x3x5xi32>
    }
  }
)mlir";

static constexpr std::string_view kAssociativeAndCombineMlir = R"mlir(
  module {
    func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
      %0 = stablehlo.and %lhs, %rhs : tensor<3xi32>
      return %0 : tensor<3xi32>
    }
  }
)mlir";

TEST_F(DispatchScanTest, AssociativeScanInfersIdentityAndEmitsChloScan) {
  const at::Tensor input = MakePlaceholderI32({4, 3});
  for (const std::string_view mlir_src :
       {kAssociativeAddCombineMlir, kAssociativeMulCombineMlir,
        kAssociativeXorCombineMlir}) {
    const std::shared_ptr<ContextedModule> body_module =
        CreateBodyModule(mlir_src);
    const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
        {input}, body_module, ScanDirection::kForward, /*dim=*/0,
        /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 1);

    std::string lowered_mlir;
    LowerAndVerify(results, {input}, /*expected_results_size=*/1,
                   /*output_buffer_index=*/0, &lowered_mlir);
    EXPECT_THAT(lowered_mlir, HasSubstr("chlo.scan"));
    EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("stablehlo.while")));
    EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("stablehlo.concatenate")));
  }

  const auto f32_or =
      DeviceBufferList::CreatePlaceholder({4, 3}, mlir::ElementType::F32);
  ABSL_CHECK(f32_or.ok()) << f32_or.status();
  const at::Tensor input_f32 = MakeTensor(*f32_or);
  for (const std::string_view mlir_src :
       {kAssociativeMaxF32CombineMlir, kAssociativeMinF32CombineMlir}) {
    const std::shared_ptr<ContextedModule> body_module =
        CreateBodyModule(mlir_src);
    const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
        {input_f32}, body_module, ScanDirection::kForward, /*dim=*/0,
        /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 1);

    std::string lowered_mlir;
    LowerAndVerify(results, {input_f32}, /*expected_results_size=*/1,
                   /*output_buffer_index=*/0, &lowered_mlir);
    EXPECT_THAT(lowered_mlir, HasSubstr("chlo.scan"));
    EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("stablehlo.while")));
    EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("stablehlo.concatenate")));
  }
}

TEST_F(DispatchScanTest, AssociativeScanMaxMinIdentityWithoutInfinities) {
  // f8E4M3FN has no infinities, so `maximum` and `minimum` scans start from its
  // lowest and highest finite values.
  const auto f8_or =
      DeviceBufferList::CreatePlaceholder({4, 3}, mlir::ElementType::F8E4M3FN);
  ABSL_CHECK(f8_or.ok()) << f8_or.status();
  const at::Tensor input_f8 = MakeTensor(*f8_or);
  struct IdentityCase {
    std::string_view combine_mlir;
    std::string_view identity;
  };
  for (const auto& [combine_mlir, identity] : std::vector<IdentityCase>{
           {kAssociativeMaxF8E4M3FNCombineMlir,
            "dense<-4.480000e+02> : tensor<3xf8E4M3FN>"},
           {kAssociativeMinF8E4M3FNCombineMlir,
            "dense<4.480000e+02> : tensor<3xf8E4M3FN>"},
       }) {
    const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
        {input_f8}, CreateBodyModule(combine_mlir), ScanDirection::kForward,
        /*dim=*/0, /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 1);

    std::string lowered_mlir;
    LowerAndVerify(results, {input_f8}, /*expected_results_size=*/1,
                   /*output_buffer_index=*/0, &lowered_mlir);
    EXPECT_THAT(lowered_mlir, HasSubstr("chlo.scan"));
    EXPECT_THAT(lowered_mlir, HasSubstr(identity));
  }
}

TEST_F(DispatchScanTest, AssociativeScanBodyOpLocationsArePreserved) {
  static constexpr std::string_view kNamedAddCombineMlir = R"mlir(
    module {
      func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
        %0 = stablehlo.add %lhs, %rhs : tensor<3xi32> loc("my_named_combine")
        return %0 : tensor<3xi32>
      }
    }
  )mlir";
  const at::Tensor input = MakePlaceholderI32({4, 3});
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kNamedAddCombineMlir);

  const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
      {input}, body_module, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);

  std::string lowered_mlir;
  LowerAndVerify(results, {input}, /*expected_results_size=*/1,
                 /*output_buffer_index=*/0, &lowered_mlir,
                 /*print_locations=*/true);
  EXPECT_THAT(lowered_mlir, HasSubstr("my_named_combine"));
}

TEST_F(DispatchScanTest, AssociativeScanBodyLocationsDoNotAffectCacheKeys) {
  static constexpr std::string_view kNamedAddCombineMlir = R"mlir(
    module {
      func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
        %0 = stablehlo.add %lhs, %rhs : tensor<3xi32> loc("my_named_combine")
        return %0 : tensor<3xi32>
      }
    }
  )mlir";
  const at::Tensor input = MakePlaceholderI32({4, 3});

  const std::vector<at::Tensor> unnamed_results = PyCreateAssociativeScanOp(
      {input}, CreateBodyModule(kAssociativeAddCombineMlir),
      ScanDirection::kForward, /*dim=*/0, /*num_scan_inputs=*/1);
  const std::vector<at::Tensor> named_results = PyCreateAssociativeScanOp(
      {input}, CreateBodyModule(kNamedAddCombineMlir), ScanDirection::kForward,
      /*dim=*/0, /*num_scan_inputs=*/1);

  ExpectSameCacheKeys(unnamed_results, named_results,
                      /*output_buffer_index=*/0);
}

TEST_F(DispatchScanTest, AssociativeScanMambaSsmTupleInfersIdentity) {
  const at::Tensor gates = MakePlaceholderI32({4, 3});
  const at::Tensor tokens = MakePlaceholderI32({4, 3});
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAssociativeMambaSsmCombineMlir);

  const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
      {gates, tokens}, body_module, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/2);
  ASSERT_EQ(results.size(), 2);

  std::string lowered_mlir;
  LowerAndVerify(results, {gates, tokens}, /*expected_results_size=*/2,
                 /*output_buffer_index=*/0, &lowered_mlir);
  EXPECT_THAT(lowered_mlir, HasSubstr("chlo.scan"));
  EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("stablehlo.while")));
  EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("stablehlo.concatenate")));
}

TEST_F(DispatchScanTest, AssociativeScanTier2SliceInitFallback) {
  // `subtract` has no two-sided identity, which forces Tier 2. It is not
  // associative, but this test only inspects the lowering and never executes.
  const at::Tensor input = MakePlaceholderI32({4, 3});
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAssociativeSubtractCombineMlir);

  for (const ScanDirection direction :
       {ScanDirection::kForward, ScanDirection::kReverse}) {
    const std::vector<at::Tensor> results =
        PyCreateAssociativeScanOp({input}, body_module, direction, /*dim=*/0,
                                  /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 1);

    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule ctx_mod,
        ExtractMlirFromGraph({input}, results, /*use_stablehlo_bounds=*/false));
    int chlo_scan_count = 0;
    int slice_count = 0;
    int concat_count = 0;
    ctx_mod.get().walk([&](mlir::Operation* op) {
      if (mlir::isa<mlir::chlo::ScanOp>(op)) {
        ++chlo_scan_count;
      } else if (mlir::isa<mlir::stablehlo::SliceOp>(op)) {
        ++slice_count;
      } else if (mlir::isa<mlir::stablehlo::ConcatenateOp>(op)) {
        ++concat_count;
      }
    });
    EXPECT_EQ(chlo_scan_count, 1);
    EXPECT_GE(slice_count, 1);
    EXPECT_EQ(concat_count, 1);
    // `chlo.scan` only inspects output types and must not emit
    // `AllocateBuffer`.
    EXPECT_EQ(CountAllocateBuffers(ctx_mod.get()), 0);
  }
}

TEST_F(DispatchScanTest, AssociativeScanTier2WhileFallbackWithConstants) {
  const at::Tensor input = MakePlaceholderI32({4, 3});
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAssociativeAffineAddCombineMlir);

  {
    const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
        {input}, body_module, ScanDirection::kForward, /*dim=*/0,
        /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 1);

    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule ctx_mod,
        ExtractMlirFromGraph({input}, results, /*use_stablehlo_bounds=*/false));
    EXPECT_EQ(CountAllocateBuffers(ctx_mod.get()), 0);
    TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                            GetSingleWhileOp(ctx_mod.get()));
    EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(while_op, /*slot=*/2, {3, 3}));
  }

  {
    const std::vector<at::Tensor> rev_results = PyCreateAssociativeScanOp(
        {input}, body_module, ScanDirection::kReverse, /*dim=*/0,
        /*num_scan_inputs=*/1);
    ASSERT_EQ(rev_results.size(), 1);

    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule rev_mod,
        ExtractMlirFromGraph({input}, rev_results,
                             /*use_stablehlo_bounds=*/false));
    EXPECT_GE(CountAllocateBuffers(rev_mod.get()), 1);
    TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp rev_while,
                            GetSingleWhileOp(rev_mod.get()));
    EXPECT_TRUE(
        VerifyWhileSlotUsesAllocateBuffer(rev_while, /*slot=*/2, {3, 3}));
  }
}

TEST_F(DispatchScanTest, AssociativeScanWithStaticInputsUsesWhile) {
  const at::Tensor input = MakePlaceholderI32({4, 3});
  const at::Tensor static_input = MakePlaceholderI32({3});
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAssociativeAddWithStaticInputCombineMlir);

  const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
      {input, static_input}, body_module, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 1);

  TT_ASSERT_OK_AND_ASSIGN(ContextedModule ctx_mod,
                          ExtractMlirFromGraph({input, static_input}, results,
                                               /*use_stablehlo_bounds=*/false));
  EXPECT_EQ(CountAllocateBuffers(ctx_mod.get()), 0);
  TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                          GetSingleWhileOp(ctx_mod.get()));
  EXPECT_TRUE(VerifyWhileSlotIsZeroInitialized(while_op, /*slot=*/2, {3, 3}));
}

TEST_F(DispatchScanTest,
       AssociativeScanTier2ZeroAndSingleElementRestAllocation) {
  {
    constexpr std::string_view kZeroElemAssocWithStaticCombineMlir = R"mlir(
      module {
        func.func @main(%lhs: tensor<0xi32>, %rhs: tensor<0xi32>, %static: tensor<0xi32>) -> tensor<0xi32> {
          %0 = stablehlo.add %lhs, %rhs : tensor<0xi32>
          %1 = stablehlo.add %0, %static : tensor<0xi32>
          return %1 : tensor<0xi32>
        }
      }
    )mlir";
    const at::Tensor input = MakePlaceholderI32({4, 0});
    const at::Tensor static_input = MakePlaceholderI32({0});
    const std::shared_ptr<ContextedModule> body_module =
        CreateBodyModule(kZeroElemAssocWithStaticCombineMlir);

    for (const ScanDirection direction :
         {ScanDirection::kForward, ScanDirection::kReverse}) {
      const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
          {input, static_input}, body_module, direction, /*dim=*/0,
          /*num_scan_inputs=*/1);
      ASSERT_EQ(results.size(), 1);

      TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_buf,
                              GetBuffer(results[0]));
      ASSERT_TRUE(out_buf.deferred_op() != nullptr);
      const LoweringResults lowered =
          LowerToMlir(out_buf.deferred_op().get(), {input, static_input});
      ASSERT_TRUE(lowered.results_or.ok());
      EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));
      EXPECT_EQ(CountAllocateBuffers(*lowered.module), 0);
      TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                              GetSingleWhileOp(*lowered.module));
      auto init_cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
          while_op->getOperand(2).getDefiningOp());
      ASSERT_TRUE(init_cst);
      EXPECT_THAT(
          mlir::cast<mlir::RankedTensorType>(init_cst.getType()).getShape(),
          ElementsAre(3, 0));

      TT_ASSERT_OK_AND_ASSIGN(
          ContextedModule ctx_mod,
          ExtractMlirFromGraph({input, static_input}, results,
                               /*use_stablehlo_bounds=*/false));
      EXPECT_EQ(CountAllocateBuffers(ctx_mod.get()), 0);
      int opt_while_count = 0;
      ctx_mod.get().walk([&](mlir::stablehlo::WhileOp) { ++opt_while_count; });
      EXPECT_EQ(opt_while_count, 0);
      auto main_func = ctx_mod.get().lookupSymbol<mlir::func::FuncOp>("main");
      ASSERT_TRUE(main_func);
      mlir::Operation* const ret_op = main_func.front().getTerminator();
      ASSERT_EQ(ret_op->getNumOperands(), 1U);
      auto folded_cst = mlir::dyn_cast_or_null<mlir::stablehlo::ConstantOp>(
          ret_op->getOperand(0).getDefiningOp());
      ASSERT_TRUE(folded_cst);
      EXPECT_THAT(
          mlir::cast<mlir::RankedTensorType>(folded_cst.getType()).getShape(),
          ElementsAre(4, 0));
    }
  }

  {
    constexpr std::string_view kSingleElemAssocWithStaticCombineMlir = R"mlir(
      module {
        func.func @main(%lhs: tensor<1xi32>, %rhs: tensor<1xi32>, %static: tensor<1xi32>) -> tensor<1xi32> {
          %0 = stablehlo.add %lhs, %rhs : tensor<1xi32>
          %1 = stablehlo.add %0, %static : tensor<1xi32>
          return %1 : tensor<1xi32>
        }
      }
    )mlir";
    const at::Tensor input = MakePlaceholderI32({2, 1});
    const at::Tensor static_input = MakePlaceholderI32({1});
    const std::shared_ptr<ContextedModule> body_module =
        CreateBodyModule(kSingleElemAssocWithStaticCombineMlir);

    for (const ScanDirection direction :
         {ScanDirection::kForward, ScanDirection::kReverse}) {
      const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
          {input, static_input}, body_module, direction, /*dim=*/0,
          /*num_scan_inputs=*/1);
      ASSERT_EQ(results.size(), 1);

      TT_ASSERT_OK_AND_ASSIGN(
          ContextedModule ctx_mod,
          ExtractMlirFromGraph({input, static_input}, results,
                               /*use_stablehlo_bounds=*/false));
      TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp while_op,
                              GetSingleWhileOp(ctx_mod.get()));
      if (direction == ScanDirection::kReverse) {
        EXPECT_GE(CountAllocateBuffers(ctx_mod.get()), 1);
        EXPECT_TRUE(
            VerifyWhileSlotUsesAllocateBuffer(while_op, /*slot=*/2, {1, 1}));
      } else {
        EXPECT_EQ(CountAllocateBuffers(ctx_mod.get()), 0);
        EXPECT_TRUE(
            VerifyWhileSlotIsZeroInitialized(while_op, /*slot=*/2, {1, 1}));
      }
    }
  }
}

TEST_F(DispatchScanTest, AssociativeScanUnwrapsMovedimView) {
  at::Tensor movedim_view = MakePlaceholderI32({3, 4});
  const int64_t view_sizes[] = {4, 3};
  const int64_t view_strides[] = {1, 4};
  movedim_view.unsafeGetTensorImpl()->set_sizes_and_strides(
      c10::IntArrayRef(view_sizes), c10::IntArrayRef(view_strides),
      /*storage_offset=*/0);

  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAssociativeAddCombineMlir);

  const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
      {movedim_view}, body_module, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 1);
  EXPECT_THAT(results[0].sizes(), ElementsAre(4, 3));
  EXPECT_THAT(results[0].strides(), ElementsAre(1, 4));

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef base_out_buf,
                          GetBaseBuffer(results[0]));
  EXPECT_THAT(base_out_buf.shape().dimensions(), ElementsAre(3, 4));
  const std::shared_ptr<DeferredOp> deferred_op = base_out_buf.deferred_op();
  ASSERT_TRUE(deferred_op != nullptr);

  const at::Tensor base_for_lowering = MakePlaceholderI32({3, 4});
  const LoweringResults lowered =
      LowerToMlir(deferred_op.get(), {base_for_lowering});
  ASSERT_TRUE(lowered.results_or.ok());
  EXPECT_TRUE(mlir::succeeded(mlir::verify(*lowered.module)));
  std::string lowered_mlir;
  llvm::raw_string_ostream os(lowered_mlir);
  lowered.module.get().print(os);
  EXPECT_THAT(lowered_mlir, HasSubstr("dimension=1"));
}

TEST_F(DispatchScanTest, AssociativeScanHighRankScansOriginalDim) {
  // A 4D (2, 3, 4, 5) input scanned along dim=2 lowers to a single `chlo.scan`
  // on the original shape, without reshapes.
  const at::Tensor input = MakePlaceholderI32({2, 3, 4, 5});
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAssociativeAdd4DCombineMlir);
  const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
      {input}, body_module, ScanDirection::kForward, /*dim=*/2,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 1);

  std::string lowered_mlir;
  LowerAndVerify(results, {input}, /*expected_results_size=*/1,
                 /*output_buffer_index=*/0, &lowered_mlir);
  EXPECT_THAT(lowered_mlir, HasSubstr("chlo.scan"));
  EXPECT_THAT(lowered_mlir, HasSubstr("dimension=2"));
  EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("stablehlo.reshape")));
  EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("stablehlo.concatenate")));
}

TEST_F(DispatchScanTest, AssociativeScanBitwiseAndUsesSliceInit) {
  // The AND identity (all ones) is not one of the inferred `IdentityKind`s for
  // signed integers, so AND must take the slice-init path rather than seed the
  // scan with a wrong identity.
  const at::Tensor input = MakePlaceholderI32({4, 3});
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAssociativeAndCombineMlir);
  const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
      {input}, body_module, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 1);

  std::string lowered_mlir;
  LowerAndVerify(results, {input}, /*expected_results_size=*/1,
                 /*output_buffer_index=*/0, &lowered_mlir);
  EXPECT_THAT(lowered_mlir, HasSubstr("chlo.scan"));
  EXPECT_THAT(lowered_mlir, HasSubstr("stablehlo.concatenate"));
}

TEST_F(DispatchScanTest, AssociativeScanSeqLenOneShortCircuits) {
  const at::Tensor input = MakePlaceholderI32({1, 3});
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAssociativeAddCombineMlir);

  const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
      {input}, body_module, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 1);

  std::string lowered_mlir;
  LowerAndVerify(results, {input}, /*expected_results_size=*/1,
                 /*output_buffer_index=*/0, &lowered_mlir);
  EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("chlo.scan")));
  EXPECT_THAT(lowered_mlir, testing::Not(HasSubstr("stablehlo.while")));
}

TEST_F(DispatchScanTest, AssociativeScanErrorValidation) {
  const at::Tensor input = MakePlaceholderI32({4, 3});
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAssociativeAddCombineMlir);

  EXPECT_THAT(([&] {
                PyCreateAssociativeScanOp({}, body_module,
                                          ScanDirection::kForward,
                                          /*dim=*/0, /*num_scan_inputs=*/1);
              }),
              ThrowsTtError(HasSubstr("expected at least 1 input tensor")));

  EXPECT_THAT(([&] {
                PyCreateAssociativeScanOp({input}, body_module,
                                          ScanDirection::kForward,
                                          /*dim=*/0, /*num_scan_inputs=*/0);
              }),
              ThrowsTtError(
                  HasSubstr("expected num_scan_inputs to be greater than 0")));

  EXPECT_THAT(([&] {
                PyCreateAssociativeScanOp({input, input}, body_module,
                                          ScanDirection::kForward,
                                          /*dim=*/0, /*num_scan_inputs=*/2);
              }),
              ThrowsTtError(HasSubstr(
                  "expected associative combine function to have 2 result "
                  "types, but it has 1")));

  EXPECT_THAT(
      ([&] {
        PyCreateAssociativeScanOp({input, input}, body_module,
                                  ScanDirection::kForward,
                                  /*dim=*/0, /*num_scan_inputs=*/1);
      }),
      ThrowsTtError(HasSubstr("expected associative combine function to have 3 "
                              "arguments, but it has 2")));
}

TEST_F(DispatchScanTest, AssociativeScanPropagatesExtractedDeviceAssignment) {
  const at::Tensor lhs = MakePlaceholderI32({3});
  const at::Tensor rhs = MakePlaceholderI32({3});
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef lhs_buf, GetBuffer(lhs));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef rhs_buf, GetBuffer(rhs));

  ScopedPythonContextCapturer capturer(OpName::kDistributedAllReduce);
  auto combine_builder = [](mlir::MlirBuilder& /*builder*/,
                            const absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{mlir::stablehlo::Add(inputs[0], inputs[1])};
  };
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> body_outputs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kDistributedAllReduce,
          .op_builder = std::move(combine_builder),
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {lhs_buf, rhs_buf},
          .output_shapes = {Shape({3}, mlir::ElementType::I32)},
          .device_assignment = DeviceAssignment(/*local=*/{0, 1},
                                                /*global=*/{0, 1, 2, 3}),
      }));
  ASSERT_EQ(body_outputs.size(), 1);
  const at::Tensor body_out = MakeTensor(std::move(body_outputs[0]));

  TT_ASSERT_OK_AND_ASSIGN(ContextedModule extracted_body,
                          ExtractMlirFromGraph(/*arg_tensors=*/{lhs, rhs},
                                               /*result_tensors=*/{body_out},
                                               /*use_stablehlo_bounds=*/false));
  EXPECT_THAT(extracted_body.device_assignment().local, ElementsAre(0, 1));
  EXPECT_THAT(extracted_body.device_assignment().global,
              ElementsAre(0, 1, 2, 3));
  EXPECT_FALSE(extracted_body.device_assignment().contains_pallas_kernel);

  const at::Tensor input = MakePlaceholderI32({4, 3});
  const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
      {input}, std::make_shared<ContextedModule>(std::move(extracted_body)),
      ScanDirection::kForward, /*dim=*/0, /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef scan_buf,
                          GetBuffer(results[0]));
  ASSERT_TRUE(scan_buf.deferred_op() != nullptr);
  EXPECT_THAT(scan_buf.deferred_op()->device_assignment(), ElementsAre(0, 1));
  EXPECT_THAT(scan_buf.deferred_op()->global_device_assignment(),
              ElementsAre(0, 1, 2, 3));
  EXPECT_FALSE(scan_buf.deferred_op()->contains_pallas_kernel());

  // Pallas flag propagation via extracted combine body.
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> pallas_outputs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kCustomKernel,
          .op_builder = [](mlir::MlirBuilder& /*builder*/,
                           const absl::Span<mlir::MlirOp> inputs)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{
                mlir::stablehlo::Add(inputs[0], inputs[1])};
          },
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {lhs_buf, rhs_buf},
          .output_shapes = {Shape({3}, mlir::ElementType::I32)},
          .device_assignment =
              DeviceAssignment(/*local=*/{0, 2, 1, 3},
                               /*global=*/{},
                               /*contains_pallas_kernel=*/true),
      }));
  ASSERT_EQ(pallas_outputs.size(), 1);
  const at::Tensor pallas_body_out = MakeTensor(std::move(pallas_outputs[0]));
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule extracted_pallas_body,
      ExtractMlirFromGraph(/*arg_tensors=*/{lhs, rhs},
                           /*result_tensors=*/{pallas_body_out},
                           /*use_stablehlo_bounds=*/false));
  EXPECT_THAT(extracted_pallas_body.device_assignment().local,
              ElementsAre(0, 2, 1, 3));
  EXPECT_TRUE(extracted_pallas_body.device_assignment().contains_pallas_kernel);

  const std::vector<at::Tensor> pallas_results = PyCreateAssociativeScanOp(
      {input},
      std::make_shared<ContextedModule>(std::move(extracted_pallas_body)),
      ScanDirection::kForward, /*dim=*/0, /*num_scan_inputs=*/1);
  ASSERT_EQ(pallas_results.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef pallas_scan_buf,
                          GetBuffer(pallas_results[0]));
  ASSERT_TRUE(pallas_scan_buf.deferred_op() != nullptr);
  EXPECT_THAT(pallas_scan_buf.deferred_op()->device_assignment(),
              ElementsAre(0, 2, 1, 3));
  EXPECT_TRUE(pallas_scan_buf.deferred_op()->contains_pallas_kernel());
}

TEST_F(DispatchScanTest,
       AssociativeScanOuterTraversalTilesKeysAndDetectsConflicts) {
  const at::Tensor input = MakePlaceholderI32({4, 3});
  // Subgroup collective inside the combine body + orthogonal outer subgroup op
  // tiles collectives and resolves the outer program's device assignment.
  const std::shared_ptr<ContextedModule> ag_combine = CreateBodyModule(R"mlir(
    module {
      func.func @main(%lhs: tensor<3xi32>, %rhs: tensor<3xi32>) -> tensor<3xi32> {
        %sum = stablehlo.add %lhs, %rhs : tensor<3xi32>
        %ag = "stablehlo.all_reduce"(%sum) <{
            channel_handle = #stablehlo.channel_handle<handle = 1, type = 0>,
            replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>,
            use_global_device_ids}> ({
          ^bb0(%a: tensor<i32>, %b: tensor<i32>):
            %r = stablehlo.add %a, %b : tensor<i32>
            stablehlo.return %r : tensor<i32>
        }) : (tensor<3xi32>) -> tensor<3xi32>
        return %ag : tensor<3xi32>
      }
    }
  )mlir");
  ag_combine->set_device_assignment(
      DeviceAssignment(/*local=*/{0, 1}, /*global=*/{0, 1, 2, 3}));

  const std::vector<at::Tensor> scan_01 = PyCreateAssociativeScanOp(
      {input}, ag_combine, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(scan_01.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef scan_01_buf,
                          GetBuffer(scan_01[0]));

  // Distinct DeviceAssignments produce distinct outer Traversal graph keys.
  const std::shared_ptr<ContextedModule> ag_combine_10 =
      CreateBodyModule(DebugString(ag_combine->get()));
  ag_combine_10->set_device_assignment(
      DeviceAssignment(/*local=*/{1, 0}, /*global=*/{0, 1, 2, 3}));
  const std::vector<at::Tensor> scan_10 = PyCreateAssociativeScanOp(
      {input}, ag_combine_10, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(scan_10.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef scan_10_buf,
                          GetBuffer(scan_10[0]));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> traversal_01,
                          Traversal::Create({scan_01_buf}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> traversal_10,
                          Traversal::Create({scan_10_buf}));
  EXPECT_NE(
      traversal_01->GetCacheKey(CompileOptionsKey(FingerprintType{0}), {}, {}),
      traversal_10->GetCacheKey(CompileOptionsKey(FingerprintType{0}), {}, {}));

  // Combining scan_01 ({0, 1} in {0, 1, 2, 3}) with an orthogonal op ({0, 2}
  // in {0, 2, 1, 3}) resolves the outer DA to {0, 1, 2, 3} and tiles groups.
  ScopedPythonContextCapturer capturer(OpName::kDistributedAllReduce);
  const at::Tensor ortho_rhs = MakePlaceholderI32({4, 3});
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ortho_rhs_buf,
                          GetBuffer(ortho_rhs));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> combined_outs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kDistributedAllReduce,
          .op_builder = [](mlir::MlirBuilder& /*builder*/,
                           const absl::Span<mlir::MlirOp> inputs)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{
                mlir::stablehlo::Add(inputs[0], inputs[1])};
          },
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {scan_01_buf, ortho_rhs_buf},
          .output_shapes = {Shape({4, 3}, mlir::ElementType::I32)},
          .device_assignment = DeviceAssignment(/*local=*/{0, 2},
                                                /*global=*/{0, 2, 1, 3}),
      }));
  ASSERT_EQ(combined_outs.size(), 1);
  const at::Tensor combined_out = MakeTensor(std::move(combined_outs[0]));
  TT_ASSERT_OK_AND_ASSIGN(
      ContextedModule outer_mod,
      ExtractMlirFromGraph(/*arg_tensors=*/{input, ortho_rhs},
                           /*result_tensors=*/{combined_out},
                           /*use_stablehlo_bounds=*/false));
  EXPECT_THAT(outer_mod.device_assignment().local, ElementsAre(0, 1, 2, 3));
  EXPECT_THAT(DebugString(outer_mod.get()), HasSubstr("[[0, 1], [2, 3]]"));

  // Conflicting Pallas scan + orthogonal/permuted Pallas anchor is rejected.
  const std::shared_ptr<ContextedModule> pallas_combine =
      CreateBodyModule(kAssociativeAddCombineMlir);
  pallas_combine->set_device_assignment(DeviceAssignment(
      /*local=*/{0, 1, 2, 3}, /*global=*/{}, /*contains_pallas_kernel=*/true));
  const std::vector<at::Tensor> pallas_scan = PyCreateAssociativeScanOp(
      {input}, pallas_combine, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(pallas_scan.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef pallas_scan_buf,
                          GetBuffer(pallas_scan[0]));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> conflict_outs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kCustomKernel,
          .op_builder = [](mlir::MlirBuilder& /*builder*/,
                           const absl::Span<mlir::MlirOp> inputs)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{
                mlir::stablehlo::Add(inputs[0], inputs[1])};
          },
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {pallas_scan_buf, ortho_rhs_buf},
          .output_shapes = {Shape({4, 3}, mlir::ElementType::I32)},
          .device_assignment =
              DeviceAssignment(/*local=*/{0, 2, 1, 3},
                               /*global=*/{},
                               /*contains_pallas_kernel=*/true),
      }));
  ASSERT_EQ(conflict_outs.size(), 1);
  const at::Tensor conflict_out = MakeTensor(std::move(conflict_outs[0]));
  EXPECT_THAT(
      ExtractMlirFromGraph(/*arg_tensors=*/{input, ortho_rhs},
                           /*result_tensors=*/{conflict_out},
                           /*use_stablehlo_bounds=*/false)
          .status(),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected Pallas kernels and scans in the same "
                         "program to have the same device assignment")));
}

TEST_F(DispatchScanTest, ExtractMlirFromGraphHandlesPlainAndErrorStatuses) {
  const at::Tensor lhs = MakePlaceholderI32({3});
  const at::Tensor rhs = MakePlaceholderI32({3});
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef lhs_buf, GetBuffer(lhs));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef rhs_buf, GetBuffer(rhs));

  // 1. Plain graph without collectives or Pallas propagates an empty
  // DeviceAssignment.
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> plain_outs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kAdd,
          .op_builder = [](mlir::MlirBuilder& /*builder*/,
                           const absl::Span<mlir::MlirOp> inputs)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{
                mlir::stablehlo::Add(inputs[0], inputs[1])};
          },
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {lhs_buf, rhs_buf},
          .output_shapes = {Shape({3}, mlir::ElementType::I32)},
      }));
  ASSERT_EQ(plain_outs.size(), 1);
  const at::Tensor plain_out = MakeTensor(std::move(plain_outs[0]));
  TT_ASSERT_OK_AND_ASSIGN(ContextedModule plain_mod,
                          ExtractMlirFromGraph(/*arg_tensors=*/{lhs, rhs},
                                               /*result_tensors=*/{plain_out},
                                               /*use_stablehlo_bounds=*/false));
  EXPECT_TRUE(plain_mod.device_assignment().local.empty());
  EXPECT_TRUE(plain_mod.device_assignment().global.empty());
  EXPECT_FALSE(plain_mod.device_assignment().contains_pallas_kernel);

  // 2. Empty results and failing op_builders return non-OK absl::Status.
  EXPECT_THAT(ExtractMlirFromGraph(/*arg_tensors=*/{lhs},
                                   /*result_tensors=*/{},
                                   /*use_stablehlo_bounds=*/false)
                  .status(),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("no result tensors provided")));

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> failing_outs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kAdd,
          .op_builder = [](mlir::MlirBuilder& /*builder*/,
                           const absl::Span<mlir::MlirOp> /*inputs*/)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return TT_ERROR(error::kInvalidArgument)
                   << "simulated op_builder failure";
          },
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {lhs_buf, rhs_buf},
          .output_shapes = {Shape({3}, mlir::ElementType::I32)},
      }));
  ASSERT_EQ(failing_outs.size(), 1);
  const at::Tensor failing_out = MakeTensor(std::move(failing_outs[0]));
  EXPECT_THAT(ExtractMlirFromGraph(/*arg_tensors=*/{lhs, rhs},
                                   /*result_tensors=*/{failing_out},
                                   /*use_stablehlo_bounds=*/false)
                  .status(),
              StatusIs(error::kInvalidArgument,
                       HasSubstr("simulated op_builder failure")));
}

TEST_F(DispatchScanTest, RepeatedDispatchReusesCachedModuleBytecode) {
  // 1. PyCreateScanOp reuses cached serialized bytecode across dispatches.
  const auto [input, carry_init, dummy_output, body_module] =
      GetStandard1DInputs();
  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> scan_bc_before,
      body_module->GetSerializedBytecode());
  const int64_t scan_uses_before = scan_bc_before.use_count();

  const std::vector<at::Tensor> scan_first = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  ASSERT_EQ(scan_first.size(), 2);
  EXPECT_GT(scan_bc_before.use_count(), scan_uses_before);

  const std::vector<at::Tensor> scan_repeat = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  ASSERT_EQ(scan_repeat.size(), 2);
  EXPECT_GT(scan_bc_before.use_count(), scan_uses_before + 1);

  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> scan_bc_after,
      body_module->GetSerializedBytecode());
  EXPECT_EQ(scan_bc_before.get(), scan_bc_after.get());

  // 2. PyCreateAssociativeScanOp reuses cached serialized bytecode too.
  const at::Tensor assoc_in = MakePlaceholderI32({4, 3});
  const std::shared_ptr<ContextedModule> combine_module =
      CreateBodyModule(kAssociativeAddCombineMlir);
  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> assoc_bc_before,
      combine_module->GetSerializedBytecode());
  const int64_t assoc_uses_before = assoc_bc_before.use_count();

  const std::vector<at::Tensor> assoc_first = PyCreateAssociativeScanOp(
      {assoc_in}, combine_module, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(assoc_first.size(), 1);
  EXPECT_GT(assoc_bc_before.use_count(), assoc_uses_before);

  const std::vector<at::Tensor> assoc_repeat = PyCreateAssociativeScanOp(
      {assoc_in}, combine_module, ScanDirection::kForward, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(assoc_repeat.size(), 1);
  EXPECT_GT(assoc_bc_before.use_count(), assoc_uses_before + 1);

  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> assoc_bc_after,
      combine_module->GetSerializedBytecode());
  EXPECT_EQ(assoc_bc_before.get(), assoc_bc_after.get());
}

TEST_F(DispatchScanTest, PassthroughStepOutputShapeMismatchReturnsError) {
  constexpr std::string_view kPassthroughStepMlir = R"mlir(
    module {
      func.func @main(%carry: tensor<1xi32>, %x: tensor<4xi32>)
          -> (tensor<1xi32>, tensor<4xi32>) {
        return %carry, %x : tensor<1xi32>, tensor<4xi32>
      }
    }
  )mlir";
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kPassthroughStepMlir);
  const at::Tensor carry_init = MakePlaceholderI32({1});
  const at::Tensor narrow_input = MakePlaceholderI32({3, 2});
  const at::Tensor dummy_output = MakePlaceholderI32({3, 4});

  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry_init}, {narrow_input}, body_module, ScanDirection::kForward,
      {dummy_output}, /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 2);

  const absl::Status passthrough_mismatch_status =
      ExtractMlirFromGraph({carry_init, narrow_input}, {results[0], results[1]},
                           /*use_stablehlo_bounds=*/false)
          .status();
  EXPECT_THAT(
      passthrough_mismatch_status,
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected step function argument 1 to have type")));
  MaybeCheckErrorMessageFormatOrDie(passthrough_mismatch_status.message(),
                                    __FILE__, __LINE__, __func__);

  // Verify 0-D scalar / complex type mismatches avoid raw StableHLO type
  // tokens (e.g. f32/i32) and satisfy ErrorFormatChecker.
  constexpr std::string_view kScalarMismatchStepMlir = R"mlir(
    module {
      func.func @main(%carry: tensor<f32>, %x: tensor<complex<f32>>)
          -> (tensor<f32>, tensor<complex<f32>>) {
        return %carry, %x : tensor<f32>, tensor<complex<f32>>
      }
    }
  )mlir";
  const std::shared_ptr<ContextedModule> scalar_body =
      CreateBodyModule(kScalarMismatchStepMlir);
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor scalar_carry,
                          MakePlaceholder(Shape({}, mlir::ElementType::F32),
                                          /*requires_grad=*/false));
  const at::Tensor scalar_input = MakePlaceholderI32({2});
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor scalar_dummy_out,
      MakePlaceholder(Shape({2}, mlir::ElementType::COMPLEXF32),
                      /*requires_grad=*/false));
  const std::vector<at::Tensor> scalar_results = PyCreateScanOp(
      {scalar_carry}, {scalar_input}, scalar_body, ScanDirection::kForward,
      {scalar_dummy_out}, /*num_scan_inputs=*/1);
  ASSERT_EQ(scalar_results.size(), 2);
  const absl::Status scalar_mismatch_status =
      ExtractMlirFromGraph({scalar_carry, scalar_input},
                           {scalar_results[0], scalar_results[1]},
                           /*use_stablehlo_bounds=*/false)
          .status();
  EXPECT_THAT(scalar_mismatch_status,
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected step function argument 1 to have "
                                 "type tensor of shape [] and dtype complex64, "
                                 "got tensor of shape [] and dtype int32")));
  MaybeCheckErrorMessageFormatOrDie(scalar_mismatch_status.message(), __FILE__,
                                    __LINE__, __func__);

  // Mismatched non-passthrough step function input argument must still be
  // caught pre-clone rather than slipping past post-clone output type checks.
  constexpr std::string_view kNonPassthroughMismatchStepMlir = R"mlir(
    module {
      func.func @main(%carry: tensor<1xi32>, %x: tensor<4xi32>)
          -> (tensor<1xi32>, tensor<1xi32>) {
        %c = stablehlo.constant dense<0> : tensor<1xi32>
        return %c, %c : tensor<1xi32>, tensor<1xi32>
      }
    }
  )mlir";
  const std::shared_ptr<ContextedModule> non_passthrough_body =
      CreateBodyModule(kNonPassthroughMismatchStepMlir);
  const std::vector<at::Tensor> non_passthrough_results =
      PyCreateScanOp({carry_init}, {narrow_input}, non_passthrough_body,
                     ScanDirection::kForward, {MakePlaceholderI32({3, 1})},
                     /*num_scan_inputs=*/1);
  ASSERT_EQ(non_passthrough_results.size(), 2);
  const absl::Status non_passthrough_mismatch_status =
      ExtractMlirFromGraph(
          {carry_init, narrow_input},
          {non_passthrough_results[0], non_passthrough_results[1]},
          /*use_stablehlo_bounds=*/false)
          .status();
  EXPECT_THAT(non_passthrough_mismatch_status,
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected step function argument 1 to have "
                                 "type tensor of shape [4] and dtype int32, "
                                 "got tensor of shape [2] and dtype int32")));
  MaybeCheckErrorMessageFormatOrDie(non_passthrough_mismatch_status.message(),
                                    __FILE__, __LINE__, __func__);
}

TEST_F(DispatchScanTest, DynamicScanShapesReturnInvalidArgument) {
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAddStepMlir);
  const at::Tensor carry_init = MakePlaceholderI32({1});

  // 0. Carry-only scan (num_outputs == 0) over a bounded-dynamic sequence
  // dimension lowers cleanly without tripping output-accumulator checks.
  {
    constexpr std::string_view kCarryOnlyStepMlir = R"mlir(
      module {
        func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>)
            -> tensor<1xi32> {
          %sum = stablehlo.add %carry, %x : tensor<1xi32>
          return %sum : tensor<1xi32>
        }
      }
    )mlir";
    const std::shared_ptr<ContextedModule> carry_only_body =
        CreateBodyModule(kCarryOnlyStepMlir);
    TT_ASSERT_OK_AND_ASSIGN(
        const at::Tensor dyn_input,
        MakePlaceholder(Shape({4, 1}, mlir::ElementType::I32, {{0, 2, 4}}),
                        /*requires_grad=*/false));
    const std::vector<at::Tensor> carry_only_results =
        PyCreateScanOp({carry_init}, {dyn_input}, carry_only_body,
                       ScanDirection::kForward, {}, /*num_scan_inputs=*/1);
    ASSERT_EQ(carry_only_results.size(), 1);
    EXPECT_THAT(
        ExtractMlirFromGraph({carry_init, dyn_input}, {carry_only_results[0]},
                             /*use_stablehlo_bounds=*/true)
            .status(),
        absl_testing::IsOk());
  }

  // 1. Bounded-dynamic sequence length in ordinary scan with outputs.
  {
    TT_ASSERT_OK_AND_ASSIGN(
        const at::Tensor dyn_input,
        MakePlaceholder(Shape({4, 1}, mlir::ElementType::I32, {{0, 2, 4}}),
                        /*requires_grad=*/false));
    const at::Tensor dummy_output = MakePlaceholderI32({4, 1});
    const std::vector<at::Tensor> results = PyCreateScanOp(
        {carry_init}, {dyn_input}, body_module, ScanDirection::kForward,
        {dummy_output}, /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 2);
    const absl::Status status =
        ExtractMlirFromGraph({carry_init, dyn_input}, {results[0], results[1]},
                             /*use_stablehlo_bounds=*/true)
            .status();
    EXPECT_THAT(
        status,
        StatusIs(error::kInvalidArgument,
                 HasSubstr("expected scan sequence dimension to be static, "
                           "got dynamic")));
    MaybeCheckErrorMessageFormatOrDie(status.message(), __FILE__, __LINE__,
                                      __func__);
  }

  // 2. Dynamic step function result type in ordinary scan.
  {
    constexpr std::string_view kDynamicResultStepMlir = R"mlir(
      module {
        func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>)
            -> (tensor<1xi32>, tensor<?xi32>) {
          %c = stablehlo.constant dense<1> : tensor<i32>
          %dyn = stablehlo.set_dimension_size %x, %c, dim = 0
              : (tensor<1xi32>, tensor<i32>) -> tensor<?xi32>
          return %carry, %dyn : tensor<1xi32>, tensor<?xi32>
        }
      }
    )mlir";
    const auto [input, unused_carry, dummy_output, dyn_body_module] =
        GetStandard1DInputs(kDynamicResultStepMlir);
    (void)unused_carry;
    const std::vector<at::Tensor> results = PyCreateScanOp(
        {carry_init}, {input}, dyn_body_module, ScanDirection::kForward,
        {dummy_output}, /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 2);
    const absl::Status status =
        ExtractMlirFromGraph({carry_init, input}, {results[0], results[1]},
                             /*use_stablehlo_bounds=*/false)
            .status();
    EXPECT_THAT(status,
                StatusIs(error::kInvalidArgument,
                         HasSubstr("expected statically shaped step function "
                                   "output type, got tensor of shape [dyn] and "
                                   "dtype int32")));
    MaybeCheckErrorMessageFormatOrDie(status.message(), __FILE__, __LINE__,
                                      __func__);
  }

  // 3. Bounded-dynamic sequence length in associative scan.
  {
    TT_ASSERT_OK_AND_ASSIGN(
        const at::Tensor dyn_assoc_input,
        MakePlaceholder(Shape({4, 3}, mlir::ElementType::I32, {{0, 2, 4}}),
                        /*requires_grad=*/false));
    const std::shared_ptr<ContextedModule> combine_module =
        CreateBodyModule(kAssociativeAddCombineMlir);
    const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
        {dyn_assoc_input}, combine_module, ScanDirection::kForward, /*dim=*/0,
        /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 1);
    const absl::Status status =
        ExtractMlirFromGraph({dyn_assoc_input}, results,
                             /*use_stablehlo_bounds=*/true)
            .status();
    EXPECT_THAT(
        status,
        StatusIs(error::kInvalidArgument,
                 HasSubstr("expected all dimensions of the scan_input tensor "
                           "to be static, got")));
    MaybeCheckErrorMessageFormatOrDie(status.message(), __FILE__, __LINE__,
                                      __func__);
  }

  // 4. Encoded static step function output type (0-D tensor ensures
  // FormatMlirTypeForError satisfies ValidateNoStableHloTypeName).
  {
    constexpr std::string_view kEncodedResultStepMlir = R"mlir(
      module {
        func.func @main(%carry: tensor<1xi32>, %x: tensor<1xi32>)
            -> (tensor<1xi32>, tensor<f32, #stablehlo.type_extensions<bounds = []>>) {
          %c = stablehlo.constant dense<0.0> : tensor<f32>
          %e = builtin.unrealized_conversion_cast %c
              : tensor<f32> to tensor<f32, #stablehlo.type_extensions<bounds = []>>
          return %carry, %e : tensor<1xi32>, tensor<f32, #stablehlo.type_extensions<bounds = []>>
        }
      }
    )mlir";
    const auto [input, unused_carry, dummy_output, encoded_body_module] =
        GetStandard1DInputs(kEncodedResultStepMlir);
    (void)unused_carry;
    const std::vector<at::Tensor> results = PyCreateScanOp(
        {carry_init}, {input}, encoded_body_module, ScanDirection::kForward,
        {dummy_output}, /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 2);
    const absl::Status status =
        ExtractMlirFromGraph({carry_init, input}, {results[0], results[1]},
                             /*use_stablehlo_bounds=*/false)
            .status();
    EXPECT_THAT(status,
                StatusIs(error::kInvalidArgument,
                         HasSubstr("expected unencoded step function output "
                                   "type, got tensor of shape [] and dtype "
                                   "float32 (encoded)")));
    MaybeCheckErrorMessageFormatOrDie(status.message(), __FILE__, __LINE__,
                                      __func__);
  }

  // 5. Bounded-dynamic additional_input in associative scan.
  {
    const at::Tensor static_assoc_input = MakePlaceholderI32({4, 3});
    TT_ASSERT_OK_AND_ASSIGN(
        const at::Tensor dyn_additional_input,
        MakePlaceholder(Shape({3}, mlir::ElementType::I32, {{0, 2, 3}}),
                        /*requires_grad=*/false));
    const std::shared_ptr<ContextedModule> extra_combine_module =
        CreateBodyModule(kAssociativeAddWithStaticInputCombineMlir);
    const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
        {static_assoc_input, dyn_additional_input}, extra_combine_module,
        ScanDirection::kForward, /*dim=*/0, /*num_scan_inputs=*/1);
    ASSERT_EQ(results.size(), 1);
    const absl::Status status =
        ExtractMlirFromGraph({static_assoc_input, dyn_additional_input},
                             results, /*use_stablehlo_bounds=*/true)
            .status();
    EXPECT_THAT(
        status,
        StatusIs(error::kInvalidArgument,
                 HasSubstr("expected all dimensions of the additional_input "
                           "tensor to be static, got")));
    MaybeCheckErrorMessageFormatOrDie(status.message(), __FILE__, __LINE__,
                                      __func__);
  }
}

TEST_F(DispatchScanTest,
       OrdinaryScanReverseAndEmptyInnerDimHandleAllocateBuffer) {
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kAddStepMlir);
  const at::Tensor carry_init = MakePlaceholderI32({1});
  const at::Tensor input = MakePlaceholderI32({4, 1});
  const at::Tensor dummy_output = MakePlaceholderI32({4, 1});

  const std::vector<at::Tensor> rev_results = PyCreateScanOp(
      {carry_init}, {input}, body_module, ScanDirection::kReverse,
      {dummy_output}, /*num_scan_inputs=*/1);
  ASSERT_EQ(rev_results.size(), 2);
  TT_ASSERT_OK_AND_ASSIGN(ContextedModule rev_mod,
                          ExtractMlirFromGraph({carry_init, input},
                                               {rev_results[0], rev_results[1]},
                                               /*use_stablehlo_bounds=*/false));
  EXPECT_GE(CountAllocateBuffers(rev_mod.get()), 1);
  TT_ASSERT_OK_AND_ASSIGN(mlir::stablehlo::WhileOp rev_while,
                          GetSingleWhileOp(rev_mod.get()));
  EXPECT_TRUE(VerifyWhileSlotUsesAllocateBuffer(rev_while, /*slot=*/2, {4, 1}));

  constexpr std::string_view kEmptyInnerStepMlir = R"mlir(
    module {
      func.func @main(%carry: tensor<0xi32>, %x: tensor<0xi32>)
          -> (tensor<0xi32>, tensor<0xi32>) {
        return %carry, %x : tensor<0xi32>, tensor<0xi32>
      }
    }
  )mlir";
  const std::shared_ptr<ContextedModule> empty_body_module =
      CreateBodyModule(kEmptyInnerStepMlir);
  const at::Tensor empty_carry = MakePlaceholderI32({0});
  const at::Tensor empty_input = MakePlaceholderI32({4, 0});
  const at::Tensor empty_dummy_output = MakePlaceholderI32({4, 0});
  for (const ScanDirection direction :
       {ScanDirection::kForward, ScanDirection::kReverse}) {
    const std::vector<at::Tensor> empty_results =
        PyCreateScanOp({empty_carry}, {empty_input}, empty_body_module,
                       direction, {empty_dummy_output}, /*num_scan_inputs=*/1);
    ASSERT_EQ(empty_results.size(), 2);
    TT_ASSERT_OK_AND_ASSIGN(
        ContextedModule empty_mod,
        ExtractMlirFromGraph({empty_carry, empty_input},
                             {empty_results[0], empty_results[1]},
                             /*use_stablehlo_bounds=*/false));
    EXPECT_EQ(CountAllocateBuffers(empty_mod.get()), 0);
  }
}

TEST_F(DispatchScanTest, ReverseAssociativeScanRejectsNarrowCarryResult) {
  constexpr std::string_view kNarrowCarryCombineMlir = R"mlir(
    module {
      func.func @main(%lhs: tensor<4xi32>, %rhs: tensor<4xi32>)
          -> tensor<2xi32> {
        %c = stablehlo.constant dense<0> : tensor<2xi32>
        %s = stablehlo.slice %lhs [0:2] : (tensor<4xi32>) -> tensor<2xi32>
        %sum = stablehlo.add %s, %c : tensor<2xi32>
        return %sum : tensor<2xi32>
      }
    }
  )mlir";
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kNarrowCarryCombineMlir);
  const at::Tensor input = MakePlaceholderI32({4, 4});
  const std::vector<at::Tensor> results = PyCreateAssociativeScanOp(
      {input}, body_module, ScanDirection::kReverse, /*dim=*/0,
      /*num_scan_inputs=*/1);
  ASSERT_EQ(results.size(), 1);
  const absl::Status status =
      ExtractMlirFromGraph({input}, results, /*use_stablehlo_bounds=*/false)
          .status();
  EXPECT_THAT(status,
              StatusIs(error::kInvalidArgument,
                       HasSubstr("expected step function carry result 0 to "
                                 "have type tensor of shape [4] and dtype "
                                 "int32, got tensor of shape [2] and dtype "
                                 "int32")));
  MaybeCheckErrorMessageFormatOrDie(status.message(), __FILE__, __LINE__,
                                    __func__);
}

TEST_F(DispatchScanTest, CreateScanOpValidatesScannableInputRanksAndLengths) {
  ScopedPythonContextCapturer capturer(OpName::kCustomKernel);
  constexpr std::string_view kTwoInputCarryOnlyStepMlir = R"mlir(
    module {
      func.func @main(%carry: tensor<2xi32>, %x0: tensor<2xi32>,
                      %x1: tensor<2xi32>) -> tensor<2xi32> {
        %0 = stablehlo.add %x0, %x1 : tensor<2xi32>
        %1 = stablehlo.add %carry, %0 : tensor<2xi32>
        return %1 : tensor<2xi32>
      }
    }
  )mlir";
  const std::shared_ptr<ContextedModule> body_module =
      CreateBodyModule(kTwoInputCarryOnlyStepMlir);
  const at::Tensor carry = MakePlaceholderI32({2});

  // Rank-0 scannable inputs (input 0 and input 1).
  const at::Tensor scalar = MakePlaceholderI32({});
  const at::Tensor valid_x = MakePlaceholderI32({4, 2});
  EXPECT_THAT(
      [&] {
        PyCreateScanOp({carry}, {scalar, valid_x}, body_module,
                       ScanDirection::kForward, /*dummy_outputs=*/{},
                       /*num_scan_inputs=*/2);
      },
      ThrowsTtError(
          HasSubstr("expected scannable input 0 to be at least 1D, got 0D")));
  EXPECT_THAT(
      [&] {
        PyCreateScanOp({carry}, {valid_x, scalar}, body_module,
                       ScanDirection::kForward, /*dummy_outputs=*/{},
                       /*num_scan_inputs=*/2);
      },
      ThrowsTtError(
          HasSubstr("expected scannable input 1 to be at least 1D, got 0D")));

  // Mismatched runtime scan lengths with identical dynamic bounds.
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor dyn_len_4,
      MakePlaceholder(Shape({4, 2}, mlir::ElementType::I32, {{0, 2, 8}}),
                      /*requires_grad=*/false));
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor dyn_len_3,
      MakePlaceholder(Shape({3, 2}, mlir::ElementType::I32, {{0, 2, 8}}),
                      /*requires_grad=*/false));
  EXPECT_THAT(
      [&] {
        PyCreateScanOp({carry}, {dyn_len_4, dyn_len_3}, body_module,
                       ScanDirection::kForward, /*dummy_outputs=*/{},
                       /*num_scan_inputs=*/2);
      },
      ThrowsTtError(
          HasSubstr("expected scannable input 1 to have size 4 along the scan "
                    "dimension (matching input 0), got 3")));

  // Static vs bounded-dynamic mismatched runtime lengths.
  EXPECT_THAT(
      [&] {
        PyCreateScanOp({carry}, {valid_x, dyn_len_3}, body_module,
                       ScanDirection::kForward, /*dummy_outputs=*/{},
                       /*num_scan_inputs=*/2);
      },
      ThrowsTtError(
          HasSubstr("expected scannable input 1 to have size 4 along the scan "
                    "dimension (matching input 0), got 3")));

  // Derived deferred dynamic input (`has_bounded_dynamic_producer() == true`)
  // is rejected for multi-input scans even when its container shape matches.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef dyn_len_4_buf,
                          GetBuffer(dyn_len_4));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> derived_bufs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kCustomKernel,
          .op_builder = [](mlir::MlirBuilder& /*builder*/,
                           const absl::Span<mlir::MlirOp> inputs)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{inputs[0]};
          },
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {dyn_len_4_buf},
          .output_shapes = {Shape({4, 2}, mlir::ElementType::I32)},
      }));
  ASSERT_EQ(derived_bufs.size(), 1);
  const at::Tensor derived_dyn = MakeTensor(std::move(derived_bufs[0]));
  EXPECT_THAT(
      [&] {
        PyCreateScanOp({carry}, {valid_x, derived_dyn}, body_module,
                       ScanDirection::kForward, /*dummy_outputs=*/{},
                       /*num_scan_inputs=*/2);
      },
      ThrowsTtError(HasSubstr(
          "dynamic shapes with unverifiable runtime length are not supported "
          "for multi-input scan xs leaf 1")));

  // `on_device_shape_is_dynamic()` is also rejected even when explicit
  // `dynamic_dimensions()` annotations are present.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef valid_x_buf,
                          GetBuffer(valid_x));
  Shape device_dyn_shape({4, 2}, mlir::ElementType::I32, {{0, 2, 8}});
  device_dyn_shape.set_on_device_shape_is_dynamic(true);
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> device_dyn_bufs,
      internal::CreateDeferredDeviceBufferList(internal::DeferredOpParams{
          .op_name = OpName::kCustomKernel,
          .op_builder = [](mlir::MlirBuilder& /*builder*/,
                           const absl::Span<mlir::MlirOp> inputs)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{inputs[0]};
          },
          .op_param_cache_keys = OpParamCacheKeys::Empty(),
          .inputs = {valid_x_buf},
          .output_shapes = {std::move(device_dyn_shape)},
      }));
  ASSERT_EQ(device_dyn_bufs.size(), 1);
  ASSERT_FALSE(
      device_dyn_bufs[0].device_buffer_list()->has_bounded_dynamic_producer());
  ASSERT_TRUE(device_dyn_bufs[0].on_device_shape_is_dynamic());
  const at::Tensor device_dyn = MakeTensor(std::move(device_dyn_bufs[0]));
  EXPECT_THAT(
      [&] {
        PyCreateScanOp({carry}, {valid_x, device_dyn}, body_module,
                       ScanDirection::kForward, /*dummy_outputs=*/{},
                       /*num_scan_inputs=*/2);
      },
      ThrowsTtError(HasSubstr(
          "dynamic shapes with unverifiable runtime length are not supported "
          "for multi-input scan xs leaf 1")));

  // Matching runtime lengths succeed and lower even with different dynamic
  // upper bounds.
  TT_ASSERT_OK_AND_ASSIGN(
      const at::Tensor dyn_len_4_bound_6,
      MakePlaceholder(Shape({4, 2}, mlir::ElementType::I32, {{0, 2, 6}}),
                      /*requires_grad=*/false));
  const std::vector<at::Tensor> results = PyCreateScanOp(
      {carry}, {dyn_len_4, dyn_len_4_bound_6}, body_module,
      ScanDirection::kForward, /*dummy_outputs=*/{}, /*num_scan_inputs=*/2);
  ASSERT_EQ(results.size(), 1);
  EXPECT_THAT(ExtractMlirFromGraph({carry, dyn_len_4, dyn_len_4_bound_6},
                                   results, /*use_stablehlo_bounds=*/true)
                  .status(),
              absl_testing::IsOk());
}

}  // namespace
}  // namespace torch_tpu
