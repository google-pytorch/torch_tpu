// Copyright 2025 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "csrc/ops/custom_kernels.h"

#include <cstdint>
#include <string>
#include <string_view>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/Dialect/Func/Extensions/AllExtensions.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/Types.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "re2/re2.h"
#include "shardy/dialect/sdy/ir/dialect.h"
#include "stablehlo/dialect/Register.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/FuncBuilder.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "xla/pjrt/mlir_to_hlo.h"

namespace torch_tpu {
namespace {

using absl_testing::StatusIs;
using testing::HasSubstr;

constexpr std::string_view kUnrefinedRank1AddMlirKernel = R"(
module @kernel_add {
  func.func public @main(%arg0: tensor<?xf32>, %arg1: tensor<?xf32>) -> (tensor<?xf32>) {
    %c = stablehlo.constant dense<1> : tensor<i32>
    %0 = stablehlo.get_dimension_size %arg0, dim = 0 : (tensor<?xf32>) -> tensor<i32>
    %1 = stablehlo.get_dimension_size %arg1, dim = 0 : (tensor<?xf32>) -> tensor<i32>
    %2 = stablehlo.compare  GE, %0, %c,  SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.custom_call @shape_assertion(%2, %0) {api_version = 2 : i32, error_message = "Input shapes do not match the polymorphic shapes specification. Expected value >= 1 for dimension variable 'a'. Using the following polymorphic shapes specifications: args[0].shape = (a,),args[1].shape = (a,). Obtained dimension variables: 'a' = {0} from specification 'a' for dimension args[0].shape[0] (= {0}),", has_side_effect = true} : (tensor<i1>, tensor<i32>) -> ()
    %3 = stablehlo.compare  EQ, %1, %0,  SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.custom_call @shape_assertion(%3, %1, %0) {api_version = 2 : i32, error_message = "Input shapes do not match the polymorphic shapes specification. Found inconsistency between dimension size args[1].shape[0] (= {0}) and the specification 'a' (= {1}). Using the following polymorphic shapes specifications: args[0].shape = (a,),args[1].shape = (a,). Obtained dimension variables: 'a' = {1} from specification 'a' for dimension args[0].shape[0] (= {1}), .", has_side_effect = true} : (tensor<i1>, tensor<i32>, tensor<i32>) -> ()
    %4 = call @_wrapped_export_main(%0, %arg0, %arg1) : (tensor<i32>, tensor<?xf32>, tensor<?xf32>) -> tensor<?xf32>
    return %4 : tensor<?xf32>
  }
  func.func private @_wrapped_export_main(%arg0: tensor<i32>, %arg1: tensor<?xf32>, %arg2: tensor<?xf32>) -> (tensor<?xf32>) {
    %0 = stablehlo.add %arg1, %arg2 : tensor<?xf32>
    return %0 : tensor<?xf32>
  }
}
)";

// A kernel whose scan is encoded as a stablehlo.custom_call with the body in
// a helper function referenced via called_computations. This is the form
// hlo-legalize-to-stablehlo produces for mhlo.scan (for example after the
// partitioning round-trip through HLO), so the kernel module holds more than
// one function.
constexpr std::string_view kCumsumScanMlirKernel = R"(
module @kernel_cumsum {
  func.func public @main(%arg0: tensor<4x2xi32>) -> tensor<4x2xi32> {
    %c0 = stablehlo.constant dense<0> : tensor<i32>
    %init = stablehlo.broadcast_in_dim %c0, dims = [] : (tensor<i32>) -> tensor<4xi32>
    %0:2 = stablehlo.custom_call @mhlo.scan(%arg0, %init) {
      called_computations = [@scan_body],
      mhlo.attributes = {
        dimension = 1 : i64,
        is_associative = true,
        is_reverse = false,
        operandSegmentSizes = array<i32: 1, 1>,
        resultSegmentSizes = array<i32: 1, 1>,
        scan_dim_size = 2 : i64
      },
      mhlo.version = 1 : i64
    } : (tensor<4x2xi32>, tensor<4xi32>) -> (tensor<4x2xi32>, tensor<4xi32>)
    return %0#0 : tensor<4x2xi32>
  }
  func.func private @scan_body(%arg0: tensor<4xi32>, %arg1: tensor<4xi32>) -> (tensor<4xi32>, tensor<4xi32>) {
    %0 = stablehlo.add %arg0, %arg1 : tensor<4xi32>
    stablehlo.return %0, %0 : tensor<4xi32>, tensor<4xi32>
  }
}
)";

// A module whose module attributes, function arguments, results, and operations
// carry MHLO and Shardy sharding annotations (including a Shardy sharding
// rule), plus an unrelated argument attribute that must be preserved.
constexpr std::string_view kShardingAnnotatedModule = R"(
module @kernel_sharded_add attributes {
    mhlo.spmd_output_sharding = "{replicated}",
    mhlo.spmd_parameters_shardings = ["{replicated}", "{replicated}"]} {
  sdy.mesh @mesh = <["x"=2]>
  func.func public @main(
      %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
      %arg1: tensor<8xf32> {mhlo.sharding = "{replicated}", tt.keep = 1 : i32})
      -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>},
          tensor<8xf32> {mhlo.sharding = "{replicated}"}) {
    %0 = stablehlo.add %arg0, %arg1 {sdy.sharding = #sdy.sharding_per_value<[<@mesh, [{"x"}]>]>, sdy.sharding_rule = #sdy.op_sharding_rule<([i], [i])->([i]) {i=8}>} : tensor<8xf32>
    %1 = stablehlo.multiply %arg0, %arg1 {mhlo.sharding = "{replicated}"} : tensor<8xf32>
    return %0, %1 : tensor<8xf32>, tensor<8xf32>
  }
}
)";

// Expects that no sharding attributes remain on `module`, or on any of its
// functions, function arguments, function results, or operations.
void ExpectNoShardingAttributes(mlir::ModuleOp module) {
  EXPECT_TRUE(mlir::succeeded(mlir::verify(module)));
  EXPECT_FALSE(module->hasAttr("mhlo.spmd_parameters_shardings"));
  EXPECT_FALSE(module->hasAttr("mhlo.spmd_output_sharding"));
  EXPECT_FALSE(module->hasAttr("sdy.parameters_shardings"));
  EXPECT_FALSE(module->hasAttr("sdy.output_shardings"));
  module->walk([](mlir::Operation* op) {
    EXPECT_FALSE(op->hasAttr("mhlo.sharding"));
    EXPECT_FALSE(op->hasAttr("sdy.sharding"));
    EXPECT_FALSE(op->hasAttr("sdy.sharding_rule"));
    if (auto func_op = mlir::dyn_cast<mlir::func::FuncOp>(op)) {
      for (unsigned i = 0; i < func_op.getNumArguments(); ++i) {
        EXPECT_FALSE(func_op.getArgAttr(i, "mhlo.sharding"));
        EXPECT_FALSE(func_op.getArgAttr(i, "sdy.sharding"));
      }
      for (unsigned i = 0; i < func_op.getNumResults(); ++i) {
        EXPECT_FALSE(func_op.getResultAttr(i, "mhlo.sharding"));
        EXPECT_FALSE(func_op.getResultAttr(i, "sdy.sharding"));
      }
    }
  });
}

class CustomKernelRegistryTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    // This must be done before CustomKernelRegistry::GetInstance() is called,
    // as the latter depends on the PjRt client.
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    absl::Status status = PjrtBackend::GetInstance().EnsureInitialized();
    ASSERT_TRUE(status.ok()) << status;
  }
};

TEST_F(CustomKernelRegistryTest, RegisterAndCallMlirKernel) {
  // Register the custom kernel
  RegisterCustomKernel("kernel_add", "", kUnrefinedRank1AddMlirKernel);

  // Initialize the MLIR builder
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::func::registerAllExtensions(registry);
  mlir::MLIRContext context;
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
  mlir::ModuleBuilder mb(context, mlir::unknownLoc(context));
  mlir::func::FunctionBuilder fb(mb, "main");

  // Load and call the loaded kernel and return
  mlir::Type arg_type =
      mlir::makeTensorType(fb.getContext(), {10}, mlir::ElementType::F32);
  mlir::MlirOp op1 = mlir::func::Argument(fb, arg_type);
  mlir::MlirOp op2 = mlir::func::Argument(fb, arg_type);
  TT_ASSERT_OK_AND_ASSIGN(auto results,
                          CallCustomKernel(fb, {op1, op2}, "kernel_add", ""));
  mlir::func::Return(fb, results);

  // Finish building the module and stringify it
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  auto debug_string = DebugString(module.get());

  // Check that we have both the loaded kernel and the main function.
  EXPECT_THAT(debug_string, HasSubstr("func.func private @kernel_add_0x"));
  EXPECT_THAT(debug_string, HasSubstr("func.func @main"));

  // Check that the loaded kernel is called.
  EXPECT_THAT(debug_string, HasSubstr("call @kernel_add_0x"));

  // Check that module is refined to the shapes of the concrete arguments.
  EXPECT_THAT(debug_string,
              HasSubstr("stablehlo.add %arg0, %arg1 : tensor<10xf32>"));
  EXPECT_THAT(debug_string, testing::Not(HasSubstr("mhlo.copy")));

  // Check that no residual sharding attributes remain on the module, functions,
  // function arguments, function results, or operations.
  ExpectNoShardingAttributes(*module);
}

TEST(RemoveShardingAnnotationsTest, StripsAllShardingAnnotations) {
  mlir::MLIRContext context;
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      xla::ParseMlirModuleString(kShardingAnnotatedModule, context));

  // Sanity check that the input carries sharding annotations on the module,
  // ops, function arguments, and function results, so the checks below are not
  // vacuous.
  ASSERT_TRUE((*module)->hasAttr("mhlo.spmd_parameters_shardings"));
  ASSERT_TRUE((*module)->hasAttr("mhlo.spmd_output_sharding"));
  auto main_func = module->lookupSymbol<mlir::func::FuncOp>("main");
  ASSERT_TRUE(main_func);
  ASSERT_TRUE(main_func.getArgAttr(0, "sdy.sharding"));
  ASSERT_TRUE(main_func.getArgAttr(1, "mhlo.sharding"));
  ASSERT_TRUE(main_func.getResultAttr(0, "sdy.sharding"));
  ASSERT_TRUE(main_func.getResultAttr(1, "mhlo.sharding"));
  int num_annotated_ops = 0;
  int num_ops_with_sharding_rule = 0;
  module->walk(
      [&num_annotated_ops, &num_ops_with_sharding_rule](mlir::Operation* op) {
        if (op->hasAttr("sdy.sharding") || op->hasAttr("mhlo.sharding")) {
          ++num_annotated_ops;
        }
        if (op->hasAttr("sdy.sharding_rule")) {
          ++num_ops_with_sharding_rule;
        }
      });
  ASSERT_EQ(num_annotated_ops, 2);
  ASSERT_EQ(num_ops_with_sharding_rule, 1);

  internal::RemoveShardingAnnotations(*module);

  ExpectNoShardingAttributes(*module);
  // Unrelated attributes are preserved.
  EXPECT_TRUE(main_func.getArgAttr(1, "tt.keep"));
}

TEST_F(CustomKernelRegistryTest, RegisterAndCallKernelWithHelperFunction) {
  // Register a kernel whose module has a main function plus a helper function
  // referenced through called_computations.
  RegisterCustomKernel("kernel_cumsum", "", kCumsumScanMlirKernel);

  // Initialize the MLIR builder
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::func::registerAllExtensions(registry);
  mlir::MLIRContext context;
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
  mlir::ModuleBuilder mb(context, mlir::unknownLoc(context));
  mlir::func::FunctionBuilder fb(mb, "main");

  // Load and call the loaded kernel and return
  mlir::Type arg_type =
      mlir::makeTensorType(fb.getContext(), {4, 2}, mlir::ElementType::I32);
  mlir::MlirOp op1 = mlir::func::Argument(fb, arg_type);
  TT_ASSERT_OK_AND_ASSIGN(auto results,
                          CallCustomKernel(fb, {op1}, "kernel_cumsum", ""));
  mlir::func::Return(fb, results);

  // Finish building the module and stringify it
  mlir::OwningOpRef<mlir::ModuleOp> module = mb.build();
  auto debug_string = DebugString(module.get());

  // The kernel entry function and the main function are both present, and the
  // kernel is called. The entry name embeds a hash of the kwargs and input
  // shapes/dtypes, so capture the actual name and assert the same one is
  // called rather than hard-coding the (unstable) suffix.
  std::string kernel_fn_name;
  ASSERT_TRUE(RE2::PartialMatch(debug_string,
                                R"(func\.func private (@kernel_cumsum_\w+))",
                                &kernel_fn_name))
      << debug_string;
  EXPECT_THAT(debug_string, HasSubstr("func.func @main"));
  EXPECT_THAT(debug_string, HasSubstr(absl::StrCat("call ", kernel_fn_name)));

  // The partitioning round-trip through HLO turns the custom_call encoding
  // back into an mhlo.scan op with its body inline (the helper function is
  // consumed); PJRT serialization re-encodes it when the graph is compiled.
  EXPECT_THAT(debug_string, HasSubstr("mhlo.scan"));
  EXPECT_THAT(debug_string, HasSubstr("dimension=1"));
}

TEST_F(CustomKernelRegistryTest, RegistrationIsIdempotent) {
  // Register the custom kernel
  RegisterCustomKernel("kernel_add", "", kUnrefinedRank1AddMlirKernel);

  // Try to register the custom kernel again
  bool inserted_again =
      RegisterCustomKernel("kernel_add", "", kUnrefinedRank1AddMlirKernel);
  // Check that it was not inserted a second time
  ASSERT_FALSE(inserted_again);
}

TEST_F(CustomKernelRegistryTest, RegisterWithDifferentKwargs) {
  // Register the custom kernel once
  RegisterCustomKernel("kernel_add", "", kUnrefinedRank1AddMlirKernel);

  // Register the custom kernel again with different kwargs
  bool inserted_again = RegisterCustomKernel("kernel_add", "different_kwargs",
                                             kUnrefinedRank1AddMlirKernel);
  // Check that we did insert a second copy of the kernel
  ASSERT_TRUE(inserted_again);
}

TEST_F(CustomKernelRegistryTest, CannotLoadNonexistentKernel) {
  // Initialize an MLIR builder
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::func::registerAllExtensions(registry);
  mlir::MLIRContext context;
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
  mlir::ModuleBuilder mb(context, mlir::unknownLoc(context));
  mlir::func::FunctionBuilder fb(mb, "main");

  // Try to call a kernel that has not been registered
  mlir::Type arg_type =
      mlir::makeTensorType(fb.getContext(), {10}, mlir::ElementType::F32);
  mlir::MlirOp op1 = mlir::func::Argument(fb, arg_type);
  mlir::MlirOp op2 = mlir::func::Argument(fb, arg_type);
  Shape arg_shape(Dimensions{10}, mlir::ElementType::F32);
  auto kernel_add_func_status =
      CallCustomKernel(fb, {op1, op2}, "does_not_exist", "");

  // Check that we get a not found error
  EXPECT_THAT(kernel_add_func_status,
              StatusIs(absl::StatusCode::kNotFound));  // STATUS_CODE_OK
}

TEST_F(CustomKernelRegistryTest, RegisterAndCallMlirKernel_InvalidShape) {
  // Register the custom kernel
  RegisterCustomKernel("kernel_add", "", kUnrefinedRank1AddMlirKernel);

  // Initialize the MLIR builder
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::func::registerAllExtensions(registry);
  mlir::MLIRContext context;
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
  mlir::ModuleBuilder mb(context, mlir::unknownLoc(context));
  mlir::func::FunctionBuilder fb(mb, "main");

  // Load the custom kernel
  // The kernel above has a shape assertion that the first argument has a
  // rank of >=1, so this refinement will fail.
  mlir::Type arg_type =
      mlir::makeTensorType(fb.getContext(), {0}, mlir::ElementType::F32);
  mlir::MlirOp op1 = mlir::func::Argument(fb, arg_type);
  mlir::MlirOp op2 = mlir::func::Argument(fb, arg_type);
  auto status = CallCustomKernel(fb, {op1, op2}, "kernel_add", "");
  EXPECT_THAT(status, StatusIs(error::kInternal));

  // Check for TorchTPU error wrapper
  EXPECT_THAT(status.status().message(),
              HasSubstr("failed to validate shape assertions"));
  EXPECT_THAT(
      status.status().message(),
      HasSubstr(
          "Input shapes do not match the polymorphic shapes specification"));
}

TEST_F(CustomKernelRegistryTest,
       RegisterAndCallMlirKernel_InvalidArgumentCount) {
  // Register the custom kernel
  RegisterCustomKernel("kernel_add", "", kUnrefinedRank1AddMlirKernel);

  // Initialize the MLIR builder
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::func::registerAllExtensions(registry);
  mlir::MLIRContext context;
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
  mlir::ModuleBuilder mb(context, mlir::unknownLoc(context));
  mlir::func::FunctionBuilder fb(mb, "main");

  // Load the custom kernel
  // The kernel above has a two arguments, so passing one argument will fail.
  mlir::Type arg_type =
      mlir::makeTensorType(fb.getContext(), {10}, mlir::ElementType::F32);
  mlir::MlirOp op = mlir::func::Argument(fb, arg_type);
  auto status = CallCustomKernel(fb, {op}, "kernel_add", "");
  EXPECT_THAT(status, StatusIs(error::kInternal));

  // Check for TorchTPU error wrapper
  EXPECT_THAT(status.status().message(),
              HasSubstr("failed to specialize custom kernel"));

  // Check for MLIR error message (controlled by the string in IR above)
  EXPECT_THAT(
      status.status().message(),
      HasSubstr(
          "number of refinements must match number of op operands 1 vs 2"));
}

absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>>
BuildModuleCallingCustomKernel(mlir::MLIRContext& context,
                               const std::string_view name,
                               const std::string_view kwargs,
                               const int64_t arg_size = 4) {
  mlir::ModuleBuilder mb(context, mlir::unknownLoc(context));
  mlir::func::FunctionBuilder fb(mb, "main");
  const mlir::Type arg_type =
      mlir::makeTensorType(fb.getContext(), {arg_size}, mlir::ElementType::F32);
  mlir::MlirOp op = mlir::func::Argument(fb, arg_type);
  TT_ASSIGN_OR_RETURN(const DynamicMlirOpResults results,
                      CallCustomKernel(fb, {op}, name, kwargs));
  mlir::func::Return(fb, results);
  return mb.build();
}

void RegisterAllDialects(mlir::MLIRContext& context) {
  mlir::DialectRegistry registry;
  mlir::stablehlo::registerAllDialects(registry);
  mlir::func::registerAllExtensions(registry);
  registry.insert<mlir::sdy::SdyDialect>();
  context.appendDialectRegistry(registry);
  context.loadAllAvailableDialects();
}

TEST_F(CustomKernelRegistryTest,
       UnshardedSideEffectingCustomKernelSkipsSpmdPartitioning) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kUnshardedSideEffectKernel = R"(
module @unsharded_side_effect {
  func.func public @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>) {
    %0 = stablehlo.custom_call @tpu_custom_call(%arg0) {
      has_side_effect = true,
      backend_config = "{\"custom_call_config\": {\"body\": \"\", \"has_side_effect\": true}}"
    } : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)";
  RegisterCustomKernel("unsharded_se", "k", kUnshardedSideEffectKernel);
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      BuildModuleCallingCustomKernel(context, "unsharded_se", "k"));
  ExpectNoShardingAttributes(*module);
  const std::string mlir_str = DebugString(module.get());
  EXPECT_THAT(mlir_str, HasSubstr("tpu_custom_call"));
  EXPECT_THAT(mlir_str, HasSubstr("has_side_effect = true"));
}

TEST_F(CustomKernelRegistryTest,
       ShardedMultiPartitionCustomKernelRunsSpmdPartitioning) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kMultiDeviceMeshSideEffectKernel = R"(
module @multi_device_mesh_se {
  sdy.mesh @mesh = <["x"=2]>
  func.func public @main(
      %arg0: tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
      -> (tensor<8xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
    %0 = sdy.manual_computation(%arg0)
        in_shardings=[<@mesh, [{"x"}]>]
        out_shardings=[<@mesh, [{"x"}]>]
        manual_axes={"x"} (%local: tensor<4xf32>) {
      %1 = stablehlo.custom_call @tpu_custom_call(%local) {
        has_side_effect = true,
        backend_config = "{\"custom_call_config\": {\"body\": \"\", \"has_side_effect\": true}}"
      } : (tensor<4xf32>) -> tensor<4xf32>
      sdy.return %1 : tensor<4xf32>
    } : (tensor<8xf32>) -> tensor<8xf32>
    return %0 : tensor<8xf32>
  }
}
)";
  RegisterCustomKernel("multi_device_sdy_se", "k",
                       kMultiDeviceMeshSideEffectKernel);
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      BuildModuleCallingCustomKernel(context, "multi_device_sdy_se", "k"));
  ExpectNoShardingAttributes(*module);
  const std::string mlir_str = DebugString(module.get());
  EXPECT_THAT(mlir_str, HasSubstr("tpu_custom_call"));
  EXPECT_THAT(mlir_str, HasSubstr("has_side_effect = true"));
  EXPECT_THAT(mlir_str, testing::Not(HasSubstr("tensor<8xf32>")));
  EXPECT_THAT(mlir_str, HasSubstr("tensor<4xf32>"));
}

TEST_F(CustomKernelRegistryTest,
       BareSdyMeshWithoutShardingAnnotationsSkipsSpmdPartitioning) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kMultiDeviceUnannotatedSideEffectKernel = R"(
module @multi_device_unannotated_se {
  sdy.mesh @mesh = <["x"=2]>
  func.func public @main(%arg0: tensor<4xf32>) -> (tensor<4xf32>) {
    %0 = stablehlo.custom_call @tpu_custom_call(%arg0) {
      has_side_effect = true,
      backend_config = "{\"custom_call_config\": {\"body\": \"\", \"has_side_effect\": true}}"
    } : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)";
  const auto parsed = mlir::parseSourceString<mlir::ModuleOp>(
      kMultiDeviceUnannotatedSideEffectKernel, &context);
  ASSERT_TRUE(parsed);
  EXPECT_FALSE(internal::HasShardingAnnotations(*parsed));
  RegisterCustomKernel("multi_device_unannotated_se", "k",
                       kMultiDeviceUnannotatedSideEffectKernel);
  TT_ASSERT_OK_AND_ASSIGN(mlir::OwningOpRef<mlir::ModuleOp> module,
                          BuildModuleCallingCustomKernel(
                              context, "multi_device_unannotated_se", "k"));
  ExpectNoShardingAttributes(*module);
  const std::string mlir_str = DebugString(module.get());
  EXPECT_THAT(mlir_str, HasSubstr("tpu_custom_call"));
  EXPECT_THAT(mlir_str, HasSubstr("has_side_effect = true"));
}

TEST(HasShardingAnnotationsTest, DetectsModuleFuncAndOpShardings) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  const auto parse = [&context](const std::string_view mlir_str) {
    return mlir::parseSourceString<mlir::ModuleOp>(mlir_str, &context);
  };

  {
    const auto module = parse(R"(
module @plain {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_FALSE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @mod_params attributes {
  mhlo.spmd_parameters_shardings = ["{replicated}"]
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @mod_output attributes {
  mhlo.spmd_output_sharding = "{replicated}"
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @sdy_mod_params attributes {
  sdy.parameters_shardings = #sdy.sharding_per_value<[<mesh<["x"=2]>, [{}]>]>
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @sdy_mod_output attributes {
  sdy.output_shardings = #sdy.sharding_per_value<[<mesh<["x"=2]>, [{}]>]>
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @arg_attr {
  func.func public @main(
      %arg0: tensor<4xf32> {mhlo.sharding = "{replicated}"}) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @op_mhlo_sharding {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 {mhlo.sharding = "{replicated}"} : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @op_sdy_sharding {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 {
      sdy.sharding = #sdy.sharding_per_value<[<mesh<["x"=2]>, [{"x"}]>]>
    } : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @op_sdy_sharding_rule {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 {
      sdy.sharding_rule = #sdy.op_sharding_rule<([i], [i])->([i]) {i=4}>
    } : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @sharding_custom_call {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.custom_call @Sharding(%arg0) : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @mod_frontend_attrs attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = "{}"}
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @arg_frontend_attr {
  func.func public @main(
      %arg0: tensor<4xf32> {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{}]>"}}) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @result_frontend_attr {
  func.func public @main(%arg0: tensor<4xf32>)
      -> (tensor<4xf32> {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{}]>"}}) {
    return %arg0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @op_frontend_attr {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 {
      mhlo.frontend_attributes = {xla.sdy.sharding_rule = "#sdy.op_sharding_rule<([i], [i])->([i]) {i=4}>"}
    } : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_TRUE(internal::HasShardingAnnotations(*module));
  }
  {
    const auto module = parse(R"(
module @non_sharding_frontend_attr attributes {
  mhlo.frontend_attributes = {custom_flag = "1"}
} {
  func.func public @main(
      %arg0: tensor<4xf32> {mhlo.frontend_attributes = {custom_flag = "1"}})
      -> (tensor<4xf32> {mhlo.frontend_attributes = {custom_flag = "1"}}) {
    %0 = stablehlo.add %arg0, %arg0 {
      mhlo.frontend_attributes = {custom_flag = "1"}
    } : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)");
    ASSERT_TRUE(module);
    EXPECT_FALSE(internal::HasShardingAnnotations(*module));
  }
  for (const std::string_view target : {
           "SPMDFullToShardShape",
           "SPMDShardToFullShape",
           "xla.sdy.FuncResultSharding",
           "xla.sdy.GlobalToLocalShape",
           "xla.sdy.LocalToGlobalShape",
           "xla.sdy.ShardingGroup",
           "xla.sdy.PropagationBarrier",
       }) {
    const auto module = parse(
        absl::StrCat(R"(
module @round_trip_custom_call {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.custom_call @)",
                     target, R"( (%arg0) : (tensor<4xf32>) -> tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)"));
    ASSERT_TRUE(module) << target;
    EXPECT_TRUE(internal::HasShardingAnnotations(*module)) << target;
  }
}

TEST_F(CustomKernelRegistryTest,
       ShardedNonPowerOfTwoMeshUsesMeshPartitionCount) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kThreePartitionMeshKernel = R"(
module @three_partition_mesh_se {
  sdy.mesh @mesh = <["x"=3]>
  func.func public @main(
      %arg0: tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>})
      -> (tensor<6xf32> {sdy.sharding = #sdy.sharding<@mesh, [{"x"}]>}) {
    %0 = sdy.manual_computation(%arg0)
        in_shardings=[<@mesh, [{"x"}]>]
        out_shardings=[<@mesh, [{"x"}]>]
        manual_axes={"x"} (%local: tensor<2xf32>) {
      %1 = stablehlo.custom_call @tpu_custom_call(%local) {
        has_side_effect = true,
        backend_config = "{\"custom_call_config\": {\"body\": \"\", \"has_side_effect\": true}}"
      } : (tensor<2xf32>) -> tensor<2xf32>
      sdy.return %1 : tensor<2xf32>
    } : (tensor<6xf32>) -> tensor<6xf32>
    return %0 : tensor<6xf32>
  }
}
)";
  RegisterCustomKernel("three_part_sdy_se", "k", kThreePartitionMeshKernel);
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      BuildModuleCallingCustomKernel(context, "three_part_sdy_se", "k",
                                     /*arg_size=*/2));
  ExpectNoShardingAttributes(*module);
  const std::string mlir_str = DebugString(module.get());
  EXPECT_THAT(mlir_str, HasSubstr("tpu_custom_call"));
  EXPECT_THAT(mlir_str, HasSubstr("tensor<2xf32>"));
  EXPECT_THAT(mlir_str, testing::Not(HasSubstr("tensor<6xf32>")));
}

TEST_F(CustomKernelRegistryTest,
       ShardedExportedSdyMeshesFrontendAttrUsesMeshPartitionCount) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kExportedSdyMeshesKernel = R"(
module @exported_sdy_meshes attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = "{mesh = #sdy.mesh<[\"x\"=3]>}"}
} {
  func.func public @main(
      %arg0: tensor<2xf32> {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{}]>"}, mhlo.sharding = "{replicated}"})
      -> (tensor<2xf32> {mhlo.frontend_attributes = {xla.sdy.sharding = "#sdy.sharding<@mesh, [{}]>"}, mhlo.sharding = "{replicated}"}) {
    %iota = stablehlo.iota dim = 0 : tensor<3x2xf32>
    %sharded = stablehlo.custom_call @Sharding(%iota) {
      mhlo.frontend_attributes = {
        xla.sdy.sharding = "#sdy.sharding_per_value<[<@mesh, [{\"x\"}, {}]>]>"
      }
    } : (tensor<3x2xf32>) -> tensor<3x2xf32>
    %sum = stablehlo.add %sharded, %sharded : tensor<3x2xf32>
    %init = stablehlo.constant dense<0.0> : tensor<f32>
    %reduced = stablehlo.reduce(%sum init: %init) across dimensions = [0] : (tensor<3x2xf32>, tensor<f32>) -> tensor<2xf32>
      reducer(%lhs: tensor<f32>, %rhs: tensor<f32>) {
        %acc = stablehlo.add %lhs, %rhs : tensor<f32>
        stablehlo.return %acc : tensor<f32>
      }
    %out = stablehlo.add %arg0, %reduced : tensor<2xf32>
    return %out : tensor<2xf32>
  }
}
)";
  RegisterCustomKernel("exported_sdy_meshes", "k", kExportedSdyMeshesKernel);
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      BuildModuleCallingCustomKernel(context, "exported_sdy_meshes", "k",
                                     /*arg_size=*/2));
  ExpectNoShardingAttributes(*module);
  const std::string mlir_str = DebugString(module.get());
  EXPECT_THAT(mlir_str, HasSubstr("stablehlo.all_reduce"));
  EXPECT_THAT(mlir_str, HasSubstr("tensor<1x2xf32>"));
  EXPECT_THAT(mlir_str, testing::Not(HasSubstr("tensor<3x2xf32>")));
}

TEST_F(CustomKernelRegistryTest, ShardedInlinedMeshUsesMeshPartitionCount) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kInlinedMeshKernel = R"(
module @inlined_mesh_se {
  func.func public @main(
      %arg0: tensor<6xf32> {sdy.sharding = #sdy.sharding<mesh<["x"=3]>, [{"x"}]>})
      -> (tensor<6xf32> {sdy.sharding = #sdy.sharding<mesh<["x"=3]>, [{"x"}]>}) {
    %0 = sdy.manual_computation(%arg0)
        in_shardings=[<mesh<["x"=3]>, [{"x"}]>]
        out_shardings=[<mesh<["x"=3]>, [{"x"}]>]
        manual_axes={"x"} (%local: tensor<2xf32>) {
      %1 = stablehlo.custom_call @tpu_custom_call(%local) {
        has_side_effect = true,
        backend_config = "{\"custom_call_config\": {\"body\": \"\", \"has_side_effect\": true}}"
      } : (tensor<2xf32>) -> tensor<2xf32>
      sdy.return %1 : tensor<2xf32>
    } : (tensor<6xf32>) -> tensor<6xf32>
    return %0 : tensor<6xf32>
  }
}
)";
  RegisterCustomKernel("inlined_mesh_se", "k", kInlinedMeshKernel);
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      BuildModuleCallingCustomKernel(context, "inlined_mesh_se", "k",
                                     /*arg_size=*/2));
  ExpectNoShardingAttributes(*module);
  const std::string mlir_str = DebugString(module.get());
  EXPECT_THAT(mlir_str, HasSubstr("tpu_custom_call"));
  EXPECT_THAT(mlir_str, HasSubstr("tensor<2xf32>"));
  EXPECT_THAT(mlir_str, testing::Not(HasSubstr("tensor<6xf32>")));
}

TEST_F(CustomKernelRegistryTest,
       MalformedSdyMeshesFrontendAttrReturnsInvalidArgument) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  struct MalformedCase {
    std::string_view kwargs;
    std::string_view mlir_module;
    std::string_view expected_detail;
  };
  const MalformedCase kMalformedCases[] = {
      {"non_string", R"(
module @non_string_meshes attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = 123 : i32}
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)",
       "must be a string attribute"},
      {"bad_escape", R"(
module @bad_escape_meshes attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = "\\x"}
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)",
       "failed to unescape attribute"},
      {"trailing_backslash", R"(
module @trailing_backslash_meshes attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = "\\"}
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)",
       R"(failed to unescape attribute (String cannot end with \))"},
      {"invalid_syntax", R"(
module @invalid_syntax_meshes attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = "{invalid"}
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)",
       "failed to parse attribute"},
      {"non_dict", R"(
module @non_dict_meshes attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = "42 : i32"}
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)",
       "must parse as a dictionary attribute"},
      {"non_mesh_value", R"(
module @non_mesh_value_meshes attributes {
  mhlo.frontend_attributes = {xla.sdy.meshes = "{mesh = 42 : i32}"}
} {
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    return %arg0 : tensor<4xf32>
  }
}
)",
       "must contain only mesh attributes"},
  };

  for (const MalformedCase& tc : kMalformedCases) {
    RegisterCustomKernel("malformed_sdy_meshes", tc.kwargs, tc.mlir_module);
    const absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
        BuildModuleCallingCustomKernel(context, "malformed_sdy_meshes",
                                       tc.kwargs);
    EXPECT_THAT(module, StatusIs(error::kInvalidArgument)) << tc.kwargs;
    EXPECT_THAT(module.status().message(),
                HasSubstr("invalid xla.sdy.meshes frontend attribute"))
        << tc.kwargs;
    EXPECT_THAT(module.status().message(), HasSubstr(tc.expected_detail))
        << tc.kwargs;
  }
}

TEST_F(CustomKernelRegistryTest, MeshAxisOverflowReturnsInvalidArgument) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kOverflowMeshKernel = R"(
module @overflow_mesh {
  sdy.mesh @mesh = <["a"=4294967296, "b"=4294967296]>
  func.func public @main(
      %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>})
      -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, [{}]>}) {
    return %arg0 : tensor<4xf32>
  }
}
)";
  RegisterCustomKernel("overflow_mesh", "k", kOverflowMeshKernel);
  const absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
      BuildModuleCallingCustomKernel(context, "overflow_mesh", "k");
  EXPECT_THAT(module, StatusIs(error::kInvalidArgument));
  EXPECT_THAT(module.status().message(),
              HasSubstr("mesh axis product overflows int64_t"));
}

TEST_F(CustomKernelRegistryTest,
       SingleDeviceMeshDeviceIdOverflowReturnsInvalidArgument) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kMaxDeviceIdMeshKernel = R"(
module @max_device_id_mesh {
  sdy.mesh @mesh = <[], device_ids=[9223372036854775807]>
  func.func public @main(
      %arg0: tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, []>})
      -> (tensor<4xf32> {sdy.sharding = #sdy.sharding<@mesh, []>}) {
    return %arg0 : tensor<4xf32>
  }
}
)";
  RegisterCustomKernel("max_device_id_mesh", "k", kMaxDeviceIdMeshKernel);
  const absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
      BuildModuleCallingCustomKernel(context, "max_device_id_mesh", "k");
  EXPECT_THAT(module, StatusIs(error::kInvalidArgument));
  EXPECT_THAT(module.status().message(),
              HasSubstr("invalid single-device mesh device id"));
}

TEST_F(CustomKernelRegistryTest,
       InlinedMeshAxisOverflowReturnsInvalidArgument) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kInlinedOverflowMeshKernel = R"(
module @inlined_overflow_mesh {
  func.func public @main(
      %arg0: tensor<4xf32> {
        sdy.sharding = #sdy.sharding<mesh<["a"=4294967296, "b"=4294967296]>, [{}]>
      })
      -> (tensor<4xf32> {
        sdy.sharding = #sdy.sharding<mesh<["a"=4294967296, "b"=4294967296]>, [{}]>
      }) {
    return %arg0 : tensor<4xf32>
  }
}
)";
  RegisterCustomKernel("inlined_overflow_mesh", "k",
                       kInlinedOverflowMeshKernel);
  const absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> module =
      BuildModuleCallingCustomKernel(context, "inlined_overflow_mesh", "k");
  EXPECT_THAT(module, StatusIs(error::kInvalidArgument));
  EXPECT_THAT(module.status().message(),
              HasSubstr("mesh axis product overflows int64_t"));
}

TEST_F(CustomKernelRegistryTest, SingleDeviceMeshUsesDeviceIdForNumPartitions) {
  mlir::MLIRContext context;
  RegisterAllDialects(context);

  constexpr std::string_view kSingleDeviceMeshKernel = R"(
module @single_device_mesh {
  sdy.mesh @mesh = <[], device_ids=[2]>
  func.func public @main(%arg0: tensor<4xf32>) -> tensor<4xf32> {
    %0 = stablehlo.add %arg0, %arg0 {
      sdy.sharding = #sdy.sharding_per_value<[<@mesh, []>]>
    } : tensor<4xf32>
    return %0 : tensor<4xf32>
  }
}
)";
  RegisterCustomKernel("single_device_mesh", "k", kSingleDeviceMeshKernel);
  TT_ASSERT_OK_AND_ASSIGN(
      mlir::OwningOpRef<mlir::ModuleOp> module,
      BuildModuleCallingCustomKernel(context, "single_device_mesh", "k"));
  ExpectNoShardingAttributes(*module);
  EXPECT_THAT(DebugString(module.get()), HasSubstr("stablehlo.add"));
}

}  // namespace
}  // namespace torch_tpu
