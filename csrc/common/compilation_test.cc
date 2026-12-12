/*
 * Copyright 2025 Google LLC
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

#include "csrc/common/compilation.h"

#include <unistd.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/types/span.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compilation_test_helper.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/excess_precision.h"
#include "csrc/common/fingerprint_utils.h"
#include "csrc/common/mlir_test_modules.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/device_assignment.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_instruction.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout_util.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/service/computation_layout.h"
#include "xla/service/device_assignment.h"
#include "xla/service/hlo_module_config.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla.pb.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using absl_testing::IsOkAndHolds;
using absl_testing::StatusIs;
using testing::Contains;
using testing::ElementsAre;
using testing::IsEmpty;
using testing::MatchesRegex;
using testing::Pair;

TEST(ContextStateSnapshotDeathTest, CaptureDoesNotInitializeRuntime) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        const auto& backend = PjrtBackend::GetInstance();
        EXPECT_FALSE(backend.InitAttempted());
        {
          ContextStateSnapshot snapshot = CaptureContextState();
          PushContextStateSnapshot(std::move(snapshot));
          PopContextStateSnapshot();
        }
        EXPECT_FALSE(backend.InitAttempted());
        _exit(testing::Test::HasFailure() ? 1 : 0);
      },
      testing::ExitedWithCode(0), "");
}

// Initializes the TPU PjRt client once per test suite.
class TpuClientTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    // This must be done before MakeCompilerOptions() is called, as the latter
    // depends on the PjRt client.
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    ABSL_CHECK_OK(PjrtBackend::GetInstance().EnsureInitialized());
  }
};

class MakeCompilerOptionsTest : public TpuClientTest {};

UniqueCompileOptions GetCompileOptions(const CompilationMode mode) {
  return GetCompilationSpec(mode).xla_compile_options;
}

TEST_F(MakeCompilerOptionsTest, DefaultOptionsInEagerMode) {
  UniqueCompileOptions options =
      GetCompileOptions(CompilationMode::kFastCompile);
  EXPECT_EQ(options->executable_build_options.optimization_level(),
            xla::ExecutionOptions::EFFORT_O1);
  EXPECT_THAT(options->env_option_overrides,
              Contains(Pair("xla_jf_program_hbm_alignment_in_kib",
                            xla::CompileOptions::OptionOverride(int64_t{1}))));
  EXPECT_THAT(options->env_option_overrides,
              Contains(Pair("xla_tpu_autofdo",
                            xla::CompileOptions::OptionOverride(false))));
  EXPECT_THAT(options->env_option_overrides,
              Contains(Pair("xla_tpu_enable_flash_attention",
                            xla::CompileOptions::OptionOverride(false))));
  EXPECT_THAT(options->env_option_overrides,
              Contains(Pair("xla_tpu_vmem_scavenging_mode",
                            xla::CompileOptions::OptionOverride(
                                "SAFE_IFF_KERNEL_REQUIRED"))));
}

TEST_F(MakeCompilerOptionsTest, DefaultOptionsInTorchCompileMode) {
  UniqueCompileOptions options =
      GetCompileOptions(CompilationMode::kFastRuntime);
  EXPECT_EQ(options->executable_build_options.optimization_level(),
            xla::ExecutionOptions::EFFORT_UNKNOWN);
  EXPECT_THAT(options->env_option_overrides,
              Contains(Pair("xla_jf_program_hbm_alignment_in_kib",
                            xla::CompileOptions::OptionOverride(int64_t{1}))));
  EXPECT_THAT(options->env_option_overrides,
              Contains(Pair("xla_tpu_autofdo",
                            xla::CompileOptions::OptionOverride(false))));
  EXPECT_THAT(options->env_option_overrides,
              Contains(Pair("xla_tpu_enable_flash_attention",
                            xla::CompileOptions::OptionOverride(false))));
  EXPECT_THAT(options->env_option_overrides,
              Contains(Pair("xla_tpu_vmem_scavenging_mode",
                            xla::CompileOptions::OptionOverride(
                                "SAFE_IFF_KERNEL_REQUIRED"))));
}

TEST_F(MakeCompilerOptionsTest, CompilerOptionOverrides) {
  {
    ScopedCompilerOptionOverrides overrides({{"xla_optimization_level", "O1"}});
    UniqueCompileOptions options =
        GetCompileOptions(CompilationMode::kFastCompile);
    EXPECT_EQ(options->executable_build_options.optimization_level(),
              xla::ExecutionOptions::EFFORT_O1);
  }

  {
    ScopedCompilerOptionOverrides overrides({{"xla_optimization_level", "O2"}});
    UniqueCompileOptions options =
        GetCompileOptions(CompilationMode::kFastCompile);
    EXPECT_EQ(options->executable_build_options.optimization_level(),
              xla::ExecutionOptions::EFFORT_O2);
  }

  {
    ScopedCompilerOptionOverrides overrides(
        {{"xla_jf_program_hbm_alignment_in_kib", "16"}});
    UniqueCompileOptions options =
        GetCompileOptions(CompilationMode::kFastCompile);
    EXPECT_THAT(
        options->env_option_overrides,
        ElementsAre(
            Pair("xla_jf_program_hbm_alignment_in_kib",
                 xla::CompileOptions::OptionOverride(std::string("16"))),
            Pair("xla_tpu_autofdo", xla::CompileOptions::OptionOverride(false)),
            Pair("xla_tpu_enable_flash_attention",
                 xla::CompileOptions::OptionOverride(false)),
            Pair("xla_tpu_vmem_scavenging_mode",
                 xla::CompileOptions::OptionOverride(
                     std::string("SAFE_IFF_KERNEL_REQUIRED")))));
  }
}

TEST_F(MakeCompilerOptionsTest, ContextStateSnapshotSharesCompilationContext) {
  std::shared_ptr<const CompilationContext> expected_context;
  ContextStateSnapshot snapshot;
  {
    ScopedCompilerOptionOverrides outer({{"xla_optimization_level", "O1"}});
    ScopedCompilerOptionOverrides inner({
        {"xla_optimization_level", "O2"},
        {"xla_memory_fitting_level", "O0"},
    });
    expected_context = GetCompilationContext();
    snapshot = CaptureContextState();
  }

  std::shared_ptr<const CompilationContext> worker_context;
  std::shared_ptr<const CompilationContext> worker_context_after;
  std::thread worker([&]() {
    {
      PushContextStateSnapshot(snapshot);
      worker_context = GetCompilationContext();
      PopContextStateSnapshot();
    }
    worker_context_after = GetCompilationContext();
  });
  worker.join();

  EXPECT_EQ(worker_context.get(), expected_context.get());
  EXPECT_THAT(worker_context->compiler_option_overrides(),
              ElementsAre(Pair("xla_memory_fitting_level", "O0"),
                          Pair("xla_optimization_level", "O2")));
  EXPECT_NE(worker_context_after.get(), expected_context.get());
  EXPECT_THAT(worker_context_after->compiler_option_overrides(), IsEmpty());
}

TEST_F(MakeCompilerOptionsTest, LocksExcessPrecision) {
  // Ensure the default compilation context is initialized hermetically.
  GetCompileOptions(CompilationMode::kFastCompile);
  EXPECT_TRUE(IsAllowExcessPrecisionLocked());
  const bool current = GetAllowExcessPrecision();
  SetAllowExcessPrecision(current);
  EXPECT_THROW(SetAllowExcessPrecision(!current), torch_tpu::TtError);
}

class TupleArgumentsTest : public TpuClientTest {
 protected:
  void SetUp() override {
    TT_ASSERT_OK_AND_ASSIGN(client_, PjrtBackend::GetInstance().GetClient());
  }

  // Compiles a program that takes the single parameter `parameter_shape` with
  // `parameter_is_tupled_arguments`.
  absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
  CompileWithTupledArguments(const xla::Shape& parameter_shape) {
    xla::XlaBuilder builder("tupled_arguments");
    const xla::XlaOp parameter =
        xla::Parameter(&builder, 0, parameter_shape, "arguments");
    TT_ASSIGN_OR_RETURN(const xla::XlaComputation computation,
                        builder.Build(xla::GetTupleElement(parameter, 0)));
    xla::CompileOptions options;
    options.parameter_is_tupled_arguments = true;
    return client_->CompileAndLoad(computation, std::move(options));
  }

  xla::PjRtClient* client_ = nullptr;
};

// Checks that `loaded_executable` reports the device shapes of 3 arguments:
// f32[2,3], f32[4,5] and f32[6], in this order.
void ExpectDeviceShapesOfThreeArguments(
    std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable) {
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_executable)));
  const absl::Span<const xla::Shape> shapes =
      executable->parameter_device_shapes();
  ASSERT_EQ(shapes.size(), 3);
  for (const xla::Shape& shape : shapes) {
    EXPECT_TRUE(shape.IsArray());
    EXPECT_TRUE(shape.is_static());
    EXPECT_TRUE(shape.has_layout());
  }
  EXPECT_THAT(shapes[0].dimensions(), ElementsAre(2, 3));
  EXPECT_THAT(shapes[1].dimensions(), ElementsAre(4, 5));
  EXPECT_THAT(shapes[2].dimensions(), ElementsAre(6));
}

class DeviceShapesTest : public TpuClientTest {
 protected:
  void SetUp() override {
    TT_ASSERT_OK_AND_ASSIGN(client_, PjrtBackend::GetInstance().GetClient());
  }

  absl::StatusOr<SharedLoadedExecutableWithMetadata> CompileTuplePassthrough() {
    xla::XlaBuilder builder("tupled_outputs");
    const xla::XlaOp p0 = xla::Parameter(
        &builder, 0, xla::ShapeUtil::MakeShape(xla::F32, {2, 3}), "p0");
    const xla::XlaOp p1 = xla::Parameter(
        &builder, 1, xla::ShapeUtil::MakeShape(xla::F32, {4, 5}), "p1");
    TT_ASSIGN_OR_RETURN(const xla::XlaComputation computation,
                        builder.Build(xla::Tuple(&builder, {p0, p1})));
    TT_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
        client_->CompileAndLoad(computation, xla::CompileOptions()));
    return LoadedExecutableWithMetadata::MakeShared(
        std::move(loaded_executable));
  }

  xla::PjRtClient* client_ = nullptr;
};

// The fixture is only used for its compiled executable.
using ExecutableUniqueIdentifierTest = DeviceShapesTest;

TEST_F(ExecutableUniqueIdentifierTest, HasFingerprintAndDeviceAssignment) {
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata executable,
                          CompileTuplePassthrough());
  TT_ASSERT_OK_AND_ASSIGN(const std::string fingerprint,
                          executable->GetExecutable()->FingerprintExecutable());

  TT_ASSERT_OK_AND_ASSIGN(const std::string unique_identifier,
                          executable->unique_identifier());

  EXPECT_THAT(unique_identifier,
              MatchesRegex(absl::StrCat(absl::BytesToHexString(fingerprint),
                                        ";device_assignment=[0-9a-f]{16}")));
}

TEST_F(ExecutableUniqueIdentifierTest, IsKeptByCopiesOfTheExecutable) {
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata executable,
                          CompileTuplePassthrough());
  TT_ASSERT_OK_AND_ASSIGN(const std::string unique_identifier,
                          executable->unique_identifier());

  const SharedLoadedExecutableWithMetadata copy =
      LoadedExecutableWithMetadata::WithArgumentIndices(executable, {1, 0});

  EXPECT_THAT(copy->unique_identifier(), IsOkAndHolds(unique_identifier));
}

TEST_F(DeviceShapesTest, FlattensTupleOutputDeviceShapes) {
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata executable,
                          CompileTuplePassthrough());

  ASSERT_NE(executable->shared_output_device_shapes(), nullptr);
  ASSERT_EQ(executable->output_device_shapes().size(), 2);
  EXPECT_TRUE(executable->output_device_shapes()[0].has_layout());
  EXPECT_TRUE(executable->output_device_shapes()[1].has_layout());
  EXPECT_THAT(executable->output_device_shapes()[0].dimensions(),
              ElementsAre(2, 3));
  EXPECT_THAT(executable->output_device_shapes()[1].dimensions(),
              ElementsAre(4, 5));
  ASSERT_EQ(executable->output_shapes().size(), 2);
  EXPECT_EQ(executable->output_shapes(), executable->output_device_shapes());
  ASSERT_EQ(executable->parameter_device_shapes().size(), 2);
  EXPECT_EQ(executable->output_device_shapes()[0],
            executable->parameter_device_shapes()[0]);
  EXPECT_EQ(executable->output_device_shapes()[1],
            executable->parameter_device_shapes()[1]);
}

TEST_F(DeviceShapesTest,
       BoundedDynamicParameterAndOutputPreserveDynamicDimensionFlags) {
  xla::XlaBuilder dyn_out_builder("bounded_dynamic_output");
  const xla::XlaOp static_in = xla::Parameter(
      &dyn_out_builder, 0, xla::ShapeUtil::MakeShape(xla::F32, {8, 8}), "x");
  const xla::XlaOp dyn_size = xla::Parameter(
      &dyn_out_builder, 1, xla::ShapeUtil::MakeShape(xla::S32, {}), "n");
  TT_ASSERT_OK_AND_ASSIGN(
      const xla::XlaComputation dyn_out_comp,
      dyn_out_builder.Build(xla::SetDimensionSize(static_in, dyn_size, 0)));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> raw_dyn_out,
      client_->CompileAndLoad(dyn_out_comp, xla::CompileOptions()));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata dyn_out_exec,
      LoadedExecutableWithMetadata::MakeShared(std::move(raw_dyn_out)));

  ASSERT_EQ(dyn_out_exec->parameter_device_shapes().size(), 2);
  EXPECT_TRUE(dyn_out_exec->parameter_device_shapes()[0].is_static());
  EXPECT_TRUE(dyn_out_exec->parameter_device_shapes()[1].is_static());
  ASSERT_EQ(dyn_out_exec->output_device_shapes().size(), 1);
  EXPECT_TRUE(dyn_out_exec->output_device_shapes()[0].is_dynamic());
  EXPECT_TRUE(dyn_out_exec->output_device_shapes()[0].is_dynamic_dimension(0));
  EXPECT_FALSE(dyn_out_exec->output_device_shapes()[0].is_dynamic_dimension(1));
  ASSERT_EQ(dyn_out_exec->output_shapes().size(), 1);
  EXPECT_THAT(dyn_out_exec->output_shapes()[0].dimensions(), ElementsAre(8, 8));

  xla::XlaBuilder dyn_param_builder("bounded_dynamic_parameter");
  const xla::Shape dyn_param_shape = xla::ShapeUtil::MakeShape(
      xla::F32, {8, 8}, /*dynamic_dimensions=*/{true, false});
  const xla::XlaOp dyn_in =
      xla::Parameter(&dyn_param_builder, 0, dyn_param_shape, "dyn_x");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation dyn_param_comp,
                          dyn_param_builder.Build(xla::Add(dyn_in, dyn_in)));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> raw_dyn_param,
      client_->CompileAndLoad(dyn_param_comp, xla::CompileOptions()));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata dyn_param_exec,
      LoadedExecutableWithMetadata::MakeShared(std::move(raw_dyn_param)));

  ASSERT_EQ(dyn_param_exec->parameter_device_shapes().size(), 1);
  EXPECT_TRUE(dyn_param_exec->parameter_device_shapes()[0].is_dynamic());
  EXPECT_TRUE(
      dyn_param_exec->parameter_device_shapes()[0].is_dynamic_dimension(0));
  ASSERT_EQ(dyn_param_exec->output_device_shapes().size(), 1);
  EXPECT_TRUE(dyn_param_exec->output_device_shapes()[0].is_dynamic());
  EXPECT_TRUE(
      dyn_param_exec->output_device_shapes()[0].is_dynamic_dimension(0));
}

TEST_F(DeviceShapesTest,
       WithArgumentIndicesPreservesParameterAndOutputDeviceShapes) {
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata executable,
                          CompileTuplePassthrough());
  const SharedLoadedExecutableWithMetadata with_indices =
      LoadedExecutableWithMetadata::WithArgumentIndices(executable, {0, 1});
  EXPECT_EQ(with_indices->parameter_device_shapes(),
            executable->parameter_device_shapes());
  EXPECT_EQ(with_indices->shared_output_device_shapes(),
            executable->shared_output_device_shapes());
}

TEST_F(DeviceShapesTest,
       PreservesParameterAndOutputDeviceShapesAcrossSerialization) {
  // 1. Static tuple-output executable preserves compiled shapes across
  // Tier-2/Tier-3 serialization round-trips.
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata static_exec,
                          CompileTuplePassthrough());
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string serialized_static,
      static_exec->GetLoadedExecutable()->SerializeExecutable());
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_static,
      client_->LoadSerializedExecutable(serialized_static,
                                        /*options=*/std::nullopt,
                                        xla::LoadOptions{}));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata deserialized_static,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_static)));
  EXPECT_EQ(deserialized_static->parameter_device_shapes(),
            static_exec->parameter_device_shapes());
  EXPECT_EQ(deserialized_static->output_device_shapes(),
            static_exec->output_device_shapes());

  // 2. Bounded-dynamic parameter and output flags also survive serialization
  // rather than turning into static upper-bound shapes.
  xla::XlaBuilder dyn_builder("serialized_bounded_dynamic");
  const xla::Shape dyn_param_shape = xla::ShapeUtil::MakeShape(
      xla::F32, {8, 8}, /*dynamic_dimensions=*/{true, false});
  const xla::XlaOp dyn_in =
      xla::Parameter(&dyn_builder, 0, dyn_param_shape, "dyn_x");
  const xla::XlaOp static_in = xla::Parameter(
      &dyn_builder, 1, xla::ShapeUtil::MakeShape(xla::F32, {8, 8}), "static_x");
  TT_ASSERT_OK_AND_ASSIGN(
      const xla::XlaComputation dyn_comp,
      dyn_builder.Build(xla::Tuple(&dyn_builder, {dyn_in, static_in})));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> raw_dyn,
      client_->CompileAndLoad(dyn_comp, xla::CompileOptions()));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata dyn_exec,
      LoadedExecutableWithMetadata::MakeShared(std::move(raw_dyn)));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string serialized_dyn,
      dyn_exec->GetLoadedExecutable()->SerializeExecutable());
  TT_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtLoadedExecutable> loaded_dyn,
                          client_->LoadSerializedExecutable(
                              serialized_dyn,
                              /*options=*/std::nullopt, xla::LoadOptions{}));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata deserialized_dyn,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_dyn)));
  ASSERT_EQ(deserialized_dyn->parameter_device_shapes().size(), 2);
  EXPECT_TRUE(deserialized_dyn->parameter_device_shapes()[0].is_dynamic());
  EXPECT_TRUE(deserialized_dyn->parameter_device_shapes()[1].is_static());
  EXPECT_EQ(deserialized_dyn->parameter_device_shapes(),
            dyn_exec->parameter_device_shapes());
  ASSERT_EQ(deserialized_dyn->output_device_shapes().size(), 2);
  EXPECT_TRUE(deserialized_dyn->output_device_shapes()[0].is_dynamic());
  EXPECT_TRUE(deserialized_dyn->output_device_shapes()[1].is_static());
  EXPECT_EQ(deserialized_dyn->output_device_shapes(),
            dyn_exec->output_device_shapes());
}

TEST_F(DeviceShapesTest,
       DynamicExecutionMetadataGatesOutputDeviceShapesOnOutputTransform) {
  const auto identity_transform =
      +[](std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>> buffers,
          absl::Span<const Shape>)
      -> absl::StatusOr<
          std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>>> {
    return buffers;
  };

  xla::XlaBuilder builder("make_shared_with_transform");
  const xla::XlaOp p0 = xla::Parameter(
      &builder, 0, xla::ShapeUtil::MakeShape(xla::F32, {2, 3}), "p0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation computation,
                          builder.Build(p0));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> raw_executable,
      client_->CompileAndLoad(computation, xla::CompileOptions()));
  UnboundedDynamicExecutionMetadata meta_with_transform;
  meta_with_transform.output_transform = identity_transform;
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata direct_transformed,
      LoadedExecutableWithMetadata::MakeShared(std::move(raw_executable),
                                               /*argument_indices=*/{},
                                               meta_with_transform));
  EXPECT_EQ(direct_transformed->parameter_device_shapes().size(), 1);
  EXPECT_EQ(direct_transformed->shared_output_device_shapes(), nullptr);
  EXPECT_TRUE(direct_transformed->output_device_shapes().empty());
  EXPECT_EQ(direct_transformed->output_shapes().size(), 1);

  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata executable,
                          CompileTuplePassthrough());

  UnboundedDynamicExecutionMetadata meta_without_transform;
  const SharedLoadedExecutableWithMetadata untransformed =
      LoadedExecutableWithMetadata::WithDynamicExecutionMetadata(
          executable, meta_without_transform);
  EXPECT_EQ(untransformed->parameter_device_shapes(),
            executable->parameter_device_shapes());
  EXPECT_EQ(untransformed->shared_output_device_shapes(),
            executable->shared_output_device_shapes());

  const SharedLoadedExecutableWithMetadata transformed =
      LoadedExecutableWithMetadata::WithDynamicExecutionMetadata(
          executable, meta_with_transform);
  EXPECT_EQ(transformed->parameter_device_shapes(),
            executable->parameter_device_shapes());
  EXPECT_EQ(transformed->shared_output_device_shapes(), nullptr);
  EXPECT_TRUE(transformed->output_device_shapes().empty());
  EXPECT_EQ(transformed->output_shapes().size(), 2);
}

TEST_F(TupleArgumentsTest, ReportsParameterDeviceShapesOfTupledArguments) {
  // PJRT takes the elements of the tuple as 3 separate arguments.
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
      CompileWithTupledArguments(xla::ShapeUtil::MakeTupleShape(
          {xla::ShapeUtil::MakeShape(xla::F32, {2, 3}),
           xla::ShapeUtil::MakeShape(xla::F32, {4, 5}),
           xla::ShapeUtil::MakeShape(xla::F32, {6})})));
  ExpectDeviceShapesOfThreeArguments(std::move(loaded_executable));
}

// PJRT only supports one level of tupled arguments (see
// xla::GetParameterShapes), so nested tuples never reach
// GetCompiledDeviceShapes. If that changes, checks that they are flattened in
// order.
TEST_F(TupleArgumentsTest, RejectsOrFlattensNestedTupledArguments) {
  absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>> loaded_executable =
      CompileWithTupledArguments(xla::ShapeUtil::MakeTupleShape(
          {xla::ShapeUtil::MakeShape(xla::F32, {2, 3}),
           xla::ShapeUtil::MakeTupleShape(
               {xla::ShapeUtil::MakeShape(xla::F32, {4, 5}),
                xla::ShapeUtil::MakeShape(xla::F32, {6})})}));
  if (!loaded_executable.ok()) {
    EXPECT_THAT(loaded_executable.status(), StatusIs(error::kInvalidArgument));
    return;
  }
  ExpectDeviceShapesOfThreeArguments(*std::move(loaded_executable));
}

// TPU programs with more than 2000 arguments take them as a single tuple.
constexpr int kFlatArguments = 2000;
constexpr int kTupledArguments = kFlatArguments + 1;

// Returns the parameter shapes of the entry computation of `executable`.
std::vector<xla::Shape> GetEntryParameterShapes(
    const xla::PjRtLoadedExecutable& executable) {
  absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>> modules =
      executable.GetHloModules();
  ABSL_CHECK_OK(modules);             // CRASH_OK
  ABSL_CHECK_EQ(modules->size(), 1);  // CRASH_OK
  const xla::ComputationLayout& layout =
      (*modules)[0]->entry_computation_layout();
  std::vector<xla::Shape> shapes;
  for (int i = 0; i < layout.parameter_count(); ++i) {
    shapes.push_back(layout.parameter_shape(i));
  }
  return shapes;
}

TEST_F(TupleArgumentsTest, TuplesArgumentsAboveThreshold) {
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      CompileAndLoadMlirModule(*client_,
                               MakeSumOfArgumentsModule(kTupledArguments),
                               xla::CompileOptions()));

  const std::vector<xla::Shape> parameter_shapes =
      GetEntryParameterShapes(*executable);
  ASSERT_EQ(parameter_shapes.size(), 1);
  ASSERT_TRUE(parameter_shapes[0].IsTuple());
  EXPECT_EQ(parameter_shapes[0].tuple_shapes().size(), kTupledArguments);
}

TEST_F(TupleArgumentsTest, KeepsArgumentsFlatAtThreshold) {
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      CompileAndLoadMlirModule(*client_,
                               MakeSumOfArgumentsModule(kFlatArguments),
                               xla::CompileOptions()));

  const std::vector<xla::Shape> parameter_shapes =
      GetEntryParameterShapes(*executable);
  ASSERT_EQ(parameter_shapes.size(), kFlatArguments);
  for (const xla::Shape& shape : parameter_shapes) {
    EXPECT_TRUE(shape.IsArray());
  }
}

TEST_F(TupleArgumentsTest, ReportsFlatIndicesOfDonatedParameters) {
  for (const int num_arguments : {2, kTupledArguments}) {
    SCOPED_TRACE(absl::StrCat("num_arguments=", num_arguments));
    // The last argument, whose flat index isn't a parameter number of the
    // tupled program.
    const int donated_argument = num_arguments - 1;
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
        CompileAndLoadMlirModule(
            *client_, MakeSumOfArgumentsModule(num_arguments, donated_argument),
            xla::CompileOptions()));
    TT_ASSERT_OK_AND_ASSIGN(
        const SharedLoadedExecutableWithMetadata executable,
        LoadedExecutableWithMetadata::MakeShared(std::move(loaded_executable)));

    EXPECT_THAT(executable->donated_parameters(),
                ElementsAre(donated_argument));
    EXPECT_THAT(
        LoadedExecutableWithMetadata::WithArgumentIndices(executable, {})
            ->donated_parameters(),
        ElementsAre(donated_argument));
  }
}

TEST_F(TupleArgumentsTest, TuplesExplicitArgumentLayouts) {
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {128, 128});
  *shape.mutable_layout() = xla::LayoutUtil::MakeLayout({1, 0});
  xla::CompileOptions options;
  options.argument_layouts = std::vector<xla::Shape>(kTupledArguments, shape);

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      CompileAndLoadMlirModule(*client_,
                               MakeSumOfArgumentsModule(kTupledArguments),
                               std::move(options)));

  const std::vector<xla::Shape> parameter_shapes =
      GetEntryParameterShapes(*executable);
  ASSERT_EQ(parameter_shapes.size(), 1);
  ASSERT_TRUE(parameter_shapes[0].IsTuple());
  EXPECT_EQ(parameter_shapes[0].tuple_shapes().size(), kTupledArguments);
}

TEST_F(TupleArgumentsTest, KeepsArgumentLayoutsOfAlreadyTupledArguments) {
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, {128, 128});
  *shape.mutable_layout() = xla::LayoutUtil::MakeLayout({1, 0});
  xla::CompileOptions options;
  options.parameter_is_tupled_arguments = true;
  options.argument_layouts =
      std::vector<xla::Shape>{xla::ShapeUtil::MakeTupleShape(
          std::vector<xla::Shape>(kTupledArguments, shape))};

  // The layouts aren't wrapped into a nested tuple again.
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      CompileAndLoadMlirModule(*client_,
                               MakeSumOfArgumentsModule(kTupledArguments),
                               std::move(options)));

  const std::vector<xla::Shape> parameter_shapes =
      GetEntryParameterShapes(*executable);
  ASSERT_EQ(parameter_shapes.size(), 1);
  ASSERT_TRUE(parameter_shapes[0].IsTuple());
  EXPECT_EQ(parameter_shapes[0].tuple_shapes().size(), kTupledArguments);
}

TEST(ContextedModuleCacheTest, CachesFingerprintAndBytecodeThreadSafely) {
  constexpr const char* kModuleA = R"mlir(
    module @site_a {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %y = stablehlo.add %x, %x : tensor<2xf32> loc("a.py":10:1)
        return %y : tensor<2xf32>
      }
    }
  )mlir";
  constexpr const char* kModuleB = R"mlir(
    module @site_b {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %y = stablehlo.add %x, %x : tensor<2xf32> loc("b.py":99:2)
        return %y : tensor<2xf32>
      }
    }
  )mlir";
  auto parse_module = [](const char* src) {
    std::unique_ptr<mlir::MLIRContext> ctx = MakeMlirContext();
    mlir::OwningOpRef<mlir::ModuleOp> mod =
        mlir::parseSourceString<mlir::ModuleOp>(src, ctx.get());
    ABSL_CHECK(mod);
    return ContextedModule(std::move(ctx), std::move(mod));
  };

  ContextedModule mod_a = parse_module(kModuleA);
  ContextedModule mod_b = parse_module(kModuleB);

  // Fingerprints ignore module sym_name and locations; bytecode preserves
  // locations and returns the exact same cached std::string pointer across
  // repeated and concurrent calls.
  const FingerprintType fp_a = mod_a.GetCacheKeyFingerprint();
  EXPECT_EQ(fp_a, mod_b.GetCacheKeyFingerprint());
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<const std::string> bc_a1,
                          mod_a.GetSerializedBytecode());
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<const std::string> bc_a2,
                          mod_a.GetSerializedBytecode());
  EXPECT_EQ(bc_a1.get(), bc_a2.get());

  // Reparsed bytecode must preserve debug locations from kModuleA.
  std::unique_ptr<mlir::MLIRContext> parse_ctx = MakeMlirContext();
  mlir::OwningOpRef<mlir::ModuleOp> reparsed =
      mlir::parseSourceString<mlir::ModuleOp>(*bc_a1, parse_ctx.get());
  ASSERT_TRUE(reparsed);
  EXPECT_THAT(DebugString(*reparsed, DebugStringOptions::kEnableDebugInfo),
              testing::HasSubstr("a.py"));

  // Move construction preserves cached artifacts without re-serializing.
  ContextedModule moved_a = std::move(mod_a);
  EXPECT_EQ(moved_a.GetCacheKeyFingerprint(), fp_a);
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<const std::string> bc_moved,
                          moved_a.GetSerializedBytecode());
  EXPECT_EQ(bc_moved.get(), bc_a1.get());

  // Concurrent first-time reads across threads must remain race-free and share
  // the exact same cached bytecode allocation.
  const std::shared_ptr<ContextedModule> shared_mod =
      std::make_shared<ContextedModule>(parse_module(kModuleA));
  constexpr int kThreads = 8;
  std::vector<FingerprintType> fps(kThreads);
  std::vector<std::shared_ptr<const std::string>> bcs(kThreads);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      fps[t] = shared_mod->GetCacheKeyFingerprint();
      absl::StatusOr<std::shared_ptr<const std::string>> bc =
          shared_mod->GetSerializedBytecode();
      ABSL_CHECK_OK(bc);
      bcs[t] = std::move(*bc);
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }
  for (int t = 0; t < kThreads; ++t) {
    EXPECT_EQ(fps[t], fp_a);
    EXPECT_EQ(bcs[t].get(), bcs[0].get());
  }

  // Move assignment onto a live ContextedModule destroys the old module before
  // its MLIRContext (note: only sanitizer builds such as ASAN catch a reversed
  // destruction order) and preserves the moved module's cached artifacts,
  // device_assignment, and side_effects.
  ContextedModule target_live = parse_module(kModuleB);
  moved_a.set_device_assignment(DeviceAssignment(/*local=*/{0, 1}));
  moved_a.MarkSideEffects(OpSideEffects::kLocal);
  target_live = std::move(moved_a);
  EXPECT_EQ(target_live.GetCacheKeyFingerprint(), fp_a);
  EXPECT_THAT(target_live.device_assignment().local,
              testing::ElementsAre(0, 1));
  EXPECT_EQ(target_live.side_effects(), OpSideEffects::kLocal);
  EXPECT_EQ(moved_a.side_effects(),  // NOLINT(bugprone-use-after-move)
            OpSideEffects::kNone);
  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> bc_move_assigned,
      target_live.GetSerializedBytecode());
  EXPECT_EQ(bc_move_assigned.get(), bc_a1.get());

  // Converting to MaybeOwningMlirModule leaves the module intact.
  xla::MaybeOwningMlirModule maybe_owning =
      std::move(target_live).ToMaybeOwningMlirModule();
  EXPECT_TRUE(maybe_owning.mlir_module() != nullptr);
}

TEST(ContextedModuleCacheTest, MoveSelfAssignAndMovedFromEdgeCases) {
  constexpr const char* kModuleA = R"mlir(
    module {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        return %x : tensor<2xf32>
      }
    }
  )mlir";
  std::unique_ptr<mlir::MLIRContext> ctx = MakeMlirContext();
  mlir::OwningOpRef<mlir::ModuleOp> mlir_mod =
      mlir::parseSourceString<mlir::ModuleOp>(kModuleA, ctx.get());
  ABSL_CHECK(mlir_mod);
  ContextedModule mod(std::move(ctx), std::move(mlir_mod));
  const FingerprintType fp = mod.GetCacheKeyFingerprint();

  // Self-move-assignment must leave the module and its cached fingerprint
  // intact.
  ContextedModule* alias_ptr = &mod;
  mod = std::move(*alias_ptr);
  EXPECT_EQ(mod.GetCacheKeyFingerprint(), fp);

  ContextedModule destination = std::move(mod);
  EXPECT_EQ(destination.GetCacheKeyFingerprint(), fp);
}

// `*DeathTest` suites run before the suites above that spawn threads, so the
// `fork()` in `EXPECT_DEATH` stays safe.
TEST(ContextedModuleCacheDeathTest, MovedFromCacheLookupCrashes) {
  std::unique_ptr<mlir::MLIRContext> ctx = MakeMlirContext();
  mlir::OwningOpRef<mlir::ModuleOp> mlir_mod =
      mlir::parseSourceString<mlir::ModuleOp>("module {}", ctx.get());
  ASSERT_TRUE(mlir_mod);
  ContextedModule mod(std::move(ctx), std::move(mlir_mod));
  const ContextedModule destination = std::move(mod);
  EXPECT_DEATH(
      (void)mod.GetCacheKeyFingerprint(),  // NOLINT(bugprone-use-after-move)
      "moved-from");
}

TEST_F(DeviceShapesTest, CompileAndLoadContextedModuleKeepsModuleAndCache) {
  constexpr const char* kModuleSrc = R"mlir(
    module {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %y = stablehlo.add %x, %x : tensor<2xf32>
        return %y : tensor<2xf32>
      }
    }
  )mlir";
  std::unique_ptr<mlir::MLIRContext> ctx = MakeMlirContext();
  mlir::OwningOpRef<mlir::ModuleOp> mlir_mod =
      mlir::parseSourceString<mlir::ModuleOp>(kModuleSrc, ctx.get());
  ASSERT_TRUE(mlir_mod);
  ContextedModule mod(std::move(ctx), std::move(mlir_mod));

  const std::string text_before =
      DebugString(mod.get(), DebugStringOptions::kEnableDebugInfo);
  const FingerprintType fp_before = mod.GetCacheKeyFingerprint();
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<const std::string> bc_before,
                          mod.GetSerializedBytecode());
  // Allows PJRT to lower in place if it reuses a context; the overload
  // deserializes bytecode into a fresh MLIRContext instead, so `mod` stays
  // unchanged for concurrent readers.
  xla::CompileOptions in_place_options;
  in_place_options.allow_in_place_mlir_modification = true;
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> executable,
      CompileAndLoadMlirModule(*client_, mod, std::move(in_place_options)));
  EXPECT_NE(executable, nullptr);

  // PJRT lowers an isolated fresh-context copy, so the module and its cached
  // artifacts are left unchanged for concurrent readers.
  EXPECT_EQ(DebugString(mod.get(), DebugStringOptions::kEnableDebugInfo),
            text_before);
  EXPECT_EQ(mod.GetCacheKeyFingerprint(), fp_before);
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<const std::string> bc_after,
                          mod.GetSerializedBytecode());
  EXPECT_EQ(bc_after.get(), bc_before.get());

  // Failed compilation also leaves the module's cached artifacts unchanged.
  std::unique_ptr<mlir::MLIRContext> bad_ctx = MakeMlirContext();
  mlir::OwningOpRef<mlir::ModuleOp> bad_mlir =
      mlir::parseSourceString<mlir::ModuleOp>("module {}", bad_ctx.get());
  ASSERT_TRUE(bad_mlir);
  ContextedModule bad_mod(std::move(bad_ctx), std::move(bad_mlir));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::shared_ptr<const std::string> bad_bc_before,
      bad_mod.GetSerializedBytecode());
  EXPECT_FALSE(
      CompileAndLoadMlirModule(*client_, bad_mod, xla::CompileOptions()).ok());
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<const std::string> bad_bc_after,
                          bad_mod.GetSerializedBytecode());
  EXPECT_EQ(bad_bc_after.get(), bad_bc_before.get());
}

TEST_F(DeviceShapesTest, CompileAndLoadContextedModuleConcurrent) {
  constexpr const char* kModuleSrc = R"mlir(
    module {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %y = stablehlo.add %x, %x : tensor<2xf32>
        return %y : tensor<2xf32>
      }
    }
  )mlir";
  std::unique_ptr<mlir::MLIRContext> ctx = MakeMlirContext();
  mlir::OwningOpRef<mlir::ModuleOp> mlir_mod =
      mlir::parseSourceString<mlir::ModuleOp>(kModuleSrc, ctx.get());
  ASSERT_TRUE(mlir_mod);
  ContextedModule mod(std::move(ctx), std::move(mlir_mod));

  std::unique_ptr<mlir::MLIRContext> bad_ctx = MakeMlirContext();
  mlir::OwningOpRef<mlir::ModuleOp> bad_mlir =
      mlir::parseSourceString<mlir::ModuleOp>("module {}", bad_ctx.get());
  ASSERT_TRUE(bad_mlir);
  ContextedModule bad_mod(std::move(bad_ctx), std::move(bad_mlir));

  const FingerprintType fp_before = mod.GetCacheKeyFingerprint();
  TT_ASSERT_OK_AND_ASSIGN(const std::shared_ptr<const std::string> bc_before,
                          mod.GetSerializedBytecode());

  constexpr int kThreads = 4;
  std::vector<absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>>
      valid_results(kThreads);
  std::vector<absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>>
      invalid_results(kThreads);
  std::vector<FingerprintType> fps(kThreads);
  std::vector<std::shared_ptr<const std::string>> bcs(kThreads);
  std::vector<std::thread> threads;
  threads.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    threads.emplace_back([&, t]() {
      valid_results[t] =
          CompileAndLoadMlirModule(*client_, mod, xla::CompileOptions());
      invalid_results[t] =
          CompileAndLoadMlirModule(*client_, bad_mod, xla::CompileOptions());
      fps[t] = mod.GetCacheKeyFingerprint();
      absl::StatusOr<std::shared_ptr<const std::string>> bc =
          mod.GetSerializedBytecode();
      ABSL_CHECK_OK(bc);
      bcs[t] = std::move(*bc);
    });
  }
  for (std::thread& thread : threads) {
    thread.join();
  }

  for (int t = 0; t < kThreads; ++t) {
    TT_ASSERT_OK_AND_ASSIGN(
        const std::unique_ptr<xla::PjRtLoadedExecutable> executable,
        std::move(valid_results[t]));
    EXPECT_NE(executable, nullptr);
    EXPECT_FALSE(invalid_results[t].ok());
    EXPECT_EQ(fps[t], fp_before);
    EXPECT_EQ(bcs[t].get(), bc_before.get());
  }
}

TEST(ContextedModuleSideEffectsTest, MakeDetectsMlirModuleSideEffects) {
  auto make_from_mlir = [](const std::string_view mlir) {
    return ContextedModule::Make(
        [mlir](mlir::MLIRContext& context)
            -> absl::StatusOr<mlir::OwningOpRef<mlir::ModuleOp>> {
          mlir::OwningOpRef<mlir::ModuleOp> mod =
              mlir::parseSourceString<mlir::ModuleOp>(mlir, &context);
          if (!mod) {
            return TT_ERROR(error::kInvalidArgument)
                   << "failed to parse test module";
          }
          return mod;
        });
  };
  constexpr std::string_view kPureMlir = R"mlir(
    module {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %y = stablehlo.add %x, %x : tensor<2xf32>
        return %y : tensor<2xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(const ContextedModule pure_mod,
                          make_from_mlir(kPureMlir));
  EXPECT_EQ(pure_mod.side_effects(), OpSideEffects::kNone);

  constexpr std::string_view kCollectiveMlir = R"mlir(
    module {
      func.func @main(%x: tensor<2xf32>) -> tensor<2xf32> {
        %y = "stablehlo.all_reduce"(%x) <{
          replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>
        }> ({
        ^bb0(%a: tensor<f32>, %b: tensor<f32>):
          %s = stablehlo.add %a, %b : tensor<f32>
          stablehlo.return %s : tensor<f32>
        }) : (tensor<2xf32>) -> tensor<2xf32>
        return %y : tensor<2xf32>
      }
    }
  )mlir";
  TT_ASSERT_OK_AND_ASSIGN(const ContextedModule collective_mod,
                          make_from_mlir(kCollectiveMlir));
  EXPECT_EQ(collective_mod.side_effects(), OpSideEffects::kCollective);

  // Monotonic `MarkSideEffects()` merges with lazy MLIR inspection and survives
  // move construction/assignment without downgrading collectives.
  TT_ASSERT_OK_AND_ASSIGN(ContextedModule overridden_mod,
                          make_from_mlir(kPureMlir));
  overridden_mod.MarkSideEffects(OpSideEffects::kLocal);
  ContextedModule moved_mod = std::move(overridden_mod);
  EXPECT_EQ(moved_mod.side_effects(), OpSideEffects::kLocal);
  moved_mod.MarkSideEffects(OpSideEffects::kCollective);
  TT_ASSERT_OK_AND_ASSIGN(ContextedModule reassigned_mod,
                          make_from_mlir(kPureMlir));
  reassigned_mod = std::move(moved_mod);
  EXPECT_EQ(reassigned_mod.side_effects(), OpSideEffects::kCollective);

  TT_ASSERT_OK_AND_ASSIGN(ContextedModule non_downgraded_collective,
                          make_from_mlir(kCollectiveMlir));
  non_downgraded_collective.MarkSideEffects(OpSideEffects::kLocal);
  EXPECT_EQ(non_downgraded_collective.side_effects(),
            OpSideEffects::kCollective);
}

absl::StatusOr<std::unique_ptr<xla::HloModule>> BuildHloModuleFromComputation(
    const xla::XlaComputation& computation, const int num_partitions = 1) {
  TT_ASSIGN_OR_RETURN(const xla::ProgramShape program_shape,
                      computation.GetProgramShape());
  xla::HloModuleConfig config(program_shape);
  config.set_num_partitions(num_partitions);
  config.set_replica_count(1);
  return xla::HloModule::CreateFromProto(computation.proto(), config);
}

absl::StatusOr<std::unique_ptr<xla::HloModule>> BuildCustomCallHloModule(
    const std::string_view target, const std::string_view opaque,
    const int num_partitions = 1) {
  xla::XlaBuilder builder("custom_call_module");
  const xla::Shape vec_shape = xla::ShapeUtil::MakeShape(xla::F32, {4});
  const xla::XlaOp p0 = xla::Parameter(&builder, 0, vec_shape, "p0");
  xla::CustomCall(&builder, std::string(target), {p0}, vec_shape,
                  std::string(opaque));
  TT_ASSIGN_OR_RETURN(const xla::XlaComputation computation, builder.Build());
  return BuildHloModuleFromComputation(computation, num_partitions);
}

absl::StatusOr<std::unique_ptr<xla::HloModule>> BuildAllReduceHloModule() {
  xla::XlaBuilder add_builder("add");
  const xla::Shape scalar_shape = xla::ShapeUtil::MakeShape(xla::F32, {});
  const xla::XlaOp a = xla::Parameter(&add_builder, 0, scalar_shape, "a");
  const xla::XlaOp b = xla::Parameter(&add_builder, 1, scalar_shape, "b");
  TT_ASSIGN_OR_RETURN(const xla::XlaComputation add_comp,
                      add_builder.Build(xla::Add(a, b)));

  xla::XlaBuilder builder("all_reduce_module");
  const xla::Shape vec_shape = xla::ShapeUtil::MakeShape(xla::F32, {4});
  const xla::XlaOp p0 = xla::Parameter(&builder, 0, vec_shape, "p0");
  xla::ReplicaGroup group;
  group.add_replica_ids(0);
  xla::AllReduce(p0, add_comp, {group});
  TT_ASSIGN_OR_RETURN(const xla::XlaComputation computation, builder.Build());
  return BuildHloModuleFromComputation(computation);
}

TEST(HloModuleHasCollectivesTest, ClassifiesCollectivesAndCustomCalls) {
  xla::XlaBuilder pure_builder("pure");
  const xla::XlaOp p0 = xla::Parameter(
      &pure_builder, 0, xla::ShapeUtil::MakeShape(xla::F32, {4}), "p0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation pure_comp,
                          pure_builder.Build(xla::Add(p0, p0)));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<xla::HloModule> pure_module,
                          BuildHloModuleFromComputation(pure_comp));
  EXPECT_FALSE(HloModuleHasCollectives(*pure_module));

  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<xla::HloModule> ar_module,
                          BuildAllReduceHloModule());
  EXPECT_TRUE(HloModuleHasCollectives(*ar_module));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<xla::HloModule> ragged_module,
      BuildCustomCallHloModule("ragged_all_to_all", /*opaque=*/""));
  EXPECT_TRUE(HloModuleHasCollectives(*ragged_module));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<xla::HloModule> non_comm_tpu_call,
      BuildCustomCallHloModule(
          "tpu_custom_call",
          R"({"custom_call_config":{"body":"","has_communication":false}})"));
  EXPECT_FALSE(HloModuleHasCollectives(*non_comm_tpu_call));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<xla::HloModule> comm_tpu_call,
      BuildCustomCallHloModule(
          "tpu_custom_call",
          R"({"custom_call_config":{"body":"","has_communication":true}})"));
  EXPECT_TRUE(HloModuleHasCollectives(*comm_tpu_call));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<xla::HloModule> bad_tpu_call,
      BuildCustomCallHloModule("tpu_custom_call", "{malformed"));
  EXPECT_TRUE(HloModuleHasCollectives(*bad_tpu_call));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<xla::HloModule> single_partition_sc,
      BuildCustomCallHloModule("SparseDenseMatmul", /*opaque=*/"",
                               /*num_partitions=*/1));
  EXPECT_FALSE(HloModuleHasCollectives(*single_partition_sc));

  TT_ASSERT_OK_AND_ASSIGN(
      const std::unique_ptr<xla::HloModule> multi_partition_sc,
      BuildCustomCallHloModule("SparseDenseMatmul", /*opaque=*/"",
                               /*num_partitions=*/2));
  EXPECT_TRUE(HloModuleHasCollectives(*multi_partition_sc));
}

class FakeHloModulesLoadedExecutable final : public xla::PjRtLoadedExecutable {
 public:
  FakeHloModulesLoadedExecutable(
      absl_nonnull std::unique_ptr<xla::PjRtLoadedExecutable> wrapped,
      absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>> hlo_modules)
      : wrapped_(std::move(wrapped)), hlo_modules_(std::move(hlo_modules)) {}

  xla::PjRtExecutable* GetExecutable() const override {
    return wrapped_->GetExecutable();
  }
  xla::PjRtClient* client() const override { return wrapped_->client(); }
  const xla::DeviceAssignment& device_assignment() const override {
    return wrapped_->device_assignment();
  }
  absl::Span<xla::PjRtDevice* const> addressable_devices() const override {
    return wrapped_->addressable_devices();
  }
  absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>> GetHloModules()
      const override {
    return hlo_modules_;
  }
  void Delete() override { wrapped_->Delete(); }
  bool IsDeleted() const override { return wrapped_->IsDeleted(); }
  absl::StatusOr<std::vector<std::vector<std::unique_ptr<xla::PjRtBuffer>>>>
  Execute(absl::Span<const std::vector<xla::PjRtBuffer*>> argument_handles,
          const xla::ExecuteOptions& options,
          std::optional<std::vector<xla::Future<>>>& returned_futures)
      const override {
    return wrapped_->Execute(argument_handles, options, returned_futures);
  }
  absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>> ExecuteSharded(
      absl::Span<xla::PjRtBuffer* const> argument_handles,
      xla::PjRtDevice* device, const xla::ExecuteOptions& options,
      std::optional<xla::Future<>>& returned_future,
      bool fill_future) const override {
    return wrapped_->ExecuteSharded(argument_handles, device, options,
                                    returned_future, fill_future);
  }
  absl::StatusOr<std::vector<std::unique_ptr<xla::PjRtBuffer>>> ExecutePortable(
      absl::Span<xla::PjRtBuffer* const> argument_handles,
      xla::PjRtDevice* device, const xla::ExecuteOptions& options,
      std::optional<xla::Future<>>& returned_future,
      bool fill_future) const override {
    return wrapped_->ExecutePortable(argument_handles, device, options,
                                     returned_future, fill_future);
  }

 private:
  absl_nonnull std::unique_ptr<xla::PjRtLoadedExecutable> wrapped_;
  absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>> hlo_modules_;
};

using LoadedExecutableCollectivesTest = DeviceShapesTest;

TEST_F(LoadedExecutableCollectivesTest,
       TracksCollectivesAndFailsClosedOnMissingOrMultiModuleHlo) {
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata pure_exec,
                          CompileTuplePassthrough());
  EXPECT_FALSE(pure_exec->has_collectives());

  // Wrap a compiled executable to exercise `LoadedExecutableWithMetadata`
  // scanning `GetHloModules()` directly (single-device XLA optimization elides
  // trivial `replica_groups=[[0]]` AllReduce before `GetHloModules()`).
  auto make_wrapped =
      [this](absl::StatusOr<std::vector<std::shared_ptr<xla::HloModule>>> mods)
      -> absl::StatusOr<SharedLoadedExecutableWithMetadata> {
    xla::XlaBuilder b("wrap");
    const xla::XlaOp p =
        xla::Parameter(&b, 0, xla::ShapeUtil::MakeShape(xla::F32, {2}), "p");
    TT_ASSIGN_OR_RETURN(const xla::XlaComputation comp, b.Build(p));
    TT_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtLoadedExecutable> raw,
                        client_->CompileAndLoad(comp, xla::CompileOptions()));
    auto fake = std::make_unique<FakeHloModulesLoadedExecutable>(
        std::move(raw), std::move(mods));
    return LoadedExecutableWithMetadata::MakeShared(std::move(fake));
  };

  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::HloModule> ar_hlo,
                          BuildAllReduceHloModule());
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata ar_exec,
      make_wrapped(
          std::vector<std::shared_ptr<xla::HloModule>>{std::move(ar_hlo)}));
  EXPECT_TRUE(ar_exec->has_collectives());
  EXPECT_TRUE(LoadedExecutableWithMetadata::WithArgumentIndices(ar_exec, {0})
                  ->has_collectives());

  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata err_exec,
      make_wrapped(absl::Status(TT_ERROR(error::kPythonNotImplementedError)
                                << "no HLO modules")));
  EXPECT_TRUE(err_exec->has_collectives());

  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata empty_exec,
      make_wrapped(std::vector<std::shared_ptr<xla::HloModule>>{}));
  EXPECT_TRUE(empty_exec->has_collectives());

  // Multi-module case: first module pure, second module collective -> true.
  xla::XlaBuilder pb("pure");
  const xla::XlaOp pp =
      xla::Parameter(&pb, 0, xla::ShapeUtil::MakeShape(xla::F32, {4}), "pp");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation pc, pb.Build(pp));
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::HloModule> pure_hlo,
                          BuildHloModuleFromComputation(pc));
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::HloModule> col_hlo,
                          BuildAllReduceHloModule());
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata multi_exec,
      make_wrapped(std::vector<std::shared_ptr<xla::HloModule>>{
          std::move(pure_hlo), std::move(col_hlo)}));
  EXPECT_TRUE(multi_exec->has_collectives());
}

}  // namespace
}  // namespace torch_tpu
