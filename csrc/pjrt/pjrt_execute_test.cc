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

#include "csrc/pjrt/pjrt_execute.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/compilation.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/mlir_test_modules.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/pjrt/counting_pjrt_buffer_test_util.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/hlo/ir/hlo_computation.h"
#include "xla/hlo/ir/hlo_module.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using absl_testing::StatusIs;
using testing::Each;
using testing::ElementsAre;
using testing::HasSubstr;
using testing::IsEmpty;
using testing::Optional;
using testing::UnorderedElementsAre;

class PjrtExecuteTest : public testing::Test {
 protected:
  void SetUp() override {
    ResetArgumentRelayoutFallbackCount();
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    TT_ASSERT_OK_AND_ASSIGN(client_, PjrtBackend::GetInstance().GetClient());
    ASSERT_FALSE(client_->addressable_devices().empty());
    TT_ASSERT_OK_AND_ASSIGN(
        memory_space_,
        client_->addressable_devices()[0]->default_memory_space());
  }

  void TearDown() override { PjrtBackend::GetInstance().Shutdown(); }

  xla::PjRtClient* client_;
  xla::PjRtMemorySpace* memory_space_ = nullptr;
};

// An XLA computation and its unbounded dynamic execution metadata.
struct DynamicMetadataProgram {
  xla::XlaComputation computation;
  UnboundedDynamicExecutionMetadata metadata;
};

// Returns a 4-parameter XLA computation with 1 logical input (N = 1) and
// 1 logical output (M = 1):
//   param 0: f32[2, 3] (logical input 0)
//   param 1: f32[2, 3] (pre-allocated donated output 0)
//   param 2: s32[2]    (disjoint metadata for param 0)
//   param 3: s32[2]    (disjoint metadata for param 1)
// Computation returns:
//   param 0 + dim0(param 2) + dim1(param 3)
absl::StatusOr<DynamicMetadataProgram> MakeDynamicMetadataProgram() {
  xla::XlaBuilder builder("dynamic_metadata_test");
  xla::Shape data_shape =
      xla::ShapeUtil::MakeShape(xla::F32, /*dimensions=*/{2, 3});
  xla::LayoutUtil::SetToDefaultLayout(&data_shape);
  xla::Shape meta_shape =
      xla::ShapeUtil::MakeShape(xla::S32, /*dimensions=*/{2});
  xla::LayoutUtil::SetToDefaultLayout(&meta_shape);

  xla::XlaOp p0 = xla::Parameter(&builder, 0, data_shape, "input_0");
  xla::XlaOp p1 = xla::Parameter(&builder, 1, data_shape, "donated_out_0");
  xla::XlaOp p2 = xla::Parameter(&builder, 2, meta_shape, "meta_in0_s32");
  xla::XlaOp p3 = xla::Parameter(&builder, 3, meta_shape, "meta_out0_s32");

  // Extract dim 0 from p2 (value = 2) and dim 1 from p3 (value = 3).
  // Insert into p1.
  xla::XlaOp dim0_s32 = xla::Reshape(xla::Slice(p2, {0}, {1}, {1}), {});
  xla::XlaOp dim0_f32 = xla::ConvertElementType(dim0_s32, xla::F32);
  xla::XlaOp dim1_s32 = xla::Reshape(xla::Slice(p3, {1}, {2}, {1}), {});
  xla::XlaOp dim1_f32 = xla::ConvertElementType(dim1_s32, xla::F32);
  xla::XlaOp c0 = xla::ConstantR0<int32_t>(&builder, 0);
  xla::XlaOp sum_dims = xla::Add(dim0_f32, dim1_f32);
  xla::XlaOp result = xla::DynamicUpdateSlice(
      p1, xla::Add(p0, xla::Broadcast(sum_dims, {2, 3})), {c0, c0});

  DynamicMetadataProgram program;
  TT_ASSIGN_OR_RETURN(program.computation, builder.Build(result));

  UnboundedDynamicExecutionMetadata& dynamic_meta = program.metadata;
  dynamic_meta.logical_input_to_pjrt_param = {0};
  dynamic_meta.donated_output_params.push_back(
      UnboundedDynamicExecutionMetadata::DonatedOutputParam{
          .logical_output_idx = 0,
          .pjrt_param_idx = 1,
      });
  dynamic_meta.metadata_params = {
      UnboundedDynamicExecutionMetadata::MetadataParamBinding{
          .buffer_pjrt_idx = 0,  // logical input 0
          .shape_pjrt_idx = 2,
      },
      UnboundedDynamicExecutionMetadata::MetadataParamBinding{
          .buffer_pjrt_idx = 1,  // donated output 0
          .shape_pjrt_idx = 3,
      }};
  dynamic_meta.pjrt_param_shapes = {
      data_shape,
      data_shape,
      meta_shape,
      meta_shape,
  };
  return program;
}

TEST_F(PjrtExecuteTest,
       Execute_WithDynamicExecutionMetadata_RoutesInputsOutputsAndMetadata) {
  TT_ASSERT_OK_AND_ASSIGN(DynamicMetadataProgram program,
                          MakeDynamicMetadataProgram());
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(program.computation, xla::CompileOptions()));

  TT_ASSERT_OK_AND_ASSIGN(
      SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec),
                                               /*argument_indices=*/{},
                                               std::move(program.metadata)));

  // Create logical input buffer on device with all 10.0f values.
  const std::vector<float> host_input(6, 10.0f);
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> input_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{2, 3},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          /*device_layout=*/nullptr));

  const Shape logical_shape({2, 3}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(PjRtBufferPointers outputs,
                          Execute(executable, {input_buf.get()},
                                  /*logical_output_shapes=*/{logical_shape}));

  ASSERT_EQ(outputs.size(), 1);
  xla::PjRtBuffer* output_buf = outputs[0].get();
  ASSERT_NE(output_buf, nullptr);

  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                          output_buf->ToLiteral().Await());

  // Each output element should be input (10.0f) + dim_0 (2.0f) + dim_1 (3.0f)
  // = 15.0f.
  EXPECT_THAT(out_literal->data<float>(),
              ElementsAre(15.0f, 15.0f, 15.0f, 15.0f, 15.0f, 15.0f));
}

// Returns a f32[128,128] device buffer filled with `value`, in the on-device
// `layout` if given.
absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> MakeFilledBuffer(
    xla::PjRtClient& client, xla::PjRtMemorySpace* memory_space,
    const float value, const xla::Layout* absl_nullable layout = nullptr) {
  const std::vector<float> host_data(128 * 128, value);
  return client.BufferFromHostBuffer(
      host_data.data(), xla::F32, /*dims=*/{128, 128},
      /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
      /*on_done_with_host_buffer=*/nullptr, memory_space, layout);
}

TEST_F(PjrtExecuteTest, Execute_WithTupledArguments_DonatesFirstArgument) {
  // More than 2000 arguments, so the program takes them as a single tuple.
  constexpr int kNumArguments = 2001;
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
      CompileAndLoadMlirModule(*client_,
                               MakeSumOfArgumentsModule(kNumArguments),
                               xla::CompileOptions()));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<std::shared_ptr<xla::HloModule>> hlo_modules,
      loaded_executable->GetHloModules());
  ASSERT_EQ(hlo_modules.size(), 1);
  ASSERT_EQ(hlo_modules[0]->entry_computation()->num_parameters(), 1);
  TT_ASSERT_OK_AND_ASSIGN(
      SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_executable)));

  std::vector<std::unique_ptr<xla::PjRtBuffer>> inputs;
  std::vector<xla::PjRtBuffer*> arguments;
  for (int i = 0; i < kNumArguments; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<xla::PjRtBuffer> input,
        MakeFilledBuffer(*client_, memory_space_, /*value=*/i + 1));
    arguments.push_back(input.get());
    inputs.push_back(std::move(input));
  }
  TT_ASSERT_OK_AND_ASSIGN(const std::uintptr_t donated_address,
                          client_->UnsafeBufferPointer(inputs[0].get()));

  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers outputs,
      Execute(executable, arguments, /*logical_output_shapes=*/{}));

  ASSERT_EQ(outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                          outputs[0]->ToLiteral().Await());
  EXPECT_THAT(
      out_literal->data<float>(),
      Each(static_cast<float>(kNumArguments * (kNumArguments + 1) / 2)));
  // The output reuses the donated buffer instead of allocating a new one.
  EXPECT_TRUE(inputs[0]->IsDeleted());
  for (int i = 1; i < kNumArguments; ++i) {
    EXPECT_FALSE(inputs[i]->IsDeleted());
  }
  TT_ASSERT_OK_AND_ASSIGN(const std::uintptr_t output_address,
                          client_->UnsafeBufferPointer(outputs[0].get()));
  EXPECT_EQ(output_address, donated_address);
}

TEST_F(PjrtExecuteTest, Execute_WithTupledArguments_KeepsNonDonatableArgument) {
  // More than 2000 arguments, so the program takes them as a single tuple.
  constexpr int kNumArguments = 2001;
  // The last argument, whose flat index isn't the tuple's parameter number.
  constexpr int kDonatedArgument = kNumArguments - 1;
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
      CompileAndLoadMlirModule(
          *client_, MakeSumOfArgumentsModule(kNumArguments, kDonatedArgument),
          xla::CompileOptions()));
  TT_ASSERT_OK_AND_ASSIGN(
      SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_executable)));
  ASSERT_THAT(executable->donated_parameters(), ElementsAre(kDonatedArgument));

  std::vector<std::unique_ptr<xla::PjRtBuffer>> inputs;
  std::vector<xla::PjRtBuffer*> arguments;
  for (int i = 0; i < kNumArguments; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<xla::PjRtBuffer> input,
        MakeFilledBuffer(*client_, memory_space_, /*value=*/1.0f));
    arguments.push_back(input.get());
    inputs.push_back(std::move(input));
  }

  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers outputs,
      Execute(executable, arguments, /*logical_output_shapes=*/{},
              ArgumentLayoutValidation::kValidate,
              /*known_argument_shapes=*/{}, BufferDonationPolicy::kAllow,
              /*non_donatable_parameters=*/{kDonatedArgument}));

  ASSERT_EQ(outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                          outputs[0]->ToLiteral().Await());
  EXPECT_THAT(out_literal->data<float>(),
              Each(static_cast<float>(kNumArguments)));
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> kept_literal,
                          inputs[kDonatedArgument]->ToLiteral().Await());
  EXPECT_THAT(kept_literal->data<float>(), Each(1.0f));
}

TEST_F(PjrtExecuteTest,
       Execute_WithTupledArguments_RelayoutsOrRejectsArgumentInAnotherLayout) {
  // More than 2000 arguments, so the program takes them as a single tuple.
  constexpr int kNumArguments = 2001;
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
      CompileAndLoadMlirModule(*client_,
                               MakeSumOfArgumentsModule(kNumArguments),
                               xla::CompileOptions()));
  TT_ASSERT_OK_AND_ASSIGN(
      SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_executable)));

  // Column-major takes as many bytes as the default row-major layout, so PJRT
  // alone would silently misread the argument. Use distinct non-constant values
  // in argument 2 so silent transposition is caught.
  constexpr int kDim = 128;
  const xla::Layout column_major({0, 1}, {xla::Tile({8, 128})});
  std::vector<float> arg2_host(kDim * kDim);
  for (int r = 0; r < kDim; ++r) {
    for (int c = 0; c < kDim; ++c) {
      arg2_host[r * kDim + c] = static_cast<float>(r * 1000 + c);
    }
  }
  std::vector<std::unique_ptr<xla::PjRtBuffer>> inputs;
  std::vector<xla::PjRtBuffer*> arguments;
  for (int i = 0; i < kNumArguments; ++i) {
    std::unique_ptr<xla::PjRtBuffer> input;
    if (i == 2) {
      TT_ASSERT_OK_AND_ASSIGN(
          input,
          client_->BufferFromHostBuffer(
              arg2_host.data(), xla::F32, /*dims=*/{kDim, kDim},
              /*byte_strides=*/std::nullopt,
              xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
              /*on_done_with_host_buffer=*/nullptr, memory_space_,
              &column_major));
    } else {
      TT_ASSERT_OK_AND_ASSIGN(
          input, MakeFilledBuffer(*client_, memory_space_, /*value=*/1.0f));
    }
    arguments.push_back(input.get());
    inputs.push_back(std::move(input));
  }

  // Strict validation rejects the mismatched argument without relayouting.
  EXPECT_THAT(
      Execute(executable, arguments, /*logical_output_shapes=*/{},
              ArgumentLayoutValidation::kValidateStrict),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected argument 2 to have on-device layout")));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 0);

  // Default kValidate relayouts argument 2 on-device and produces exact sums.
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers outputs,
      Execute(executable, arguments, /*logical_output_shapes=*/{},
              ArgumentLayoutValidation::kValidate));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 1);
  ASSERT_EQ(outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                          outputs[0]->ToLiteral().Await());
  std::vector<float> expected(kDim * kDim);
  for (int i = 0; i < kDim * kDim; ++i) {
    expected[i] = static_cast<float>(kNumArguments - 1) + arg2_host[i];
  }
  EXPECT_EQ(out_literal->data<float>(), absl::MakeConstSpan(expected));
}

TEST_F(PjrtExecuteTest,
       Execute_ArgumentLayoutValidation_ValidatesRelayoutsOrSkipsAsRequested) {
  xla::XlaBuilder builder("layout_validation_test");
  const xla::Shape default_layout_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, /*dimensions=*/{8, 8},
                                               /*minor_to_major=*/{1, 0});
  const xla::XlaOp p0 =
      xla::Parameter(&builder, 0, default_layout_shape, "input_0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation computation,
                          builder.Build(p0));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {default_layout_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(computation, compile_options));

  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec),
                                               /*argument_indices=*/{}));

  // Create an input buffer with a transposed on-device layout ({0, 1}) and
  // asymmetric values so silent misinterpretation is caught.
  const xla::Shape transposed_layout_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, /*dimensions=*/{8, 8},
                                               /*minor_to_major=*/{0, 1});
  std::vector<float> host_input(64);
  for (int r = 0; r < 8; ++r) {
    for (int c = 0; c < 8; ++c) {
      host_input[r * 8 + c] = static_cast<float>(r * 100 + c);
    }
  }
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> mismatched_input_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          &transposed_layout_shape.layout()));

  const Shape logical_shape({8, 8}, mlir::ElementType::F32);

  // With ArgumentLayoutValidation::kValidateStrict, Execute() rejects the
  // mismatched layout before calling PjRtLoadedExecutable::Execute.
  EXPECT_THAT(
      Execute(executable, {mismatched_input_buf.get()},
              /*logical_output_shapes=*/{logical_shape},
              ArgumentLayoutValidation::kValidateStrict),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected argument 0 to have on-device layout")));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 0);

  // With ArgumentLayoutValidation::kValidate, Execute() relayouts the argument
  // on-device and produces exact elementwise results.
  TT_ASSERT_OK_AND_ASSIGN(PjRtBufferPointers relaid_out_result,
                          Execute(executable, {mismatched_input_buf.get()},
                                  /*logical_output_shapes=*/{logical_shape},
                                  ArgumentLayoutValidation::kValidate));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 1);
  ASSERT_EQ(relaid_out_result.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> relaid_out_literal,
                          relaid_out_result[0]->ToLiteral().Await());
  EXPECT_EQ(relaid_out_literal->data<float>(), absl::MakeConstSpan(host_input));

  // With ArgumentLayoutValidation::kSkip, Execute() skips validation/relayout
  // and dispatches directly to PJRT.
  TT_ASSERT_OK_AND_ASSIGN(PjRtBufferPointers skipped_result,
                          Execute(executable, {mismatched_input_buf.get()},
                                  /*logical_output_shapes=*/{logical_shape},
                                  ArgumentLayoutValidation::kSkip));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 1);
  EXPECT_EQ(skipped_result.size(), 1);
}

TEST_F(PjrtExecuteTest,
       Execute_ArgumentLayoutValidation_QueriesOnDeviceShapeOncePerBuffer) {
  xla::XlaBuilder builder("layout_validation_count_test");
  const xla::Shape default_layout_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, /*dimensions=*/{8, 8},
                                               /*minor_to_major=*/{1, 0});
  const xla::XlaOp p0 =
      xla::Parameter(&builder, 0, default_layout_shape, "input_0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation computation,
                          builder.Build(p0));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {default_layout_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(computation, compile_options));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec),
                                               /*argument_indices=*/{}));

  const xla::Shape transposed_layout_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, /*dimensions=*/{8, 8},
                                               /*minor_to_major=*/{0, 1});
  const std::vector<float> host_input(64, 1.0f);
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> raw_input_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          &transposed_layout_shape.layout()));

  const auto on_device_shape_calls = std::make_shared<std::atomic<int>>(0);
  CountingPjRtBuffer counting_buf(std::move(raw_input_buf),
                                  on_device_shape_calls);
  const Shape logical_shape({8, 8}, mlir::ElementType::F32);

  EXPECT_THAT(
      Execute(executable, {&counting_buf},
              /*logical_output_shapes=*/{logical_shape},
              ArgumentLayoutValidation::kValidateStrict),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected argument 0 to have on-device layout")));
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 1);
}

TEST_F(PjrtExecuteTest,
       Execute_KnownArgumentShapes_ValidatesFastAndSlowPathsWithoutQuerying) {
  xla::XlaBuilder builder("known_argument_shapes_test");
  const xla::Shape default_layout_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, /*dimensions=*/{8, 8},
                                               /*minor_to_major=*/{1, 0});
  const xla::XlaOp p0 =
      xla::Parameter(&builder, 0, default_layout_shape, "input_0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation computation,
                          builder.Build(p0));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {default_layout_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(computation, compile_options));
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata executable,
                          LoadedExecutableWithMetadata::MakeShared(
                              std::make_unique<CountingPjRtLoadedExecutable>(
                                  std::move(loaded_exec)),
                              /*argument_indices=*/{}));
  ASSERT_EQ(executable->parameter_device_shapes().size(), 1);
  const xla::Shape& param_shape = executable->parameter_device_shapes()[0];

  const std::vector<float> host_input(64, 1.0f);
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> raw_input_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          /*device_layout=*/nullptr));

  const auto on_device_shape_calls = std::make_shared<std::atomic<int>>(0);
  CountingPjRtBuffer counting_buf(std::move(raw_input_buf),
                                  on_device_shape_calls);
  const Shape logical_shape({8, 8}, mlir::ElementType::F32);

  // 1. Same shape address hits the pointer-equality check.
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers fast_outputs,
      Execute(executable, {&counting_buf},
              /*logical_output_shapes=*/{logical_shape},
              ArgumentLayoutValidation::kValidate, {&param_shape}));
  ASSERT_EQ(fast_outputs.size(), 1);
  ASSERT_EQ(fast_outputs[0]->GetReadyFuture().Await(), absl::OkStatus());
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 0);

  // 2. Separate copy with distinct address exercises the value-based layout
  // comparison without querying `counting_buf.on_device_shape()`.
  const xla::Shape distinct_copy = param_shape;
  ASSERT_NE(&distinct_copy, &param_shape);
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers slow_outputs,
      Execute(executable, {&counting_buf},
              /*logical_output_shapes=*/{logical_shape},
              ArgumentLayoutValidation::kValidate, {&distinct_copy}));
  ASSERT_EQ(slow_outputs.size(), 1);
  ASSERT_EQ(slow_outputs[0]->GetReadyFuture().Await(), absl::OkStatus());
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 0);

  // 3. Mismatched layout in `known_argument_shapes` is rejected under strict
  // validation without querying `counting_buf.on_device_shape()`.
  xla::Shape mismatched_known_shape = param_shape;
  *mismatched_known_shape.mutable_layout() =
      xla::Layout({0, 1}, {xla::Tile({8, 128})});
  EXPECT_THAT(
      Execute(executable, {&counting_buf},
              /*logical_output_shapes=*/{logical_shape},
              ArgumentLayoutValidation::kValidateStrict,
              {&mismatched_known_shape}),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected argument 0 to have on-device layout")));
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 0);
}

TEST_F(PjrtExecuteTest,
       Execute_KnownArgumentShapes_AllowsDimensionMismatchAndPartialSpans) {
  // 1. Partial `known_argument_shapes` on a 2-argument executable: arg 0 uses
  // its known shape (0 calls) while arg 1 falls back to `on_device_shape()` (1
  // call).
  xla::XlaBuilder two_arg_builder("partial_known_shapes");
  const xla::Shape arg_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::F32, /*dimensions=*/{8, 8}, /*minor_to_major=*/{1, 0});
  const xla::XlaOp p0 = xla::Parameter(&two_arg_builder, 0, arg_shape, "p0");
  const xla::XlaOp p1 = xla::Parameter(&two_arg_builder, 1, arg_shape, "p1");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation two_arg_comp,
                          two_arg_builder.Build(xla::Add(p0, p1)));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> raw_two_arg,
      client_->CompileAndLoad(two_arg_comp, xla::CompileOptions()));
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata two_arg_exec,
                          LoadedExecutableWithMetadata::MakeShared(
                              std::make_unique<CountingPjRtLoadedExecutable>(
                                  std::move(raw_two_arg))));

  const std::vector<float> host_input(64, 2.0f);
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> raw_buf0,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          /*device_layout=*/nullptr));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> raw_buf1,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          /*device_layout=*/nullptr));

  const auto calls0 = std::make_shared<std::atomic<int>>(0);
  const auto calls1 = std::make_shared<std::atomic<int>>(0);
  CountingPjRtBuffer buf0(std::move(raw_buf0), calls0);
  CountingPjRtBuffer buf1(std::move(raw_buf1), calls1);
  const Shape logical_shape({8, 8}, mlir::ElementType::F32);

  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers partial_outputs,
      Execute(two_arg_exec, {&buf0, &buf1}, {logical_shape},
              ArgumentLayoutValidation::kValidate,
              {&two_arg_exec->parameter_device_shapes()[0]}));
  ASSERT_EQ(partial_outputs.size(), 1);
  ASSERT_EQ(partial_outputs[0]->GetReadyFuture().Await(), absl::OkStatus());
  EXPECT_EQ(calls0->load(std::memory_order_relaxed), 0);
  EXPECT_EQ(calls1->load(std::memory_order_relaxed), 1);

  // 2. A real one-element `f32[1]` buffer passed to a scalar `f32[]` parameter
  // (e.g. FlashAttention's RNG seed) has different dimensions (`{1}` vs `{}`)
  // and `minor_to_major` (`{0}` vs `{}`). Passing its true on-device shape
  // skips the layout comparison without querying `on_device_shape()`.
  xla::XlaBuilder scalar_builder("scalar_param_reinterpretation");
  const xla::Shape scalar_shape = xla::ShapeUtil::MakeShape(xla::F32, {});
  const xla::XlaOp scalar_param =
      xla::Parameter(&scalar_builder, 0, scalar_shape, "seed");
  TT_ASSERT_OK_AND_ASSIGN(
      const xla::XlaComputation scalar_comp,
      scalar_builder.Build(xla::Add(scalar_param, scalar_param)));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> raw_scalar_exec,
      client_->CompileAndLoad(scalar_comp, xla::CompileOptions()));
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata scalar_exec,
                          LoadedExecutableWithMetadata::MakeShared(
                              std::make_unique<CountingPjRtLoadedExecutable>(
                                  std::move(raw_scalar_exec))));

  const float seed_val = 7.0f;
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> raw_one_elem_buf,
      client_->BufferFromHostBuffer(
          &seed_val, xla::F32, /*dims=*/{1},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          /*device_layout=*/nullptr));
  const xla::Shape true_one_elem_shape = raw_one_elem_buf->on_device_shape();

  const auto one_elem_calls = std::make_shared<std::atomic<int>>(0);
  CountingPjRtBuffer one_elem_buf(std::move(raw_one_elem_buf), one_elem_calls);
  const Shape scalar_logical_shape({}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers reinterpreted_outputs,
      Execute(scalar_exec, {&one_elem_buf}, {scalar_logical_shape},
              ArgumentLayoutValidation::kValidate, {&true_one_elem_shape}));
  ASSERT_EQ(reinterpreted_outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> scalar_literal,
                          reinterpreted_outputs[0]->ToLiteral().Await());
  EXPECT_THAT(scalar_literal->data<float>(), ElementsAre(14.0f));
  EXPECT_EQ(one_elem_calls->load(std::memory_order_relaxed), 0);
}

TEST_F(PjrtExecuteTest, Execute_WithTupledArguments_UsesKnownArgumentShapes) {
  constexpr int kNumArguments = 2001;
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_executable,
      CompileAndLoadMlirModule(*client_,
                               MakeSumOfArgumentsModule(kNumArguments),
                               xla::CompileOptions()));
  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata executable,
                          LoadedExecutableWithMetadata::MakeShared(
                              std::make_unique<CountingPjRtLoadedExecutable>(
                                  std::move(loaded_executable))));
  ASSERT_EQ(executable->parameter_device_shapes().size(), kNumArguments);

  const auto on_device_shape_calls = std::make_shared<std::atomic<int>>(0);
  std::vector<std::unique_ptr<CountingPjRtBuffer>> inputs;
  std::vector<xla::PjRtBuffer*> arguments;
  std::vector<const xla::Shape* absl_nullable> known_shapes;
  inputs.reserve(kNumArguments);
  arguments.reserve(kNumArguments);
  known_shapes.reserve(kNumArguments);
  for (int i = 0; i < kNumArguments; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> raw_input,
                            MakeFilledBuffer(*client_, memory_space_, 1.0f));
    auto counting = std::make_unique<CountingPjRtBuffer>(std::move(raw_input),
                                                         on_device_shape_calls);
    arguments.push_back(counting.get());
    inputs.push_back(std::move(counting));
    known_shapes.push_back(&executable->parameter_device_shapes()[i]);
  }

  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers outputs,
      Execute(executable, std::move(arguments), /*logical_output_shapes=*/{},
              ArgumentLayoutValidation::kValidate, known_shapes));
  ASSERT_EQ(outputs.size(), 1);
  ASSERT_EQ(outputs[0]->GetReadyFuture().Await(), absl::OkStatus());
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 0);
}

TEST_F(PjrtExecuteTest,
       Execute_WithDynamicExecutionMetadata_ResetsKnownArgumentShapes) {
  // Physical param 0 is S32[2] metadata; physical param 1 is the logical input
  // f32[8, 8] compiled for default layout {1, 0}.
  xla::XlaBuilder builder("dynamic_resets_known_shapes");
  const xla::Shape meta_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::S32, {2}, {0});
  const xla::Shape data_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, {8, 8}, {1, 0});
  xla::Parameter(&builder, 0, meta_shape, "meta_s32");
  const xla::XlaOp p1 = xla::Parameter(&builder, 1, data_shape, "input_0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation computation,
                          builder.Build(p1));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {meta_shape, data_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(computation, compile_options));

  UnboundedDynamicExecutionMetadata dynamic_meta;
  dynamic_meta.logical_input_to_pjrt_param = {1};
  dynamic_meta.pjrt_param_shapes = {meta_shape, data_shape};

  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(
          std::make_unique<CountingPjRtLoadedExecutable>(
              std::move(loaded_exec)),
          /*argument_indices=*/{}, std::move(dynamic_meta)));

  // Supply a logical input buffer in transposed layout {0, 1}, while passing a
  // `known_argument_shapes` span claiming default layout. Because `Execute`
  // clears `known_argument_shapes` after remapping arguments, layout validation
  // queries `counting_buf.on_device_shape()` and rejects physical argument 1.
  const xla::Shape transposed_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, {8, 8}, {0, 1});
  const std::vector<float> host_input(64, 1.0f);
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> raw_mismatched_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          &transposed_shape.layout()));

  const auto on_device_shape_calls = std::make_shared<std::atomic<int>>(0);
  CountingPjRtBuffer counting_buf(std::move(raw_mismatched_buf),
                                  on_device_shape_calls);
  const Shape logical_shape({8, 8}, mlir::ElementType::F32);
  const std::vector<const xla::Shape* absl_nullable> stale_known_shapes = {
      &executable->parameter_device_shapes()[0],
      &executable->parameter_device_shapes()[1],
  };

  EXPECT_THAT(
      Execute(executable, {&counting_buf},
              /*logical_output_shapes=*/{logical_shape},
              ArgumentLayoutValidation::kValidateStrict, stale_known_shapes),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected argument 1 to have on-device layout")));
  EXPECT_EQ(on_device_shape_calls->load(std::memory_order_relaxed), 1);
}

TEST_F(PjrtExecuteTest,
       Execute_PortableWithDynamicExecutionMetadata_RunsOnProcessDevice) {
  TT_ASSERT_OK_AND_ASSIGN(DynamicMetadataProgram program,
                          MakeDynamicMetadataProgram());
  xla::CompileOptions compile_options;
  compile_options.compile_portable_executable = true;
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(program.computation, compile_options));
  auto counting_exec =
      std::make_unique<CountingPjRtLoadedExecutable>(std::move(loaded_exec));
  const CountingPjRtLoadedExecutable* const counting_exec_ptr =
      counting_exec.get();
  ASSERT_THAT(counting_exec->addressable_devices(), IsEmpty());
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(counting_exec),
                                               /*argument_indices=*/{},
                                               std::move(program.metadata)));
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtDevice* const process_device,
                          PjrtBackend::GetInstance().GetDevice());

  const std::vector<float> host_input(6, 10.0f);
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> input_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{2, 3},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          /*device_layout=*/nullptr));

  const Shape logical_shape({2, 3}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(PjRtBufferPointers outputs,
                          Execute(executable, {input_buf.get()},
                                  /*logical_output_shapes=*/{logical_shape}));

  // `Execute` succeeds only if `ExecutePortable` filled the future that keeps
  // the ephemeral buffers alive until the execution completes.
  EXPECT_THAT(counting_exec_ptr->last_portable_fill_future(), Optional(true));
  ASSERT_EQ(outputs.size(), 1);
  EXPECT_EQ(outputs[0]->device(), process_device);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                          outputs[0]->ToLiteral().Await());
  EXPECT_THAT(out_literal->data<float>(),
              ElementsAre(15.0f, 15.0f, 15.0f, 15.0f, 15.0f, 15.0f));
}

TEST_F(PjrtExecuteTest,
       Execute_PortableWithoutEphemeralBuffers_RunsOnProcessDevice) {
  xla::CompileOptions compile_options;
  compile_options.compile_portable_executable = true;
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      CompileAndLoadMlirModule(*client_,
                               MakeSumOfArgumentsModule(/*num_arguments=*/2),
                               compile_options));
  auto counting_exec =
      std::make_unique<CountingPjRtLoadedExecutable>(std::move(loaded_exec));
  const CountingPjRtLoadedExecutable* const counting_exec_ptr =
      counting_exec.get();
  ASSERT_THAT(counting_exec->addressable_devices(), IsEmpty());
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(counting_exec)));
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtDevice* const process_device,
                          PjrtBackend::GetInstance().GetDevice());

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> input0,
      MakeFilledBuffer(*client_, memory_space_, /*value=*/1.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> input1,
      MakeFilledBuffer(*client_, memory_space_, /*value=*/2.0f));

  TT_ASSERT_OK_AND_ASSIGN(PjRtBufferPointers outputs,
                          Execute(executable, {input0.get(), input1.get()},
                                  /*logical_output_shapes=*/{}));

  EXPECT_THAT(counting_exec_ptr->last_portable_fill_future(), Optional(false));
  ASSERT_EQ(outputs.size(), 1);
  EXPECT_EQ(outputs[0]->device(), process_device);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                          outputs[0]->ToLiteral().Await());
  EXPECT_THAT(out_literal->data<float>(), Each(3.0f));
}

TEST_F(PjrtExecuteTest, Execute_SuppressesDonationForStaticExecutable) {
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      CompileAndLoadMlirModule(*client_,
                               MakeSumOfArgumentsModule(/*num_arguments=*/2),
                               xla::CompileOptions()));
  auto counting_exec =
      std::make_unique<CountingPjRtLoadedExecutable>(std::move(loaded_exec));
  const CountingPjRtLoadedExecutable* const counting_exec_ptr =
      counting_exec.get();
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(counting_exec)));

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> input0,
      MakeFilledBuffer(*client_, memory_space_, /*value=*/1.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> input1,
      MakeFilledBuffer(*client_, memory_space_, /*value=*/2.0f));

  // `MakeSumOfArgumentsModule` marks arg 0 as `jax.buffer_donor`; suppressing
  // donation marks all logical inputs non-donatable and keeps `input0` alive.
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers suppressed_outputs,
      Execute(executable, {input0.get(), input1.get()},
              /*logical_output_shapes=*/{}, ArgumentLayoutValidation::kValidate,
              /*known_argument_shapes=*/{}, BufferDonationPolicy::kSuppress));
  EXPECT_THAT(counting_exec_ptr->last_non_donatable_input_indices(),
              UnorderedElementsAre(0, 1));
  EXPECT_FALSE(input0->IsDeleted());
  EXPECT_FALSE(input1->IsDeleted());
  ASSERT_EQ(suppressed_outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> suppressed_literal,
                          suppressed_outputs[0]->ToLiteral().Await());
  EXPECT_THAT(suppressed_literal->data<float>(), Each(3.0f));

  // Allowing donation leaves `non_donatable_input_indices` empty and donates
  // `input0`.
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers donated_outputs,
      Execute(executable, {input0.get(), input1.get()},
              /*logical_output_shapes=*/{}, ArgumentLayoutValidation::kValidate,
              /*known_argument_shapes=*/{}, BufferDonationPolicy::kAllow));
  EXPECT_THAT(counting_exec_ptr->last_non_donatable_input_indices(), IsEmpty());
  EXPECT_TRUE(input0->IsDeleted());
  EXPECT_FALSE(input1->IsDeleted());
  ASSERT_EQ(donated_outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> donated_literal,
                          donated_outputs[0]->ToLiteral().Await());
  EXPECT_THAT(donated_literal->data<float>(), Each(3.0f));
}

TEST_F(
    PjrtExecuteTest,
    Execute_WithDynamicExecutionMetadata_SuppressesOnlyLogicalInputDonation) {
  // Place the pre-allocated donated output at physical param 0 and logical
  // input 0 at physical param 1 so `non_donatable_input_indices` distinguishes
  // `logical_input_to_pjrt_param` ({1}) from sequential logical indices ({0}).
  // Logical input 0 is a buffer donor, so its donation is observable.
  xla::XlaBuilder builder("dynamic_suppress_donation_test");
  xla::Shape data_shape =
      xla::ShapeUtil::MakeShape(xla::F32, /*dimensions=*/{2, 3});
  xla::LayoutUtil::SetToDefaultLayout(&data_shape);
  xla::Shape meta_shape =
      xla::ShapeUtil::MakeShape(xla::S32, /*dimensions=*/{2});
  xla::LayoutUtil::SetToDefaultLayout(&meta_shape);

  const xla::XlaOp p0_out =
      xla::Parameter(&builder, 0, data_shape, "donated_out_0");
  const xla::XlaOp p1_in = xla::Parameter(&builder, 1, data_shape, "input_0");
  const xla::XlaOp p2_meta_in =
      xla::Parameter(&builder, 2, meta_shape, "meta_in0_s32");
  const xla::XlaOp p3_meta_out =
      xla::Parameter(&builder, 3, meta_shape, "meta_out0_s32");

  const xla::XlaOp dim0_f32 = xla::ConvertElementType(
      xla::Reshape(xla::Slice(p2_meta_in, {0}, {1}, {1}), {}), xla::F32);
  const xla::XlaOp dim1_f32 = xla::ConvertElementType(
      xla::Reshape(xla::Slice(p3_meta_out, {1}, {2}, {1}), {}), xla::F32);
  const xla::XlaOp c0 = xla::ConstantR0<int32_t>(&builder, 0);
  const xla::XlaOp result = xla::DynamicUpdateSlice(
      p0_out,
      xla::Add(p1_in, xla::Broadcast(xla::Add(dim0_f32, dim1_f32), {2, 3})),
      {c0, c0});
  builder.AddBufferDonor(/*param_number=*/1, /*param_index=*/{});
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation computation,
                          builder.Build(result));

  UnboundedDynamicExecutionMetadata dynamic_meta;
  dynamic_meta.logical_input_to_pjrt_param = {1};
  dynamic_meta.donated_output_params.push_back(
      UnboundedDynamicExecutionMetadata::DonatedOutputParam{
          .logical_output_idx = 0,
          .pjrt_param_idx = 0,
      });
  dynamic_meta.metadata_params = {
      UnboundedDynamicExecutionMetadata::MetadataParamBinding{
          .buffer_pjrt_idx = 1,
          .shape_pjrt_idx = 2,
      },
      UnboundedDynamicExecutionMetadata::MetadataParamBinding{
          .buffer_pjrt_idx = 0,
          .shape_pjrt_idx = 3,
      }};
  dynamic_meta.pjrt_param_shapes = {
      data_shape,
      data_shape,
      meta_shape,
      meta_shape,
  };

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(computation, xla::CompileOptions()));
  auto counting_exec =
      std::make_unique<CountingPjRtLoadedExecutable>(std::move(loaded_exec));
  const CountingPjRtLoadedExecutable* const counting_exec_ptr =
      counting_exec.get();
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(counting_exec),
                                               /*argument_indices=*/{},
                                               std::move(dynamic_meta)));

  const std::vector<float> host_input(6, 10.0f);
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> input_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{2, 3},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          /*device_layout=*/nullptr));

  const Shape logical_shape({2, 3}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers suppressed_outputs,
      Execute(executable, {input_buf.get()},
              /*logical_output_shapes=*/{logical_shape},
              ArgumentLayoutValidation::kValidate,
              /*known_argument_shapes=*/{}, BufferDonationPolicy::kSuppress));
  EXPECT_THAT(counting_exec_ptr->last_non_donatable_input_indices(),
              UnorderedElementsAre(1));
  EXPECT_FALSE(input_buf->IsDeleted());
  ASSERT_EQ(suppressed_outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> suppressed_literal,
                          suppressed_outputs[0]->ToLiteral().Await());
  EXPECT_THAT(suppressed_literal->data<float>(),
              ElementsAre(15.0f, 15.0f, 15.0f, 15.0f, 15.0f, 15.0f));

  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers allowed_outputs,
      Execute(executable, {input_buf.get()},
              /*logical_output_shapes=*/{logical_shape},
              ArgumentLayoutValidation::kValidate,
              /*known_argument_shapes=*/{}, BufferDonationPolicy::kAllow));
  EXPECT_THAT(counting_exec_ptr->last_non_donatable_input_indices(), IsEmpty());
  EXPECT_TRUE(input_buf->IsDeleted());
  ASSERT_EQ(allowed_outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> allowed_literal,
                          allowed_outputs[0]->ToLiteral().Await());
  EXPECT_THAT(allowed_literal->data<float>(),
              ElementsAre(15.0f, 15.0f, 15.0f, 15.0f, 15.0f, 15.0f));
}

TEST_F(PjrtExecuteTest,
       Execute_RelayoutFallback_ConvertsMinorToMajorTilesAnd3D) {
  // 1. 2D compact tile {1, 0:T(2, 128)} -> {0, 1:T(8, 128)} on f32[2, 256]
  // (2nd-minor dim == 2 is valid for compact T(2, 128) tiling on TPU).
  {
    const xla::Shape col_major_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::F32, /*dimensions=*/{2, 256}, /*minor_to_major=*/{0, 1},
        /*tiles=*/{xla::Tile({8, 128})});
    xla::XlaBuilder builder("relayout_2d_compact_to_col_major");
    const xla::XlaOp p0 = xla::Parameter(&builder, 0, col_major_shape, "p0");
    TT_ASSERT_OK_AND_ASSIGN(
        const xla::XlaComputation comp,
        builder.Build(xla::Add(p0, xla::ConstantR0<float>(&builder, 10.0f))));

    xla::CompileOptions compile_options;
    compile_options.argument_layouts = {col_major_shape};
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
        client_->CompileAndLoad(comp, compile_options));
    TT_ASSERT_OK_AND_ASSIGN(
        const SharedLoadedExecutableWithMetadata executable,
        LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec)));

    std::vector<float> host_input(2 * 256);
    for (int r = 0; r < 2; ++r) {
      for (int c = 0; c < 256; ++c) {
        host_input[r * 256 + c] = static_cast<float>(r * 1000 + c);
      }
    }
    const xla::Layout row_major_t2({1, 0}, {xla::Tile({2, 128})});
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<xla::PjRtBuffer> mismatched_buf,
        client_->BufferFromHostBuffer(
            host_input.data(), xla::F32, /*dims=*/{2, 256},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/nullptr, memory_space_,
            &row_major_t2));

    const Shape logical_shape({2, 256}, mlir::ElementType::F32);
    TT_ASSERT_OK_AND_ASSIGN(
        PjRtBufferPointers outputs,
        Execute(executable, {mismatched_buf.get()}, {logical_shape}));
    EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 1);
    ASSERT_EQ(outputs.size(), 1);
    TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                            outputs[0]->ToLiteral().Await());
    std::vector<float> expected(host_input.size());
    for (size_t i = 0; i < host_input.size(); ++i) {
      expected[i] = host_input[i] + 10.0f;
    }
    const xla::Literal out_row_major =
        out_literal->Relayout(xla::LayoutUtil::GetDefaultLayoutForR2());
    EXPECT_EQ(out_row_major.data<float>(), absl::MakeConstSpan(expected));
  }

  // 2. 3D {0, 2, 1} -> {2, 1, 0} with non-constant values.
  {
    const xla::Shape default_3d = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::F32, /*dimensions=*/{4, 8, 16}, /*minor_to_major=*/{2, 1, 0});
    xla::XlaBuilder builder("relayout_3d");
    const xla::XlaOp p0 = xla::Parameter(&builder, 0, default_3d, "p0");
    TT_ASSERT_OK_AND_ASSIGN(
        const xla::XlaComputation comp,
        builder.Build(xla::Mul(p0, xla::ConstantR0<float>(&builder, 2.0f))));

    xla::CompileOptions compile_options;
    compile_options.argument_layouts = {default_3d};
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
        client_->CompileAndLoad(comp, compile_options));
    TT_ASSERT_OK_AND_ASSIGN(
        const SharedLoadedExecutableWithMetadata executable,
        LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec)));

    std::vector<float> host_input(4 * 8 * 16);
    for (size_t i = 0; i < host_input.size(); ++i) {
      host_input[i] = static_cast<float>(i + 1);
    }
    const xla::Layout custom_3d({0, 2, 1});
    TT_ASSERT_OK_AND_ASSIGN(
        std::unique_ptr<xla::PjRtBuffer> mismatched_buf,
        client_->BufferFromHostBuffer(
            host_input.data(), xla::F32, /*dims=*/{4, 8, 16},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/nullptr, memory_space_, &custom_3d));

    const Shape logical_shape({4, 8, 16}, mlir::ElementType::F32);
    TT_ASSERT_OK_AND_ASSIGN(
        PjRtBufferPointers outputs,
        Execute(executable, {mismatched_buf.get()}, {logical_shape}));
    EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 2);
    ASSERT_EQ(outputs.size(), 1);
    TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                            outputs[0]->ToLiteral().Await());
    std::vector<float> expected(host_input.size());
    for (size_t i = 0; i < host_input.size(); ++i) {
      expected[i] = host_input[i] * 2.0f;
    }
    EXPECT_EQ(out_literal->data<float>(), absl::MakeConstSpan(expected));
  }
}

TEST_F(PjrtExecuteTest, Execute_RelayoutFallback_CachesCompiledExecutable) {
  ClearArgumentRelayoutCache();
  ASSERT_EQ(GetArgumentRelayoutCacheSize(), 0);

  const xla::Shape expected_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::F32, /*dimensions=*/{8, 16}, /*minor_to_major=*/{1, 0});
  xla::XlaBuilder builder("relayout_cache_test");
  const xla::XlaOp p0 = xla::Parameter(&builder, 0, expected_shape, "p0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation comp, builder.Build(p0));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {expected_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(comp, compile_options));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec)));

  std::vector<float> host_input(8 * 16);
  for (size_t i = 0; i < host_input.size(); ++i) {
    host_input[i] = static_cast<float>(i);
  }
  const xla::Layout mismatched_layout({0, 1});
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> mismatched_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 16},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          &mismatched_layout));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> matched_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 16},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          &expected_shape.layout()));

  const Shape logical_shape({8, 16}, mlir::ElementType::F32);

  // Matched buffer takes the fast path without touching the relayout cache.
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers matched_out,
      Execute(executable, {matched_buf.get()}, {logical_shape}));
  ASSERT_EQ(matched_out[0]->GetReadyFuture().Await(), absl::OkStatus());
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 0);
  EXPECT_EQ(GetArgumentRelayoutCacheSize(), 0);

  // First mismatched execution compiles and caches the 1-op copy executable.
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers first_out,
      Execute(executable, {mismatched_buf.get()}, {logical_shape}));
  ASSERT_EQ(first_out[0]->GetReadyFuture().Await(), absl::OkStatus());
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 1);
  EXPECT_EQ(GetArgumentRelayoutCacheSize(), 1);

  // Second mismatched execution hits the cache (cache size stays 1).
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers second_out,
      Execute(executable, {mismatched_buf.get()}, {logical_shape}));
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> second_literal,
                          second_out[0]->ToLiteral().Await());
  EXPECT_EQ(second_literal->data<float>(), absl::MakeConstSpan(host_input));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 2);
  EXPECT_EQ(GetArgumentRelayoutCacheSize(), 1);
}

TEST_F(PjrtExecuteTest,
       Execute_RelayoutFallback_DeduplicatesAliasedDonatedArguments) {
  // Both parameters are marked as buffer donors (`p0 + 2 * p1`). Passing the
  // same mismatched buffer for both parameters must deduplicate the relayout,
  // mark both slots non-donatable to prevent double-donation, preserve the
  // caller's original buffer, and produce `3 * x`.
  const xla::Shape expected_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::F32, /*dimensions=*/{8, 8}, /*minor_to_major=*/{1, 0});
  xla::XlaBuilder builder("relayout_aliased_donors");
  const xla::XlaOp p0 = xla::Parameter(&builder, 0, expected_shape, "p0");
  const xla::XlaOp p1 = xla::Parameter(&builder, 1, expected_shape, "p1");
  builder.AddBufferDonor(/*param_number=*/0, /*param_index=*/{});
  builder.AddBufferDonor(/*param_number=*/1, /*param_index=*/{});
  const xla::XlaOp result =
      xla::Add(p0, xla::Mul(p1, xla::ConstantR0<float>(&builder, 2.0f)));
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation comp,
                          builder.Build(result));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {expected_shape, expected_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(comp, compile_options));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec)));

  std::vector<float> host_input(64);
  for (int r = 0; r < 8; ++r) {
    for (int c = 0; c < 8; ++c) {
      host_input[r * 8 + c] = static_cast<float>(r * 10 + c + 1);
    }
  }
  const xla::Layout mismatched_layout({0, 1});
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> mismatched_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_,
          &mismatched_layout));

  const Shape logical_shape({8, 8}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers outputs,
      Execute(executable, {mismatched_buf.get(), mismatched_buf.get()},
              {logical_shape}, ArgumentLayoutValidation::kValidate,
              /*known_argument_shapes=*/{}, BufferDonationPolicy::kAllow));

  // Deduplicated: only 1 relayout executed for the 2 aliased argument slots.
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 1);
  ASSERT_EQ(outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                          outputs[0]->ToLiteral().Await());
  std::vector<float> expected(64);
  for (size_t i = 0; i < 64; ++i) {
    expected[i] = 3.0f * host_input[i];
  }
  EXPECT_EQ(out_literal->data<float>(), absl::MakeConstSpan(expected));

  // Caller's original buffer remains live and unmodified.
  EXPECT_FALSE(mismatched_buf->IsDeleted());
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> orig_literal,
                          mismatched_buf->ToLiteral().Await());
  const xla::Literal orig_row_major =
      orig_literal->Relayout(xla::LayoutUtil::GetDefaultLayoutForR2());
  EXPECT_EQ(orig_row_major.data<float>(), absl::MakeConstSpan(host_input));
}

TEST_F(PjrtExecuteTest,
       Execute_RelayoutFallback_MultipleDistinctMismatchedArguments) {
  const xla::Shape expected_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::F32, /*dimensions=*/{4, 8, 16}, /*minor_to_major=*/{2, 1, 0});
  xla::XlaBuilder builder("relayout_two_distinct");
  const xla::XlaOp p0 = xla::Parameter(&builder, 0, expected_shape, "p0");
  const xla::XlaOp p1 = xla::Parameter(&builder, 1, expected_shape, "p1");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation comp,
                          builder.Build(xla::Sub(p0, p1)));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {expected_shape, expected_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(comp, compile_options));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec)));

  constexpr int kNumElems = 4 * 8 * 16;
  std::vector<float> host0(kNumElems);
  std::vector<float> host1(kNumElems);
  for (int i = 0; i < kNumElems; ++i) {
    host0[i] = static_cast<float>(i * 3 + 1);
    host1[i] = static_cast<float>((kNumElems - i) * 2);
  }
  const xla::Layout perm_021({0, 2, 1});
  const xla::Layout perm_102({1, 0, 2});
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> buf0,
      client_->BufferFromHostBuffer(
          host0.data(), xla::F32, /*dims=*/{4, 8, 16},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_, &perm_021));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> buf1,
      client_->BufferFromHostBuffer(
          host1.data(), xla::F32, /*dims=*/{4, 8, 16},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_, &perm_102));

  const Shape logical_shape({4, 8, 16}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers outputs,
      Execute(executable, {buf0.get(), buf1.get()}, {logical_shape}));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 2);
  ASSERT_EQ(outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                          outputs[0]->ToLiteral().Await());
  std::vector<float> expected(kNumElems);
  for (int i = 0; i < kNumElems; ++i) {
    expected[i] = host0[i] - host1[i];
  }
  EXPECT_EQ(out_literal->data<float>(), absl::MakeConstSpan(expected));
}

TEST_F(PjrtExecuteTest,
       Execute_RelayoutFallback_ClearedOnShutdownAndReinitializes) {
  auto run_once = [this]() -> absl::Status {
    const xla::Shape expected_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
        xla::F32, /*dimensions=*/{8, 8}, /*minor_to_major=*/{1, 0});
    xla::XlaBuilder builder("relayout_shutdown_test");
    const xla::XlaOp p0 = xla::Parameter(&builder, 0, expected_shape, "p0");
    TT_ASSIGN_OR_RETURN(const xla::XlaComputation comp, builder.Build(p0));

    xla::CompileOptions compile_options;
    compile_options.argument_layouts = {expected_shape};
    TT_ASSIGN_OR_RETURN(std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
                        client_->CompileAndLoad(comp, compile_options));
    TT_ASSIGN_OR_RETURN(
        const SharedLoadedExecutableWithMetadata executable,
        LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec)));

    std::vector<float> host_input(64);
    for (size_t i = 0; i < 64; ++i) {
      host_input[i] = static_cast<float>(i);
    }
    const xla::Layout mismatched_layout({0, 1});
    TT_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtBuffer> mismatched_buf,
        client_->BufferFromHostBuffer(
            host_input.data(), xla::F32, /*dims=*/{8, 8},
            /*byte_strides=*/std::nullopt,
            xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
            /*on_done_with_host_buffer=*/nullptr, memory_space_,
            &mismatched_layout));
    const Shape logical_shape({8, 8}, mlir::ElementType::F32);
    TT_ASSIGN_OR_RETURN(
        PjRtBufferPointers outputs,
        Execute(executable, {mismatched_buf.get()}, {logical_shape}));
    TT_ASSIGN_OR_RETURN(std::shared_ptr<xla::Literal> out_literal,
                        outputs[0]->ToLiteral().Await());
    EXPECT_EQ(out_literal->data<float>(), absl::MakeConstSpan(host_input));
    return absl::OkStatus();
  };

  ASSERT_EQ(run_once(), absl::OkStatus());
  EXPECT_GT(GetArgumentRelayoutCacheSize(), 0);

  // Shutdown must clear the relayout cache before destroying the PjRtClient.
  PjrtBackend::GetInstance().Shutdown();
  EXPECT_EQ(GetArgumentRelayoutCacheSize(), 0);

  // Re-initialize and confirm relayout fallback works cleanly on the new
  // client without stale cached executables.
  TT_ASSERT_OK_AND_ASSIGN(client_, PjrtBackend::GetInstance().GetClient());
  TT_ASSERT_OK_AND_ASSIGN(
      memory_space_, client_->addressable_devices()[0]->default_memory_space());
  ASSERT_EQ(run_once(), absl::OkStatus());
  EXPECT_EQ(GetArgumentRelayoutCacheSize(), 1);
}

TEST_F(PjrtExecuteTest,
       Execute_RelayoutFallback_WithDynamicExecutionMetadataRelayoutsInput) {
  xla::XlaBuilder builder("dynamic_relayout_input");
  const xla::Shape meta_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::S32, {2}, {0});
  const xla::Shape data_shape =
      xla::ShapeUtil::MakeShapeWithDenseLayout(xla::F32, {8, 8}, {1, 0});
  xla::Parameter(&builder, 0, meta_shape, "meta_s32");
  const xla::XlaOp p1 = xla::Parameter(&builder, 1, data_shape, "input_0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation computation,
                          builder.Build(p1));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {meta_shape, data_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(computation, compile_options));

  UnboundedDynamicExecutionMetadata dynamic_meta;
  dynamic_meta.logical_input_to_pjrt_param = {1};
  dynamic_meta.pjrt_param_shapes = {meta_shape, data_shape};
  dynamic_meta.metadata_params = {
      UnboundedDynamicExecutionMetadata::MetadataParamBinding{
          .buffer_pjrt_idx = 1,
          .shape_pjrt_idx = 0,
      }};

  TT_ASSERT_OK_AND_ASSIGN(const SharedLoadedExecutableWithMetadata executable,
                          LoadedExecutableWithMetadata::MakeShared(
                              std::move(loaded_exec), /*argument_indices=*/{},
                              std::move(dynamic_meta)));

  std::vector<float> host_input(64);
  for (int r = 0; r < 8; ++r) {
    for (int c = 0; c < 8; ++c) {
      host_input[r * 8 + c] = static_cast<float>(r * 100 + c);
    }
  }
  const xla::Layout col_major({0, 1});
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> mismatched_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{8, 8},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_, &col_major));

  const Shape logical_shape({8, 8}, mlir::ElementType::F32);
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtBufferPointers outputs,
      Execute(executable, {mismatched_buf.get()}, {logical_shape},
              ArgumentLayoutValidation::kValidate));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 1);
  ASSERT_EQ(outputs.size(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> out_literal,
                          outputs[0]->ToLiteral().Await());
  EXPECT_EQ(out_literal->data<float>(), absl::MakeConstSpan(host_input));
}

TEST_F(PjrtExecuteTest,
       Execute_RelayoutFallback_RejectsSparseCore1DTiled2DBuffer) {
  // 1D SparseCore tiling (`T(8)`) on a 2D array must be rejected cleanly
  // instead of attempting a TensorCore copy.
  const xla::Shape expected_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
      xla::F32, /*dimensions=*/{16, 16}, /*minor_to_major=*/{1, 0});
  xla::XlaBuilder builder("reject_sparsecore_t8");
  const xla::XlaOp p0 = xla::Parameter(&builder, 0, expected_shape, "p0");
  TT_ASSERT_OK_AND_ASSIGN(const xla::XlaComputation comp, builder.Build(p0));

  xla::CompileOptions compile_options;
  compile_options.argument_layouts = {expected_shape};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> loaded_exec,
      client_->CompileAndLoad(comp, compile_options));
  TT_ASSERT_OK_AND_ASSIGN(
      const SharedLoadedExecutableWithMetadata executable,
      LoadedExecutableWithMetadata::MakeShared(std::move(loaded_exec)));

  const xla::Layout sparsecore_t8({1, 0}, {xla::Tile({8})});
  const std::vector<float> host_input(256, 1.0f);
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> t8_buf,
      client_->BufferFromHostBuffer(
          host_input.data(), xla::F32, /*dims=*/{16, 16},
          /*byte_strides=*/std::nullopt,
          xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
          /*on_done_with_host_buffer=*/nullptr, memory_space_, &sparsecore_t8));

  const Shape logical_shape({16, 16}, mlir::ElementType::F32);
  EXPECT_THAT(
      Execute(executable, {t8_buf.get()}, {logical_shape},
              ArgumentLayoutValidation::kValidate),
      StatusIs(error::kInvalidArgument,
               HasSubstr("expected argument 0 to have on-device layout")));
  EXPECT_EQ(GetArgumentRelayoutFallbackCount(), 0);
}

}  // namespace
}  // namespace torch_tpu
