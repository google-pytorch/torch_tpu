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

#include "csrc/pjrt/pjrt_execution_graph.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/utils.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/future.h"
#include "xla/hlo/builder/xla_builder.h"
#include "xla/hlo/builder/xla_computation.h"
#include "xla/layout_util.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::Each;
using ::testing::ElementsAre;
using ::testing::IsEmpty;
using ::testing::Not;

class PjrtExecutionGraphTest : public testing::Test {
 protected:
  void SetUp() override {
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    TT_ASSIGN_OR_CRASH(client_, PjrtBackend::GetInstance().GetClient());
    ABSL_CHECK(!client_->addressable_devices().empty());
    TT_ASSIGN_OR_CRASH(
        memory_space_,
        client_->addressable_devices()[0]->default_memory_space());
  }

  void TearDown() override { PjrtBackend::GetInstance().Shutdown(); }

  xla::PjRtClient* client_ = nullptr;
  xla::PjRtMemorySpace* memory_space_ = nullptr;
};

#if TT_IS_INTERNAL_TORCH_TPU

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CompileAddScalarExecutable(xla::PjRtClient& client,
                           absl::Span<const int64_t> dims, float delta) {
  xla::XlaBuilder builder("add_scalar");
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, dims);
  xla::LayoutUtil::SetToDefaultLayout(&shape);
  const xla::XlaOp param = xla::Parameter(&builder, 0, shape, "x");
  const xla::XlaOp constant = xla::ConstantR0<float>(&builder, delta);
  TT_ASSIGN_OR_RETURN(
      const xla::XlaComputation computation,
      builder.Build(xla::Add(param, xla::Broadcast(constant, dims))));
  return client.CompileAndLoad(computation, xla::CompileOptions());
}

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CompileScaleExecutable(xla::PjRtClient& client, absl::Span<const int64_t> dims,
                       float factor) {
  xla::XlaBuilder builder("scale");
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, dims);
  xla::LayoutUtil::SetToDefaultLayout(&shape);
  const xla::XlaOp param = xla::Parameter(&builder, 0, shape, "x");
  const xla::XlaOp constant = xla::ConstantR0<float>(&builder, factor);
  TT_ASSIGN_OR_RETURN(
      const xla::XlaComputation computation,
      builder.Build(xla::Mul(param, xla::Broadcast(constant, dims))));
  return client.CompileAndLoad(computation, xla::CompileOptions());
}

absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CompileBinaryAddExecutable(xla::PjRtClient& client,
                           absl::Span<const int64_t> dims) {
  xla::XlaBuilder builder("binary_add");
  xla::Shape shape = xla::ShapeUtil::MakeShape(xla::F32, dims);
  xla::LayoutUtil::SetToDefaultLayout(&shape);
  const xla::XlaOp lhs = xla::Parameter(&builder, 0, shape, "lhs");
  const xla::XlaOp rhs = xla::Parameter(&builder, 1, shape, "rhs");
  TT_ASSIGN_OR_RETURN(const xla::XlaComputation computation,
                      builder.Build(xla::Add(lhs, rhs)));
  return client.CompileAndLoad(computation, xla::CompileOptions());
}

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> CreateFilledDeviceBuffer(
    xla::PjRtClient& client, xla::PjRtMemorySpace* memory_space,
    absl::Span<const int64_t> dims, float value) {
  int64_t num_elements = 1;
  for (const int64_t dim : dims) {
    num_elements *= dim;
  }
  const std::vector<float> host_data(num_elements, value);
  return client.BufferFromHostBuffer(
      host_data.data(), xla::F32, dims, /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
      /*on_done_with_host_buffer=*/nullptr, memory_space,
      /*device_layout=*/nullptr);
}

TEST_F(PjrtExecutionGraphTest, ChainsMultipleExecutablesAndPatchesBuffers) {
  ASSERT_TRUE(IsExecutionGraphExtensionAvailable());

  constexpr int64_t kDims[] = {8, 128};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> add_exec,
      CompileAddScalarExecutable(*client_, kDims, /*delta=*/2.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> scale_exec,
      CompileScaleExecutable(*client_, kDims, /*factor=*/3.0f));

  const ExecutableGraphSupport add_support =
      QueryExecutableGraphSupport(*add_exec);
  EXPECT_TRUE(add_support.is_supported) << add_support.unsupported_reason;
  const ExecutableGraphSupport scale_support =
      QueryExecutableGraphSupport(*scale_exec);
  EXPECT_TRUE(scale_support.is_supported) << scale_support.unsupported_reason;

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> input_a,
      CreateFilledDeviceBuffer(*client_, memory_space_, kDims, 5.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> scratch,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> output_a,
      CreateUninitializedPjRtBuffer(input_a->on_device_shape()));

  TT_ASSERT_OK_AND_ASSIGN(PjRtExecutionGraphBuilder builder,
                          PjRtExecutionGraphBuilder::Create());

  xla::PjRtBuffer* const add_inputs[] = {input_a.get()};
  xla::PjRtBuffer* const add_outputs[] = {scratch.get()};
  const GraphBufferOwnership add_output_ownership[] = {
      GraphBufferOwnership::kInternalScratch};
  TT_ASSERT_OK_AND_ASSIGN(const uint32_t add_node_id,
                          builder.AddExecutableNode({
                              .queue_id = 0,
                              .executable = add_exec.get(),
                              .inputs = add_inputs,
                              .outputs = add_outputs,
                              .output_ownerships = add_output_ownership,
                          }));

  xla::PjRtBuffer* const scale_inputs[] = {scratch.get()};
  xla::PjRtBuffer* const scale_outputs[] = {output_a.get()};
  const GraphBufferOwnership scale_input_ownership[] = {
      GraphBufferOwnership::kInternalScratch};
  TT_ASSERT_OK_AND_ASSIGN(const uint32_t scale_node_id,
                          builder.AddExecutableNode({
                              .queue_id = 0,
                              .executable = scale_exec.get(),
                              .inputs = scale_inputs,
                              .outputs = scale_outputs,
                              .input_ownerships = scale_input_ownership,
                          }));

  // Allocate replacement boundary buffers before `built` so they outlive
  // `built.graph` after `UpdateNodeBuffers` binds them.
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> input_b,
      CreateFilledDeviceBuffer(*client_, memory_space_, kDims, 10.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> output_b,
      CreateUninitializedPjRtBuffer(input_a->on_device_shape()));

  TT_ASSERT_OK_AND_ASSIGN(BuiltExecutionGraph built,
                          std::move(builder).Build());
  EXPECT_THAT(built.ready_future.Await(), IsOk());

  // Internal scratch wrappers may be dropped once `Build()` succeeds.
  scratch.reset();

  // First replay: (5 + 2) * 3 = 21.
  TT_ASSERT_OK_AND_ASSIGN(PjRtGraphExecuteResult replay1,
                          built.graph->Execute());
  ASSERT_THAT(replay1.done_future.Await(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> lit1,
                          output_a->ToLiteral().Await());
  EXPECT_THAT(lit1->data<float>(), Each(21.0f));

  // Patch both external input and external output buffers and replay again:
  // (10 + 2) * 3 = 36, while `output_a` retains 21.

  const PjRtGraphBufferPatch patches[] = {
      {
          .node_id = add_node_id,
          .slot_kind = GraphBufferSlotKind::kInput,
          .slot_index = 0,
          .new_buffer = input_b.get(),
      },
      {
          .node_id = scale_node_id,
          .slot_kind = GraphBufferSlotKind::kOutput,
          .slot_index = 0,
          .new_buffer = output_b.get(),
      },
  };
  TT_ASSERT_OK_AND_ASSIGN(xla::Future<void> update_done,
                          built.graph->UpdateNodeBuffers(patches));
  TT_ASSERT_OK_AND_ASSIGN(PjRtGraphExecuteResult replay2,
                          built.graph->Execute());
  ASSERT_THAT(update_done.Await(), IsOk());
  ASSERT_THAT(replay2.done_future.Await(), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> lit2_b,
                          output_b->ToLiteral().Await());
  EXPECT_THAT(lit2_b->data<float>(), Each(36.0f));
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> lit2_a,
                          output_a->ToLiteral().Await());
  EXPECT_THAT(lit2_a->data<float>(), Each(21.0f));
}

TEST_F(PjrtExecutionGraphTest, CopiesStridedHostBufferAndPatchesHostPointer) {
  constexpr int64_t kDims[] = {2, 2};
  // Strided 2x2 slice (row stride = 4 floats = 16 bytes, col stride = 4 bytes)
  // inside a 2x4 host buffer.
  constexpr int64_t kByteStrides[] = {16, 4};
  std::vector<float> host_src_a = {
      1.0f, 2.0f, 99.0f, 99.0f,  // row 0 -> [1, 2]
      3.0f, 4.0f, 99.0f, 99.0f,  // row 1 -> [3, 4]
  };
  const std::vector<float> host_src_b = {
      10.0f, 20.0f, -1.0f, -1.0f,  // row 0 -> [10, 20]
      30.0f, 40.0f, -1.0f, -1.0f,  // row 1 -> [30, 40]
  };

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> scale_exec,
      CompileScaleExecutable(*client_, kDims, /*factor=*/2.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> h2d_scratch,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> exec_scratch,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> final_output,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));

  TT_ASSERT_OK_AND_ASSIGN(PjRtExecutionGraphBuilder builder,
                          PjRtExecutionGraphBuilder::Create());
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t h2d_node_id,
      builder.AddHostToDeviceCopyNode({
          .queue_id = 0,
          .src_host_ptr = host_src_a.data(),
          .element_type = xla::F32,
          .dimensions = kDims,
          .byte_strides = kByteStrides,
          .dst_buffer = h2d_scratch.get(),
          .dst_ownership = GraphBufferOwnership::kInternalScratch,
      }));

  xla::PjRtBuffer* const scale_inputs[] = {h2d_scratch.get()};
  xla::PjRtBuffer* const scale_outputs[] = {exec_scratch.get()};
  const GraphBufferOwnership scratch_ownership[] = {
      GraphBufferOwnership::kInternalScratch};
  ASSERT_THAT(builder.AddExecutableNode({
                  .queue_id = 0,
                  .executable = scale_exec.get(),
                  .inputs = scale_inputs,
                  .outputs = scale_outputs,
                  .input_ownerships = scratch_ownership,
                  .output_ownerships = scratch_ownership,
              }),
              IsOk());

  ASSERT_THAT(builder.AddDeviceToDeviceCopyNode({
                  .queue_id = 0,
                  .src_buffer = exec_scratch.get(),
                  .src_ownership = GraphBufferOwnership::kInternalScratch,
                  .dst_buffer = final_output.get(),
                  .dst_ownership = GraphBufferOwnership::kExternal,
              }),
              IsOk());

  TT_ASSERT_OK_AND_ASSIGN(BuiltExecutionGraph built,
                          std::move(builder).Build());

  // Replay 1 reads `host_src_a`: [1, 2, 3, 4] * 2 = [2, 4, 6, 8].
  TT_ASSERT_OK_AND_ASSIGN(PjRtGraphExecuteResult r1, built.graph->Execute());
  ASSERT_THAT(r1.done_future.Await(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> lit1,
                          final_output->ToLiteral().Await());
  EXPECT_THAT(lit1->data<float>(), ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));

  // Mutating `host_src_a` in place is observed on replay without patching.
  host_src_a[0] = 5.0f;
  TT_ASSERT_OK_AND_ASSIGN(PjRtGraphExecuteResult r2, built.graph->Execute());
  ASSERT_THAT(r2.done_future.Await(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> lit2,
                          final_output->ToLiteral().Await());
  EXPECT_THAT(lit2->data<float>(), ElementsAre(10.0f, 4.0f, 6.0f, 8.0f));

  // Patching `src_host_ptr` switches to `host_src_b`.
  const PjRtGraphHostPointerPatch host_patches[] = {{
      .node_id = h2d_node_id,
      .new_host_ptr = host_src_b.data(),
  }};
  TT_ASSERT_OK_AND_ASSIGN(
      xla::Future<void> patch_done,
      built.graph->UpdateNodeBuffers(/*buffer_patches=*/{}, host_patches));
  TT_ASSERT_OK_AND_ASSIGN(PjRtGraphExecuteResult r3, built.graph->Execute());
  ASSERT_THAT(patch_done.Await(), IsOk());
  ASSERT_THAT(r3.done_future.Await(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> lit3,
                          final_output->ToLiteral().Await());
  EXPECT_THAT(lit3->data<float>(), ElementsAre(20.0f, 40.0f, 60.0f, 80.0f));
}

TEST_F(PjrtExecutionGraphTest, ForksAndJoinsMultipleQueuesWithExportedEvents) {
  constexpr int64_t kDims[] = {8, 128};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> add_two,
      CompileAddScalarExecutable(*client_, kDims, /*delta=*/2.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> mul_three,
      CompileScaleExecutable(*client_, kDims, /*factor=*/3.0f));
  TT_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtLoadedExecutable> binary_add,
                          CompileBinaryAddExecutable(*client_, kDims));

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> x_buf,
      CreateFilledDeviceBuffer(*client_, memory_space_, kDims, 4.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> left_scratch,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> right_scratch,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> out_buf,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));

  TT_ASSERT_OK_AND_ASSIGN(PjRtExecutionGraphBuilder builder,
                          PjRtExecutionGraphBuilder::Create());
  TT_ASSERT_OK_AND_ASSIGN(const uint32_t side_queue,
                          builder.CreateQueue(CorePinningMode::kTensorCore));
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t fork_event,
      builder.CreateSyncEvent(GraphSyncEventScope::kInternal));
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t join_event,
      builder.CreateSyncEvent(GraphSyncEventScope::kInternal));
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t exported_event,
      builder.CreateSyncEvent(GraphSyncEventScope::kExternal));

  // Fork from queue 0 onto `side_queue` immediately at graph start.
  ASSERT_THAT(builder.RecordSyncEvent(/*queue_id=*/0, fork_event), IsOk());
  ASSERT_THAT(builder.WaitSyncEvent(side_queue, fork_event), IsOk());

  const GraphBufferOwnership scratch_flag[] = {
      GraphBufferOwnership::kInternalScratch};
  const GraphBufferOwnership two_scratch_flags[] = {
      GraphBufferOwnership::kInternalScratch,
      GraphBufferOwnership::kInternalScratch,
  };

  // Queue 0 computes `left = x + 2 = 6`.
  xla::PjRtBuffer* const left_in[] = {x_buf.get()};
  xla::PjRtBuffer* const left_out[] = {left_scratch.get()};
  ASSERT_THAT(builder.AddExecutableNode({
                  .queue_id = 0,
                  .executable = add_two.get(),
                  .inputs = left_in,
                  .outputs = left_out,
                  .output_ownerships = scratch_flag,
              }),
              IsOk());

  // `side_queue` computes `right = x * 3 = 12`, then signals `join_event`.
  xla::PjRtBuffer* const right_in[] = {x_buf.get()};
  xla::PjRtBuffer* const right_out[] = {right_scratch.get()};
  ASSERT_THAT(builder.AddExecutableNode({
                  .queue_id = side_queue,
                  .executable = mul_three.get(),
                  .inputs = right_in,
                  .outputs = right_out,
                  .output_ownerships = scratch_flag,
              }),
              IsOk());
  ASSERT_THAT(builder.RecordSyncEvent(side_queue, join_event), IsOk());

  // Queue 0 waits on `join_event`, sums `left + right = 18`, and records
  // `exported_event`.
  ASSERT_THAT(builder.WaitSyncEvent(/*queue_id=*/0, join_event), IsOk());
  xla::PjRtBuffer* const sum_in[] = {left_scratch.get(), right_scratch.get()};
  xla::PjRtBuffer* const sum_out[] = {out_buf.get()};
  ASSERT_THAT(builder.AddExecutableNode({
                  .queue_id = 0,
                  .executable = binary_add.get(),
                  .inputs = sum_in,
                  .outputs = sum_out,
                  .input_ownerships = two_scratch_flags,
              }),
              IsOk());
  ASSERT_THAT(builder.RecordSyncEvent(/*queue_id=*/0, exported_event), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(BuiltExecutionGraph built,
                          std::move(builder).Build());
  const uint32_t exported_ids[] = {exported_event};
  TT_ASSERT_OK_AND_ASSIGN(
      PjRtGraphExecuteResult result,
      built.graph->Execute({.exported_sync_event_ids = exported_ids}));
  ASSERT_EQ(result.exported_event_futures.size(), 1);
  EXPECT_THAT(result.exported_event_futures[0].Await(), IsOk());
  EXPECT_THAT(result.done_future.Await(), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> lit,
                          out_buf->ToLiteral().Await());
  EXPECT_THAT(lit->data<float>(), Each(18.0f));
}

TEST_F(PjrtExecutionGraphTest, RejectsUnjoinedSecondaryQueueCleanly) {
  constexpr int64_t kDims[] = {8, 128};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> add_two,
      CompileAddScalarExecutable(*client_, kDims, /*delta=*/2.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> x_buf,
      CreateFilledDeviceBuffer(*client_, memory_space_, kDims, 1.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> out_buf,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));

  TT_ASSERT_OK_AND_ASSIGN(PjRtExecutionGraphBuilder builder,
                          PjRtExecutionGraphBuilder::Create());
  TT_ASSERT_OK_AND_ASSIGN(const uint32_t side_queue,
                          builder.CreateQueue(CorePinningMode::kUnpinned));
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t fork_event,
      builder.CreateSyncEvent(GraphSyncEventScope::kInternal));
  ASSERT_THAT(builder.RecordSyncEvent(/*queue_id=*/0, fork_event), IsOk());
  ASSERT_THAT(builder.WaitSyncEvent(side_queue, fork_event), IsOk());

  xla::PjRtBuffer* const inputs[] = {x_buf.get()};
  xla::PjRtBuffer* const outputs[] = {out_buf.get()};
  ASSERT_THAT(builder.AddExecutableNode({
                  .queue_id = side_queue,
                  .executable = add_two.get(),
                  .inputs = inputs,
                  .outputs = outputs,
              }),
              IsOk());

  // `side_queue` never joins back into queue 0; `Build()` rejects the DAG and
  // `~PjRtExecutionGraphBuilder()` frees the poisoned builder cleanly.
  EXPECT_THAT(std::move(builder).Build().status(),
              StatusIs(error::kInvalidArgument));
}

absl::StatusOr<BuiltExecutionGraph> BuildFromRef(
    PjRtExecutionGraphBuilder& builder) {
  return std::move(builder).Build();
}

void MoveOutGraph(PjRtExecutionGraph& src,
                  std::optional<PjRtExecutionGraph>& dst) {
  dst.emplace(std::move(src));
}

TEST_F(PjrtExecutionGraphTest, ValidatesNullArgumentsAndConsumedState) {
  constexpr int64_t kDims[] = {4};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> add_two,
      CompileAddScalarExecutable(*client_, kDims, /*delta=*/2.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> x_buf,
      CreateFilledDeviceBuffer(*client_, memory_space_, kDims, 1.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> out_buf,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));

  TT_ASSERT_OK_AND_ASSIGN(PjRtExecutionGraphBuilder builder,
                          PjRtExecutionGraphBuilder::Create());

  EXPECT_THAT(builder
                  .AddExecutableNode({
                      .queue_id = 0,
                      .executable = nullptr,
                  })
                  .status(),
              StatusIs(error::kInvalidArgument));

  xla::PjRtBuffer* const null_in[] = {nullptr};
  xla::PjRtBuffer* const valid_out[] = {out_buf.get()};
  EXPECT_THAT(builder
                  .AddExecutableNode({
                      .queue_id = 0,
                      .executable = add_two.get(),
                      .inputs = null_in,
                      .outputs = valid_out,
                  })
                  .status(),
              StatusIs(error::kInvalidArgument));

  xla::PjRtBuffer* const valid_in[] = {x_buf.get()};
  const GraphBufferOwnership bad_ownerships[] = {
      GraphBufferOwnership::kExternal,
      GraphBufferOwnership::kExternal,
  };
  EXPECT_THAT(builder
                  .AddExecutableNode({
                      .queue_id = 0,
                      .executable = add_two.get(),
                      .inputs = valid_in,
                      .outputs = valid_out,
                      .input_ownerships = bad_ownerships,
                  })
                  .status(),
              StatusIs(error::kInvalidArgument));

  EXPECT_THAT(builder
                  .AddHostToDeviceCopyNode({
                      .queue_id = 0,
                      .src_host_ptr = nullptr,
                      .dst_buffer = out_buf.get(),
                  })
                  .status(),
              StatusIs(error::kInvalidArgument));

  const float host_vals[] = {1.0f, 2.0f, 3.0f, 4.0f};
  EXPECT_THAT(builder
                  .AddHostToDeviceCopyNode({
                      .queue_id = 0,
                      .src_host_ptr = host_vals,
                      .element_type = xla::TUPLE,
                      .dimensions = kDims,
                      .dst_buffer = out_buf.get(),
                  })
                  .status(),
              StatusIs(error::kInvalidArgument));
  EXPECT_THAT(builder
                  .AddHostToDeviceCopyNode({
                      .queue_id = 0,
                      .src_host_ptr = host_vals,
                      .element_type = xla::OPAQUE_TYPE,
                      .dimensions = kDims,
                      .dst_buffer = out_buf.get(),
                  })
                  .status(),
              StatusIs(error::kInvalidArgument));

  EXPECT_THAT(builder
                  .AddDeviceToDeviceCopyNode({
                      .queue_id = 0,
                      .src_buffer = nullptr,
                      .dst_buffer = out_buf.get(),
                  })
                  .status(),
              StatusIs(error::kInvalidArgument));

  TT_ASSERT_OK_AND_ASSIGN(const uint32_t node_id,
                          builder.AddExecutableNode({
                              .queue_id = 0,
                              .executable = add_two.get(),
                              .inputs = valid_in,
                              .outputs = valid_out,
                          }));
  TT_ASSERT_OK_AND_ASSIGN(BuiltExecutionGraph built, BuildFromRef(builder));

  // Post-`Build()` consumed builder rejects further mutations and `Build()`.
  EXPECT_THAT(builder.CreateQueue(CorePinningMode::kUnpinned).status(),
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(builder.CreateSyncEvent().status(),
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(builder.RecordSyncEvent(0, 0),
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(builder.WaitSyncEvent(0, 0),
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(BuildFromRef(builder).status(),
              StatusIs(error::kFailedPrecondition));

  // Invalid patches are rejected cleanly on a live graph.
  const PjRtGraphBufferPatch null_buf_patch[] = {{
      .node_id = node_id,
      .slot_kind = GraphBufferSlotKind::kInput,
      .slot_index = 0,
      .new_buffer = nullptr,
  }};
  EXPECT_THAT(built.graph->UpdateNodeBuffers(null_buf_patch).status(),
              StatusIs(error::kInvalidArgument));

  const PjRtGraphHostPointerPatch null_host_patch[] = {{
      .node_id = node_id,
      .new_host_ptr = nullptr,
  }};
  EXPECT_THAT(built.graph->UpdateNodeBuffers({}, null_host_patch).status(),
              StatusIs(error::kInvalidArgument));

  // Moved-from `PjRtExecutionGraph` rejects `UpdateNodeBuffers` and `Execute`.
  std::optional<PjRtExecutionGraph> moved_graph;
  MoveOutGraph(*built.graph, moved_graph);
  EXPECT_THAT(built.graph->UpdateNodeBuffers({}).status(),
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(built.graph->Execute().status(),
              StatusIs(error::kFailedPrecondition));

  // Invalid / non-array shapes for uninitialized buffer helpers return
  // `kInvalidArgument` instead of aborting.
  EXPECT_THAT(CreateUninitializedPjRtBuffer(xla::ShapeUtil::MakeTupleShape({}))
                  .status(),
              StatusIs(error::kInvalidArgument));
  EXPECT_THAT(
      CreateUninitializedPjRtBuffer(xla::ShapeUtil::MakeTokenShape()).status(),
      StatusIs(error::kInvalidArgument));
  EXPECT_THAT(CreateUninitializedPjRtBuffer(
                  xla::ShapeUtil::MakeShape(xla::F32, {4},
                                            /*dynamic_dimensions=*/{true}))
                  .status(),
              StatusIs(error::kInvalidArgument));
  EXPECT_THAT(
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::TUPLE, {}).status(),
      StatusIs(error::kInvalidArgument));
  EXPECT_THAT(
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::TOKEN, {}).status(),
      StatusIs(error::kInvalidArgument));
  EXPECT_THAT(
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::OPAQUE_TYPE, {})
          .status(),
      StatusIs(error::kInvalidArgument));
  EXPECT_THAT(CreateUninitializedPjRtBufferWithDefaultLayout(
                  xla::F32, {xla::Shape::kUnboundedSize})
                  .status(),
              StatusIs(error::kInvalidArgument));
  EXPECT_THAT(CreateUninitializedPjRtBufferWithDefaultLayout(
                  xla::PRIMITIVE_TYPE_INVALID, {4})
                  .status(),
              StatusIs(error::kInvalidArgument));
  EXPECT_THAT(
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, {-1}).status(),
      StatusIs(error::kInvalidArgument));

  // Failed `Build()` (waiting on an unrecorded sync event) poisons and consumes
  // the builder so subsequent calls cleanly return `kFailedPrecondition`.
  TT_ASSERT_OK_AND_ASSIGN(PjRtExecutionGraphBuilder bad_builder,
                          PjRtExecutionGraphBuilder::Create());
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t unrecorded_ev,
      bad_builder.CreateSyncEvent(GraphSyncEventScope::kInternal));
  ASSERT_THAT(bad_builder.WaitSyncEvent(/*queue_id=*/0, unrecorded_ev), IsOk());
  EXPECT_THAT(BuildFromRef(bad_builder).status(), Not(IsOk()));
  EXPECT_THAT(bad_builder.CreateQueue(CorePinningMode::kUnpinned).status(),
              StatusIs(error::kFailedPrecondition));
  EXPECT_THAT(BuildFromRef(bad_builder).status(),
              StatusIs(error::kFailedPrecondition));
}

TEST_F(PjrtExecutionGraphTest,
       DefaultCompactHostLayoutPerNodeSyncEventsAndLaunchOptions) {
  constexpr int64_t kDims[] = {2, 2};
  std::vector<float> host_src = {1.5f, 2.5f, 3.5f, 4.5f};

  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> scale_exec,
      CompileScaleExecutable(*client_, kDims, /*factor=*/2.0f));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> h2d_scratch,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> exec_scratch,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> final_output,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kDims));

  TT_ASSERT_OK_AND_ASSIGN(PjRtExecutionGraphBuilder builder,
                          PjRtExecutionGraphBuilder::Create());
  TT_ASSERT_OK_AND_ASSIGN(const uint32_t side_queue,
                          builder.CreateQueue(CorePinningMode::kTensorCore));
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t start_ev,
      builder.CreateSyncEvent(GraphSyncEventScope::kInternal));
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t h2d_done_ev,
      builder.CreateSyncEvent(GraphSyncEventScope::kInternal));
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t exec_done_ev,
      builder.CreateSyncEvent(GraphSyncEventScope::kInternal));
  TT_ASSERT_OK_AND_ASSIGN(
      const uint32_t d2d_done_ev,
      builder.CreateSyncEvent(GraphSyncEventScope::kExternal));

  ASSERT_THAT(builder.RecordSyncEvent(/*queue_id=*/0, start_ev), IsOk());

  // Default compact host layout (`element_type = PRIMITIVE_TYPE_INVALID` with
  // empty `dimensions` and `byte_strides`) plus per-node wait/signal spans.
  const uint32_t h2d_waits[] = {start_ev};
  const uint32_t h2d_signals[] = {h2d_done_ev};
  ASSERT_THAT(builder.AddHostToDeviceCopyNode({
                  .queue_id = side_queue,
                  .src_host_ptr = host_src.data(),
                  .dst_buffer = h2d_scratch.get(),
                  .dst_ownership = GraphBufferOwnership::kInternalScratch,
                  .wait_sync_events = h2d_waits,
                  .signal_sync_events = h2d_signals,
              }),
              IsOk());

  xla::PjRtBuffer* const scale_inputs[] = {h2d_scratch.get()};
  xla::PjRtBuffer* const scale_outputs[] = {exec_scratch.get()};
  const GraphBufferOwnership scratch_ownership[] = {
      GraphBufferOwnership::kInternalScratch};
  const uint32_t exec_waits[] = {h2d_done_ev};
  const uint32_t exec_signals[] = {exec_done_ev};
  ASSERT_THAT(builder.AddExecutableNode({
                  .queue_id = side_queue,
                  .executable = scale_exec.get(),
                  .inputs = scale_inputs,
                  .outputs = scale_outputs,
                  .input_ownerships = scratch_ownership,
                  .output_ownerships = scratch_ownership,
                  .wait_sync_events = exec_waits,
                  .signal_sync_events = exec_signals,
                  .launch_id = 42,
              }),
              IsOk());

  const uint32_t d2d_waits[] = {exec_done_ev};
  const uint32_t d2d_signals[] = {d2d_done_ev};
  ASSERT_THAT(builder.AddDeviceToDeviceCopyNode({
                  .queue_id = 0,
                  .src_buffer = exec_scratch.get(),
                  .src_ownership = GraphBufferOwnership::kInternalScratch,
                  .dst_buffer = final_output.get(),
                  .dst_ownership = GraphBufferOwnership::kExternal,
                  .wait_sync_events = d2d_waits,
                  .signal_sync_events = d2d_signals,
              }),
              IsOk());

  TT_ASSERT_OK_AND_ASSIGN(BuiltExecutionGraph built,
                          std::move(builder).Build());
  ASSERT_THAT(built.ready_future.Await(), IsOk());

  const uint32_t exported_ids[] = {d2d_done_ev};
  TT_ASSERT_OK_AND_ASSIGN(PjRtGraphExecuteResult res,
                          built.graph->Execute({
                              .launch_id = 7,
                              .rng_seed = 12345,
                              .exported_sync_event_ids = exported_ids,
                          }));
  ASSERT_EQ(res.exported_event_futures.size(), 1);
  ASSERT_THAT(res.exported_event_futures[0].Await(), IsOk());
  ASSERT_THAT(res.done_future.Await(), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(std::shared_ptr<xla::Literal> lit,
                          final_output->ToLiteral().Await());
  EXPECT_THAT(lit->data<float>(), ElementsAre(3.0f, 5.0f, 7.0f, 9.0f));
}

TEST_F(PjrtExecutionGraphTest, QueryExecutableGraphSupportRejectsDeleted) {
  ASSERT_TRUE(IsExecutionGraphExtensionAvailable());

  constexpr int64_t kDims[] = {4};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtLoadedExecutable> deleted_exec,
      CompileAddScalarExecutable(*client_, kDims, /*delta=*/2.0f));
  deleted_exec->Delete();

  const ExecutableGraphSupport support =
      QueryExecutableGraphSupport(*deleted_exec);
  EXPECT_FALSE(support.is_supported);
  EXPECT_THAT(support.unsupported_reason, Not(IsEmpty()));
}

TEST_F(PjrtExecutionGraphTest, ZeroElementHostCopyAndPatchAllowNullPointer) {
  constexpr int64_t kEmptyDims[] = {2, 0};
  constexpr int64_t kNonEmptyDims[] = {2};
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> empty_dst,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kEmptyDims));
  TT_ASSERT_OK_AND_ASSIGN(
      std::unique_ptr<xla::PjRtBuffer> non_empty_dst,
      CreateUninitializedPjRtBufferWithDefaultLayout(xla::F32, kNonEmptyDims));

  TT_ASSERT_OK_AND_ASSIGN(PjRtExecutionGraphBuilder builder,
                          PjRtExecutionGraphBuilder::Create());
  TT_ASSERT_OK_AND_ASSIGN(const uint32_t empty_h2d_node_id,
                          builder.AddHostToDeviceCopyNode({
                              .queue_id = 0,
                              .src_host_ptr = nullptr,
                              .element_type = xla::F32,
                              .dimensions = kEmptyDims,
                              .dst_buffer = empty_dst.get(),
                          }));
  const float non_empty_host[2] = {1.0f, 2.0f};
  TT_ASSERT_OK_AND_ASSIGN(const uint32_t non_empty_h2d_node_id,
                          builder.AddHostToDeviceCopyNode({
                              .queue_id = 0,
                              .src_host_ptr = non_empty_host,
                              .element_type = xla::F32,
                              .dimensions = kNonEmptyDims,
                              .dst_buffer = non_empty_dst.get(),
                          }));

  TT_ASSERT_OK_AND_ASSIGN(BuiltExecutionGraph built,
                          std::move(builder).Build());
  ASSERT_THAT(built.ready_future.Await(), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(PjRtGraphExecuteResult replay1,
                          built.graph->Execute());
  ASSERT_THAT(replay1.done_future.Await(), IsOk());

  const PjRtGraphHostPointerPatch empty_patch[] = {{
      .node_id = empty_h2d_node_id,
      .new_host_ptr = nullptr,
  }};
  TT_ASSERT_OK_AND_ASSIGN(xla::Future<void> patch_future,
                          built.graph->UpdateNodeBuffers({}, empty_patch));
  ASSERT_THAT(patch_future.Await(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(PjRtGraphExecuteResult replay2,
                          built.graph->Execute());
  ASSERT_THAT(replay2.done_future.Await(), IsOk());

  // Non-empty H2D nodes still reject null host pointer patches.
  const PjRtGraphHostPointerPatch non_empty_null_patch[] = {{
      .node_id = non_empty_h2d_node_id,
      .new_host_ptr = nullptr,
  }};
  EXPECT_THAT(built.graph->UpdateNodeBuffers({}, non_empty_null_patch).status(),
              StatusIs(error::kInvalidArgument));
}

#else

TEST_F(PjrtExecutionGraphTest, UnavailableWhenExtensionDisabledInBuild) {
  EXPECT_FALSE(IsExecutionGraphExtensionAvailable());
  EXPECT_THAT(PjRtExecutionGraphBuilder::Create().status(),
              StatusIs(error::kUnavailable));
}

#endif  // TT_IS_INTERNAL_TORCH_TPU

}  // namespace
}  // namespace torch_tpu
