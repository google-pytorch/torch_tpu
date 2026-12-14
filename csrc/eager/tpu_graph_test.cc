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

#include "csrc/eager/tpu_graph.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/base/nullability.h"
#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/barrier.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "csrc/common/macro_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#if TT_TORCH_VERSION_GE(2, 12)
#include "ATen/core/GraphImplInterface.h"
#endif
#include "ATen/core/TensorBody.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/DispatchKey.h"
#include "c10/core/DispatchKeySet.h"
#include "c10/core/Event.h"
#include "c10/core/Storage.h"
#include "c10/core/Stream.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "c10/core/impl/VirtualGuardImpl.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "c10/util/typeid.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/thread_pool.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/common/utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/device_gen_impl.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/graph_capture_storage.h"
#include "csrc/eager/host_allocator.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/op_dispatcher.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/eager/traversal.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_execute.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "csrc/pjrt/pjrt_utils.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/shape.h"
#include "xla/shape_util.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

#if TT_TORCH_VERSION_GE(2, 12)

class TpuGraphTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    const std::string device_type = "tpu";
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = device_type});
    ASSERT_EQ(AddTpuHooks(), absl::OkStatus());
    RegisterTpuAllocator();
    CompilationCache::GetInstance().SetOptions({});
  }

  static void TearDownTestSuite() {
    ShutDownMaterializationState();
    CompilationCache::ShutDown();
    PjrtBackend::GetInstance().Shutdown();
  }

  void SetUp() override { ClearAllStreams(); }
  void TearDown() override { ClearAllStreams(); }
};

absl::StatusOr<at::Tensor> CreateFloatTensor(absl::Span<const float> values) {
  const auto* raw = reinterpret_cast<const uint8_t*>(values.data());
  std::vector<uint8_t> bytes(raw, raw + values.size() * sizeof(float));
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buf,
                      HostToDeviceTransfer::FromBytesVector(
                          std::move(bytes), mlir::ElementType::F32,
                          {static_cast<int64_t>(values.size())})
                          .Run());
  return MakeTensor(std::move(buf), /*device_idx=*/0);
}

absl::Status AssignFloatTensor(at::Tensor& tensor,
                               absl::Span<const float> values) {
  const auto* raw = reinterpret_cast<const uint8_t*>(values.data());
  std::vector<uint8_t> bytes(raw, raw + values.size() * sizeof(float));
  TT_ASSIGN_OR_RETURN(DeviceBufferRef buf,
                      HostToDeviceTransfer::FromBytesVector(
                          std::move(bytes), mlir::ElementType::F32,
                          {static_cast<int64_t>(values.size())})
                          .Run());
  return AssignBufferToAtTensor(std::move(buf), tensor);
}

absl::StatusOr<std::vector<float>> ReadFloatTensor(const at::Tensor& tensor) {
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef buf,
      MaterializeAndReturn(tensor, MaterializationReason::kCpuTransfer));
  std::vector<float> out(tensor.numel());
  TT_RETURN_IF_ERROR(DeviceToHostTransfer::IntoBytes(std::move(buf), out.data())
                         .Run()
                         .Await());
  return out;
}

absl::StatusOr<at::Tensor> CaptureDoubleOp(
    const at::Tensor& input, OpSplitMode split_mode = OpSplitMode::kNone,
    OpParamCacheKeys param_keys = OpParamCacheKeys::Empty()) {
  TT_ASSIGN_OR_RETURN(DeviceBufferRef in_buf, GetBuffer(input));
  Shape out_shape(CopyIntVector(in_buf.dimensions()), in_buf.element_type());
  auto op_builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    TT_RET_CHECK(inputs.size() == 1, error::kInternal)
        << "expected 1 input, got " << inputs.size();
    return DynamicMlirOpResults{mlir::stablehlo::Add(inputs[0], inputs[0])};
  };
  TT_ASSIGN_OR_RETURN(std::vector<DeviceBufferRef> results,
                      internal::CreateDeferredDeviceBufferList({
                          .op_name = OpName::kAdd,
                          .op_builder = std::move(op_builder),
                          .op_param_cache_keys = std::move(param_keys),
                          .inputs = {std::move(in_buf)},
                          .output_shapes = {std::move(out_shape)},
                          .split_mode = split_mode,
                      }));
  return MakeTensor(std::move(results[0]), /*device_idx=*/0);
}

absl::StatusOr<at::Tensor> CaptureAddOp(
    const at::Tensor& lhs, const at::Tensor& rhs,
    OpSplitMode split_mode = OpSplitMode::kNone) {
  TT_ASSIGN_OR_RETURN(DeviceBufferRef lhs_buf, GetBuffer(lhs));
  TT_ASSIGN_OR_RETURN(DeviceBufferRef rhs_buf, GetBuffer(rhs));
  Shape out_shape(CopyIntVector(lhs_buf.dimensions()), lhs_buf.element_type());
  auto op_builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    TT_RET_CHECK(inputs.size() == 2, error::kInternal)
        << "expected 2 inputs, got " << inputs.size();
    return DynamicMlirOpResults{mlir::stablehlo::Add(inputs[0], inputs[1])};
  };
  TT_ASSIGN_OR_RETURN(std::vector<DeviceBufferRef> results,
                      internal::CreateDeferredDeviceBufferList({
                          .op_name = OpName::kAdd,
                          .op_builder = std::move(op_builder),
                          .op_param_cache_keys = OpParamCacheKeys::Empty(),
                          .inputs = {std::move(lhs_buf), std::move(rhs_buf)},
                          .output_shapes = {std::move(out_shape)},
                          .split_mode = split_mode,
                      }));
  return MakeTensor(std::move(results[0]), /*device_idx=*/0);
}

std::string ReadFileContents(const std::string& path) {
  std::ifstream file(path);
  EXPECT_TRUE(file.is_open()) << "Failed to open " << path;
  std::ostringstream ss;
  ss << file.rdbuf();
  return ss.str();
}

TEST_F(TpuGraphTest, MultiStageCaptureAndReplayAndDebugDump) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph(at::GraphImplArgs{.keep_graph = true});
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor stage0,
                          CaptureDoubleOp(x, OpSplitMode::kSplitAfter));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor stage1,
                          CaptureDoubleOp(stage0, OpSplitMode::kSplitAfter));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor stage2,
                          CaptureDoubleOp(stage1, OpSplitMode::kNone));
  graph.capture_end();

  const std::string dump_path =
      absl::StrCat(testing::TempDir(), "multi_stage_graph_dump.mlir");
  graph.debug_dump(dump_path);
  const std::string mlir = ReadFileContents(dump_path);
  EXPECT_THAT(mlir, testing::StartsWith("// Stage 0 of 3\n"));
  EXPECT_THAT(mlir, testing::HasSubstr("\n// -----\n// Stage 1 of 3\n"));
  EXPECT_THAT(mlir, testing::HasSubstr("\n// -----\n// Stage 2 of 3\n"));
  EXPECT_THAT(mlir, testing::HasSubstr("stablehlo.add"));

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out1, ReadFloatTensor(stage2));
  EXPECT_THAT(out1, ElementsAre(8.0f, 16.0f, 24.0f, 32.0f));

  ASSERT_EQ(AssignFloatTensor(x, {2.0f, -1.0f, 0.5f, 4.0f}), absl::OkStatus());
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out2, ReadFloatTensor(stage2));
  EXPECT_THAT(out2, ElementsAre(16.0f, -8.0f, 4.0f, 32.0f));
}

TEST_F(TpuGraphTest, KeepGraphConcurrentReplaysSucceed) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph(at::GraphImplArgs{.keep_graph = true});
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor stage0,
                          CaptureDoubleOp(x, OpSplitMode::kSplitAfter));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor stage1,
                          CaptureDoubleOp(stage0, OpSplitMode::kNone));
  graph.capture_end();
  EXPECT_EQ(graph.pool(), (at::MempoolId_t{0, 0}));

  constexpr int kNumThreads = 4;
  absl::Barrier barrier(kNumThreads);
  std::atomic<int> failures{0};
  std::vector<std::thread> threads;
  threads.reserve(kNumThreads);
  for (int i = 0; i < kNumThreads; ++i) {
    threads.emplace_back([&] {
      ScopedPythonContextCapturer thread_capturer(OpName::kAdd);
      barrier.Block();
      try {
        graph.replay();
      } catch (...) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& t : threads) {
    t.join();
  }
  EXPECT_EQ(failures.load(std::memory_order_relaxed), 0);
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(stage1));
  EXPECT_THAT(vals, ElementsAre(4.0f, 8.0f, 12.0f, 16.0f));
}

TEST_F(TpuGraphTest,
       ClearAllStreamsMidCaptureAbortsCaptureEndAndRestoresState) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x, CreateFloatTensor({1.0f, 2.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor other, CreateFloatTensor({3.0f, 4.0f}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_x, GetBaseBuffer(x));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_other,
                          GetBaseBuffer(other));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor y, CaptureDoubleOp(x));
  EXPECT_EQ(y.sizes(), x.sizes());

  ClearAllStreams();
  // After ClearAllStreams() resets stream capture state, reading `other` no
  // longer installs a capture placeholder.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef peeked_other,
                          GetBaseBuffer(other));
  EXPECT_EQ(peeked_other, init_other);

  EXPECT_THAT([&] { graph.capture_end(); },
              testing::ThrowsMessage<std::exception>(
                  testing::HasSubstr("capture stream state was cleared")));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_x, GetBaseBuffer(x));
  EXPECT_EQ(restored_x, init_x);
}

TEST_F(TpuGraphTest,
       StaleCaptureCleanupAfterClearAllStreamsPreservesNewCaptureRngSteps) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Generator gen_holder,
                          MakeDeviceGenerator(/*idx=*/0));
  auto* gen = gen_holder.get<EagerModeDeviceGeneratorImpl>();
  ASSERT_NE(gen, nullptr);
  ASSERT_TRUE(gen->DeviceStateTensor().defined());

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  auto stale_graph = std::make_unique<TpuGraphImpl>();
  stale_graph->capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  ASSERT_EQ(
      gen->AdvanceDeviceStateTensor(/*num_elements=*/128, /*bit_width=*/32),
      absl::OkStatus());

  ClearAllStreams();

  TpuGraphImpl fresh_graph;
  fresh_graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  ASSERT_EQ(
      gen->AdvanceDeviceStateTensor(/*num_elements=*/256, /*bit_width=*/32),
      absl::OkStatus());

  // Destroying the stale pre-ClearAllStreams graph while `fresh_graph` is
  // actively capturing must not clear `fresh_graph`'s accumulated RNG steps.
  stale_graph.reset();

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef shifted_after_stale_cleanup,
                          GetBaseBuffer(gen->DeviceStateTensor()));
  EXPECT_TRUE(shifted_after_stale_cleanup.is_deferred());

  fresh_graph.capture_end();
}

TEST_F(TpuGraphTest, ConstantWriteSourcePinnedAgainstAutodonation) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor dst, CreateFloatTensor({0.0f, 0.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  ASSERT_EQ(AssignFloatTensor(dst, {7.0f, 9.0f}), absl::OkStatus());
  graph.capture_end();

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef assigned_buf,
                          GetBaseBuffer(dst));
  // Both `dst`'s storage and `graph`'s pinned constant source hold live refs,
  // preventing eager auto-donation (`live_data_ptrs == 1`) from donating it.
  EXPECT_GE(assigned_buf.live_data_ptrs(), 2);

  // Releasing the graph unpins the constant buffer cleanly.
  graph.reset();
  EXPECT_EQ(assigned_buf.live_data_ptrs(), 1);
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(dst));
  EXPECT_THAT(vals, ElementsAre(7.0f, 9.0f));
}

TEST_F(TpuGraphTest, CrossSplitIntermediateCarriedAcrossOpSplitBoundary) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  std::optional<at::Tensor> out;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  {
    // `t1` is consumed both within segment 0 (`t_intra`) and after the hard
    // `kSplitBoth` split (`out`), and its temporary tensor drops before
    // `capture_end()` (`live_data_ptrs == 0`). `capture_end()` must keep `t1`
    // as a stage-0 output so stage 2 binds it via `StageOutputRef` instead of
    // pinning a deferred op.
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor t1, CaptureDoubleOp(x));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor t_intra, CaptureDoubleOp(t1));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor t2,
                            CaptureDoubleOp(t_intra, OpSplitMode::kSplitBoth));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor captured_out, CaptureAddOp(t1, t2));
    out = std::move(captured_out);
  }
  graph.capture_end();
  ASSERT_TRUE(out.has_value());

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out1, ReadFloatTensor(*out));
  EXPECT_THAT(out1, ElementsAre(10.0f, 20.0f, 30.0f, 40.0f));

  ASSERT_EQ(AssignFloatTensor(x, {2.0f, -1.0f, 0.5f, 4.0f}), absl::OkStatus());
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out2, ReadFloatTensor(*out));
  EXPECT_THAT(out2, ElementsAre(20.0f, -10.0f, 5.0f, 40.0f));
}

TEST_F(TpuGraphTest, ReplayPopulatesCompiledOutputLayout) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  std::vector<float> init_vals(8 * 128, 1.5f);
  const auto* raw = reinterpret_cast<const uint8_t*>(init_vals.data());
  std::vector<uint8_t> bytes(raw, raw + init_vals.size() * sizeof(float));
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef init_buf,
      HostToDeviceTransfer::FromBytesVector(std::move(bytes),
                                            mlir::ElementType::F32, {8, 128})
          .Run());
  at::Tensor x = MakeTensor(std::move(init_buf), /*device_idx=*/0);

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureDoubleOp(x));
  graph.capture_end();

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef replayed_buf,
                          GetBaseBuffer(out));
  EXPECT_TRUE(replayed_buf.shape().layout().has_value());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(out));
  ASSERT_EQ(vals.size(), 8 * 128);
  EXPECT_FLOAT_EQ(vals.front(), 3.0f);
  EXPECT_FLOAT_EQ(vals.back(), 3.0f);
}

TEST_F(TpuGraphTest, SingleOpGraphDisallowsUnboundedDynamicKernels) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  auto make_unique_params = [] {
    OpParamCacheKeys params = OpParamCacheKeys::Empty();
    EXPECT_EQ(
        params.SetParam("test_case", "tpu_graph_disallows_unbounded_kernel"),
        absl::OkStatus());
    return params;
  };

  // Compute the ExtentlessKey for a single-op traversal using `unique_params`
  // and register an always-enabled unbounded dynamic kernel that would fail if
  // `InstantiateLocked()` passed `UnboundedKernelPolicy::kAllow`.
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef placeholder_in,
      DeviceBufferList::CreatePlaceholder({4}, mlir::ElementType::F32));
  auto probe_builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{mlir::stablehlo::Add(inputs[0], inputs[0])};
  };
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> probe_refs,
      DeviceBufferList::CreateDeferred(OpName::kAdd, std::move(probe_builder),
                                       {placeholder_in}, make_unique_params(),
                                       {Shape({4}, mlir::ElementType::F32)}));
  TT_ASSERT_OK_AND_ASSIGN(const std::unique_ptr<Traversal> probe_tr,
                          Traversal::Create({probe_refs[0]}));
  const ExtentlessKey extentless_key =
      probe_tr
          ->GetCacheKey(CompileOptionsKey({}), /*argument_layouts=*/{},
                        /*donated_inputs=*/{})
          .graph_key()
          .extentless_key();
  const CompilationCacheKey kernel_key(
      GraphKey(extentless_key, DimensionsKey({})), CompileOptionsKey({}),
      /*id_key=*/0);
  const absl::Status reg_status =
      LegacyUnboundedDynamicKernelRegistry::GetInstance().RegisterKernel(
          LegacyUnboundedDynamicKernelRegistration{
              .kernel = LegacyUnboundedDynamicKernel{
                  .build = [](xla::PjRtClient&,
                              std::unique_ptr<xla::CompileOptions>)
                      -> absl::StatusOr<
                          std::unique_ptr<xla::PjRtLoadedExecutable>> {
                    return TT_ERROR(error::kInternal)
                           << "unexpected unbounded dynamic kernel build";
                  },
                  .metadata = {},
                  .key = kernel_key,
                  .enabled_by_default = true,
              }});
  ASSERT_TRUE(reg_status.ok() || absl::IsAlreadyExists(reg_status))
      << reg_status;

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(
      at::Tensor out,
      CaptureDoubleOp(x, OpSplitMode::kNone, make_unique_params()));
  graph.capture_end();

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(out));
  EXPECT_THAT(vals, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
}

TEST_F(TpuGraphTest, EagerlyExecuteStreamInvalidatesActiveCapture) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor y, CaptureDoubleOp(x));
  EXPECT_EQ(y.sizes(), x.sizes());

  EXPECT_THAT(EagerlyExecuteStream(/*device_index=*/0, capture_stream,
                                   MaterializationReason::kExplicitSync),
              absl_testing::StatusIs(error::kFailedPrecondition,
                                     testing::HasSubstr("cannot materialize")));
  EXPECT_THAT([&] { graph.capture_end(); },
              testing::ThrowsMessage<std::exception>(
                  testing::HasSubstr("earlier error during capture")));
}

TEST_F(TpuGraphTest, CanDonateBaseToWriteBackDisabledDuringCapture) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor base,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
  at::Tensor partial_view(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(base.storage()), base.key_set(), base.dtype()));
  partial_view.unsafeGetTensorImpl()->set_sizes_contiguous({2});
  partial_view.unsafeGetTensorImpl()->set_storage_offset(1);

  ASSERT_TRUE(
      internal::CanDonateBaseToWriteBack(partial_view, mlir::ElementType::F32));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  EXPECT_FALSE(
      internal::CanDonateBaseToWriteBack(partial_view, mlir::ElementType::F32));
  graph.capture_end();

  EXPECT_TRUE(
      internal::CanDonateBaseToWriteBack(partial_view, mlir::ElementType::F32));
}

TEST_F(TpuGraphTest, MultiStageReplayMaterializesSharedDeferredInputOnce) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor base,
                          CreateFloatTensor({2.0f, 3.0f, 4.0f, 5.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  // Both stage 0 and stage 1 read `x`.
  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor stage0,
                          CaptureDoubleOp(x, OpSplitMode::kSplitAfter));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureAddOp(stage0, x));
  graph.capture_end();

  // Populate `x` with an unmaterialized deferred buffer before replay so
  // `MaterializeStageInputsLocked()` materializes it once before running both
  // stages.
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor deferred_x, CaptureDoubleOp(base));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef deferred_buf,
                          GetBaseBuffer(deferred_x));
  ASSERT_TRUE(deferred_buf.is_deferred());
  ASSERT_EQ(AssignBufferToAtTensor(deferred_buf, x), absl::OkStatus());

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(out));
  EXPECT_THAT(vals, ElementsAre(12.0f, 18.0f, 24.0f, 30.0f));
}

TEST_F(TpuGraphTest, ReplayRejectsHostPinningMismatch) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureDoubleOp(x));
  graph.capture_end();

  // Replace `x`'s buffer with a buffer marked `is_pinned_host()` after capture.
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor replacement,
                          CreateFloatTensor({5.0f, 6.0f, 7.0f, 8.0f}));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef pinned_buf,
                          GetBaseBuffer(replacement));
  pinned_buf.set_is_pinned_host();
  ASSERT_EQ(AssignBufferToAtTensor(pinned_buf, x), absl::OkStatus());

  EXPECT_THAT(
      [&] { graph.replay(); },
      testing::ThrowsMessage<std::exception>(testing::HasSubstr(
          "input tensor's host-pinning placement changed after capture")));
  (void)out;
}

TEST_F(TpuGraphTest, ReplayRejectsOnDeviceLayoutMismatchAndPreservesOutputs) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  auto make_2x2_tensor =
      [](absl::Span<const float> values) -> absl::StatusOr<at::Tensor> {
    const auto* raw = reinterpret_cast<const uint8_t*>(values.data());
    std::vector<uint8_t> bytes(raw, raw + values.size() * sizeof(float));
    TT_ASSIGN_OR_RETURN(DeviceBufferRef buf,
                        HostToDeviceTransfer::FromBytesVector(
                            std::move(bytes), mlir::ElementType::F32, {2, 2})
                            .Run());
    return MakeTensor(std::move(buf), /*device_idx=*/0);
  };

  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          make_2x2_tensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureDoubleOp(x));
  graph.capture_end();

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> initial_vals,
                          ReadFloatTensor(out));
  EXPECT_THAT(initial_vals, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));

  // Replace `x` with a same-shape, same-dtype buffer carrying a non-default
  // column-major on-device layout. Replay must fail before running any stage
  // and leave `out` untouched.
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor mismatched,
                          make_2x2_tensor({5.0f, 6.0f, 7.0f, 8.0f}));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef mismatched_buf,
                          GetBaseBuffer(mismatched));
  mismatched_buf.set_layout(
      CustomLayout{.minor_to_major = {0, 1}, .tiles = {{8, 128}}});
  ASSERT_EQ(AssignBufferToAtTensor(mismatched_buf, x), absl::OkStatus());

  EXPECT_THAT([&] { graph.replay(); },
              testing::ThrowsMessage<std::exception>(testing::HasSubstr(
                  "input tensor's on-device layout changed after capture")));
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> unchanged_vals,
                          ReadFloatTensor(out));
  EXPECT_THAT(unchanged_vals, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));

  // Replacing `x` with a buffer whose CustomLayout resolves to the same
  // default layout (omitting tiles and `element_size_in_bits`, normalized
  // against the materialized buffer's default XLA layout) replays cleanly.
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor equivalent,
                          make_2x2_tensor({5.0f, 6.0f, 7.0f, 8.0f}));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef equivalent_buf,
                          GetBaseBuffer(equivalent));
  equivalent_buf.set_layout(CustomLayout{
      .minor_to_major = {1, 0},
      .tiles = {},
      .element_size_in_bits = 0,
  });
  ASSERT_EQ(AssignBufferToAtTensor(equivalent_buf, x), absl::OkStatus());

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> updated_vals,
                          ReadFloatTensor(out));
  EXPECT_THAT(updated_vals, ElementsAre(10.0f, 12.0f, 14.0f, 16.0f));
}

TEST_F(TpuGraphTest, NonZeroPoolWarnsOnceAndExperimentalWarningEmitted) {
  class WarningCapture final : public c10::WarningHandler {
   public:
    WarningCapture() : guard_(this) {}
    void process(const c10::Warning& warning) override {
      messages_.push_back(warning.msg());
    }
    const std::vector<std::string>& messages() const { return messages_; }

   private:
    std::vector<std::string> messages_;
    c10::WarningUtils::WarningHandlerGuard guard_;
  };

  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  // Verify the ExperimentalApi warning fires when warnAlways is enabled (as in
  // `scan_tt_apis.py`) and that non-zero custom pools warn once and return
  // `{0, 0}` from `pool()`.
  const bool prev_warn_always = c10::WarningUtils::get_warnAlways();
  const absl::Cleanup restore_warn_always = [prev_warn_always] {
    c10::WarningUtils::set_warnAlways(prev_warn_always);
  };
  {
    // Check process-wide warn-once behavior before toggling warnAlways(true)
    // and track whether an earlier `--gtest_repeat` iteration consumed it.
    static bool pool_warning_consumed = false;
    c10::WarningUtils::set_warnAlways(false);
    WarningCapture capture;
    TpuGraphImpl g1;
    g1.capture_begin(/*pool=*/{1, 0}, at::GraphCaptureMode::Default);
    g1.capture_end();
    EXPECT_EQ(g1.pool(), (at::MempoolId_t{0, 0}));

    TpuGraphImpl g2;
    g2.capture_begin(/*pool=*/{2, 0}, at::GraphCaptureMode::Default);
    g2.capture_end();
    EXPECT_EQ(g2.pool(), (at::MempoolId_t{0, 0}));

    int pool_warnings = 0;
    for (const std::string& msg : capture.messages()) {
      if (absl::StrContains(
              msg, "custom graph memory pools are not supported on TPU")) {
        ++pool_warnings;
      }
    }
    EXPECT_EQ(pool_warnings, pool_warning_consumed ? 0 : 1);
    pool_warning_consumed = true;
  }
  {
    c10::WarningUtils::set_warnAlways(true);
    WarningCapture capture;
    TpuGraphImpl exp_graph;
    EXPECT_THAT(capture.messages(),
                testing::Contains(testing::StartsWith(
                    "//TorchTpu/ApiStage/ExperimentalApi// ")));
  }
}

TEST_F(TpuGraphTest,
       ResidentExecutionGraphReusesOutputBufferUntilExternallyAliased) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor stage0,
                          CaptureDoubleOp(x, OpSplitMode::kSplitAfter));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out,
                          CaptureDoubleOp(stage0, OpSplitMode::kNone));
  graph.capture_end();

  graph.replay();
  EXPECT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  const DeviceBufferList* replay1_list = nullptr;
  xla::PjRtBuffer* replay1_pjrt = nullptr;
  {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf_after_replay1,
                            PeekBaseBuffer(out));
    EXPECT_THAT(buf_after_replay1.Synchronize(), IsOk());
    // Both `out`'s storage and `graph`'s persistent output pin hold live refs.
    EXPECT_GE(buf_after_replay1.live_data_ptrs(), 2);
    replay1_list = buf_after_replay1.device_buffer_list().get();
    TT_ASSERT_OK_AND_ASSIGN(replay1_pjrt, buf_after_replay1.AwaitBuffer());
  }
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1, ReadFloatTensor(out));
  EXPECT_THAT(vals1, ElementsAre(4.0f, 8.0f, 12.0f, 16.0f));

  // Without external DataPtr or DeviceBufferRef aliases, steady-state replay
  // reuses the persistent output buffer in place with zero allocations.
  ASSERT_THAT(AssignFloatTensor(x, {3.0f, -2.0f, 0.5f, 5.0f}), IsOk());
  graph.replay();
  EXPECT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf_after_replay2,
                          PeekBaseBuffer(out));
  EXPECT_EQ(buf_after_replay2.device_buffer_list().get(), replay1_list);
  EXPECT_THAT(buf_after_replay2.GetReadyFuture().Await(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer * replay2_pjrt,
                          buf_after_replay2.AwaitBuffer());
  EXPECT_EQ(replay2_pjrt, replay1_pjrt);
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(out));
  EXPECT_THAT(vals2, ElementsAre(12.0f, -8.0f, 2.0f, 20.0f));

  // Creating an external tensor sharing `buf_after_replay2` triggers CoW buffer
  // replacement on the next replay so `snapshot` retains replay 2's values.
  at::Tensor snapshot = MakeTensor(buf_after_replay2, /*device_idx=*/0);
  ASSERT_THAT(AssignFloatTensor(x, {10.0f, 20.0f, 30.0f, 40.0f}), IsOk());
  graph.replay();
  EXPECT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf_after_replay3,
                          PeekBaseBuffer(out));
  EXPECT_NE(buf_after_replay3, buf_after_replay2);
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals3, ReadFloatTensor(out));
  EXPECT_THAT(vals3, ElementsAre(40.0f, 80.0f, 120.0f, 160.0f));
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> snap_vals,
                          ReadFloatTensor(snapshot));
  EXPECT_THAT(snap_vals, ElementsAre(12.0f, -8.0f, 2.0f, 20.0f));
}

TEST_F(TpuGraphTest, ResidentExecutionGraphDestructionAwaitsRetiredBuffers) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  std::optional<at::Tensor> out;
  std::optional<at::Tensor> snapshot;
  {
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(out, CaptureDoubleOp(x, OpSplitMode::kNone));
    graph.capture_end();

    graph.replay();
    ASSERT_TRUE(graph.HasBuiltExecutionGraphForTesting());
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf1, PeekBaseBuffer(*out));
    snapshot = MakeTensor(buf1, /*device_idx=*/0);

    // Replace both input and output bindings to enqueue `UpdateNodeBuffers`
    // retirements, then immediately destroy `graph` without manual sync.
    ASSERT_THAT(AssignFloatTensor(x, {5.0f, 6.0f, 7.0f, 8.0f}), IsOk());
    graph.replay();
  }

  ASSERT_TRUE(snapshot.has_value());
  ASSERT_TRUE(out.has_value());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> snap_vals,
                          ReadFloatTensor(*snapshot));
  EXPECT_THAT(snap_vals, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out_vals, ReadFloatTensor(*out));
  EXPECT_THAT(out_vals, ElementsAre(10.0f, 12.0f, 14.0f, 16.0f));
}

at::Tensor CreatePinnedFloatTensor(const absl::Span<const float> values) {
  const size_t nbytes = values.size() * sizeof(float);
  c10::DataPtr data_ptr = GetTpuPinnedAllocator()->allocate(nbytes);
  if (nbytes > 0) {
    std::memcpy(data_ptr.get(), values.data(), nbytes);
  }
  c10::Storage storage(c10::Storage::use_byte_size_t{}, nbytes,
                       std::move(data_ptr), GetTpuPinnedAllocator(),
                       /*resizable=*/true);
  auto impl = c10::make_intrusive<c10::TensorImpl>(
      std::move(storage), c10::DispatchKeySet(c10::DispatchKey::CPU),
      caffe2::TypeMeta::Make<float>());
  impl->set_sizes_contiguous({static_cast<int64_t>(values.size())});
  return at::Tensor(std::move(impl));
}

absl::StatusOr<SharedLoadedExecutableWithMetadata> CompileDoubleExecutable(
    const absl::Span<const int64_t> donated_indices) {
  TT_ASSIGN_OR_RETURN(
      const DeviceBufferRef placeholder_in,
      DeviceBufferList::CreatePendingExecution(
          Shape({4}, mlir::ElementType::F32), /*device_index=*/0,
          /*stream_id=*/0));
  auto op_builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{mlir::stablehlo::Add(inputs[0], inputs[0])};
  };
  TT_ASSIGN_OR_RETURN(
      const std::vector<DeviceBufferRef> deferred,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, std::move(op_builder), {placeholder_in},
          OpParamCacheKeys::Empty(), {Shape({4}, mlir::ElementType::F32)},
          OpSplitMode::kNone,
          Indices(donated_indices.begin(), donated_indices.end())));
  TT_ASSIGN_OR_RETURN(const std::unique_ptr<Traversal> traversal,
                      Traversal::Create({deferred[0]}));
  CompilationSpec spec(std::make_unique<xla::CompileOptions>(),
                       CompileOptionsKey({}));
  TT_ASSIGN_OR_RETURN(
      CompiledKernel compiled,
      traversal->Compile(spec, UnboundedKernelPolicy::kDisallow,
                         /*out_mlir_text=*/nullptr,
                         /*use_stablehlo_bounds=*/false,
                         /*argument_layouts=*/{}, donated_indices));
  return compiled.fixed_shape_kernel.get();
}

TEST_F(TpuGraphTest, ResidentExecutionGraphPatchesRelocatedHostInputPointer) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  at::Tensor pinned_host = CreatePinnedFloatTensor({1.0f, 2.0f, 3.0f, 4.0f});

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef host_ph,
      CreateCapturedHostInput(pinned_host, /*device_index=*/0));
  at::Tensor host_tensor = MakeTensor(std::move(host_ph), /*device_idx=*/0);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out,
                          CaptureDoubleOp(host_tensor, OpSplitMode::kNone));
  graph.capture_end();

  graph.replay();
  ASSERT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1, ReadFloatTensor(out));
  EXPECT_THAT(vals1, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));

  // Relocate `pinned_host`'s backing pointer to a fresh pinned allocation while
  // keeping the same `c10::Storage` size, exercising `host_patches`.
  const void* const old_ptr = pinned_host.const_data_ptr();
  const std::vector<float> new_vals = {10.0f, 20.0f, 30.0f, 40.0f};
  c10::DataPtr new_data_ptr =
      GetTpuPinnedAllocator()->allocate(new_vals.size() * sizeof(float));
  ASSERT_NE(new_data_ptr.get(), old_ptr);
  std::memcpy(new_data_ptr.get(), new_vals.data(),
              new_vals.size() * sizeof(float));
  pinned_host.storage().set_data_ptr_noswap(std::move(new_data_ptr));

  graph.replay();
  EXPECT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(out));
  EXPECT_THAT(vals2, ElementsAre(20.0f, 40.0f, 60.0f, 80.0f));
}

TEST_F(TpuGraphTest, ResidentExecutionGraphHandlesZeroByteTailWrite) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef empty_src_buf,
      CreateEmptyDeviceBufferRef({0}, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef empty_dst_buf,
      CreateEmptyDeviceBufferRef({0}, mlir::ElementType::F32));
  at::Tensor empty_src = MakeTensor(std::move(empty_src_buf), /*device_idx=*/0);
  at::Tensor empty_dst = MakeTensor(std::move(empty_dst_buf), /*device_idx=*/0);

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out,
                          CaptureDoubleOp(x, OpSplitMode::kNone));
  // Copying a 0-element storage writes a non-direct zero-byte tail write,
  // exercising `BindSingleTailWriteLocked`'s `size_bytes == 0` path.
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef captured_empty_src,
                          GetBaseBuffer(empty_src));
  ASSERT_THAT(AssignBufferAsStorageBase(captured_empty_src, empty_dst), IsOk());
  graph.capture_end();

  graph.replay();
  ASSERT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1, ReadFloatTensor(out));
  EXPECT_THAT(vals1, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef empty_out_buf,
                          PeekBaseBuffer(empty_dst));
  EXPECT_EQ(empty_out_buf.size_bytes(), 0);

  ASSERT_THAT(AssignFloatTensor(x, {3.0f, 4.0f, 5.0f, 6.0f}), IsOk());
  graph.replay();
  EXPECT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(out));
  EXPECT_THAT(vals2, ElementsAre(6.0f, 8.0f, 10.0f, 12.0f));
}

TEST_F(TpuGraphTest, ExecutionGraphFallsBackForUnsupportedInputsAndStages) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  // 1. Custom-layout host input triggers `IsInputSupportedInExecutionGraph`
  // fallback while still replaying accurately.
  {
    at::Tensor pinned_host = CreatePinnedFloatTensor({1.0f, 2.0f, 3.0f, 4.0f});
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(
        DeviceBufferRef host_ph,
        CreateCapturedHostInput(pinned_host, /*device_index=*/0,
                                ToCustomLayout(xla::Layout({0}))));
    at::Tensor host_tensor = MakeTensor(std::move(host_ph), /*device_idx=*/0);
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor out,
                            CaptureDoubleOp(host_tensor, OpSplitMode::kNone));
    graph.capture_end();

    graph.replay();
    EXPECT_FALSE(graph.HasBuiltExecutionGraphForTesting());
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(out));
    EXPECT_THAT(vals, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
  }

  // 2. Pinned-host storage input triggers `IsInputSupportedInExecutionGraph`
  // fallback on the `StorageInput` branch while still replaying accurately.
  {
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                            CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor dst,
                            CreateFloatTensor({0.0f, 0.0f, 0.0f, 0.0f}));
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef x_buf, PeekBaseBuffer(x));
    x_buf.set_is_pinned_host();
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef x_ph, GetBaseBuffer(x));
    ASSERT_THAT(AssignBufferAsStorageBase(std::move(x_ph), dst), IsOk());
    graph.capture_end();

    graph.replay();
    EXPECT_FALSE(graph.HasBuiltExecutionGraphForTesting());
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(dst));
    EXPECT_THAT(vals, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  }

  // 3. Precompiled stage with HLO input-output alias triggers
  // `IsStageSupportedInExecutionGraph` fallback and suppresses donation.
  {
    TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata aliased_exec,
                            CompileDoubleExecutable(/*donated_indices=*/{0}));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                            CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef x_ph, GetBaseBuffer(x));
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> stage_outs,
        EnqueueExecutable(aliased_exec, {x_ph}, "aliased_stage",
                          BufferDonationPolicy::kSuppress));
    at::Tensor out = MakeTensor(std::move(stage_outs[0]), /*device_idx=*/0);
    graph.capture_end();

    graph.replay();
    EXPECT_FALSE(graph.HasBuiltExecutionGraphForTesting());
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out_vals, ReadFloatTensor(out));
    EXPECT_THAT(out_vals, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> x_vals, ReadFloatTensor(x));
    EXPECT_THAT(x_vals, ElementsAre(1.0f, 2.0f, 3.0f, 4.0f));
  }

  // 4. Precompiled stage carrying `unbounded_dynamic_execution_metadata`
  // triggers `IsStageSupportedInExecutionGraph` fallback.
  {
    TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata base_exec,
                            CompileDoubleExecutable(/*donated_indices=*/{}));
    ASSERT_EQ(base_exec->parameter_device_shapes().size(), 1);
    SharedLoadedExecutableWithMetadata dyn_meta_exec =
        LoadedExecutableWithMetadata::WithDynamicExecutionMetadata(
            base_exec, UnboundedDynamicExecutionMetadata{
                           .logical_input_to_pjrt_param = {0},
                           .pjrt_param_shapes = {
                               base_exec->parameter_device_shapes()[0]}});
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                            CreateFloatTensor({2.0f, 3.0f, 4.0f, 5.0f}));
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef x_ph, GetBaseBuffer(x));
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> stage_outs,
        EnqueueExecutable(dyn_meta_exec, {x_ph}, "dyn_meta_stage",
                          BufferDonationPolicy::kSuppress));
    at::Tensor out = MakeTensor(std::move(stage_outs[0]), /*device_idx=*/0);
    graph.capture_end();

    graph.replay();
    EXPECT_FALSE(graph.HasBuiltExecutionGraphForTesting());
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out_vals, ReadFloatTensor(out));
    EXPECT_THAT(out_vals, ElementsAre(4.0f, 6.0f, 8.0f, 10.0f));
  }

  // 5. Precompiled stage with logical `output_shapes` overriding dimensions or
  // marking an output dynamic triggers `IsStageSupportedInExecutionGraph`
  // fallback.
  {
    TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata base_exec,
                            CompileDoubleExecutable(/*donated_indices=*/{}));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                            CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
    Shape dynamic_out_shape({4}, mlir::ElementType::F32);
    dynamic_out_shape.set_on_device_shape_is_dynamic(true);
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef x_ph, GetBaseBuffer(x));
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> stage_outs,
        EnqueueExecutable(base_exec, {x_ph}, {dynamic_out_shape},
                          "dynamic_out_shape_stage",
                          BufferDonationPolicy::kSuppress));
    at::Tensor out = MakeTensor(std::move(stage_outs[0]), /*device_idx=*/0);
    graph.capture_end();

    graph.replay();
    EXPECT_FALSE(graph.HasBuiltExecutionGraphForTesting());
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_buf, GetBaseBuffer(out));
    EXPECT_TRUE(out_buf.on_device_shape_is_dynamic());
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out_vals, ReadFloatTensor(out));
    EXPECT_THAT(out_vals, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
  }

  // 6. Precompiled stage with bounded dynamic `output_shapes` triggers
  // `IsStageSupportedInExecutionGraph` fallback and preserves dynamic metadata.
  {
    TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata base_exec,
                            CompileDoubleExecutable(/*donated_indices=*/{}));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                            CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
    const Shape bounded_out_shape(
        {4}, mlir::ElementType::F32,
        {BoundedDynamicDimension{
            .dimension = 0, .lower_bound = 1, .upper_bound = 4}});
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef x_ph, GetBaseBuffer(x));
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> stage_outs,
        EnqueueExecutable(base_exec, {x_ph}, {bounded_out_shape},
                          "bounded_out_shape_stage",
                          BufferDonationPolicy::kSuppress));
    at::Tensor out = MakeTensor(std::move(stage_outs[0]), /*device_idx=*/0);
    graph.capture_end();

    graph.replay();
    EXPECT_FALSE(graph.HasBuiltExecutionGraphForTesting());
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_buf, GetBaseBuffer(out));
    EXPECT_FALSE(out_buf.dynamic_dimensions().empty());
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out_vals, ReadFloatTensor(out));
    EXPECT_THAT(out_vals, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
  }
}

TEST_F(TpuGraphTest, ExecutionGraphTransientFallbackOnceRecoversOnStaticInput) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
  TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata base_exec,
                          CompileDoubleExecutable(/*donated_indices=*/{}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out,
                          CaptureDoubleOp(x, OpSplitMode::kNone));
  graph.capture_end();

  auto make_dynamic_buf = [&](const absl::Span<const float> half_values,
                              const bool use_bounded_dims =
                                  false) -> absl::StatusOr<DeviceBufferRef> {
    TT_ASSIGN_OR_RETURN(at::Tensor src, CreateFloatTensor(half_values));
    TT_ASSIGN_OR_RETURN(DeviceBufferRef src_buf, PeekBaseBuffer(src));
    Shape dynamic_shape =
        use_bounded_dims
            ? Shape({4}, mlir::ElementType::F32,
                    {BoundedDynamicDimension{
                        .dimension = 0, .lower_bound = 1, .upper_bound = 4}})
            : Shape({4}, mlir::ElementType::F32);
    if (!use_bounded_dims) {
      dynamic_shape.set_on_device_shape_is_dynamic(true);
    }
    TT_ASSIGN_OR_RETURN(std::vector<DeviceBufferRef> outs,
                        EnqueueExecutable(base_exec, {src_buf}, {dynamic_shape},
                                          "make_dynamic_input",
                                          BufferDonationPolicy::kSuppress));
    TT_RETURN_IF_ERROR(outs[0].Synchronize());
    return std::move(outs[0]);
  };

  // Before the first execution-graph build (`StageGraphInputBuffersLocked`), a
  // dynamic-shape replacement buffer falls back once without marking the graph
  // unsupported.
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef dyn_before,
                          make_dynamic_buf({1.5f, 2.0f, 2.5f, 3.0f}));
  ASSERT_THAT(AssignBufferToAtTensor(std::move(dyn_before), x), IsOk());
  graph.replay();
  EXPECT_FALSE(graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals_dyn_before,
                          ReadFloatTensor(out));
  EXPECT_THAT(vals_dyn_before, ElementsAre(6.0f, 8.0f, 10.0f, 12.0f));

  // Restoring a normal static device buffer builds and uses the execution
  // graph.
  ASSERT_THAT(AssignFloatTensor(x, {1.0f, 2.0f, 3.0f, 4.0f}), IsOk());
  graph.replay();
  EXPECT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  // Record the raw pointer without holding a `DeviceBufferRef` across replays,
  // which would appear as an external alias (`use_count() > expected`) and
  // force persistent-output CoW allocation on the later static replay.
  const DeviceBufferList* out_list_static1 = nullptr;
  {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_buf_static1,
                            PeekBaseBuffer(out));
    out_list_static1 = out_buf_static1.device_buffer_list().get();
  }
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals_static1,
                          ReadFloatTensor(out));
  EXPECT_THAT(vals_static1, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));

  // After `exec_graph_` is built (`PatchChangedStorageInputLocked`), a
  // transient dynamic-shape input falls back once while retaining the built
  // execution graph for subsequent static replays.
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef dyn_after,
                          make_dynamic_buf({3.0f, 3.5f, 4.0f, 4.5f}));
  ASSERT_THAT(AssignBufferToAtTensor(std::move(dyn_after), x), IsOk());
  graph.replay();
  EXPECT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_buf_dyn_after,
                            PeekBaseBuffer(out));
    EXPECT_NE(out_buf_dyn_after.device_buffer_list().get(), out_list_static1);
  }
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals_dyn_after,
                          ReadFloatTensor(out));
  EXPECT_THAT(vals_dyn_after, ElementsAre(12.0f, 14.0f, 16.0f, 18.0f));

  // Bounded `dynamic_dimensions` metadata (with `on_device_shape_is_dynamic`
  // false) also takes the single-replay fallback without poisoning the graph.
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef bounded_after,
      make_dynamic_buf({4.0f, 4.5f, 5.0f, 5.5f}, /*use_bounded_dims=*/true));
  ASSERT_THAT(AssignBufferToAtTensor(std::move(bounded_after), x), IsOk());
  graph.replay();
  EXPECT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_buf_bounded_after,
                            PeekBaseBuffer(out));
    EXPECT_NE(out_buf_bounded_after.device_buffer_list().get(),
              out_list_static1);
  }
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals_bounded_after,
                          ReadFloatTensor(out));
  EXPECT_THAT(vals_bounded_after, ElementsAre(16.0f, 18.0f, 20.0f, 22.0f));

  ASSERT_THAT(AssignFloatTensor(x, {7.0f, 8.0f, 9.0f, 10.0f}), IsOk());
  graph.replay();
  EXPECT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef out_buf_static2,
                            PeekBaseBuffer(out));
    EXPECT_EQ(out_buf_static2.device_buffer_list().get(), out_list_static1);
  }
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals_static2,
                          ReadFloatTensor(out));
  EXPECT_THAT(vals_static2, ElementsAre(14.0f, 16.0f, 18.0f, 20.0f));
}

TEST_F(TpuGraphTest,
       ConsecutiveExecutionGraphsOrderProducerToConsumerWithoutHostSync) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph1;
  graph1.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor y, CaptureDoubleOp(x, OpSplitMode::kNone));
  graph1.capture_end();

  TpuGraphImpl graph2;
  graph2.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor z, CaptureDoubleOp(y, OpSplitMode::kNone));
  graph2.capture_end();

  graph1.replay();
  graph2.replay();
  EXPECT_TRUE(graph1.HasBuiltExecutionGraphForTesting());
  EXPECT_TRUE(graph2.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1, ReadFloatTensor(z));
  EXPECT_THAT(vals1, ElementsAre(4.0f, 8.0f, 12.0f, 16.0f));

  ASSERT_THAT(AssignFloatTensor(x, {3.0f, -2.0f, 0.5f, 5.0f}), IsOk());
  graph1.replay();
  graph2.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(z));
  EXPECT_THAT(vals2, ElementsAre(12.0f, -8.0f, 2.0f, 20.0f));
}

TEST_F(TpuGraphTest, CrossDeviceCapturedEventWaitInvalidatesCapture) {
  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  const c10::Device device0(c10::DeviceType::PrivateUse1, /*index=*/0);
  const c10::Stream stream0(c10::Stream::UNSAFE, device0, capture_stream);
  const c10::Device device1(c10::DeviceType::PrivateUse1, /*index=*/1);
  const c10::Stream stream1(c10::Stream::UNSAFE, device1,
                            NextStreamId(/*device_index=*/1));
  c10::Event captured_event(c10::DeviceType::PrivateUse1,
                            c10::EventFlag::BACKEND_DEFAULT);

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  captured_event.record(stream0);
  const c10::impl::VirtualGuardImpl guard(c10::DeviceType::PrivateUse1);
  EXPECT_THAT([&] { guard.block(captured_event.eventId(), stream1); },
              testing::ThrowsMessage<c10::Error>(testing::HasSubstr(
                  "cannot fork graph capture onto a stream on device 1")));
  EXPECT_THROW(graph.capture_end(), c10::Error);
  graph.reset();
}

TEST_F(TpuGraphTest, CapturedEventDirectGuardElapsedTimeFails) {
  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  const c10::Device device(c10::DeviceType::PrivateUse1, /*index=*/0);
  const c10::Stream stream(c10::Stream::UNSAFE, device, capture_stream);
  c10::Event eager_event(c10::DeviceType::PrivateUse1,
                         c10::EventFlag::BACKEND_DEFAULT);
  eager_event.record(stream);
  eager_event.synchronize();

  c10::Event captured_event(c10::DeviceType::PrivateUse1,
                            c10::EventFlag::BACKEND_DEFAULT);
  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  captured_event.record(stream);
  graph.capture_end();

  const c10::impl::VirtualGuardImpl guard(c10::DeviceType::PrivateUse1);
  const auto expect_elapsed_time_fails = [&guard](void* first, void* second) {
    EXPECT_THAT(
        [&] { return guard.elapsedTime(first, second, /*device_index=*/0); },
        testing::ThrowsMessage<c10::Error>(testing::HasSubstr(
            "cannot compute elapsed time for an event recorded during graph "
            "capture")));
  };
  expect_elapsed_time_fails(captured_event.eventId(), eager_event.eventId());
  expect_elapsed_time_fails(eager_event.eventId(), captured_event.eventId());
}

TEST_F(TpuGraphTest, ForkedStreamFlushesPendingUncapturedWaitBeforeEnrolling) {
  const c10::StreamId capture_stream_id = NextStreamId(/*device_index=*/0);
  const c10::StreamId fork_stream_id = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  const c10::Device device(c10::DeviceType::PrivateUse1, /*index=*/0);
  const c10::Stream capture_stream(c10::Stream::UNSAFE, device,
                                   capture_stream_id);
  const c10::Stream fork_stream(c10::Stream::UNSAFE, device, fork_stream_id);
  const c10::impl::VirtualGuardImpl guard(c10::DeviceType::PrivateUse1);

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);

  // Enqueue uncompleted pre-enrollment work onto `fork_stream` after
  // `capture_begin()` (which synchronizes pre-existing work), so removing
  // `FlushStreamBeforeGraphCapture()` would leave `fork_stream` with a
  // non-ready `CrossStreamWait` / `SnapshotRequest` and fail enrollment.
  auto [promise, future] = xla::MakePromise<void>();
  internal::MarkStreamActive(/*device_index=*/0, fork_stream_id,
                             std::move(future));
  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot external_snapshot,
      EventSnapshot::Record(/*device_index=*/0, fork_stream_id,
                            /*must_materialize=*/{},
                            MaterializationReason::kExplicitSync,
                            GraphSplitMode::kSplitGraph));
  InsertStreamWait(/*device_index=*/0, fork_stream_id, external_snapshot);
  ASSERT_FALSE(external_snapshot.OkCallback().IsReady());

  torch_tpu::ThreadPool pool("graph_test", /*num_threads=*/1);
  pool.Schedule([promise = std::move(promise)]() mutable {
    absl::SleepFor(absl::Milliseconds(50));
    promise.Set(absl::OkStatus());
  });

  c10::Event fork_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  fork_event.record(capture_stream);
  guard.block(fork_event.eventId(), fork_stream);
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, fork_stream_id));

  c10::Event join_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  join_event.record(fork_stream);
  guard.block(join_event.eventId(), capture_stream);
  graph.capture_end();
}

TEST_F(TpuGraphTest, SameBufferCrossStreamOverwriteRequiresSync) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor dst, CreateFloatTensor({0.0f, 0.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor src, CreateFloatTensor({1.0f, 2.0f}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef shared_buf, GetBaseBuffer(src));

  const c10::StreamId capture_stream_id = NextStreamId(/*device_index=*/0);
  const c10::StreamId fork_stream_id = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  const c10::Device device(c10::DeviceType::PrivateUse1, /*index=*/0);
  const c10::Stream capture_stream(c10::Stream::UNSAFE, device,
                                   capture_stream_id);
  const c10::Stream fork_stream(c10::Stream::UNSAFE, device, fork_stream_id);
  const c10::impl::VirtualGuardImpl guard(c10::DeviceType::PrivateUse1);
  c10::Event fork_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  c10::Event join_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);

  // Unsynchronized same-buffer overwrite across streams must fail capture.
  {
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    fork_event.record(capture_stream);
    guard.block(fork_event.eventId(), fork_stream);
    ASSERT_EQ(AssignBufferToAtTensor(shared_buf, dst), absl::OkStatus());

    ExchangeCurrentStreamId(/*device_index=*/0, fork_stream_id);
    ASSERT_EQ(AssignBufferToAtTensor(shared_buf, dst), absl::OkStatus());
    join_event.record(fork_stream);
    ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    guard.block(join_event.eventId(), capture_stream);

    EXPECT_THAT([&] { graph.capture_end(); },
                testing::ThrowsMessage<c10::Error>(testing::HasSubstr(
                    "cross-stream tensor dependency during graph capture")));
    graph.reset();
  }

  // Synchronizing the forked stream after the first write allows capture.
  {
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    ASSERT_EQ(AssignBufferToAtTensor(shared_buf, dst), absl::OkStatus());
    fork_event.record(capture_stream);
    guard.block(fork_event.eventId(), fork_stream);

    ExchangeCurrentStreamId(/*device_index=*/0, fork_stream_id);
    ASSERT_EQ(AssignBufferToAtTensor(shared_buf, dst), absl::OkStatus());
    join_event.record(fork_stream);
    ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    guard.block(join_event.eventId(), capture_stream);

    graph.capture_end();
    graph.replay();
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(dst));
    EXPECT_THAT(vals, testing::ElementsAre(1.0f, 2.0f));
  }
}

TEST_F(TpuGraphTest, DeadOpsPrunedWhileSideEffectingChainRetained) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor live_in, CreateFloatTensor({1.0f, 2.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor dead_in, CreateFloatTensor({3.0f, 4.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor side_in, CreateFloatTensor({5.0f, 6.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  auto capture_side_effect_double =
      [](const at::Tensor& input) -> absl::StatusOr<at::Tensor> {
    TT_ASSIGN_OR_RETURN(DeviceBufferRef in_buf, GetBuffer(input));
    Shape out_shape(CopyIntVector(in_buf.dimensions()), in_buf.element_type());
    auto op_builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> inputs)
        -> absl::StatusOr<DynamicMlirOpResults> {
      TT_RET_CHECK(inputs.size() == 1, error::kInternal)
          << "expected 1 input, got " << inputs.size();
      return DynamicMlirOpResults{mlir::stablehlo::Add(inputs[0], inputs[0])};
    };
    TT_ASSIGN_OR_RETURN(std::vector<DeviceBufferRef> results,
                        internal::CreateDeferredDeviceBufferList({
                            .op_name = OpName::kDistributedAllReduce,
                            .op_builder = std::move(op_builder),
                            .op_param_cache_keys = OpParamCacheKeys::Empty(),
                            .inputs = {std::move(in_buf)},
                            .output_shapes = {std::move(out_shape)},
                            .split_mode = OpSplitMode::kSplitAfter,
                        }));
    return MakeTensor(std::move(results[0]), /*device_idx=*/0);
  };

  TpuGraphImpl graph(at::GraphImplArgs{.keep_graph = true});
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  {
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor dead1,
                            CaptureDoubleOp(dead_in, OpSplitMode::kSplitAfter));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor dead2,
                            CaptureDoubleOp(dead1, OpSplitMode::kSplitAfter));
    (void)dead2;
  }
  {
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor side_dep,
                            CaptureDoubleOp(side_in, OpSplitMode::kSplitAfter));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor side_eff,
                            capture_side_effect_double(side_dep));
    (void)side_eff;
  }
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor live_out, CaptureDoubleOp(live_in));
  graph.capture_end();

  const std::string dump_path =
      absl::StrCat(testing::TempDir(), "pruned_dead_ops_graph_dump.mlir");
  graph.debug_dump(dump_path);
  const std::string mlir = ReadFileContents(dump_path);
  EXPECT_THAT(mlir, testing::StartsWith("// Stage 0 of 3\n"));
  EXPECT_THAT(mlir, testing::HasSubstr("\n// -----\n// Stage 1 of 3\n"));
  EXPECT_THAT(mlir, testing::HasSubstr("\n// -----\n// Stage 2 of 3\n"));
  EXPECT_THAT(mlir, testing::Not(testing::HasSubstr("Stage 3 of")));

  // `dead_in` was pruned from captured graph inputs, so marking its buffer as
  // host-pinned after capture still lets replay succeed.
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor replacement,
                          CreateFloatTensor({7.0f, 8.0f}));
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef pinned_buf,
                          GetBaseBuffer(replacement));
  pinned_buf.set_is_pinned_host();
  ASSERT_EQ(AssignBufferToAtTensor(pinned_buf, dead_in), absl::OkStatus());
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(live_out));
  EXPECT_THAT(vals, testing::ElementsAre(2.0f, 4.0f));

  // `side_in` stayed live via the retained side-effecting chain.
  ASSERT_EQ(AssignBufferToAtTensor(pinned_buf, side_in), absl::OkStatus());
  EXPECT_THAT(
      [&] { graph.replay(); },
      testing::ThrowsMessage<std::exception>(testing::HasSubstr(
          "input tensor's host-pinning placement changed after capture")));
}

TEST_F(TpuGraphTest,
       ExecutionGraphSurfacesArgumentLayoutMismatchOnBuildAndPatch) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  auto make_unset_layout_2x3 =
      [](const absl::Span<const float> values,
         const std::optional<std::array<int64_t, 2>> minor_to_major)
      -> absl::StatusOr<at::Tensor> {
    TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const device,
                        PjrtBackend::GetInstance().GetDevice());
    TT_ASSIGN_OR_RETURN(xla::PjRtMemorySpace* const memory_space,
                        GetDefaultMemorySpace(device));
    std::optional<xla::Shape> custom_shape;
    if (minor_to_major.has_value()) {
      custom_shape = xla::ShapeUtil::MakeShapeWithDenseLayout(
          xla::F32, /*dimensions=*/{2, 3}, *minor_to_major);
    }
    const std::vector<float> host_values(values.begin(), values.end());
    TT_ASSIGN_OR_RETURN(
        std::unique_ptr<xla::PjRtBuffer> pjrt_buf,
        WrapXlaError(
            device->client()->BufferFromHostBuffer(
                host_values.data(), xla::F32, /*dims=*/{2, 3},
                /*byte_strides=*/std::nullopt,
                xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
                /*on_done_with_host_buffer=*/nullptr, memory_space,
                custom_shape.has_value() ? &custom_shape->layout() : nullptr),
            "failed to upload 2x3 test buffer"));
    TT_RETURN_IF_ERROR(WrapXlaError(pjrt_buf->GetReadyFuture().Await(),
                                    "failed awaiting 2x3 test buffer"));
    TT_ASSIGN_OR_RETURN(
        DeviceBufferRef ref,
        DeviceBufferList::CreatePendingExecution(
            Shape({2, 3}, mlir::ElementType::F32), /*device_index=*/0,
            /*stream_id=*/0));
    std::vector<absl_nonnull std::unique_ptr<xla::PjRtBuffer>> bufs;
    bufs.push_back(std::move(pjrt_buf));
    TT_RETURN_IF_ERROR(ref.device_buffer_list()->SetAsMaterialized(
        std::move(bufs), /*device_shapes=*/nullptr));
    return MakeTensor(std::move(ref), /*device_idx=*/0);
  };

  const std::vector<float> kInputVals = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x_build,
                          make_unset_layout_2x3(kInputVals, std::nullopt));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x_patch,
                          make_unset_layout_2x3(kInputVals, std::nullopt));
  TT_ASSERT_OK_AND_ASSIGN(
      at::Tensor x_restore,
      make_unset_layout_2x3({3.0f, 3.0f, 3.0f, 3.0f, 3.0f, 3.0f},
                            std::nullopt));
  TT_ASSERT_OK_AND_ASSIGN(
      at::Tensor x_col,
      make_unset_layout_2x3(kInputVals, std::array<int64_t, 2>{0, 1}));

  {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef col_ref, GetBuffer(x_col));
    EXPECT_EQ(col_ref.shape().layout(), std::nullopt);
    EXPECT_EQ(col_ref.known_device_shape(), nullptr);
    TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer* const col_pjrt,
                            col_ref.AwaitBuffer());
    EXPECT_THAT(col_pjrt->on_device_shape().layout().minor_to_major(),
                ElementsAre(0, 1));
  }

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  // Build-time mismatch: `Shape::layout()` is unset on both `x_build`'s
  // placeholder and `x_col`, so `ReadStorageInput()` accepts it and execution
  // graph building surfaces `ValidateArgumentLayouts()` in
  // `AddSingleStageToGraphLocked`.
  TpuGraphImpl build_graph;
  build_graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor build_out,
                          CaptureDoubleOp(x_build, OpSplitMode::kNone));
  (void)build_out;
  build_graph.capture_end();
  {
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef col_ref, GetBuffer(x_col));
    ASSERT_THAT(AssignBufferToAtTensor(std::move(col_ref), x_build), IsOk());
  }
  EXPECT_THAT([&] { build_graph.replay(); },
              ThrowsMessage<c10::Error>(
                  HasSubstr("expected argument 0 to have on-device layout")));
  EXPECT_FALSE(build_graph.HasBuiltExecutionGraphForTesting());

  // Patch-time mismatch: replay 1 builds with row-major `x_patch`, replay 2
  // swaps `x_patch` to `x_col` (`Shape::layout()` still unset) so
  // `ValidateSingleStageLayoutForReplayLocked()` surfaces the mismatch, and
  // replay 3 succeeds after restoring `x_restore`.
  TpuGraphImpl patch_graph;
  patch_graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor patch_out,
                          CaptureDoubleOp(x_patch, OpSplitMode::kNone));
  patch_graph.capture_end();

  patch_graph.replay();
  EXPECT_TRUE(patch_graph.HasBuiltExecutionGraphForTesting());
  const xla::PjRtBuffer* pjrt_out1 = nullptr;
  {
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef out1_ref, GetBuffer(patch_out));
    TT_ASSERT_OK_AND_ASSIGN(pjrt_out1, out1_ref.AwaitBuffer());
  }
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1, ReadFloatTensor(patch_out));
  EXPECT_THAT(vals1, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f));

  {
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef col_ref, GetBuffer(x_col));
    ASSERT_THAT(AssignBufferToAtTensor(std::move(col_ref), x_patch), IsOk());
  }
  EXPECT_THAT([&] { patch_graph.replay(); },
              ThrowsMessage<c10::Error>(
                  HasSubstr("expected argument 0 to have on-device layout")));
  EXPECT_TRUE(patch_graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals_after_err,
                          ReadFloatTensor(patch_out));
  EXPECT_THAT(vals_after_err,
              ElementsAre(2.0f, 4.0f, 6.0f, 8.0f, 10.0f, 12.0f));

  {
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef restore_ref, GetBuffer(x_restore));
    ASSERT_THAT(AssignBufferToAtTensor(std::move(restore_ref), x_patch),
                IsOk());
  }
  patch_graph.replay();
  EXPECT_TRUE(patch_graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef out3_ref, GetBuffer(patch_out));
  EXPECT_THAT(out3_ref.AwaitBuffer(), IsOkAndHolds(pjrt_out1));
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals3, ReadFloatTensor(patch_out));
  EXPECT_THAT(vals3, ElementsAre(6.0f, 6.0f, 6.0f, 6.0f, 6.0f, 6.0f));
}

TEST_F(TpuGraphTest,
       LaunchBlockingCommitSurfacesErrorOnceWithoutLeavingStreamError) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));

  const c10::StreamId stream_id = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, stream_id);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out,
                          CaptureDoubleOp(x, OpSplitMode::kNone));
  graph.capture_end();

  graph.replay();
  ASSERT_TRUE(graph.HasBuiltExecutionGraphForTesting());
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> initial_vals,
                          ReadFloatTensor(out));
  EXPECT_THAT(initial_vals, ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));

  const EagerMode prev_mode = GetEagerMode();
  const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

  // In blocking mode, awaiting directly surfaces the failure without leaving
  // the failed future queued on `stream_id` for a subsequent `Synchronize()`.
  SetEagerMode(EagerMode::kDeferNeverAndLaunchBlocking);
  const xla::Future<void> blocking_failure(TT_ERROR(error::kAborted)
                                           << "injected blocking failure");
  EXPECT_THAT(
      graph.CommitExecutionGraphOutputsForTesting(stream_id, blocking_failure),
      StatusIs(error::kAborted,
               AllOf(HasSubstr("failed to execute execution graph"),
                     HasSubstr("injected blocking failure"))));
  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot after_blocking_sync,
      MaterializeStream(/*device_index=*/0, stream_id,
                        MaterializationReason::kExplicitSync));
  EXPECT_THAT(after_blocking_sync.Synchronize(), IsOk());

  // In non-blocking mode, the failure is deferred onto `stream_id` and
  // surfaced once on the next `Synchronize()`.
  SetEagerMode(EagerMode::kDeferNever);
  const xla::Future<void> async_failure(TT_ERROR(error::kAborted)
                                        << "injected async failure");
  EXPECT_THAT(
      graph.CommitExecutionGraphOutputsForTesting(stream_id, async_failure),
      IsOk());
  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot first_async_sync,
      MaterializeStream(/*device_index=*/0, stream_id,
                        MaterializationReason::kExplicitSync));
  EXPECT_THAT(first_async_sync.Synchronize(),
              StatusIs(error::kAborted,
                       AllOf(HasSubstr("failed to execute execution graph"),
                             HasSubstr("injected async failure"))));
  TT_ASSERT_OK_AND_ASSIGN(
      EventSnapshot second_async_sync,
      MaterializeStream(/*device_index=*/0, stream_id,
                        MaterializationReason::kExplicitSync));
  EXPECT_THAT(second_async_sync.Synchronize(), IsOk());
}

#else  // !TT_TORCH_VERSION_GE(2, 12)

TEST(TpuGraphTest, RequiresTorch212OrNewer) {
  RegisterTpuGraphImpl();
  GTEST_SKIP() << "TpuGraphImpl requires PyTorch 2.12 or later.";
}

#endif  // TT_TORCH_VERSION_GE(2, 12)

}  // namespace
}  // namespace torch_tpu
