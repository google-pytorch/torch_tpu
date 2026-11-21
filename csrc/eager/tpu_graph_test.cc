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

#include <atomic>
#include <cstdint>
#include <exception>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/barrier.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "csrc/common/macro_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#if TT_TORCH_VERSION_GE(2, 12)
#include "ATen/core/GraphImplInterface.h"
#endif
#include "ATen/core/TensorBody.h"
#include "c10/core/AutogradState.h"
#include "c10/core/Device.h"
#include "c10/core/Event.h"
#include "c10/core/Stream.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "c10/core/impl/VirtualGuardImpl.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"

namespace torch_tpu {
namespace {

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
    const at::Tensor& input, OpSplitMode split_mode = OpSplitMode::kNone) {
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
                          .op_param_cache_keys = OpParamCacheKeys::Empty(),
                          .inputs = {std::move(in_buf)},
                          .output_shapes = {std::move(out_shape)},
                          .split_mode = split_mode,
                      }));
  return MakeTensor(std::move(results[0]), /*device_idx=*/0);
}

std::string ReadFileContents(const std::string& path) {
  std::ifstream file(path);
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
      testing::TempDir() + "/multi_stage_graph_dump.mlir";
  graph.debug_dump(dump_path);
  const std::string mlir = ReadFileContents(dump_path);
  EXPECT_THAT(mlir, testing::HasSubstr("// ----- Stage 1 -----"));
  EXPECT_THAT(mlir, testing::HasSubstr("// ----- Stage 2 -----"));

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out1, ReadFloatTensor(stage2));
  EXPECT_THAT(out1, testing::ElementsAre(8.0f, 16.0f, 24.0f, 32.0f));

  ASSERT_TRUE(AssignFloatTensor(x, {2.0f, -1.0f, 0.5f, 4.0f}).ok());
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out2, ReadFloatTensor(stage2));
  EXPECT_THAT(out2, testing::ElementsAre(16.0f, -8.0f, 4.0f, 32.0f));
}

TEST_F(TpuGraphTest,
       ConcurrentWaitersSerializeOnOrphanAbortAndRestoreStorages) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_x, GetBaseBuffer(x));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  absl::Notification captured;
  absl::Notification graph_destroyed;
  std::unique_ptr<TpuGraphImpl> graph;
  absl::StatusOr<at::Tensor> created_out = TT_ERROR(error::kInternal)
                                           << "capture did not run";

  std::thread owner([&] {
    ScopedPythonContextCapturer thread_capturer(OpName::kAdd);
    const StreamId prev =
        ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
    const absl::Cleanup restore = [prev] {
      ExchangeCurrentStreamId(/*device_index=*/0, prev);
    };
    const absl::Cleanup notify_captured = [&] {
      if (!captured.HasBeenNotified()) {
        captured.Notify();
      }
    };
    graph = std::make_unique<TpuGraphImpl>();
    graph->capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    created_out = CaptureDoubleOp(x);
    captured.Notify();
    graph_destroyed.WaitForNotification();
  });

  captured.WaitForNotification();
  // Destroying the graph on a non-owner thread leaves capture active/orphaned
  // while the owner thread is still alive.
  graph.reset();
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, capture_stream));
  MaybeEndOrphanedGraphCaptures();
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, capture_stream));

  graph_destroyed.Notify();
  owner.join();
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor created_tensor, std::move(created_out));

  constexpr int kNumWaiters = 4;
  absl::Barrier ready_barrier(kNumWaiters);
  std::atomic<int> failures{0};
  std::vector<std::thread> waiters;
  waiters.reserve(kNumWaiters);
  for (int i = 0; i < kNumWaiters; ++i) {
    waiters.emplace_back([&] {
      ready_barrier.Block();
      const absl::StatusOr<DeviceBufferRef> buf = GetBaseBuffer(x);
      if (!buf.ok() || *buf != init_x) {
        failures.fetch_add(1, std::memory_order_relaxed);
      }
    });
  }
  for (std::thread& t : waiters) {
    t.join();
  }

  EXPECT_EQ(failures.load(std::memory_order_relaxed), 0);
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, capture_stream));
  const absl::StatusOr<std::vector<float>> read_created =
      ReadFloatTensor(created_tensor);
  ASSERT_FALSE(read_created.ok());
  EXPECT_THAT(
      read_created.status().message(),
      testing::HasSubstr(
          "cannot use a tensor created during an aborted graph capture"));
}

TEST_F(TpuGraphTest, OrphanedCaptureEndsWhenOwnerBeginsNextCapture) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  absl::Notification first_captured;
  absl::Notification first_destroyed;
  std::unique_ptr<TpuGraphImpl> first_graph;
  absl::StatusOr<at::Tensor> first_out = TT_ERROR(error::kInternal)
                                         << "first capture did not run";
  absl::StatusOr<at::Tensor> out = TT_ERROR(error::kInternal)
                                   << "second capture did not run";

  std::thread owner([&] {
    ScopedPythonContextCapturer thread_capturer(OpName::kAdd);
    const StreamId prev =
        ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
    const absl::Cleanup restore = [prev] {
      ExchangeCurrentStreamId(/*device_index=*/0, prev);
    };
    const absl::Cleanup notify_first = [&] {
      if (!first_captured.HasBeenNotified()) {
        first_captured.Notify();
      }
    };
    first_graph = std::make_unique<TpuGraphImpl>();
    first_graph->capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    first_out = CaptureDoubleOp(x);
    first_captured.Notify();
    first_destroyed.WaitForNotification();
    if (!first_out.ok()) {
      return;
    }

    // Starting a new capture on the owner thread aborts the orphaned capture.
    TpuGraphImpl second_graph;
    second_graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    out = CaptureDoubleOp(x);
    if (!out.ok()) {
      second_graph.reset();
      return;
    }
    second_graph.capture_end();
    second_graph.replay();
  });

  first_captured.WaitForNotification();
  first_graph.reset();
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, capture_stream));
  first_destroyed.Notify();
  owner.join();

  ASSERT_TRUE(first_out.ok()) << first_out.status();
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor result, std::move(out));
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(result));
  EXPECT_THAT(vals, testing::ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
}

TEST_F(TpuGraphTest, KeepGraphConcurrentReplaysSerializeInstantiation) {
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
  EXPECT_NE(graph.pool().first, 0);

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
  EXPECT_THAT(vals, testing::ElementsAre(4.0f, 8.0f, 12.0f, 16.0f));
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
  (void)y;
  EXPECT_FALSE(
      c10::AutogradState::get_tls_state().get_multithreading_enabled());

  ClearAllStreams();
  // After ClearAllStreams() resets stream capture state, reading `other` no
  // longer installs a capture placeholder.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef peeked_other,
                          GetBaseBuffer(other));
  EXPECT_EQ(peeked_other, init_other);

  std::string err;
  try {
    graph.capture_end();
    FAIL() << "Expected capture_end() to fail after ClearAllStreams()";
  } catch (const std::exception& e) {
    err = e.what();
  }
  EXPECT_THAT(err, testing::HasSubstr("capture stream state was cleared"));
  EXPECT_TRUE(c10::AutogradState::get_tls_state().get_multithreading_enabled());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_x, GetBaseBuffer(x));
  EXPECT_EQ(restored_x, init_x);
}

TEST_F(TpuGraphTest, PreCaptureFlushFailureReleasesStreamReservation) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x, CreateFloatTensor({1.0f, 2.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  // Enqueue a deferred op whose MLIR builder fails during pre-capture flush,
  // and keep a live DataPtr alias so pre-capture materialization executes it.
  {
    auto failing_builder =
        [](mlir::MlirBuilder&,
           absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
      return TT_ERROR(error::kInternal) << "injected pre-capture flush failure";
    };
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> bad_refs,
        internal::CreateDeferredDeviceBufferList({
            .op_name = OpName::kAdd,
            .op_builder = std::move(failing_builder),
            .op_param_cache_keys = OpParamCacheKeys::Empty(),
            .inputs = {},
            .output_shapes = {Shape(Dimensions{2}, mlir::ElementType::F32)},
        }));
    at::Tensor bad_tensor =
        MakeTensor(std::move(bad_refs[0]), /*device_idx=*/0);
    TpuGraphImpl failed_graph;
    EXPECT_THROW(failed_graph.capture_begin(/*pool=*/{0, 0},
                                            at::GraphCaptureMode::Default),
                 TtError);
    (void)bad_tensor;
  }

  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, capture_stream));
  EXPECT_FALSE(
      IsStreamCapturedByCurrentThread(/*device_index=*/0, capture_stream));
  bool captured_by_other = true;
  std::thread([&] {
    captured_by_other =
        IsStreamCapturedByAnotherThread(/*device_index=*/0, capture_stream);
  }).join();
  EXPECT_FALSE(captured_by_other);

  // Verify the stream reservation was released and future captures succeed.
  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureDoubleOp(x));
  graph.capture_end();
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(out));
  EXPECT_THAT(vals, testing::ElementsAre(2.0f, 4.0f));
}

TEST_F(TpuGraphTest,
       ExitedOwnerOrphanDestroyDeferredDuringOtherCaptureEndsAfterCapture) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x1, CreateFloatTensor({1.0f, 2.0f}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_x1, GetBaseBuffer(x1));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x2, CreateFloatTensor({3.0f, 4.0f}));

  const c10::StreamId stream1 = NextStreamId(/*device_index=*/0);
  const c10::StreamId stream2 = NextStreamId(/*device_index=*/0);
  std::unique_ptr<TpuGraphImpl> graph1;
  absl::StatusOr<at::Tensor> created1 = TT_ERROR(error::kInternal)
                                        << "capture did not run";

  std::thread owner1([&] {
    ScopedPythonContextCapturer thread_capturer(OpName::kAdd);
    const StreamId prev = ExchangeCurrentStreamId(/*device_index=*/0, stream1);
    const absl::Cleanup restore = [prev] {
      ExchangeCurrentStreamId(/*device_index=*/0, prev);
    };
    graph1 = std::make_unique<TpuGraphImpl>();
    graph1->capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    created1 = CaptureDoubleOp(x1);
  });
  owner1.join();
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor created_tensor1,
                          std::move(created1));
  ASSERT_TRUE(IsStreamCapturing(/*device_index=*/0, stream1));

  // Destroy the exited thread's graph while capturing another graph on
  // `stream2`: orphan cleanup must defer until `graph2.capture_end()` finishes.
  const StreamId prev = ExchangeCurrentStreamId(/*device_index=*/0, stream2);
  const absl::Cleanup restore = [prev] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev);
  };
  TpuGraphImpl graph2;
  graph2.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out2, CaptureDoubleOp(x2));

  graph1.reset();
  EXPECT_TRUE(HasOrphanedGraphCaptures());
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, stream1));

  graph2.capture_end();
  EXPECT_FALSE(HasOrphanedGraphCaptures());
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, stream1));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_x1, GetBaseBuffer(x1));
  EXPECT_EQ(restored_x1, init_x1);

  const absl::StatusOr<std::vector<float>> read_created1 =
      ReadFloatTensor(created_tensor1);
  ASSERT_FALSE(read_created1.ok());
  EXPECT_THAT(
      read_created1.status().message(),
      testing::HasSubstr(
          "cannot use a tensor created during an aborted graph capture"));

  graph2.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(out2));
  EXPECT_THAT(vals2, testing::ElementsAre(6.0f, 8.0f));
}

TEST_F(TpuGraphTest,
       StaleOrphanedSessionAfterClearAllStreamsDoesNotAbortNewCapture) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x1, CreateFloatTensor({1.0f, 2.0f}));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_x1, GetBaseBuffer(x1));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x2, CreateFloatTensor({5.0f, 6.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor unrelated,
                          CreateFloatTensor({7.0f, 8.0f}));

  const c10::StreamId shared_stream = NextStreamId(/*device_index=*/0);
  absl::Notification captured1;
  absl::Notification release_owner1;
  std::unique_ptr<TpuGraphImpl> graph1;
  absl::StatusOr<at::Tensor> created1 = TT_ERROR(error::kInternal)
                                        << "capture did not run";

  std::thread owner1([&] {
    ScopedPythonContextCapturer thread_capturer(OpName::kAdd);
    const StreamId prev =
        ExchangeCurrentStreamId(/*device_index=*/0, shared_stream);
    const absl::Cleanup restore = [prev] {
      ExchangeCurrentStreamId(/*device_index=*/0, prev);
    };
    const absl::Cleanup notify = [&] {
      if (!captured1.HasBeenNotified()) {
        captured1.Notify();
      }
    };
    graph1 = std::make_unique<TpuGraphImpl>();
    graph1->capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    created1 = CaptureDoubleOp(x1);
    captured1.Notify();
    release_owner1.WaitForNotification();
  });

  captured1.WaitForNotification();
  graph1.reset();
  ClearAllStreams();
  ASSERT_FALSE(IsStreamCapturing(/*device_index=*/0, shared_stream));

  // Reuse `shared_stream` for a new capture `graph2` while `owner1` is still
  // alive with an orphaned session on the same stream ID.
  const StreamId prev =
      ExchangeCurrentStreamId(/*device_index=*/0, shared_stream);
  const absl::Cleanup restore = [prev] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev);
  };
  TpuGraphImpl graph2;
  graph2.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out2, CaptureDoubleOp(x2));

  // Let `owner1` exit, then trigger orphan cleanup on another non-capturing
  // thread while `graph2` is still actively capturing `shared_stream`.
  release_owner1.Notify();
  owner1.join();
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor created_tensor1,
                          std::move(created1));
  EXPECT_TRUE(HasOrphanedGraphCaptures());

  absl::StatusOr<std::vector<float>> unrelated_vals;
  std::thread([&] { unrelated_vals = ReadFloatTensor(unrelated); }).join();
  ASSERT_TRUE(unrelated_vals.ok()) << unrelated_vals.status();
  EXPECT_FALSE(HasOrphanedGraphCaptures());
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, shared_stream));

  graph2.capture_end();
  graph2.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(out2));
  EXPECT_THAT(vals2, testing::ElementsAre(10.0f, 12.0f));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_x1, GetBaseBuffer(x1));
  EXPECT_EQ(restored_x1, init_x1);
  EXPECT_FALSE(ReadFloatTensor(created_tensor1).ok());
}

TEST_F(TpuGraphTest, DebugDumpFailsOnDevFullWriteError) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x, CreateFloatTensor({1.0f, 2.0f}));
  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph(at::GraphImplArgs{.keep_graph = true});
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor y, CaptureDoubleOp(x));
  (void)y;
  graph.capture_end();

  std::string err;
  try {
    graph.debug_dump("/dev/full");
    FAIL() << "Expected debug_dump(\"/dev/full\") to fail";
  } catch (const std::exception& e) {
    err = e.what();
  }
  EXPECT_THAT(err,
              testing::HasSubstr("failed to write debug_dump path: /dev/full"));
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
  const DeviceBufferList* replay1_list = nullptr;
  xla::PjRtBuffer* replay1_pjrt = nullptr;
  {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf_after_replay1,
                            PeekBaseBuffer(out));
    EXPECT_TRUE(buf_after_replay1.Synchronize().ok());
    replay1_list = buf_after_replay1.device_buffer_list().get();
    TT_ASSERT_OK_AND_ASSIGN(replay1_pjrt, buf_after_replay1.AwaitBuffer());
  }
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1, ReadFloatTensor(out));
  EXPECT_THAT(vals1, testing::ElementsAre(4.0f, 8.0f, 12.0f, 16.0f));

  // Without external DataPtr or DeviceBufferRef aliases, steady-state replay
  // reuses the persistent output buffer in place with zero allocations.
  ASSERT_TRUE(AssignFloatTensor(x, {3.0f, -2.0f, 0.5f, 5.0f}).ok());
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf_after_replay2,
                          PeekBaseBuffer(out));
  EXPECT_EQ(buf_after_replay2.device_buffer_list().get(), replay1_list);
  EXPECT_TRUE(buf_after_replay2.GetReadyFuture().Await().ok());
  TT_ASSERT_OK_AND_ASSIGN(xla::PjRtBuffer * replay2_pjrt,
                          buf_after_replay2.AwaitBuffer());
  EXPECT_EQ(replay2_pjrt, replay1_pjrt);
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(out));
  EXPECT_THAT(vals2, testing::ElementsAre(12.0f, -8.0f, 2.0f, 20.0f));

  // Creating an external tensor sharing `buf_after_replay2` triggers CoW buffer
  // replacement on the next replay so `snapshot` retains replay 2's values.
  at::Tensor snapshot = MakeTensor(buf_after_replay2, /*device_idx=*/0);
  ASSERT_TRUE(AssignFloatTensor(x, {10.0f, 20.0f, 30.0f, 40.0f}).ok());
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf_after_replay3,
                          PeekBaseBuffer(out));
  EXPECT_NE(buf_after_replay3, buf_after_replay2);
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals3, ReadFloatTensor(out));
  EXPECT_THAT(vals3, testing::ElementsAre(40.0f, 80.0f, 120.0f, 160.0f));
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> snap_vals,
                          ReadFloatTensor(snapshot));
  EXPECT_THAT(snap_vals, testing::ElementsAre(12.0f, -8.0f, 2.0f, 20.0f));
}

TEST_F(TpuGraphTest, CrossDeviceCapturedEventWaitInvalidatesCapture) {
  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(
      const CapturedGraphEvent event,
      RecordCapturedGraphEvent(/*device_index=*/0, capture_stream));
  const absl::Status wait_status = WaitOnCapturedGraphEvent(
      event, /*device_index=*/1, NextStreamId(/*device_index=*/1));
  EXPECT_EQ(wait_status.code(), error::kFailedPrecondition);
  EXPECT_THAT(std::string(wait_status.message()),
              testing::HasSubstr(
                  "cannot fork graph capture onto a stream on device 1"));
  EXPECT_THROW(graph.capture_end(), TtError);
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
    std::string err;
    try {
      (void)guard.elapsedTime(first, second, /*device_index=*/0);
      FAIL() << "Expected elapsedTime on captured event to fail";
    } catch (const std::exception& e) {
      err = e.what();
    }
    EXPECT_THAT(err, testing::HasSubstr("cannot compute elapsed time for an "
                                        "event recorded during graph capture"));
  };
  expect_elapsed_time_fails(captured_event.eventId(), eager_event.eventId());
  expect_elapsed_time_fails(eager_event.eventId(), captured_event.eventId());
}

#else  // !TT_TORCH_VERSION_GE(2, 12)

TEST(TpuGraphTest, RequiresTorch212OrNewer) {
  RegisterTpuGraphImpl();
  GTEST_SKIP() << "TpuGraphImpl requires PyTorch 2.12 or later.";
}

#endif  // TT_TORCH_VERSION_GE(2, 12)

}  // namespace
}  // namespace torch_tpu
