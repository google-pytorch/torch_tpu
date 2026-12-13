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
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "absl/synchronization/barrier.h"
#include "absl/types/span.h"
#include "csrc/common/macro_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#if TT_TORCH_VERSION_GE(2, 12)
#include "ATen/core/GraphImplInterface.h"
#endif
#include "ATen/core/TensorBody.h"
#include "ATen/ops/zeros.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/DispatchKey.h"
#include "c10/core/DispatchKeySet.h"
#include "c10/core/Event.h"
#include "c10/core/ScalarType.h"
#include "c10/core/ScalarTypeToTypeMeta.h"
#include "c10/core/Storage.h"
#include "c10/core/StorageImpl.h"
#include "c10/core/Stream.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "c10/core/impl/VirtualGuardImpl.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/compilation_spec.h"
#include "csrc/common/compile_options_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/unbounded_dynamic_kernel_registry.h"
#include "csrc/common/utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_assignment.h"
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
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_executable.h"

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

at::Tensor CreatePinnedHostFloatTensor(absl::Span<const float> values) {
  const size_t nbytes = values.size() * sizeof(float);
  c10::DataPtr ptr = GetTpuPinnedAllocator()->allocate(nbytes);
  std::memcpy(ptr.get(), values.data(), nbytes);
  c10::Storage storage(c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), nbytes, std::move(ptr),
      /*allocator=*/nullptr, /*resizable=*/false));
  at::Tensor tensor(c10::make_intrusive<c10::TensorImpl>(
      std::move(storage), c10::DispatchKeySet(c10::DispatchKey::CPU),
      c10::scalarTypeToTypeMeta(at::kFloat)));
  tensor.unsafeGetTensorImpl()->set_sizes_contiguous(
      {static_cast<int64_t>(values.size())});
  return tensor;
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
    OpParamCacheKeys param_keys = OpParamCacheKeys::Empty(),
    OpName op_name = OpName::kAdd, DeviceAssignment device_assignment = {}) {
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
                          .op_name = op_name,
                          .op_builder = std::move(op_builder),
                          .op_param_cache_keys = std::move(param_keys),
                          .inputs = {std::move(in_buf)},
                          .output_shapes = {std::move(out_shape)},
                          .split_mode = split_mode,
                          .device_assignment = std::move(device_assignment),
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
  EXPECT_THAT(out1, testing::ElementsAre(8.0f, 16.0f, 24.0f, 32.0f));

  ASSERT_EQ(AssignFloatTensor(x, {2.0f, -1.0f, 0.5f, 4.0f}), absl::OkStatus());
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out2, ReadFloatTensor(stage2));
  EXPECT_THAT(out2, testing::ElementsAre(16.0f, -8.0f, 4.0f, 32.0f));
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
  const at::Tensor base_state = gen->DeviceStateTensor();
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef base_ref_before,
                          PeekBaseBuffer(base_state));
  EXPECT_FALSE(base_ref_before.is_deferred());
  ASSERT_EQ(
      gen->AdvanceDeviceStateTensor(/*num_elements=*/128, /*bit_width=*/32),
      absl::OkStatus());
  ASSERT_EQ(
      gen->AdvanceDeviceStateTensor(/*num_elements=*/128, /*bit_width=*/32),
      absl::OkStatus());

  // Destroying the stale pre-ClearAllStreams graph while `fresh_graph` is
  // actively capturing must not clear `fresh_graph`'s accumulated RNG steps.
  stale_graph.reset();

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef base_ref_after,
                          PeekBaseBuffer(base_state));
  EXPECT_NE(base_ref_after, base_ref_before);
  EXPECT_FALSE(base_ref_after.is_deferred());
  EXPECT_THAT(base_ref_after.AwaitBuffer().status(),
              absl_testing::StatusIs(error::kFailedPrecondition));

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef shifted_after_stale_cleanup,
                          PeekBaseBuffer(gen->DeviceStateTensor()));
  EXPECT_NE(shifted_after_stale_cleanup, base_ref_after);
  EXPECT_TRUE(shifted_after_stale_cleanup.is_deferred());
  ASSERT_NE(shifted_after_stale_cleanup.deferred_op().get(), nullptr);
  EXPECT_EQ(shifted_after_stale_cleanup.deferred_op()->split_mode(),
            OpSplitMode::kNone);
  EXPECT_TRUE(
      shifted_after_stale_cleanup.deferred_op()->op_param_cache_keys().empty());
  ASSERT_THAT(shifted_after_stale_cleanup.deferred_op()->inputs(),
              testing::SizeIs(2));
  EXPECT_EQ(shifted_after_stale_cleanup.deferred_op()->inputs()[0],
            base_ref_after);
  EXPECT_FALSE(
      shifted_after_stale_cleanup.deferred_op()->inputs()[1].is_deferred());

  fresh_graph.capture_end();
  EXPECT_EQ(gen->get_offset(), 0u);

  fresh_graph.replay();
  // 256 32-bit elements = 8192 bits = 64 Philox steps (distinct from
  // stale_graph's 128 * 32 / 128 = 32 steps).
  EXPECT_EQ(gen->get_offset(), 64u);
}

TEST_F(TpuGraphTest,
       CrossDeviceDeviceStateTensorDuringCaptureFailsWithoutRecording) {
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

  auto expect_cross_device_state_fails = [gen] {
    const DeviceIndex prev_device = ExchangeCurrentDeviceIndex(1);
    const absl::Cleanup restore_device = [prev_device] {
      ExchangeCurrentDeviceIndex(prev_device);
    };
    try {
      [[maybe_unused]] const at::Tensor unused = gen->DeviceStateTensor();
      FAIL() << "Expected DeviceStateTensor() to fail on non-capturing device";
    } catch (const TtError& e) {
      EXPECT_THAT(e.status(),
                  absl_testing::StatusIs(error::kFailedPrecondition,
                                         testing::HasSubstr("device 1")));
    }
  };

  {
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    ASSERT_EQ(
        gen->AdvanceDeviceStateTensor(/*num_elements=*/128, /*bit_width=*/32),
        absl::OkStatus());
    expect_cross_device_state_fails();
    // Drain directly before aborting at scope exit to verify the failed call
    // queued no captured device work; a fresh capture below then exercises
    // normal `capture_end()` + `replay()`.
    const std::vector<StreamWork> drained =
        DrainCapturedDeviceWork(/*device_index=*/0);
    ASSERT_EQ(drained.size(), 1u);
    EXPECT_EQ(drained[0].stream_id, capture_stream);
    EXPECT_THAT(drained[0].work_items, testing::IsEmpty());
  }
  EXPECT_EQ(gen->get_offset(), 0u);

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  ASSERT_EQ(
      gen->AdvanceDeviceStateTensor(/*num_elements=*/128, /*bit_width=*/32),
      absl::OkStatus());
  expect_cross_device_state_fails();
  graph.capture_end();
  graph.replay();
  EXPECT_EQ(gen->get_offset(), 32u);
}

TEST_F(TpuGraphTest, CapturedRngStepShiftsShareCompilationAcrossSplitSegments) {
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

  auto capture_split_shifts = [&](const int64_t elements_per_step) {
    TpuGraphImpl graph;
    std::vector<at::Tensor> retained_outputs;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    ASSERT_EQ(gen->AdvanceDeviceStateTensor(elements_per_step,
                                            /*bit_width=*/32),
              absl::OkStatus());
    TT_ASSERT_OK_AND_ASSIGN(
        at::Tensor shifted_1,
        CaptureDoubleOp(gen->DeviceStateTensor(), OpSplitMode::kSplitBoth));
    retained_outputs.push_back(std::move(shifted_1));
    ASSERT_EQ(gen->AdvanceDeviceStateTensor(elements_per_step,
                                            /*bit_width=*/32),
              absl::OkStatus());
    TT_ASSERT_OK_AND_ASSIGN(
        at::Tensor shifted_2,
        CaptureDoubleOp(gen->DeviceStateTensor(), OpSplitMode::kSplitBoth));
    retained_outputs.push_back(std::move(shifted_2));
    ASSERT_EQ(gen->AdvanceDeviceStateTensor(elements_per_step,
                                            /*bit_width=*/32),
              absl::OkStatus());
    graph.capture_end();
    graph.replay();
  };

  // Warm up fused and standalone `kRngStateUpdate` executables across split
  // capture segments (`128` 32-bit elements => 32 Philox steps per op).
  capture_split_shifts(/*elements_per_step=*/128);
  const int64_t compilations_after_warmup =
      CompilationCache::GetInstance().GetCacheStats().num_compilations;

  // Unseen cumulative offsets (`256` 32-bit elements/step => cumulative offsets
  // 64, 128, and 192) must reuse the cached runtime-delta executables without
  // recompiling.
  capture_split_shifts(/*elements_per_step=*/256);
  EXPECT_EQ(CompilationCache::GetInstance().GetCacheStats().num_compilations,
            compilations_after_warmup);
  EXPECT_EQ(gen->get_offset(), 288u);
}

TEST_F(TpuGraphTest,
       AdvanceDeviceStateTensorValidatesOverflowBeforeInstallingPlaceholder) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Generator gen_holder,
                          MakeDeviceGenerator(/*idx=*/0));
  auto* gen = gen_holder.get<EagerModeDeviceGeneratorImpl>();
  ASSERT_NE(gen, nullptr);
  const at::Tensor base_state = gen->DeviceStateTensor();
  ASSERT_TRUE(base_state.defined());

  EXPECT_THAT(gen->AdvanceDeviceStateTensor(std::numeric_limits<int64_t>::max(),
                                            /*bit_width=*/64),
              testing::Not(absl_testing::IsOk()));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TpuGraphImpl graph;
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref_before,
                          PeekBaseBuffer(base_state));
  EXPECT_THAT(gen->AdvanceDeviceStateTensor(std::numeric_limits<int64_t>::max(),
                                            /*bit_width=*/64),
              testing::Not(absl_testing::IsOk()));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef ref_after,
                          PeekBaseBuffer(base_state));
  EXPECT_EQ(ref_after, ref_before);

  ASSERT_EQ(gen->AdvanceDeviceStateTensor(/*num_elements=*/0, /*bit_width=*/32),
            absl::OkStatus());
  graph.capture_end();
  graph.replay();
  EXPECT_EQ(gen->get_offset(), 0u);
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
  EXPECT_THAT(vals, testing::ElementsAre(7.0f, 9.0f));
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
  EXPECT_THAT(out1, testing::ElementsAre(10.0f, 20.0f, 30.0f, 40.0f));

  ASSERT_EQ(AssignFloatTensor(x, {2.0f, -1.0f, 0.5f, 4.0f}), absl::OkStatus());
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> out2, ReadFloatTensor(*out));
  EXPECT_THAT(out2, testing::ElementsAre(20.0f, -10.0f, 5.0f, 40.0f));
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
  EXPECT_THAT(vals, testing::ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));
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
  EXPECT_THAT(vals, testing::ElementsAre(12.0f, 18.0f, 24.0f, 30.0f));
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
  EXPECT_THAT(initial_vals, testing::ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));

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
  EXPECT_THAT(unchanged_vals, testing::ElementsAre(2.0f, 4.0f, 6.0f, 8.0f));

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
  EXPECT_THAT(updated_vals, testing::ElementsAre(10.0f, 12.0f, 14.0f, 16.0f));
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

absl::StatusOr<SharedLoadedExecutableWithMetadata> CompileDoubleExecutable() {
  TT_ASSIGN_OR_RETURN(
      const DeviceBufferRef placeholder_in,
      DeviceBufferList::CreatePlaceholder({2}, mlir::ElementType::F32));
  auto probe_builder = [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    return DynamicMlirOpResults{mlir::stablehlo::Add(inputs[0], inputs[0])};
  };
  TT_ASSIGN_OR_RETURN(
      const std::vector<DeviceBufferRef> probe_refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd, std::move(probe_builder), {placeholder_in},
          OpParamCacheKeys::Empty(), {Shape({2}, mlir::ElementType::F32)}));
  TT_ASSIGN_OR_RETURN(const std::unique_ptr<Traversal> probe_tr,
                      Traversal::Create({probe_refs[0]}));
  TT_ASSIGN_OR_RETURN(
      CompiledKernel kernel,
      probe_tr->Compile(GetCompilationSpec(CompilationMode::kFastCompile),
                        UnboundedKernelPolicy::kDisallow));
  return kernel.fixed_shape_kernel.get();
}

TEST_F(TpuGraphTest,
       DebugDumpIncludesLiveHostCopyBetweenStagesAndOmitsDeadHostCopy) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x, CreateFloatTensor({1.0f, 2.0f}));
  at::Tensor live_host = CreatePinnedHostFloatTensor({1.0f, 1.0f});
  const at::Tensor dead_host =
      at::zeros({2}, at::TensorOptions().dtype(at::kFloat));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata executable,
                          CompileDoubleExecutable());

  TpuGraphImpl graph;
  graph.enable_debug_mode();
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef x_buf, GetBaseBuffer(x));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> stage0_outs,
      EnqueueExecutable(std::move(executable), {std::move(x_buf)},
                        "stage0_precompiled"));
  ASSERT_EQ(stage0_outs.size(), 1);
  const at::Tensor stage0_out =
      MakeTensor(std::move(stage0_outs[0]), /*device_idx=*/0);
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef live_host_ref,
      CreateCapturedHostInput(live_host, /*device_index=*/0));
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef dead_host_ref,
      CreateCapturedHostInput(dead_host, /*device_index=*/0));
  (void)dead_host_ref;
  const at::Tensor live_host_tensor =
      MakeTensor(std::move(live_host_ref), /*device_idx=*/0);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor stage1_out,
                          CaptureAddOp(stage0_out, live_host_tensor));
  graph.capture_end();

  const std::string dump_path =
      absl::StrCat(testing::TempDir(), "/host_copy_timeline_dump.mlir");
  graph.debug_dump(dump_path);
  const std::string dump_text = ReadFileContents(dump_path);

  const size_t stage0_pos = dump_text.find("// Stage 0 of 2\n");
  const size_t host_copy_pos = dump_text.find("// Host copy: input ");
  const size_t stage1_pos = dump_text.find("\n// -----\n// Stage 1 of 2\n");
  ASSERT_NE(stage0_pos, std::string::npos) << dump_text;
  ASSERT_NE(host_copy_pos, std::string::npos) << dump_text;
  ASSERT_NE(stage1_pos, std::string::npos) << dump_text;
  EXPECT_LT(stage0_pos, host_copy_pos);
  EXPECT_LT(host_copy_pos, stage1_pos);
  EXPECT_EQ(dump_text.find("// Host copy: input ", host_copy_pos + 1),
            std::string::npos)
      << dump_text;

  // Replaying also proves dead unpinned `dead_host` was omitted from `inputs_`.
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1,
                          ReadFloatTensor(stage1_out));
  EXPECT_THAT(vals1, testing::ElementsAre(3.0f, 5.0f));

  ASSERT_EQ(AssignFloatTensor(x, {3.0f, 4.0f}), absl::OkStatus());
  live_host.fill_(10.0f);
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2,
                          ReadFloatTensor(stage1_out));
  EXPECT_THAT(vals2, testing::ElementsAre(16.0f, 18.0f));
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
                  "cannot fork graph capture onto a stream on device 1 when "
                  "capture began on device 0")));
  EXPECT_THAT(
      [&] { graph.capture_end(); },
      testing::ThrowsMessage<c10::Error>(testing::HasSubstr(
          "graph capture failed because of an earlier error during "
          "capture: cannot fork graph capture onto a stream on device 1 "
          "when capture began on device 0")));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, capture_stream));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/1, stream1.id()));
  graph.reset();
}

TEST_F(TpuGraphTest, ForkedStreamResetStopsCaptureAndClearsEnrollment) {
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
  c10::Event fork_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  fork_event.record(capture_stream);
  guard.block(fork_event.eventId(), fork_stream);
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, capture_stream_id));
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, fork_stream_id));

  graph.reset();
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, capture_stream_id));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, fork_stream_id));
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
  // `capture_begin()` (which synchronizes pre-existing work). Even after
  // `future` becomes ready, `external_snapshot` and its `CrossStreamWait`
  // remain queued on `fork_stream` until `FlushStreamBeforeGraphCapture()`
  // drains it; removing `FlushStreamBeforeGraphCapture()` would leave that
  // non-captured wait inside the captured stream and fail at `capture_end()`.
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
  promise.Set(absl::OkStatus());
  ASSERT_FALSE(external_snapshot.OkCallback().IsReady());

  auto pre_capture_flushed_before_enroll =
      std::make_shared<std::atomic<bool>>(false);
  external_snapshot.OkCallback().OnReady([fork_stream_id,
                                          pre_capture_flushed_before_enroll](
                                             const absl::Status& status) {
    EXPECT_TRUE(status.ok()) << status;
    EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, fork_stream_id));
    pre_capture_flushed_before_enroll->store(true, std::memory_order_release);
  });

  c10::Event fork_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  fork_event.record(capture_stream);
  guard.block(fork_event.eventId(), fork_stream);
  EXPECT_TRUE(
      pre_capture_flushed_before_enroll->load(std::memory_order_acquire));
  EXPECT_TRUE(IsStreamCapturing(/*device_index=*/0, fork_stream_id));

  c10::Event join_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  join_event.record(fork_stream);
  guard.block(join_event.eventId(), capture_stream);
  graph.capture_end();
}

TEST_F(TpuGraphTest, FlushFailureDuringForkEnrollmentInvalidatesCapture) {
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

  auto [promise, future] = xla::MakePromise<void>();
  const absl::Status failure = TT_ERROR(error::kInternal)
                               << "pre-capture stream failure";
  promise.Set(failure);
  internal::MarkStreamActive(/*device_index=*/0, fork_stream_id,
                             std::move(future));

  c10::Event fork_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  fork_event.record(capture_stream);
  EXPECT_THAT([&] { guard.block(fork_event.eventId(), fork_stream); },
              testing::ThrowsMessage<c10::Error>(
                  testing::HasSubstr("pre-capture stream failure")));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, fork_stream_id));
  EXPECT_THAT(
      [&] { graph.capture_end(); },
      testing::ThrowsMessage<c10::Error>(testing::HasSubstr(
          "graph capture failed because of an earlier error during capture: "
          "pre-capture stream failure")));
  graph.reset();
}

TEST_F(TpuGraphTest, WaitOnCapturedEventDuringFxTraceDoesNotEnrollStream) {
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
  c10::Event fork_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  fork_event.record(capture_stream);

  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalCompileFxGraph);
  {
    const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };
    guard.block(fork_event.eventId(), fork_stream);
  }
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, fork_stream_id));

  graph.capture_end();
}

TEST_F(TpuGraphTest, UnsynchronizedPinnedHostCopyCrossStreamReadFails) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  at::Tensor pinned_host = CreatePinnedHostFloatTensor({3.0f, 3.0f});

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

  c10::Event fork_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  fork_event.record(capture_stream);
  guard.block(fork_event.eventId(), fork_stream);

  std::optional<at::Tensor> fork_host;
  {
    ExchangeCurrentStreamId(/*device_index=*/0, fork_stream_id);
    const absl::Cleanup restore_capture_stream = [capture_stream_id] {
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    };
    TT_ASSERT_OK_AND_ASSIGN(
        DeviceBufferRef fork_host_ref,
        CreateCapturedHostInput(pinned_host, /*device_index=*/0));
    fork_host.emplace(MakeTensor(std::move(fork_host_ref), /*device_idx=*/0));
  }

  // Reading the `HostCopyCaptureSegment` placeholder on `capture_stream`
  // before synchronizing with `fork_stream` must fail cross-stream validation
  // even when `fork_stream` later joins back before `capture_end()`.
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor bad_read, CaptureDoubleOp(*fork_host));
  (void)bad_read;
  fork_host.reset();

  c10::Event join_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  join_event.record(fork_stream);
  guard.block(join_event.eventId(), capture_stream);

  EXPECT_THAT(
      [&] { graph.capture_end(); },
      testing::ThrowsMessage<c10::Error>(testing::AllOf(
          testing::HasSubstr("cross-stream tensor or generator state "
                             "dependency during graph capture"),
          testing::HasSubstr(absl::StrCat("stream ", fork_stream_id)),
          testing::HasSubstr(absl::StrCat("stream ", capture_stream_id)))));
  graph.reset();
}

TEST_F(TpuGraphTest, TransitiveDiamondMultiStreamForkJoinCaptureAndReplay) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x, CreateFloatTensor({1.0f, 2.0f}));

  const c10::StreamId capture_stream_id = NextStreamId(/*device_index=*/0);
  const c10::StreamId fork1_stream_id = NextStreamId(/*device_index=*/0);
  const c10::StreamId fork2_stream_id = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  const c10::Device device(c10::DeviceType::PrivateUse1, /*index=*/0);
  const c10::Stream capture_stream(c10::Stream::UNSAFE, device,
                                   capture_stream_id);
  const c10::Stream fork1_stream(c10::Stream::UNSAFE, device, fork1_stream_id);
  const c10::Stream fork2_stream(c10::Stream::UNSAFE, device, fork2_stream_id);
  const c10::impl::VirtualGuardImpl guard(c10::DeviceType::PrivateUse1);

  TpuGraphImpl graph(at::GraphImplArgs{.keep_graph = true});
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);

  TT_ASSERT_OK_AND_ASSIGN(at::Tensor base, CaptureDoubleOp(x));
  c10::Event fork_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  fork_event.record(capture_stream);
  guard.block(fork_event.eventId(), fork1_stream);
  guard.block(fork_event.eventId(), fork2_stream);

  std::optional<at::Tensor> left;
  c10::Event fork1_done(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  {
    ExchangeCurrentStreamId(/*device_index=*/0, fork1_stream_id);
    const absl::Cleanup restore_capture_stream = [capture_stream_id] {
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    };
    TT_ASSERT_OK_AND_ASSIGN(left, CaptureDoubleOp(base));
    fork1_done.record(fork1_stream);
  }

  std::optional<at::Tensor> merged;
  c10::Event fork2_done(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  {
    ExchangeCurrentStreamId(/*device_index=*/0, fork2_stream_id);
    const absl::Cleanup restore_capture_stream = [capture_stream_id] {
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    };
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor right, CaptureDoubleOp(base));
    guard.block(fork1_done.eventId(), fork2_stream);
    TT_ASSERT_OK_AND_ASSIGN(merged, CaptureAddOp(*left, right));
    left.reset();
    fork2_done.record(fork2_stream);
  }

  // Join `fork1_stream` transitively via `fork2_stream` back to
  // `capture_stream`.
  guard.block(fork2_done.eventId(), capture_stream);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureAddOp(base, *merged));
  merged.reset();
  graph.capture_end();

  const std::string dump_path =
      absl::StrCat(testing::TempDir(), "/diamond_multi_stream_dump.mlir");
  graph.debug_dump(dump_path);
  const std::string mlir = ReadFileContents(dump_path);
  EXPECT_THAT(mlir, testing::StartsWith("// Stage 0 of 5\n"));
  EXPECT_THAT(mlir, testing::HasSubstr("\n// -----\n// Stage 4 of 5\n"));
  EXPECT_THAT(mlir, testing::Not(testing::HasSubstr("Stage 5 of")));

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1, ReadFloatTensor(out));
  EXPECT_THAT(vals1, testing::ElementsAre(10.0f, 20.0f));

  ASSERT_EQ(AssignFloatTensor(x, {3.0f, -1.0f}), absl::OkStatus());
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(out));
  EXPECT_THAT(vals2, testing::ElementsAre(30.0f, -10.0f));
}

TEST_F(TpuGraphTest, MultiStreamForkJoinCaptureAndReplay) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x, CreateFloatTensor({1.0f, 2.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor dead_in, CreateFloatTensor({9.0f, 9.0f}));
  at::Tensor host_bias = CreatePinnedHostFloatTensor({3.0f, 3.0f});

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

  TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata executable,
                          CompileDoubleExecutable());

  TpuGraphImpl graph(at::GraphImplArgs{.keep_graph = true});
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);

  TT_ASSERT_OK_AND_ASSIGN(at::Tensor pre, CaptureDoubleOp(x));
  c10::Event fork_event(c10::DeviceType::PrivateUse1,
                        c10::EventFlag::BACKEND_DEFAULT);
  fork_event.record(capture_stream);
  guard.block(fork_event.eventId(), fork_stream);

  std::optional<at::Tensor> fork_sum;
  std::optional<at::Tensor> fork_host;
  {
    ExchangeCurrentStreamId(/*device_index=*/0, fork_stream_id);
    const absl::Cleanup restore_capture_stream = [capture_stream_id] {
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    };
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor dead_fork, CaptureDoubleOp(dead_in));
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef pre_buf, GetBaseBuffer(pre));
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> fork_outs,
        EnqueueExecutable(std::move(executable), {std::move(pre_buf)},
                          "fork_precompiled"));
    ASSERT_EQ(fork_outs.size(), 1);
    (void)dead_fork;
    const at::Tensor fork_mid =
        MakeTensor(std::move(fork_outs[0]), /*device_idx=*/0);
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef fork_host_ref,
                            CreateCapturedHostInput(host_bias,
                                                    /*device_index=*/0));
    fork_host.emplace(MakeTensor(std::move(fork_host_ref), /*device_idx=*/0));
    TT_ASSERT_OK_AND_ASSIGN(fork_sum, CaptureAddOp(fork_mid, *fork_host));

    c10::Event join_event(c10::DeviceType::PrivateUse1,
                          c10::EventFlag::BACKEND_DEFAULT);
    join_event.record(fork_stream);
    guard.block(join_event.eventId(), capture_stream);
  }

  // Also read `fork_host` on `capture_stream` after `join_event` to exercise
  // synchronized cross-stream `HostCopyCaptureSegment` gating.
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureAddOp(*fork_sum, *fork_host));
  fork_sum.reset();
  fork_host.reset();
  graph.capture_end();
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, capture_stream_id));
  EXPECT_FALSE(IsStreamCapturing(/*device_index=*/0, fork_stream_id));

  const std::string dump_path =
      absl::StrCat(testing::TempDir(), "/multi_stream_fork_join_dump.mlir");
  graph.debug_dump(dump_path);
  const std::string mlir = ReadFileContents(dump_path);
  const size_t stage0_pos = mlir.find("// Stage 0 of 4\n");
  const size_t stage1_pos =
      mlir.find("\n// -----\n// Stage 1 of 4\n// Precompiled executable:");
  const size_t host_copy_pos = mlir.find("// Host copy: input ");
  const size_t stage2_pos = mlir.find("\n// -----\n// Stage 2 of 4\n");
  const size_t stage3_pos = mlir.find("\n// -----\n// Stage 3 of 4\n");
  ASSERT_NE(stage0_pos, std::string::npos) << mlir;
  ASSERT_NE(stage1_pos, std::string::npos) << mlir;
  ASSERT_NE(host_copy_pos, std::string::npos) << mlir;
  ASSERT_NE(stage2_pos, std::string::npos) << mlir;
  ASSERT_NE(stage3_pos, std::string::npos) << mlir;
  EXPECT_LT(stage0_pos, stage1_pos);
  EXPECT_LT(stage1_pos, host_copy_pos);
  EXPECT_LT(host_copy_pos, stage2_pos);
  EXPECT_LT(stage2_pos, stage3_pos);
  EXPECT_THAT(mlir, testing::Not(testing::HasSubstr("Stage 4 of")));

  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1, ReadFloatTensor(out));
  EXPECT_THAT(vals1, testing::ElementsAre(10.0f, 14.0f));

  ASSERT_EQ(AssignFloatTensor(x, {3.0f, 4.0f}), absl::OkStatus());
  host_bias.fill_(5.0f);
  graph.replay();
  TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(out));
  EXPECT_THAT(vals2, testing::ElementsAre(22.0f, 26.0f));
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

    EXPECT_THAT(
        [&] { graph.capture_end(); },
        testing::ThrowsMessage<c10::Error>(testing::AllOf(
            testing::HasSubstr(
                "cross-stream tensor or generator state dependency during "
                "graph capture"),
            testing::HasSubstr(absl::StrCat("stream ", capture_stream_id)),
            testing::HasSubstr(absl::StrCat("stream ", fork_stream_id)))));
    graph.reset();
  }

  // Synchronizing the forked stream after the first write allows capture, and
  // replay reflects the forked stream's later overwrite rather than the
  // capture stream's earlier write.
  {
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor second_src,
                            CreateFloatTensor({3.0f, 4.0f}));
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef second_buf,
                            GetBaseBuffer(second_src));
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    ASSERT_EQ(AssignBufferToAtTensor(shared_buf, dst), absl::OkStatus());
    fork_event.record(capture_stream);
    guard.block(fork_event.eventId(), fork_stream);

    ExchangeCurrentStreamId(/*device_index=*/0, fork_stream_id);
    ASSERT_EQ(AssignBufferToAtTensor(second_buf, dst), absl::OkStatus());
    join_event.record(fork_stream);
    ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    guard.block(join_event.eventId(), capture_stream);

    graph.capture_end();
    graph.replay();
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(dst));
    EXPECT_THAT(vals, testing::ElementsAre(3.0f, 4.0f));
  }
}

TEST_F(TpuGraphTest,
       ZeroElementDataPtrReplacementEnforcesCrossStreamAndJoinOrdering) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor src, CreateFloatTensor({1.0f, 2.0f}));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef replacement_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef zero_buf,
      CreateEmptyDeviceBufferRef({0}, mlir::ElementType::F32));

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

  // Truncating to a zero-element owning DataPtr on `fork_stream` followed by
  // regrowing on `capture_stream` without syncing must fail cross-stream
  // validation.
  {
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor created, CaptureDoubleOp(src));
    fork_event.record(capture_stream);
    guard.block(fork_event.eventId(), fork_stream);

    ExchangeCurrentStreamId(/*device_index=*/0, fork_stream_id);
    ASSERT_EQ(
        ReplaceStorageDataPtr(created.storage(), MakeDataPtr(zero_buf, 0)),
        absl::OkStatus());

    ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    ASSERT_EQ(ReplaceStorageDataPtr(created.storage(),
                                    MakeDataPtr(replacement_buf, 0)),
              absl::OkStatus());
    join_event.record(fork_stream);
    guard.block(join_event.eventId(), capture_stream);

    EXPECT_THAT(
        [&] { graph.capture_end(); },
        testing::ThrowsMessage<c10::Error>(testing::AllOf(
            testing::HasSubstr(
                "cross-stream tensor or generator state dependency during "
                "graph capture"),
            testing::HasSubstr(absl::StrCat("stream ", fork_stream_id)),
            testing::HasSubstr(absl::StrCat("stream ", capture_stream_id)))));
    graph.reset();
  }

  // Joining the forked stream before regrowing the zero-element-truncated
  // storage on `capture_stream` succeeds capture and downstream replay.
  {
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor regrow_src,
                            CreateFloatTensor({5.0f, 6.0f}));
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef regrow_buf,
                            GetBaseBuffer(regrow_src));
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor created, CaptureDoubleOp(src));
    fork_event.record(capture_stream);
    guard.block(fork_event.eventId(), fork_stream);

    ExchangeCurrentStreamId(/*device_index=*/0, fork_stream_id);
    ASSERT_EQ(
        ReplaceStorageDataPtr(created.storage(), MakeDataPtr(zero_buf, 0)),
        absl::OkStatus());
    join_event.record(fork_stream);
    ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    guard.block(join_event.eventId(), capture_stream);

    ASSERT_EQ(
        ReplaceStorageDataPtr(created.storage(), MakeDataPtr(regrow_buf, 0)),
        absl::OkStatus());
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureDoubleOp(created));

    graph.capture_end();
    graph.replay();
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(out));
    EXPECT_THAT(vals, testing::ElementsAre(10.0f, 12.0f));
  }
}

TEST_F(TpuGraphTest, StorageWriteAndReadMarkersPreserveSingleStreamXlaFusion) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor x, CreateFloatTensor({1.0f, 2.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor copy_dst, CreateFloatTensor({0.0f, 0.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor copy_src, CreateFloatTensor({3.0f, 4.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor regrow_src,
                          CreateFloatTensor({5.0f, 6.0f}));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef zero_buf,
      CreateEmptyDeviceBufferRef({0}, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef copy_buf,
                          GetBaseBuffer(copy_src));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef regrow_buf,
                          GetBaseBuffer(regrow_src));

  const auto count_substr = [](std::string_view haystack,
                               std::string_view needle) {
    size_t count = 0;
    size_t pos = 0;
    while ((pos = haystack.find(needle, pos)) != std::string_view::npos) {
      ++count;
      pos += needle.size();
    }
    return count;
  };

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

  // Intervening `StorageWriteMarker` items (pre-existing overwrite and created
  // storage truncate/regrow) do not split surrounding deferred ops.
  {
    TpuGraphImpl graph(at::GraphImplArgs{.keep_graph = true});
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor stage_a, CaptureDoubleOp(x));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor resized, CaptureDoubleOp(x));
    ASSERT_EQ(AssignBufferToAtTensor(copy_buf, copy_dst), absl::OkStatus());
    ASSERT_EQ(
        ReplaceStorageDataPtr(resized.storage(), MakeDataPtr(zero_buf, 0)),
        absl::OkStatus());
    ASSERT_EQ(
        ReplaceStorageDataPtr(resized.storage(), MakeDataPtr(regrow_buf, 0)),
        absl::OkStatus());
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor sum, CaptureAddOp(stage_a, copy_dst));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureAddOp(sum, resized));
    graph.capture_end();

    const std::string dump_path =
        absl::StrCat(testing::TempDir(), "/storage_write_marker_fusion.mlir");
    graph.debug_dump(dump_path);
    const std::string mlir = ReadFileContents(dump_path);
    EXPECT_THAT(mlir, testing::StartsWith("module @"));
    EXPECT_EQ(count_substr(mlir, "stablehlo.add"), 3);
    EXPECT_THAT(mlir, testing::Not(testing::HasSubstr("// -----")));

    graph.replay();
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals1, ReadFloatTensor(out));
    EXPECT_THAT(vals1, testing::ElementsAre(10.0f, 14.0f));

    ASSERT_EQ(AssignFloatTensor(x, {2.0f, 3.0f}), absl::OkStatus());
    graph.replay();
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals2, ReadFloatTensor(out));
    EXPECT_THAT(vals2, testing::ElementsAre(12.0f, 16.0f));
  }

  // Emitting a `StorageReadMarker` between deferred ops after a synchronized
  // cross-stream storage write keeps those deferred ops fused into one stage.
  {
    ASSERT_EQ(AssignFloatTensor(x, {1.0f, 2.0f}), absl::OkStatus());
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor shared, CreateFloatTensor({0.0f, 0.0f}));
    c10::Event fork_event(c10::DeviceType::PrivateUse1,
                          c10::EventFlag::BACKEND_DEFAULT);
    c10::Event join_event(c10::DeviceType::PrivateUse1,
                          c10::EventFlag::BACKEND_DEFAULT);

    TpuGraphImpl graph(at::GraphImplArgs{.keep_graph = true});
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    fork_event.record(capture_stream);
    guard.block(fork_event.eventId(), fork_stream);

    ExchangeCurrentStreamId(/*device_index=*/0, fork_stream_id);
    ASSERT_EQ(AssignBufferToAtTensor(copy_buf, shared), absl::OkStatus());
    join_event.record(fork_stream);
    ExchangeCurrentStreamId(/*device_index=*/0, capture_stream_id);
    guard.block(join_event.eventId(), capture_stream);

    TT_ASSERT_OK_AND_ASSIGN(at::Tensor op1, CaptureDoubleOp(x));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor out, CaptureAddOp(op1, shared));
    graph.capture_end();

    const std::string dump_path =
        absl::StrCat(testing::TempDir(), "/storage_read_marker_fusion.mlir");
    graph.debug_dump(dump_path);
    const std::string mlir = ReadFileContents(dump_path);
    EXPECT_THAT(mlir, testing::StartsWith("module @"));
    EXPECT_EQ(count_substr(mlir, "stablehlo.add"), 2);
    EXPECT_THAT(mlir, testing::Not(testing::HasSubstr("// -----")));

    graph.replay();
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(out));
    EXPECT_THAT(vals, testing::ElementsAre(5.0f, 8.0f));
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

  TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata executable,
                          CompileDoubleExecutable());

  TpuGraphImpl graph(at::GraphImplArgs{.keep_graph = true});
  graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
  std::optional<at::Tensor> stage1_out_tensor;
  {
    // Flush Segment 0 while dead ops and unreferenced constant/empty tensors
    // are still live so `CollectDeferredOpsForGraphBreakLocked` retains them
    // across the graph break, exercising cross-segment backward pruning and
    // skipping empty Segment 0 before the PrecompiledCaptureSegment.
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor dead1,
                            CaptureDoubleOp(dead_in, OpSplitMode::kSplitAfter));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor dead2,
                            CaptureDoubleOp(dead1, OpSplitMode::kSplitAfter));
    const std::vector<float> dead_const_vals = {7.0f, 7.0f};
    const auto* raw_const =
        reinterpret_cast<const char*>(dead_const_vals.data());
    std::vector<char> dead_const_bytes(
        raw_const, raw_const + dead_const_vals.size() * sizeof(float));
    TT_ASSERT_OK_AND_ASSIGN(
        DeviceBufferRef dead_const_ref,
        CreateConstantDeviceBufferRef(std::move(dead_const_bytes), {2},
                                      mlir::ElementType::F32));
    const at::Tensor dead_const =
        MakeTensor(std::move(dead_const_ref), /*device_idx=*/0);
    TT_ASSERT_OK_AND_ASSIGN(
        at::Tensor dead_const_op,
        CaptureDoubleOp(dead_const, OpSplitMode::kSplitAfter));
    TT_ASSERT_OK_AND_ASSIGN(
        DeviceBufferRef dead_empty_ref,
        CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::F32));
    const at::Tensor dead_empty =
        MakeTensor(std::move(dead_empty_ref), /*device_idx=*/0);
    TT_ASSERT_OK_AND_ASSIGN(
        at::Tensor dead_empty_op,
        CaptureDoubleOp(dead_empty, OpSplitMode::kSplitAfter));

    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef live_in_buf,
                            GetBaseBuffer(live_in));
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> stage0_outs,
        EnqueueExecutable(executable, {std::move(live_in_buf)},
                          "stage0_precompiled"));
    ASSERT_EQ(stage0_outs.size(), 1);
    const at::Tensor stage0_out =
        MakeTensor(std::move(stage0_outs[0]), /*device_idx=*/0);

    // Consume `dead1` in Segment 2 and flush Segment 2 via another
    // precompiled call while `dead_cross_cons` is live so cross-segment
    // backward pruning is required to drop `dead1` in Segment 0.
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor dead_cross_cons,
                            CaptureDoubleOp(dead1, OpSplitMode::kSplitAfter));
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef stage0_out_buf,
                            GetBaseBuffer(stage0_out));
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> stage1_outs,
        EnqueueExecutable(std::move(executable), {std::move(stage0_out_buf)},
                          "stage1_precompiled"));
    ASSERT_EQ(stage1_outs.size(), 1);
    stage1_out_tensor = MakeTensor(std::move(stage1_outs[0]), /*device_idx=*/0);
    (void)dead2;
    (void)dead_const_op;
    (void)dead_empty_op;
    (void)dead_cross_cons;
  }
  {
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor side_dep,
                            CaptureDoubleOp(side_in, OpSplitMode::kSplitAfter));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor side_eff,
                            CaptureDoubleOp(side_dep, OpSplitMode::kSplitAfter,
                                            OpParamCacheKeys::Empty(),
                                            OpName::kDistributedAllReduce));
    (void)side_eff;
  }
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor live_out,
                          CaptureDoubleOp(*stage1_out_tensor));
  stage1_out_tensor.reset();
  graph.capture_end();

  const std::string dump_path =
      absl::StrCat(testing::TempDir(), "/pruned_dead_ops_graph_dump.mlir");
  graph.debug_dump(dump_path);
  const std::string mlir = ReadFileContents(dump_path);
  EXPECT_THAT(
      mlir, testing::StartsWith("// Stage 0 of 5\n// Precompiled executable:"));
  EXPECT_THAT(mlir,
              testing::HasSubstr(
                  "\n// -----\n// Stage 1 of 5\n// Precompiled executable:"));
  EXPECT_THAT(mlir, testing::HasSubstr("\n// -----\n// Stage 2 of 5\n"));
  EXPECT_THAT(mlir, testing::HasSubstr("\n// -----\n// Stage 3 of 5\n"));
  EXPECT_THAT(mlir, testing::HasSubstr("\n// -----\n// Stage 4 of 5\n"));
  EXPECT_THAT(mlir, testing::Not(testing::HasSubstr("Stage 5 of")));
  EXPECT_THAT(mlir, testing::Not(testing::HasSubstr("2x3xf32")));
  EXPECT_THAT(mlir, testing::Not(testing::HasSubstr("7.0")));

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
  EXPECT_THAT(vals, testing::ElementsAre(8.0f, 16.0f));

  // `side_in` stayed live via the retained side-effecting chain.
  ASSERT_EQ(AssignBufferToAtTensor(pinned_buf, side_in), absl::OkStatus());
  EXPECT_THAT(
      [&] { graph.replay(); },
      testing::ThrowsMessage<std::exception>(testing::HasSubstr(
          "input tensor's host-pinning placement changed after capture")));
}

TEST_F(TpuGraphTest,
       SideEffectingCollectivesAndMultiDeviceOpsRetainedWhenOutputUnused) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor ragged_in,
                          CreateFloatTensor({1.0f, 2.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor pallas_in,
                          CreateFloatTensor({3.0f, 4.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor local_da_in,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f}));
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor global_da_in,
                          CreateFloatTensor({1.0f, 2.0f, 3.0f, 4.0f, 5.0f}));

  const c10::StreamId capture_stream = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream =
      ExchangeCurrentStreamId(/*device_index=*/0, capture_stream);
  const absl::Cleanup restore_stream = [prev_stream] {
    ExchangeCurrentStreamId(/*device_index=*/0, prev_stream);
  };

  TT_ASSERT_OK_AND_ASSIGN(SharedLoadedExecutableWithMetadata executable,
                          CompileDoubleExecutable());
  TT_ASSERT_OK_AND_ASSIGN(at::Tensor live_in, CreateFloatTensor({5.0f, 6.0f}));

  // Case 1: Unreferenced `kRaggedAllToAll` and a Pallas custom kernel with a
  // fixed device assignment dropped before a graph break stay alive across
  // both `events_queue` and `PropagateEagerSegmentLiveness`, keeping their
  // inputs live.
  {
    TpuGraphImpl graph;
    graph.capture_begin(/*pool=*/{0, 0}, at::GraphCaptureMode::Default);
    {
      TT_ASSERT_OK_AND_ASSIGN(
          at::Tensor ragged_unused,
          CaptureDoubleOp(ragged_in, OpSplitMode::kSplitAfter,
                          OpParamCacheKeys::Empty(), OpName::kRaggedAllToAll));
      TT_ASSERT_OK_AND_ASSIGN(
          at::Tensor pallas_unused,
          CaptureDoubleOp(pallas_in, OpSplitMode::kSplitAfter,
                          OpParamCacheKeys::Empty(), OpName::kCustomKernel,
                          DeviceAssignment(/*local=*/{}, /*global=*/{},
                                           /*contains_pallas_kernel=*/true)));
      (void)ragged_unused;
      (void)pallas_unused;
    }
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef live_in_buf,
                            GetBaseBuffer(live_in));
    TT_ASSERT_OK_AND_ASSIGN(
        std::vector<DeviceBufferRef> outs,
        EnqueueExecutable(executable, {std::move(live_in_buf)},
                          "precompiled_after_side_effects"));
    ASSERT_EQ(outs.size(), 1);
    const at::Tensor live_out =
        MakeTensor(std::move(outs[0]), /*device_idx=*/0);
    graph.capture_end();

    graph.replay();
    TT_ASSERT_OK_AND_ASSIGN(std::vector<float> vals, ReadFloatTensor(live_out));
    EXPECT_THAT(vals, testing::ElementsAre(10.0f, 12.0f));

    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef orig_ragged_buf,
                            GetBaseBuffer(ragged_in));
    TT_ASSERT_OK_AND_ASSIGN(at::Tensor replacement,
                            CreateFloatTensor({7.0f, 8.0f}));
    TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef pinned_buf,
                            GetBaseBuffer(replacement));
    pinned_buf.set_is_pinned_host();
    ASSERT_EQ(AssignBufferToAtTensor(pinned_buf, ragged_in), absl::OkStatus());
    EXPECT_THAT(
        [&] { graph.replay(); },
        testing::ThrowsMessage<std::exception>(testing::HasSubstr(
            "input tensor's host-pinning placement changed after capture")));

    // Restore `ragged_in` and confirm positive replay before pinning
    // `pallas_in`, so the `pallas_in` check cannot pass on `ragged_in`'s error.
    ASSERT_EQ(AssignBufferToAtTensor(orig_ragged_buf, ragged_in),
              absl::OkStatus());
    graph.replay();

    ASSERT_EQ(AssignBufferToAtTensor(pinned_buf, pallas_in), absl::OkStatus());
    EXPECT_THAT(
        [&] { graph.replay(); },
        testing::ThrowsMessage<std::exception>(testing::HasSubstr(
            "input tensor's host-pinning placement changed after capture")));
  }

  // Case 2: Unreferenced multi-device ops (`local.size() > 1` or
  // `global.size() > 1`) are retained across graph breaks and backward liveness
  // pruning, while pure single-device dead ops are still pruned.
  TpuGraphImpl multi_device_graph;
  multi_device_graph.enable_debug_mode();
  multi_device_graph.capture_begin(/*pool=*/{0, 0},
                                   at::GraphCaptureMode::Default);
  {
    TT_ASSERT_OK_AND_ASSIGN(
        DeviceBufferRef dead_empty_ref,
        CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::F32));
    const at::Tensor dead_empty =
        MakeTensor(std::move(dead_empty_ref), /*device_idx=*/0);
    TT_ASSERT_OK_AND_ASSIGN(
        at::Tensor dead_op,
        CaptureDoubleOp(dead_empty, OpSplitMode::kSplitAfter));
    TT_ASSERT_OK_AND_ASSIGN(
        at::Tensor local_da_unused,
        CaptureDoubleOp(local_da_in, OpSplitMode::kSplitAfter,
                        OpParamCacheKeys::Empty(), OpName::kCustomKernel,
                        DeviceAssignment(/*local=*/{0, 1})));
    TT_ASSERT_OK_AND_ASSIGN(
        at::Tensor global_da_unused,
        CaptureDoubleOp(global_da_in, OpSplitMode::kSplitAfter,
                        OpParamCacheKeys::Empty(),
                        OpName::kTorchTpuInternalWhileLoop,
                        DeviceAssignment(/*local=*/{0}, /*global=*/{0, 1})));
    (void)dead_op;
    (void)local_da_unused;
    (void)global_da_unused;
  }
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef live_in_buf, GetBaseBuffer(live_in));
  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> outs,
      EnqueueExecutable(std::move(executable), {std::move(live_in_buf)},
                        "precompiled_end"));
  ASSERT_EQ(outs.size(), 1);
  const at::Tensor live_out = MakeTensor(std::move(outs[0]), /*device_idx=*/0);
  (void)live_out;
  multi_device_graph.capture_end();

  const std::string dump_path =
      absl::StrCat(testing::TempDir(), "/multi_device_side_effect_dump.mlir");
  multi_device_graph.debug_dump(dump_path);
  const std::string mlir = ReadFileContents(dump_path);
  EXPECT_THAT(mlir, testing::HasSubstr("4xf32"));
  EXPECT_THAT(mlir, testing::HasSubstr("5xf32"));
  EXPECT_THAT(mlir, testing::Not(testing::HasSubstr("2x3xf32")));
}

#else  // !TT_TORCH_VERSION_GE(2, 12)

TEST(TpuGraphTest, RequiresTorch212OrNewer) {
  RegisterTpuGraphImpl();
  GTEST_SKIP() << "TpuGraphImpl requires PyTorch 2.12 or later.";
}

#endif  // TT_TORCH_VERSION_GE(2, 12)

}  // namespace
}  // namespace torch_tpu
