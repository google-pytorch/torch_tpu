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
#include <optional>
#include <sstream>
#include <string>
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
#include "c10/core/Event.h"
#include "c10/core/Storage.h"
#include "c10/core/Stream.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "c10/core/impl/VirtualGuardImpl.h"
#include "c10/util/Exception.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation_cache.h"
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

#else  // !TT_TORCH_VERSION_GE(2, 12)

TEST(TpuGraphTest, RequiresTorch212OrNewer) {
  RegisterTpuGraphImpl();
  GTEST_SKIP() << "TpuGraphImpl requires PyTorch 2.12 or later.";
}

#endif  // TT_TORCH_VERSION_GE(2, 12)

}  // namespace
}  // namespace torch_tpu
