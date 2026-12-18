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

#include "csrc/ops/copy_from/cpu_to_tpu.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <optional>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "ATen/ops/arange.h"
#include "ATen/ops/equal.h"
#include "ATen/ops/zeros.h"
#include "ATen/ops/zeros_like.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/inlined_vector.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/time/clock.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "c10/core/ScalarType.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/compilation_cache.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/context_states.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/dtype.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/ops/copy_from/copy_common.h"
#include "csrc/ops/copy_from/tpu_to_cpu.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_state.h"
#include "csrc/pjrt/pjrt_transfer.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "stablehlo/integrations/cpp/builder/StablehloBuilder.h"
#include "xla/future.h"
#include "xla/layout.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::AllOf;
using ::testing::ElementsAre;
using ::testing::Field;
using ::testing::HasSubstr;
using ::testing::Matcher;
using ::testing::Optional;

// The tests copy 128x128 float32 tensors, whose default layout is row-major,
// {1,0:T(8,128)}.
constexpr int64_t kTensorSize = 128;

// Column-major, which takes as many bytes as the default layout.
xla::Layout ColumnMajorLayout() {
  return xla::Layout({0, 1}, {xla::Tile({8, 128})},
                     /*element_size_in_bits=*/0);
}

// Row-major with 8-element tiles, like SparseCore embedding tables.
xla::Layout SparseCoreLayout() {
  return xla::Layout({1, 0}, {xla::Tile({8})}, /*element_size_in_bits=*/0);
}

// Matches a buffer's layout by its dimension order and tiles. Unlike
// LayoutContext layouts, buffer layouts also record the dtype's width as their
// element size.
Matcher<const std::optional<CustomLayout>&> HasLayout(
    Matcher<const Indices&> minor_to_major,
    Matcher<const absl::InlinedVector<Indices, 1>&> tiles) {
  return Optional(
      AllOf(Field("minor_to_major", &CustomLayout::minor_to_major,
                  std::move(minor_to_major)),
            Field("tiles", &CustomLayout::tiles, std::move(tiles))));
}

// Gives new TPU buffers `layout` while in scope, like LayoutContext in Python.
class ScopedLayoutContext {
 public:
  explicit ScopedLayoutContext(xla::Layout layout) {
    PushContextState<LayoutContextState>(
        std::make_shared<const xla::Layout>(std::move(layout)));
  }
  ScopedLayoutContext(const ScopedLayoutContext&) = delete;
  ScopedLayoutContext& operator=(const ScopedLayoutContext&) = delete;
  ~ScopedLayoutContext() { PopContextState<LayoutContextState>(); }
};

// Returns a TPU tensor with a copy of `cpu`, in `layout` if given.
absl::StatusOr<at::Tensor> ToTpu(
    const at::Tensor& cpu, std::optional<xla::Layout> layout = std::nullopt) {
  std::optional<ScopedLayoutContext> layout_context;
  if (layout.has_value()) layout_context.emplace(*std::move(layout));
  TT_ASSIGN_OR_RETURN(const mlir::ElementType element_type,
                      ConvertTo<mlir::ElementType>(cpu.scalar_type()));
  TT_ASSIGN_OR_RETURN(
      DeviceBufferRef buffer,
      HostToDeviceTransfer::FromTensor(
          cpu.data_ptr(), cpu.storage().data_ptr().get(), element_type,
          absl::MakeConstSpan(cpu.sizes().data(), cpu.sizes().size()))
          .Run());
  TT_RETURN_IF_ERROR(buffer.Synchronize());
  return MakeTensor(std::move(buffer));
}

// Returns the values of the TPU tensor `tpu` on the CPU.
absl::StatusOr<at::Tensor> ToCpu(const at::Tensor& tpu) {
  TT_ASSIGN_OR_RETURN(const DeviceBufferRef buffer, GetBuffer(tpu));
  return CopyDeviceBufferRefToCpuTensor(buffer, TransferSyncMode::kIsolated);
}

class CopyCpuToTpuTest : public testing::Test {
 protected:
  static void SetUpTestSuite() {
    PjrtBackend::GetInstance().SetPjRtInitializationOptions(
        {.device_type = "tpu"});
    ASSERT_EQ(AddTpuHooks(), absl::OkStatus());
    RegisterTpuAllocator();
    CompilationCache::GetInstance().SetOptions({});
  }

  static void TearDownTestSuite() {
    ShutDownMaterializationState();
    CompilationCache::ShutDown();
    PjrtBackend::GetInstance().Shutdown();
  }

  const at::Tensor src_ = at::arange(kTensorSize * kTensorSize, at::kFloat)
                              .reshape({kTensorSize, kTensorSize});
};

TEST_F(CopyCpuToTpuTest, KeepsNonDefaultLayoutOfDestination) {
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor dest,
                          ToTpu(at::zeros_like(src_), ColumnMajorLayout()));

  ASSERT_THAT(CopyCpuToTpu(src_, dest, TransferSyncMode::kIsolated), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buffer, GetBuffer(dest));
  EXPECT_THAT(buffer.shape().layout(),
              HasLayout(ElementsAre(0, 1), ElementsAre(ElementsAre(8, 128))));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor copied, ToCpu(dest));
  EXPECT_TRUE(at::equal(copied, src_));
  // The copy doesn't leave its layout behind for later buffers.
  EXPECT_FALSE(GetContextState<LayoutContextState>().has_value());
}

TEST_F(CopyCpuToTpuTest,
       KeepsNonDefaultLayoutOfDestinationWhenConvertingDtype) {
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor dest,
                          ToTpu(at::zeros_like(src_), ColumnMajorLayout()));

  ASSERT_THAT(
      CopyCpuToTpu(src_.to(at::kDouble), dest, TransferSyncMode::kIsolated),
      IsOk());

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buffer, GetBuffer(dest));
  EXPECT_THAT(buffer.shape().layout(),
              HasLayout(ElementsAre(0, 1), ElementsAre(ElementsAre(8, 128))));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor copied, ToCpu(dest));
  EXPECT_TRUE(at::equal(copied, src_));
}

TEST_F(CopyCpuToTpuTest, KeepsDefaultLayoutOfDestination) {
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor dest, ToTpu(at::zeros_like(src_)));

  ASSERT_THAT(CopyCpuToTpu(src_, dest, TransferSyncMode::kIsolated), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buffer, GetBuffer(dest));
  EXPECT_THAT(buffer.shape().layout(),
              HasLayout(ElementsAre(1, 0), ElementsAre(ElementsAre(8, 128))));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor copied, ToCpu(dest));
  EXPECT_TRUE(at::equal(copied, src_));
}

TEST_F(CopyCpuToTpuTest, UsesLayoutOfActiveLayoutContext) {
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor dest,
                          ToTpu(at::zeros_like(src_), ColumnMajorLayout()));
  const ScopedLayoutContext layout_context(SparseCoreLayout());
  const std::optional<LayoutContextState> active_layout =
      GetContextState<LayoutContextState>();

  ASSERT_THAT(CopyCpuToTpu(src_, dest, TransferSyncMode::kIsolated), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buffer, GetBuffer(dest));
  EXPECT_THAT(buffer.shape().layout(),
              HasLayout(ElementsAre(1, 0), ElementsAre(ElementsAre(8))));
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor copied, ToCpu(dest));
  EXPECT_TRUE(at::equal(copied, src_));
  // The LayoutContext is still active.
  EXPECT_EQ(GetContextState<LayoutContextState>(), active_layout);
}

TEST_F(CopyCpuToTpuTest,
       BlockingCopyCpuToTpuAwaitsTransferWhenMaterializeFails) {
  ClearAllStreams();
  absl::Cleanup clear_streams = [] { ClearAllStreams(); };

  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor dest, ToTpu(at::zeros_like(src_)));
  const auto [device_index, default_stream_id] = GetCurrentDeviceStreamId();

  // Block transfers on a secondary stream until `promise` is set.
  auto [promise, wait_future] = xla::MakePromise<void>();
  internal::MarkStreamActive(device_index, default_stream_id,
                             std::move(wait_future));
  TT_ASSERT_OK_AND_ASSIGN(EventSnapshot wait_snapshot,
                          MaterializeStream(device_index, default_stream_id,
                                            MaterializationReason::kUnknown));
  const auto transfer_stream_id = NextStreamId(device_index);
  ExchangeCurrentStreamId(device_index, transfer_stream_id);
  absl::Cleanup restore_stream = [device_index, default_stream_id] {
    ExchangeCurrentStreamId(device_index, default_stream_id);
  };
  InsertStreamWait(device_index, transfer_stream_id, std::move(wait_snapshot));

  // Force MaterializeCurrentStream() inside CopyCpuToTpu() to return an error.
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalCompileFxGraph);
  absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

  std::atomic<bool> copy_returned = false;
  std::thread unblocker([&] {
    absl::SleepFor(absl::Milliseconds(50));
    EXPECT_FALSE(copy_returned.load(std::memory_order_acquire));
    promise.Set(absl::OkStatus());
  });
  absl::Cleanup join_unblocker = [&] { unblocker.join(); };

  // Copy a non-contiguous unpinned CPU tensor so CopyCpuToTpu allocates a
  // stack-local temporary `effective_src`.
  const at::Tensor non_contiguous_src = src_.t();
  const absl::Status status =
      CopyCpuToTpu(non_contiguous_src, dest, TransferSyncMode::kEagerBlocking);
  copy_returned.store(true, std::memory_order_release);

  EXPECT_EQ(status.code(), error::kInvalidArgument);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buffer, GetBuffer(dest));
  EXPECT_TRUE(buffer.is_materialized());
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor copied, ToCpu(dest));
  EXPECT_TRUE(at::equal(copied, non_contiguous_src));
}

TEST_F(CopyCpuToTpuTest,
       BlockingCopyTpuToCpuRejectsFxTraceWithoutSchedulingTransfer) {
  ClearAllStreams();
  absl::Cleanup clear_streams = [] { ClearAllStreams(); };

  // Create a still-deferred buffer on the current stream.
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  const Dimensions dims = {8};
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [dims](mlir::MlirBuilder& builder, absl::Span<mlir::MlirOp>)
              -> absl::StatusOr<DynamicMlirOpResults> {
            const auto out_type = mlir::makeTensorType(
                builder.getContext(), dims, mlir::ElementType::F32);
            return DynamicMlirOpResults{
                mlir::stablehlo::Iota(builder, out_type, /*iota_dimension=*/0)};
          },
          /*inputs=*/{}, OpParamCacheKeys::Empty(),
          {Shape(dims, mlir::ElementType::F32)}));
  const DeviceBufferRef& deferred_buf = refs[0];
  RecordDeferredOpCreated(deferred_buf.device_buffer_list());

  at::Tensor dst = at::zeros({8}, at::kFloat);
  {
    const EagerMode prev_mode = GetEagerMode();
    SetEagerMode(EagerMode::kInternalCompileFxGraph);
    absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

    const absl::Status status = CopyDeviceBufferRefToCpuPtr(
        deferred_buf, dst.data_ptr(), TransferSyncMode::kEagerBlocking);
    EXPECT_EQ(status.code(), error::kInvalidArgument);
  }

  // Materialize the deferred buffer afterward; no orphaned D2H callback may
  // fire into `dst`, and the stream must remain healthy.
  ASSERT_THAT(Materialize(deferred_buf, MaterializationReason::kExplicitSync),
              IsOk());
  ASSERT_THAT(deferred_buf.Synchronize(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(
      const EventSnapshot snapshot,
      MaterializeCurrentStream(MaterializationReason::kExplicitSync));
  ASSERT_THAT(snapshot.Synchronize(), IsOk());
  EXPECT_TRUE(at::equal(dst, at::zeros({8}, at::kFloat)));
}

TEST_F(CopyCpuToTpuTest,
       BlockingCopyTpuToCpuAwaitsTransferOnPriorMaterializationError) {
  ClearAllStreams();
  absl::Cleanup clear_streams = [] { ClearAllStreams(); };

  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor src_tpu, ToTpu(src_));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef src_buf, GetBuffer(src_tpu));
  const auto [device_index, default_stream_id] = GetCurrentDeviceStreamId();

  // Block the transfer stream behind a promise-controlled snapshot so the D2H
  // transfer cannot finish before the unblocker releases it.
  auto [promise, wait_future] = xla::MakePromise<void>();
  internal::MarkStreamActive(device_index, default_stream_id,
                             std::move(wait_future));
  TT_ASSERT_OK_AND_ASSIGN(EventSnapshot wait_snapshot,
                          MaterializeStream(device_index, default_stream_id,
                                            MaterializationReason::kUnknown));
  const auto transfer_stream_id = NextStreamId(device_index);
  ExchangeCurrentStreamId(device_index, transfer_stream_id);
  absl::Cleanup restore_stream = [device_index, default_stream_id] {
    ExchangeCurrentStreamId(device_index, default_stream_id);
  };
  InsertStreamWait(device_index, transfer_stream_id, std::move(wait_snapshot));

  // Enqueue a deferred op on the same stream that fails during lowering.
  CompilationCache::GetInstance().EvictAll();
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> failing_refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder&,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            return TT_ERROR(error::kInternal) << "injected lowering failure";
          },
          /*inputs=*/{}, OpParamCacheKeys::Empty(),
          {Shape(Dimensions{7}, mlir::ElementType::F32)}));
  RecordDeferredOpCreated(failing_refs[0].device_buffer_list());

  std::atomic<bool> copy_returned = false;
  std::thread unblocker([&] {
    absl::SleepFor(absl::Milliseconds(50));
    EXPECT_FALSE(copy_returned.load(std::memory_order_acquire));
    promise.Set(absl::OkStatus());
  });
  absl::Cleanup join_unblocker = [&] { unblocker.join(); };

  at::Tensor dst = at::zeros_like(src_);
  const absl::Status status = CopyDeviceBufferRefToCpuPtr(
      src_buf, dst.data_ptr(), TransferSyncMode::kEagerBlocking);
  copy_returned.store(true, std::memory_order_release);

  EXPECT_THAT(status, StatusIs(error::kInternal,
                               HasSubstr("injected lowering failure")));
  EXPECT_TRUE(at::equal(dst, src_));
}

TEST_F(CopyCpuToTpuTest,
       BlockingCopyTpuToCpuSettlesPlaceholderDependentBufferOnError) {
  ClearAllStreams();
  absl::Cleanup clear_streams = [] { ClearAllStreams(); };

  CompilationCache::GetInstance().EvictAll();
  const ScopedPythonContextCapturer capturer(OpName::kAdd);
  // Create a placeholder-dependent deferred op (pruned by MakeExecutionTasks)
  // alongside a separate deferred op that fails lowering, so
  // ProcessEagerExecution has a non-OK `first_error` while `placeholder_dep`
  // is still unmaterialized.
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef placeholder,
      DeviceBufferList::CreatePlaceholder({8}, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> placeholder_dep_refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder&, absl::Span<mlir::MlirOp> operands)
              -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{
                mlir::stablehlo::Add(operands[0], operands[0])};
          },
          {placeholder}, OpParamCacheKeys::Empty(),
          {Shape(Dimensions{8}, mlir::ElementType::F32)}));
  const DeviceBufferRef& placeholder_dep = placeholder_dep_refs[0];
  RecordDeferredOpCreated(placeholder_dep.device_buffer_list());

  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> failing_refs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder&,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            return TT_ERROR(error::kInternal) << "injected lowering failure";
          },
          /*inputs=*/{}, OpParamCacheKeys::Empty(),
          {Shape(Dimensions{7}, mlir::ElementType::F32)}));
  RecordDeferredOpCreated(failing_refs[0].device_buffer_list());

  at::Tensor dst = at::zeros({8}, at::kFloat);
  const absl::Status status = CopyDeviceBufferRefToCpuPtr(
      placeholder_dep, dst.data_ptr(), TransferSyncMode::kEagerBlocking);
  EXPECT_THAT(status, StatusIs(error::kInternal,
                               HasSubstr("injected lowering failure")));
  EXPECT_THAT(
      placeholder_dep.Synchronize(),
      StatusIs(error::kInternal, HasSubstr("materialization failed for node")));
  EXPECT_TRUE(at::equal(dst, at::zeros({8}, at::kFloat)));
}

TEST_F(CopyCpuToTpuTest,
       DeviceToHostTransferHandleCancelsUnstartedAndAwaitsStarted) {
  TT_ASSERT_OK_AND_ASSIGN(const at::Tensor src_tpu, ToTpu(src_));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef src_buf, GetBuffer(src_tpu));

  // Unstarted transfer: CancelOrAwait resolves immediately and disarms the
  // callback so unblocking never writes to `cancelled_dst`.
  at::Tensor cancelled_dst = at::zeros_like(src_);
  auto [promise, wait_future] = xla::MakePromise<void>();
  DeviceToHostTransfer pending_transfer =
      DeviceToHostTransfer::IntoBytes(src_buf, cancelled_dst.data_ptr());
  const DeviceToHostTransfer::Handle pending_handle =
      pending_transfer.GetHandle();
  pending_transfer.RunAfter({wait_future});

  pending_handle.CancelOrAwait();
  EXPECT_TRUE(pending_handle.future().IsKnownReady());
  EXPECT_THAT(pending_handle.future().Await(), IsOk());

  promise.Set(absl::OkStatus());
  EXPECT_TRUE(at::equal(cancelled_dst, at::zeros_like(src_)));

  // Started transfer: CancelOrAwait blocks until DMA finishes writing
  // `started_dst`.
  at::Tensor started_dst = at::zeros_like(src_);
  DeviceToHostTransfer started_transfer =
      DeviceToHostTransfer::IntoBytes(src_buf, started_dst.data_ptr());
  const DeviceToHostTransfer::Handle started_handle =
      started_transfer.GetHandle();
  started_transfer.Run();

  started_handle.CancelOrAwait();
  EXPECT_TRUE(started_handle.future().IsKnownReady());
  EXPECT_THAT(started_handle.future().Await(), IsOk());
  EXPECT_TRUE(at::equal(started_dst, src_));
}

}  // namespace
}  // namespace torch_tpu
