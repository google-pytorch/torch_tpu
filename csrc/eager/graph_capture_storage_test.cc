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

#include "csrc/eager/graph_capture_storage.h"

#include <atomic>
#include <cstdint>
#include <initializer_list>
#include <memory>
#include <optional>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <variant>
#include <vector>

#include "ATen/core/TensorBody.h"
#include "ATen/ops/ones.h"
#include "absl/cleanup/cleanup.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "c10/core/Allocator.h"
#include "c10/core/Device.h"
#include "c10/core/ScalarType.h"
#include "c10/core/Storage.h"
#include "c10/core/StorageImpl.h"
#include "c10/core/TensorImpl.h"
#include "c10/core/impl/COW.h"
#include "c10/util/UniqueVoidPtr.h"
#include "c10/util/intrusive_ptr.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_builder.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/device_buffer_utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/graph_capture_state.h"
#include "csrc/eager/storage_slot.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "torch/headeronly/core/DeviceType.h"
#include "xla/future.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/shape.h"
#include "xla/shape_util.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

// Starts both active graph capture state (enrolling `stream` in events_queue)
// and storage tracking for `stream`, returning the monotonic capture ID.
uint64_t BeginTestGraphCapture(const DeviceStreamId stream) {
  const std::optional<uint64_t> capture_id = TryBeginActiveGraphCapture(stream);
  ABSL_CHECK(capture_id.has_value());  // CRASH_OK=test helper
  BeginGraphCaptureStorageTracking(stream, *capture_id);
  return *capture_id;
}

CapturedGraphStorages EndTestGraphCapture(const c10::DeviceIndex device_index,
                                          const uint64_t capture_id) {
  DrainCapturedDeviceWork(device_index);
  CapturedGraphStorages captured = EndGraphCaptureStorageTracking(capture_id);
  EndActiveGraphCapture();
  return captured;
}

absl::StatusOr<std::unique_ptr<xla::PjRtBuffer>> MakeMaterializedPjRtBuffer(
    absl::Span<const int64_t> dims) {
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});
  TT_ASSIGN_OR_RETURN(xla::PjRtClient* const client,
                      PjrtBackend::GetInstance().GetClient());
  TT_ASSIGN_OR_RETURN(xla::PjRtDevice* const device,
                      PjrtBackend::GetInstance().GetDevice());
  TT_ASSIGN_OR_RETURN(xla::PjRtMemorySpace* const memory_space,
                      device->default_memory_space());
  int64_t num_elements = 1;
  for (const int64_t d : dims) {
    num_elements *= d;
  }
  const std::vector<float> host_data(num_elements, 1.0f);
  return client->BufferFromHostBuffer(
      host_data.data(), xla::PrimitiveType::F32, dims,
      /*byte_strides=*/std::nullopt,
      xla::PjRtClient::HostBufferSemantics::kImmutableOnlyDuringCall,
      /*on_done_with_host_buffer=*/nullptr, memory_space,
      /*device_layout=*/nullptr);
}

at::Tensor MakeBorrowingTensor(const at::Tensor& owner) {
  c10::Storage borrowed_storage(c10::make_intrusive<c10::StorageImpl>(
      c10::StorageImpl::use_byte_size_t(), owner.storage().nbytes(),
      c10::DataPtr(owner.storage().data_ptr().get(), /*ctx=*/nullptr,
                   &c10::detail::deleteNothing, owner.device()),
      /*allocator=*/nullptr, /*resizable=*/false));
  at::Tensor borrowed(c10::make_intrusive<c10::TensorImpl>(
      std::move(borrowed_storage), owner.key_set(), owner.dtype()));
  borrowed.unsafeGetTensorImpl()->set_sizes_contiguous(owner.sizes());
  return borrowed;
}

testing::Matcher<CapturedStorageWrite> MatchesCapturedWrite(
    const at::Tensor& tensor, const DeviceBufferRef& final_buffer,
    const bool created) {
  return testing::AllOf(
      testing::Field("storage", &CapturedStorageWrite::storage,
                     testing::Property(
                         &c10::Storage::unsafeGetStorageImpl,
                         testing::Eq(tensor.storage().unsafeGetStorageImpl()))),
      testing::Field("final_buffer", &CapturedStorageWrite::final_buffer,
                     testing::Eq(final_buffer)),
      testing::Field("created", &CapturedStorageWrite::created,
                     testing::Eq(created)));
}

TEST(GraphCaptureStorageTest,
     TracksPreexistingStoragesAndRestoresOriginalBuffers) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // Start on the default stream so pre-existing buffers are created there and
  // the off-stream read rejection below is verified before switching to
  // `capture_stream`.
  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_read_only,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  const CustomLayout custom_layout{.minor_to_major = {0, 1}};
  Shape pinned_custom_shape({2, 2}, f32_type);
  pinned_custom_shape.set_layout(custom_layout);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef init_pinned,
      DeviceBufferList::CreatePendingExecution(std::move(pinned_custom_shape),
                                               /*device_index=*/0,
                                               /*stream_id=*/0));
  init_pinned.set_is_pinned_host();
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_write_first,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_read_then_write,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_partial_write,
                          CreateEmptyDeviceBufferRef({4}, f32_type));

  at::Tensor read_only = MakeTensor(init_read_only);
  at::Tensor pinned_read_only = MakeTensor(init_pinned);
  at::Tensor write_first = MakeTensor(init_write_first);
  at::Tensor read_then_write = MakeTensor(init_read_then_write);
  at::Tensor partial_write = MakeTensor(init_partial_write);
  at::Tensor partial_view(c10::make_intrusive<c10::TensorImpl>(
      c10::Storage(partial_write.storage()), partial_write.key_set(),
      partial_write.dtype()));
  partial_view.unsafeGetTensorImpl()->set_sizes_contiguous({2});
  partial_view.unsafeGetTensorImpl()->set_storage_offset(1);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef written_first_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef written_after_read_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef partial_write_buf,
                          CreateEmptyDeviceBufferRef({2}, f32_type));

  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };

  // Reading on a stream other than `capture_stream` fails without installing
  // a placeholder.
  EXPECT_THAT(GetBuffer(read_only).status(),
              absl_testing::StatusIs(error::kFailedPrecondition));

  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  // First read installs an error-marked static-shape placeholder on
  // `capture_stream`; reading again returns the same placeholder without
  // installing another or marking a write.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder_ro_1,
                          GetBuffer(read_only));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder_ro_2,
                          GetBuffer(read_only));
  EXPECT_NE(placeholder_ro_1, init_read_only);
  EXPECT_EQ(placeholder_ro_1, placeholder_ro_2);
  EXPECT_EQ(placeholder_ro_1.device_index(), capture_stream.device_index);
  EXPECT_EQ(placeholder_ro_1.stream_id(), capture_stream.stream_id);
  EXPECT_FALSE(placeholder_ro_1.is_deferred());
  EXPECT_TRUE(placeholder_ro_1.dynamic_dimensions().empty());
  const absl::Status await_status = placeholder_ro_1.AwaitBuffer().status();
  EXPECT_EQ(await_status.code(), error::kFailedPrecondition);
  EXPECT_THAT(await_status.message(),
              testing::HasSubstr("accessed by a graph capture in progress"));
  EXPECT_TRUE(internal::GetRootOpNamePayload(await_status).empty());

  // Placeholders preserve pinned-host status and custom layout.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder_pinned,
                          GetBuffer(pinned_read_only));
  EXPECT_TRUE(placeholder_pinned.is_pinned_host());
  EXPECT_THAT(placeholder_pinned.shape().layout(),
              testing::Optional(custom_layout));

  // Contiguously overwriting a pre-existing storage before any read records
  // the write without installing an unused capture placeholder.
  ASSERT_EQ(AssignBufferToAtTensor(written_first_buf, write_first),
            absl::OkStatus());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef read_after_write,
                          GetBuffer(write_first));
  EXPECT_EQ(read_after_write, written_first_buf);

  // Reading then writing records both the placeholder and the final write.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder_rtw,
                          GetBuffer(read_then_write));
  EXPECT_NE(placeholder_rtw, init_read_then_write);
  ASSERT_EQ(AssignBufferToAtTensor(written_after_read_buf, read_then_write),
            absl::OkStatus());

  // A partial-view write to an unread pre-existing storage takes the
  // non-contiguous branch: it reads the base (installing a placeholder) and
  // records the inverse-view result as the final write.
  ASSERT_THAT(AssignBufferToAtTensor(partial_write_buf, partial_view),
              absl_testing::IsOk());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef partial_final_buf,
                          GetBaseBuffer(partial_write.storage()));

  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured =
      EndTestGraphCapture(capture_stream.device_index, capture_id);

  // Ending the same capture ID twice is a harmless no-op.
  const CapturedGraphStorages second_end =
      EndGraphCaptureStorageTracking(capture_id);
  EXPECT_TRUE(second_end.placeholder_to_storage.empty());
  EXPECT_TRUE(second_end.writes.empty());

  ASSERT_EQ(captured.placeholder_to_storage.size(), 4);
  EXPECT_TRUE(captured.placeholder_to_storage.contains(placeholder_ro_1));
  EXPECT_TRUE(captured.placeholder_to_storage.contains(placeholder_pinned));
  EXPECT_TRUE(captured.placeholder_to_storage.contains(placeholder_rtw));
  bool found_partial_placeholder = false;
  for (const auto& [placeholder, storage] : captured.placeholder_to_storage) {
    if (storage.unsafeGetStorageImpl() ==
        partial_write.storage().unsafeGetStorageImpl()) {
      found_partial_placeholder = true;
      EXPECT_NE(partial_final_buf, placeholder);
    }
  }
  EXPECT_TRUE(found_partial_placeholder);

  EXPECT_THAT(captured.writes,
              testing::UnorderedElementsAre(
                  MatchesCapturedWrite(write_first, written_first_buf,
                                       /*created=*/false),
                  MatchesCapturedWrite(read_then_write, written_after_read_buf,
                                       /*created=*/false),
                  MatchesCapturedWrite(partial_write, partial_final_buf,
                                       /*created=*/false)));

  // All pre-existing storages are restored to their pre-capture buffers.
  const std::pair<at::Tensor, DeviceBufferRef> restored_pairs[] = {
      {read_only, init_read_only},
      {pinned_read_only, init_pinned},
      {write_first, init_write_first},
      {read_then_write, init_read_then_write},
      {partial_write, init_partial_write},
  };
  for (const auto& [tensor, expected_initial] : restored_pairs) {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored, GetBuffer(tensor));
    EXPECT_EQ(restored, expected_initial);
  }
}

TEST(GraphCaptureStorageTest, RejectsDynamicShapesDuringCapture) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  // 1. Dynamic on-device flag set directly on Shape.
  Shape dynamic_on_device_shape({4}, f32_type);
  dynamic_on_device_shape.set_on_device_shape_is_dynamic(true);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef init_dynamic_on_device,
      DeviceBufferList::CreatePendingExecution(
          std::move(dynamic_on_device_shape), /*device_index=*/0,
          /*stream_id=*/0));
  at::Tensor dynamic_on_device = MakeTensor(init_dynamic_on_device);

  // 2. Bounded-dynamic dimension bounds via MarkDynamic.
  TT_ASSERT_OK_AND_ASSIGN(DeviceBufferRef init_marked_dynamic,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  ASSERT_EQ(init_marked_dynamic.MarkDynamic(0, 2, 8), absl::OkStatus());
  at::Tensor marked_dynamic = MakeTensor(init_marked_dynamic);

  // 3. Deferred op whose upstream input has bounded-dynamic dimensions.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> init_upstream_dynamic_outputs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder&,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{};
          },
          {init_marked_dynamic}, OpParamCacheKeys::Empty(),
          {Shape({4}, f32_type)}));
  ASSERT_EQ(init_upstream_dynamic_outputs.size(), 1);
  at::Tensor upstream_dynamic = MakeTensor(init_upstream_dynamic_outputs[0]);

  // 4. Materialized buffer whose `known_device_shape()` is dynamic even though
  // `on_device_shape_is_dynamic()` and `dynamic_dimensions()` are unset.
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef init_known_dynamic,
      DeviceBufferList::CreatePendingExecution(Shape({4}, f32_type),
                                               /*device_index=*/0,
                                               /*stream_id=*/0));
  TT_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> pjrt_buf,
                          MakeMaterializedPjRtBuffer({4}));
  std::vector<std::unique_ptr<xla::PjRtBuffer>> mat_buffers;
  mat_buffers.push_back(std::move(pjrt_buf));
  const auto dynamic_device_shapes = std::make_shared<std::vector<xla::Shape>>(
      std::initializer_list<xla::Shape>{
          xla::ShapeUtil::MakeShape(xla::F32, {4}, {true})});
  ASSERT_EQ(init_known_dynamic.device_buffer_list()->SetAsMaterialized(
                std::move(mat_buffers), dynamic_device_shapes,
                /*device_shapes_offset=*/0),
            absl::OkStatus());
  ASSERT_FALSE(init_known_dynamic.on_device_shape_is_dynamic());
  ASSERT_TRUE(init_known_dynamic.dynamic_dimensions().empty());
  ASSERT_NE(init_known_dynamic.known_device_shape(), nullptr);
  ASSERT_TRUE(init_known_dynamic.known_device_shape()->is_dynamic());
  at::Tensor known_dynamic = MakeTensor(init_known_dynamic);

  // 5. Unmaterialized pending execution buffer whose shape kind is
  // bounded-dynamic (`known_device_shape() == nullptr`).
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef init_pending_bounded_dynamic,
      DeviceBufferList::CreatePendingExecution(
          Shape({4}, f32_type), /*device_index=*/0, /*stream_id=*/0,
          PendingExecutionShapeKind::kBoundedDynamic));
  ASSERT_FALSE(init_pending_bounded_dynamic.on_device_shape_is_dynamic());
  ASSERT_TRUE(init_pending_bounded_dynamic.dynamic_dimensions().empty());
  ASSERT_EQ(init_pending_bounded_dynamic.known_device_shape(), nullptr);
  at::Tensor pending_bounded_dynamic = MakeTensor(init_pending_bounded_dynamic);

  // 6. Unmaterialized deferred op (`OpName::kSetDimensionLogicalSize`) with
  // static inputs (`known_device_shape() == nullptr`).
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_static_base,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef init_static_size,
      CreateEmptyDeviceBufferRef(/*dimensions=*/{}, mlir::ElementType::I32));
  ASSERT_FALSE(init_static_base.may_have_dynamic_on_device_shape());
  ASSERT_FALSE(init_static_size.may_have_dynamic_on_device_shape());
  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> init_deferred_logical_size_outputs,
      DeviceBufferList::CreateDeferred(
          OpName::kSetDimensionLogicalSize,
          [](mlir::MlirBuilder&,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{};
          },
          {init_static_base, init_static_size}, OpParamCacheKeys::Empty(),
          {Shape({4}, f32_type)}));
  ASSERT_EQ(init_deferred_logical_size_outputs.size(), 1);
  ASSERT_FALSE(
      init_deferred_logical_size_outputs[0].on_device_shape_is_dynamic());
  ASSERT_TRUE(
      init_deferred_logical_size_outputs[0].dynamic_dimensions().empty());
  ASSERT_EQ(init_deferred_logical_size_outputs[0].known_device_shape(),
            nullptr);
  at::Tensor deferred_logical_size =
      MakeTensor(init_deferred_logical_size_outputs[0]);

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  for (const at::Tensor& tensor :
       {dynamic_on_device, marked_dynamic, upstream_dynamic, known_dynamic,
        pending_bounded_dynamic, deferred_logical_size}) {
    const absl::Status status = GetBuffer(tensor).status();
    EXPECT_EQ(status.code(), error::kPythonNotImplementedError);
    EXPECT_THAT(status.message(), testing::HasSubstr("dynamic shape"));
  }
}

TEST(GraphCaptureStorageTest, RejectsNonOwningStoragesDuringCapture) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef new_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  at::Tensor owner = MakeTensor(init_buf);
  at::Tensor borrowed = MakeBorrowingTensor(owner);

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  // Reading or writing a borrowing storage before its owner is tracked fails
  // closed without tracking or modifying the slot.
  const absl::Status read_before = GetBuffer(borrowed).status();
  EXPECT_EQ(read_before.code(), error::kPythonNotImplementedError);
  EXPECT_THAT(read_before.message(), testing::HasSubstr("non-owning storage"));

  const absl::Status write_before = AssignBufferToAtTensor(new_buf, borrowed);
  EXPECT_EQ(write_before.code(), error::kPythonNotImplementedError);
  EXPECT_THAT(write_before.message(), testing::HasSubstr("non-owning storage"));

  // Even after the owner is tracked, accessing via a borrowing alias is
  // rejected.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef owner_placeholder,
                          GetBuffer(owner));
  EXPECT_NE(owner_placeholder, init_buf);

  const absl::Status read_after = GetBuffer(borrowed).status();
  EXPECT_EQ(read_after.code(), error::kPythonNotImplementedError);
  EXPECT_THAT(read_after.message(), testing::HasSubstr("non-owning storage"));

  const absl::Status write_after = AssignBufferToAtTensor(new_buf, borrowed);
  EXPECT_EQ(write_after.code(), error::kPythonNotImplementedError);
  EXPECT_THAT(write_after.message(), testing::HasSubstr("non-owning storage"));

  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured =
      EndTestGraphCapture(capture_stream.device_index, capture_id);

  // Only the owning storage was tracked and restored.
  ASSERT_EQ(captured.placeholder_to_storage.size(), 1);
  EXPECT_TRUE(captured.writes.empty());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored, GetBuffer(owner));
  EXPECT_EQ(restored, init_buf);

  // Outside capture, reading and writing through the borrowing alias still
  // work.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef borrowed_read,
                          GetBuffer(borrowed));
  EXPECT_EQ(borrowed_read, init_buf);
  ASSERT_EQ(AssignBufferToAtTensor(new_buf, borrowed), absl::OkStatus());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef updated_owner,
                          GetBuffer(owner));
  EXPECT_EQ(updated_owner, new_buf);
}

TEST(GraphCaptureStorageTest,
     TracksLiveCreatedStoragesAndClearsDeferredBuffers) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_preexisting_read,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_preexisting_written,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef preexisting_new_buf,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef deferred_live,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  const CustomLayout custom_layout{.minor_to_major = {0, 1}};
  Shape pending_custom_shape({2, 3}, f32_type);
  pending_custom_shape.set_layout(custom_layout);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef pending_exec_live,
      DeviceBufferList::CreatePendingExecution(std::move(pending_custom_shape),
                                               /*device_index=*/0,
                                               /*stream_id=*/0));
  pending_exec_live.set_is_pinned_host();
  TT_ASSERT_OK_AND_ASSIGN(std::unique_ptr<xla::PjRtBuffer> pjrt_buf,
                          MakeMaterializedPjRtBuffer({2, 3}));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef materialized_live,
      DeviceBufferList::CreateMaterialized(std::move(pjrt_buf)));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef deferred_freed,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef deferred_freed_written,
                          CreateEmptyDeviceBufferRef({2, 3}, f32_type));

  at::Tensor preexisting_read = MakeTensor(init_preexisting_read);
  at::Tensor preexisting_written = MakeTensor(init_preexisting_written);

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef captured_placeholder,
                          GetBuffer(preexisting_read));
  ASSERT_EQ(AssignBufferToAtTensor(preexisting_new_buf, preexisting_written),
            absl::OkStatus());

  at::Tensor live_deferred_tensor = MakeTensor(deferred_live);
  at::Tensor live_placeholder_tensor = MakeTensor(captured_placeholder);
  at::Tensor live_pending_exec_tensor = MakeTensor(pending_exec_live);
  at::Tensor live_materialized_tensor = MakeTensor(materialized_live);
  // A created storage whose DataPtr is moved away (e.g. shrink resize) must be
  // skipped instead of dereferenced during collection.
  at::Tensor moved_data_ptr_tensor = MakeTensor(deferred_live);
  moved_data_ptr_tensor.storage().set_data_ptr(c10::DataPtr());
  {
    at::Tensor freed_tensor = MakeTensor(deferred_freed);
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef freed_read,
                            GetBuffer(freed_tensor));
    EXPECT_EQ(freed_read, deferred_freed);
    ASSERT_EQ(AssignBufferToAtTensor(deferred_freed_written, freed_tensor),
              absl::OkStatus());
  }

  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured =
      EndTestGraphCapture(capture_stream.device_index, capture_id);

  ASSERT_EQ(captured.placeholder_to_storage.size(), 1);
  EXPECT_TRUE(captured.placeholder_to_storage.contains(captured_placeholder));
  EXPECT_THAT(
      captured.writes,
      testing::UnorderedElementsAre(
          MatchesCapturedWrite(live_deferred_tensor, deferred_live,
                               /*created=*/true),
          MatchesCapturedWrite(live_placeholder_tensor, captured_placeholder,
                               /*created=*/true),
          MatchesCapturedWrite(live_pending_exec_tensor, pending_exec_live,
                               /*created=*/true),
          MatchesCapturedWrite(live_materialized_tensor, materialized_live,
                               /*created=*/true),
          MatchesCapturedWrite(preexisting_written, preexisting_new_buf,
                               /*created=*/false)));

  // Clear while the current device differs from the captured storages' device
  // (0) to verify `ClearCapturedDeferredStorages` switches to each storage's
  // device and restores the caller's current device on exit.
  const DeviceIndex prev_device = ExchangeCurrentDeviceIndex(1);
  const absl::Cleanup restore_device = [prev_device] {
    ExchangeCurrentDeviceIndex(prev_device);
  };
  ASSERT_EQ(GetCurrentDeviceIndex(), 1);
  ASSERT_EQ(ClearCapturedDeferredStorages(captured, StorageClearMode::kNormal),
            absl::OkStatus());
  EXPECT_EQ(GetCurrentDeviceIndex(), 1);

  // Created storages holding captured deferred ops, placeholders, or
  // un-fulfilled pending execution buffers are replaced with fresh empty
  // buffers on the storage's device, preserving layout and `is_pinned_host`.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef cleared_deferred,
                          GetBaseBuffer(live_deferred_tensor.storage()));
  EXPECT_NE(cleared_deferred, deferred_live);
  EXPECT_TRUE(cleared_deferred.is_deferred());
  EXPECT_EQ(cleared_deferred.device_index(), 0);
  EXPECT_THAT(cleared_deferred.dimensions(), testing::ElementsAre(2, 3));
  EXPECT_EQ(cleared_deferred.element_type(), f32_type);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef cleared_placeholder,
                          GetBaseBuffer(live_placeholder_tensor.storage()));
  EXPECT_NE(cleared_placeholder, captured_placeholder);
  EXPECT_TRUE(cleared_placeholder.is_deferred());
  EXPECT_EQ(cleared_placeholder.device_index(), 0);
  EXPECT_THAT(cleared_placeholder.dimensions(), testing::ElementsAre(2, 3));
  EXPECT_EQ(cleared_placeholder.element_type(), f32_type);

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef cleared_pending_exec,
                          GetBaseBuffer(live_pending_exec_tensor.storage()));
  EXPECT_NE(cleared_pending_exec, pending_exec_live);
  EXPECT_TRUE(cleared_pending_exec.is_deferred());
  EXPECT_EQ(cleared_pending_exec.device_index(), 0);
  EXPECT_TRUE(cleared_pending_exec.is_pinned_host());
  EXPECT_THAT(cleared_pending_exec.shape().layout(),
              testing::Optional(custom_layout));

  // Created storages holding already-materialized buffers are left untouched.
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef kept_materialized,
                          GetBaseBuffer(live_materialized_tensor.storage()));
  EXPECT_EQ(kept_materialized, materialized_live);
}

TEST(GraphCaptureStorageTest, ResetForTestingRestoresAndAllowsNextCapture) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  at::Tensor tensor = MakeTensor(init_buf);

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  const uint64_t first_id = BeginTestGraphCapture(capture_stream);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder, GetBuffer(tensor));
  EXPECT_NE(placeholder, init_buf);

  DrainCapturedDeviceWork(capture_stream.device_index);
  internal::ResetGraphCaptureStorageTrackingForTesting();
  EndActiveGraphCapture();

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored, GetBuffer(tensor));
  EXPECT_EQ(restored, init_buf);

  // A new capture can begin cleanly, and a late End(first_id) is a no-op.
  const uint64_t second_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_second = [capture_stream, second_id] {
    EndTestGraphCapture(capture_stream.device_index, second_id);
  };
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef second_placeholder,
                          GetBuffer(tensor));
  EXPECT_NE(second_placeholder, init_buf);
  EXPECT_TRUE(EndGraphCaptureStorageTracking(first_id).writes.empty());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef still_placeholder,
                          GetBuffer(tensor));
  EXPECT_EQ(still_placeholder, second_placeholder);
}

TEST(GraphCaptureStorageTest,
     ClearAllStreamsResetsStorageTrackingAndPreventsStaleRestore) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_read,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_write,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef during_write,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef post_reset_write,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  at::Tensor read_tensor = MakeTensor(init_read);
  at::Tensor write_tensor = MakeTensor(init_write);

  const DeviceStreamId stream{.device_index = 0,
                              .stream_id = NextStreamId(/*device_index=*/0)};
  const std::optional<uint64_t> first_id = TryBeginActiveGraphCapture(stream);
  ASSERT_TRUE(first_id.has_value());
  BeginGraphCaptureStorageTracking(stream, *first_id);
  absl::Cleanup clear_first = [] { ClearAllStreams(); };
  {
    const StreamId prev_stream =
        ExchangeCurrentStreamId(stream.device_index, stream.stream_id);
    const absl::Cleanup restore_stream = [stream, prev_stream] {
      ExchangeCurrentStreamId(stream.device_index, prev_stream);
    };
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder,
                            GetBuffer(read_tensor));
    EXPECT_NE(placeholder, init_read);
    ASSERT_EQ(AssignBufferToAtTensor(during_write, write_tensor),
              absl::OkStatus());
  }

  // ClearAllStreams must reset storage tracking alongside ActiveGraphCapture.
  std::move(clear_first).Cancel();
  ClearAllStreams();
  EXPECT_FALSE(internal::IsGraphCaptureStorageTrackingActive());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_read,
                          GetBuffer(read_tensor));
  EXPECT_EQ(restored_read, init_read);
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored_write,
                          GetBuffer(write_tensor));
  EXPECT_EQ(restored_write, init_write);

  // Post-reset writes must not be clobbered by a late End(first_id).
  ASSERT_EQ(AssignBufferToAtTensor(post_reset_write, write_tensor),
            absl::OkStatus());
  const CapturedGraphStorages stale_end =
      EndGraphCaptureStorageTracking(*first_id);
  EXPECT_TRUE(stale_end.placeholder_to_storage.empty());
  EXPECT_TRUE(stale_end.writes.empty());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef after_late_end,
                          GetBuffer(write_tensor));
  EXPECT_EQ(after_late_end, post_reset_write);

  // A subsequent capture begins cleanly without crashing on stale state.
  const DeviceStreamId next_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const std::optional<uint64_t> second_id =
      TryBeginActiveGraphCapture(next_stream);
  ASSERT_TRUE(second_id.has_value());
  BeginGraphCaptureStorageTracking(next_stream, *second_id);
  absl::Cleanup end_second = [&] {
    EndGraphCaptureStorageTracking(*second_id);
    EndStreamGraphCapture(next_stream.device_index, next_stream.stream_id);
    EndActiveGraphCapture();
  };
  const StreamId prev_next_stream =
      ExchangeCurrentStreamId(next_stream.device_index, next_stream.stream_id);
  const absl::Cleanup restore_next_stream = [next_stream, prev_next_stream] {
    ExchangeCurrentStreamId(next_stream.device_index, prev_next_stream);
  };
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef second_placeholder,
                          GetBuffer(read_tensor));
  EXPECT_NE(second_placeholder, init_read);
}

TEST(GraphCaptureStorageTest,
     ReplaceSlotBufferPreservesLiveDataPtrsOnSelfAndSiblingReplacement) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> outputs,
      DeviceBufferList::CreateDeferred(
          OpName::kAdd,
          [](mlir::MlirBuilder&,
             absl::Span<mlir::MlirOp>) -> absl::StatusOr<DynamicMlirOpResults> {
            return DynamicMlirOpResults{};
          },
          {}, OpParamCacheKeys::Empty(),
          {Shape({4}, f32_type), Shape({4}, f32_type)}));
  ASSERT_EQ(outputs.size(), 2);

  at::Tensor tensor = MakeTensor(outputs[0]);
  ASSERT_EQ(outputs[0].live_data_ptrs(), 1);
  ASSERT_FALSE(outputs[0].device_buffer_list()->is_stale());

  // Self-replacement keeps both per-index and list-wide counts at 1.
  DeviceBufferRef& slot = internal::GetStorageSlot(tensor.storage());
  const DeviceBufferRef prev_self =
      internal::ReplaceSlotBuffer(slot, outputs[0]);
  EXPECT_EQ(prev_self, outputs[0]);
  EXPECT_EQ(outputs[0].live_data_ptrs(), 1);
  EXPECT_FALSE(outputs[0].device_buffer_list()->is_stale());

  // Replacing with a sibling output in the same DeviceBufferList keeps the
  // list non-stale and transfers the per-index live count cleanly.
  const DeviceBufferRef prev_sibling =
      internal::ReplaceSlotBuffer(slot, outputs[1]);
  EXPECT_EQ(prev_sibling, outputs[0]);
  EXPECT_EQ(outputs[0].live_data_ptrs(), 0);
  EXPECT_EQ(outputs[1].live_data_ptrs(), 1);
  EXPECT_EQ(outputs[1].device_buffer_list()->live_data_ptrs(), 1);
  EXPECT_FALSE(outputs[1].device_buffer_list()->is_stale());
}

TEST(GraphCaptureStorageTest, IsThreadSafeAcrossBeginAndEnd) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  at::Tensor captured_tensor = MakeTensor(init_buf);
  std::atomic<bool> stop{false};

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef worker_init,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  at::Tensor worker_tensor = MakeTensor(worker_init);
  std::thread worker([&stop, f32_type,
                      worker_tensor = std::move(worker_tensor)] {
    ScopedPythonContextCapturer worker_capturer(OpName::kAdd);
    while (!stop.load(std::memory_order_acquire)) {
      const absl::StatusOr<DeviceBufferRef> read_buf = GetBuffer(worker_tensor);
      ASSERT_TRUE(read_buf.ok() ||
                  read_buf.status().code() == error::kFailedPrecondition)
          << read_buf.status();
      if (read_buf.ok()) {
        EXPECT_EQ(read_buf->element_type(), f32_type);
      }
      const absl::StatusOr<DeviceBufferRef> temp_buf =
          CreateEmptyDeviceBufferRef({4}, f32_type);
      ASSERT_TRUE(temp_buf.ok() ||
                  temp_buf.status().code() == error::kFailedPrecondition)
          << temp_buf.status();
      if (temp_buf.ok()) {
        try {
          at::Tensor temp = MakeTensor(*temp_buf);
          const absl::Status write_status =
              AssignBufferToAtTensor(*temp_buf, temp);
          ASSERT_TRUE(write_status.ok() ||
                      write_status.code() == error::kFailedPrecondition)
              << write_status;
        } catch (const TtError& err) {
          ASSERT_EQ(err.status().code(), error::kFailedPrecondition)
              << err.status();
        }
      }
    }
  });
  absl::Cleanup join_worker = [&stop, &worker] {
    stop.store(true, std::memory_order_release);
    if (worker.joinable()) {
      worker.join();
    }
  };

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  for (int i = 0; i < 100; ++i) {
    const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf,
                            GetBuffer(captured_tensor));
    EXPECT_EQ(buf.element_type(), f32_type);
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  }
  stop.store(true, std::memory_order_release);
  worker.join();

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef restored,
                          GetBuffer(captured_tensor));
  EXPECT_EQ(restored, init_buf);
}

TEST(GraphCaptureStorageTest, ClearCapturedDeferredStoragesAbortedSetsErrors) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef deferred_one,
      CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::F32));
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef deferred_two,
      CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::F32));

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  at::Tensor t1 = MakeTensor(deferred_one);
  at::Tensor t2 = MakeTensor(deferred_two);

  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured =
      EndTestGraphCapture(capture_stream.device_index, capture_id);
  ASSERT_EQ(captured.writes.size(), 2);

  ASSERT_EQ(ClearCapturedDeferredStorages(captured, StorageClearMode::kAborted),
            absl::OkStatus());
  for (const at::Tensor& tensor : {t1, t2}) {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef buf, GetBaseBuffer(tensor));
    const xla::Future<> future =
        buf.device_buffer_list()->GetMaterializationFuture();
    ASSERT_TRUE(future.IsValid());
    ASSERT_TRUE(future.IsKnownReady());
    const absl::Status status = future.Await();
    EXPECT_FALSE(status.ok());
    EXPECT_THAT(status.message(), testing::HasSubstr("aborted graph capture"));
    EXPECT_THAT(status.message(),
                testing::Not(testing::HasSubstr("storage()")));
  }
}

TEST(GraphCaptureStorageTest,
     ValidateCaptureStreamRejectsMismatchedOrOobDevice) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef buf,
      CreateEmptyDeviceBufferRef({4}, mlir::ElementType::F32));

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };

  for (const c10::DeviceIndex bad_device :
       {c10::DeviceIndex{1}, c10::DeviceIndex{-1},
        static_cast<c10::DeviceIndex>(kMaxDevices)}) {
    try {
      [[maybe_unused]] c10::DataPtr ptr = MakeDataPtr(buf, bad_device);
      FAIL() << "Expected MakeDataPtr to fail for device "
             << static_cast<int>(bad_device);
    } catch (const TtError& e) {
      EXPECT_THAT(e.status(),
                  absl_testing::StatusIs(error::kFailedPrecondition));
    }
  }
}

TEST(GraphCaptureStorageTest,
     ReplaceStorageDataPtrValidatesCaptureOwnershipAndStream) {
  using absl_testing::IsOk;
  using absl_testing::IsOkAndHolds;
  using absl_testing::StatusIs;

  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });
  constexpr auto f32_type = mlir::ElementType::F32;

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef preexisting_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef created_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef replacement_buf,
                          CreateEmptyDeviceBufferRef({8}, f32_type));
  const at::Tensor preexisting = MakeTensor(preexisting_buf);

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };

  // Switch onto the capture stream to create a storage and test replacing a
  // pre-existing storage directly via ReplaceStorageDataPtr.
  {
    const StreamId prev_stream = ExchangeCurrentStreamId(
        capture_stream.device_index, capture_stream.stream_id);
    const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
      ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
    };

    const at::Tensor created = MakeTensor(created_buf);
    c10::DataPtr rejected_ptr = MakeDataPtr(replacement_buf, /*device_idx=*/0);
    EXPECT_THAT(
        ReplaceStorageDataPtr(preexisting.storage(), std::move(rejected_ptr)),
        StatusIs(error::kFailedPrecondition));

    // Replacing a capture-created storage on the capture stream succeeds.
    c10::DataPtr valid_ptr = MakeDataPtr(replacement_buf, /*device_idx=*/0);
    ASSERT_THAT(ReplaceStorageDataPtr(created.storage(), std::move(valid_ptr)),
                IsOk());
    EXPECT_THAT(GetBaseBuffer(created.storage()),
                IsOkAndHolds(replacement_buf));

    // Replacing a capture-created storage with a COW DataPtr or replacing a
    // COW storage is rejected during active capture.
    const at::Tensor cow_target = MakeTensor(created_buf);
    const c10::intrusive_ptr<c10::StorageImpl> cow_clone_impl =
        c10::impl::cow::lazy_clone_storage(
            *cow_target.storage().unsafeGetStorageImpl());
    ASSERT_NE(cow_clone_impl, nullptr);
    const c10::Storage cow_clone_storage(cow_clone_impl);
    EXPECT_THAT(
        ReplaceStorageDataPtr(cow_target.storage(),
                              MakeDataPtr(replacement_buf, /*device_idx=*/0)),
        StatusIs(error::kPythonNotImplementedError));
    c10::DataPtr cow_new_data_ptr =
        std::move(cow_clone_storage.unsafeGetStorageImpl()
                      ->_mutable_data_ptr_no_checks());
    EXPECT_THAT(
        ReplaceStorageDataPtr(created.storage(), std::move(cow_new_data_ptr)),
        StatusIs(error::kPythonNotImplementedError));
    // Verify `created` was not mutated by the rejected COW replacement.
    EXPECT_THAT(PeekBaseBuffer(created.storage()),
                IsOkAndHolds(replacement_buf));

    // Replacing a capture-created storage with a non-TPU, cross-device, or
    // non-owning non-null DataPtr is rejected without mutating the storage.
    int dummy_cpu_data = 0;
    c10::DataPtr cpu_data_ptr(&dummy_cpu_data, /*ctx=*/nullptr,
                              &c10::detail::deleteNothing,
                              c10::Device(c10::DeviceType::CPU));
    EXPECT_THAT(
        ReplaceStorageDataPtr(created.storage(), std::move(cpu_data_ptr)),
        StatusIs(error::kInvalidArgument));
    c10::DataPtr other_device_ptr(created.storage().data_ptr().get(),
                                  /*ctx=*/nullptr, &c10::detail::deleteNothing,
                                  c10::Device(created.device().type(), 1));
    EXPECT_THAT(
        ReplaceStorageDataPtr(created.storage(), std::move(other_device_ptr)),
        StatusIs(error::kInvalidArgument));
    c10::DataPtr non_owning_tpu_ptr(
        created.storage().data_ptr().get(),
        /*ctx=*/nullptr, &c10::detail::deleteNothing, created.device());
    EXPECT_THAT(
        ReplaceStorageDataPtr(created.storage(), std::move(non_owning_tpu_ptr)),
        StatusIs(error::kInvalidArgument));
    EXPECT_THAT(PeekBaseBuffer(created.storage()),
                IsOkAndHolds(replacement_buf));

    // Replacing a capture-created storage on a non-capture stream fails
    // without mutating the storage.
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
    c10::DataPtr wrong_stream_ptr(nullptr, created.device());
    EXPECT_THAT(
        ReplaceStorageDataPtr(created.storage(), std::move(wrong_stream_ptr)),
        StatusIs(error::kFailedPrecondition));
    EXPECT_THAT(PeekBaseBuffer(created.storage()),
                IsOkAndHolds(replacement_buf));
  }

  std::move(end_tracking).Cancel();
  EndTestGraphCapture(capture_stream.device_index, capture_id);

  EXPECT_THAT(GetBaseBuffer(preexisting.storage()),
              IsOkAndHolds(preexisting_buf));
}

TEST(GraphCaptureStorageTest,
     PeekBufferWithoutCreatingViewSkipsCaptureTrackingAndHandlesFp4AndViews) {
  using absl_testing::IsOkAndHolds;
  using testing::Eq;
  using testing::IsEmpty;
  using testing::Optional;

  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef preexisting_buf,
      CreateEmptyDeviceBufferRef({2, 3}, mlir::ElementType::F32));
  const at::Tensor preexisting = MakeTensor(preexisting_buf);
  at::Tensor transposed = MakeTensor(preexisting_buf);
  transposed.t_();

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef fp4_buf,
      CreateEmptyDeviceBufferRef({8}, mlir::ElementType::F4E2M1FN));
  const at::Tensor fp4_tensor = MakeTensor(fp4_buf);

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };

  // Peeking off-stream during active capture succeeds without installing
  // placeholders or creating deferred view ops, and resolves packed FP4 shapes
  // via `ResolveTpuLayout`.
  EXPECT_THAT(PeekBufferWithoutCreatingView(preexisting),
              IsOkAndHolds(Optional(preexisting_buf)));
  EXPECT_THAT(PeekBufferWithoutCreatingView(fp4_tensor),
              IsOkAndHolds(Optional(fp4_buf)));
  EXPECT_THAT(PeekBufferWithoutCreatingView(transposed),
              IsOkAndHolds(Eq(std::nullopt)));

  EXPECT_EQ(preexisting_buf.device_buffer_list()->num_child_ops(), 0);
  EXPECT_EQ(fp4_buf.device_buffer_list()->num_child_ops(), 0);
  EXPECT_THAT(PeekBaseBuffer(preexisting.storage()),
              IsOkAndHolds(preexisting_buf));
  EXPECT_THAT(PeekBaseBuffer(fp4_tensor.storage()), IsOkAndHolds(fp4_buf));

  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured =
      EndTestGraphCapture(capture_stream.device_index, capture_id);

  EXPECT_THAT(captured.placeholder_to_storage, IsEmpty());
  EXPECT_THAT(captured.writes, IsEmpty());
}

TEST(GraphCaptureStorageTest, FxSubTraceRejectsTrackedStorageAccessesOnly) {
  using absl_testing::IsOk;
  using absl_testing::IsOkAndHolds;
  using absl_testing::StatusIs;
  using testing::HasSubstr;
  using testing::UnorderedElementsAre;

  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef preexisting_tracked_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor preexisting_tracked = MakeTensor(preexisting_tracked_buf);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef preexisting_write_only_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor preexisting_write_only =
      MakeTensor(preexisting_write_only_buf);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef preexisting_untracked_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor preexisting_untracked =
      MakeTensor(preexisting_untracked_buf);

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  // Read `preexisting_tracked`, write `preexisting_write_only`, allocate
  // `created_during_capture`, and allocate a compile-mode placeholder inside
  // the active capture so all four are tracked.
  ASSERT_THAT(GetBaseBuffer(preexisting_tracked.storage()).status(), IsOk());
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef capture_write_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  ASSERT_THAT(
      AssignBufferAsStorageBase(capture_write_buf, preexisting_write_only),
      IsOk());
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef created_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor created_during_capture = MakeTensor(created_buf);
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef fx_placeholder_buf,
      DeviceBufferList::CreatePlaceholder({2}, mlir::ElementType::F32));
  std::optional<at::Tensor> fx_placeholder = MakeTensor(fx_placeholder_buf);

  // Switch to an explicit FX sub-trace during the active capture.
  SetEagerMode(EagerMode::kInternalCompileFxGraph);

  EXPECT_TRUE(
      IsStorageTrackedByActiveGraphCapture(preexisting_tracked.storage()));
  EXPECT_TRUE(
      IsStorageTrackedByActiveGraphCapture(preexisting_write_only.storage()));
  EXPECT_TRUE(
      IsStorageTrackedByActiveGraphCapture(created_during_capture.storage()));
  EXPECT_TRUE(IsStorageTrackedByActiveGraphCapture(fx_placeholder->storage()));
  EXPECT_FALSE(
      IsStorageTrackedByActiveGraphCapture(preexisting_untracked.storage()));

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef fx_local_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor fx_local = MakeTensor(fx_local_buf);
  EXPECT_FALSE(IsStorageTrackedByActiveGraphCapture(fx_local.storage()));

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef write_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));

  // Tracked storages (pre-existing read, pre-existing write-only, and
  // capture-created) reject tracked reads during FX sub-traces while keeping
  // peek reads and compile-mode placeholders readable.
  for (const at::Tensor* tracked :
       {&preexisting_tracked, &preexisting_write_only,
        &created_during_capture}) {
    EXPECT_THAT(
        GetBaseBuffer(tracked->storage()).status(),
        StatusIs(error::kFailedPrecondition,
                 HasSubstr("cannot use a tensor accessed by a graph capture")));
    EXPECT_THAT(
        GetBuffer(*tracked).status(),
        StatusIs(error::kFailedPrecondition,
                 HasSubstr("cannot use a tensor accessed by a graph capture")));
    EXPECT_THAT(PeekBufferWithoutCreatingView(*tracked).status(), IsOk());
    EXPECT_THAT(PeekBaseBuffer(tracked->storage()).status(), IsOk());
  }
  EXPECT_THAT(GetBaseBuffer(fx_placeholder->storage()),
              IsOkAndHolds(fx_placeholder_buf));
  EXPECT_THAT(GetBuffer(*fx_placeholder), IsOkAndHolds(fx_placeholder_buf));
  EXPECT_THAT(GetBaseBuffer(preexisting_untracked.storage()),
              IsOkAndHolds(preexisting_untracked_buf));
  EXPECT_THAT(GetBaseBuffer(fx_local.storage()), IsOkAndHolds(fx_local_buf));

  // Tracked storages (pre-existing and capture-created) reject writes and
  // resizes during FX sub-traces.
  EXPECT_THAT(
      AssignBufferAsStorageBase(write_buf, preexisting_tracked),
      StatusIs(error::kFailedPrecondition,
               HasSubstr("cannot use a tensor accessed by a graph capture")));
  EXPECT_THAT(
      AssignBufferAsStorageBase(write_buf, created_during_capture),
      StatusIs(error::kFailedPrecondition,
               HasSubstr("cannot use a tensor accessed by a graph capture")));
  EXPECT_THAT(
      ValidateStorageResizableDuringGraphCapture(preexisting_tracked.storage()),
      StatusIs(error::kFailedPrecondition,
               HasSubstr("cannot use a tensor accessed by a graph capture")));
  EXPECT_THAT(
      ValidateStorageResizableDuringGraphCapture(
          created_during_capture.storage()),
      StatusIs(error::kFailedPrecondition,
               HasSubstr("cannot use a tensor accessed by a graph capture")));
  EXPECT_THAT(
      ReplaceStorageDataPtr(preexisting_tracked.storage(),
                            MakeDataPtr(write_buf, /*device_idx=*/0)),
      StatusIs(error::kFailedPrecondition,
               HasSubstr("cannot use a tensor accessed by a graph capture")));
  EXPECT_THAT(
      ReplaceStorageDataPtr(created_during_capture.storage(),
                            MakeDataPtr(write_buf, /*device_idx=*/0)),
      StatusIs(error::kFailedPrecondition,
               HasSubstr("cannot use a tensor accessed by a graph capture")));

  // Untracked pre-existing and FX-local storages remain writable and resizable.
  EXPECT_THAT(AssignBufferAsStorageBase(write_buf, preexisting_untracked),
              IsOk());
  EXPECT_THAT(AssignBufferAsStorageBase(write_buf, fx_local), IsOk());
  EXPECT_THAT(ValidateStorageResizableDuringGraphCapture(
                  preexisting_untracked.storage()),
              IsOk());
  EXPECT_THAT(ValidateStorageResizableDuringGraphCapture(fx_local.storage()),
              IsOk());
  EXPECT_THAT(ReplaceStorageDataPtr(preexisting_untracked.storage(),
                                    MakeDataPtr(write_buf, /*device_idx=*/0)),
              IsOk());
  EXPECT_THAT(ReplaceStorageDataPtr(fx_local.storage(),
                                    MakeDataPtr(write_buf, /*device_idx=*/0)),
              IsOk());

  // `ValidateFxTraceStorageAccessDuringGraphCapture` rejects tracked storages
  // up front, while allowing reads (`kRead`) of compile-mode placeholders and
  // any access to untracked/FX-local storages.
  EXPECT_THAT(
      ValidateFxTraceStorageAccessDuringGraphCapture(
          preexisting_tracked.storage(), FxTraceStorageAccess::kWrite),
      StatusIs(error::kFailedPrecondition,
               HasSubstr("cannot use a tensor accessed by a graph capture")));
  EXPECT_THAT(
      ValidateFxTraceStorageAccessDuringGraphCapture(
          created_during_capture.storage(), FxTraceStorageAccess::kRead),
      StatusIs(error::kFailedPrecondition,
               HasSubstr("cannot use a tensor accessed by a graph capture")));
  EXPECT_THAT(ValidateFxTraceStorageAccessDuringGraphCapture(
                  fx_placeholder->storage(), FxTraceStorageAccess::kRead),
              IsOk());
  EXPECT_THAT(
      ValidateFxTraceStorageAccessDuringGraphCapture(
          fx_placeholder->storage(), FxTraceStorageAccess::kWrite),
      StatusIs(error::kFailedPrecondition,
               HasSubstr("cannot use a tensor accessed by a graph capture")));
  EXPECT_THAT(
      ValidateFxTraceStorageAccessDuringGraphCapture(
          preexisting_untracked.storage(), FxTraceStorageAccess::kWrite),
      IsOk());
  EXPECT_THAT(ValidateFxTraceStorageAccessDuringGraphCapture(
                  fx_local.storage(), FxTraceStorageAccess::kWrite),
              IsOk());

  fx_placeholder.reset();
  SetEagerMode(EagerMode::kInternalDeferAll);
  std::move(end_tracking).Cancel();
  const CapturedGraphStorages captured =
      EndTestGraphCapture(capture_stream.device_index, capture_id);

  EXPECT_THAT(GetBaseBuffer(preexisting_tracked.storage()),
              IsOkAndHolds(preexisting_tracked_buf));
  EXPECT_THAT(GetBaseBuffer(preexisting_write_only.storage()),
              IsOkAndHolds(preexisting_write_only_buf));
  EXPECT_THAT(ValidateFxTraceStorageAccessDuringGraphCapture(
                  preexisting_tracked.storage(), FxTraceStorageAccess::kWrite),
              IsOk());
  ASSERT_EQ(captured.writes.size(), 2);
  const std::vector<const c10::StorageImpl*> written_impls = {
      captured.writes[0].storage.unsafeGetStorageImpl(),
      captured.writes[1].storage.unsafeGetStorageImpl()};
  EXPECT_THAT(written_impls,
              UnorderedElementsAre(
                  preexisting_write_only.storage().unsafeGetStorageImpl(),
                  created_during_capture.storage().unsafeGetStorageImpl()));
}

TEST(GraphCaptureStorageTest,
     GetCapturedPlaceholderInitialBufferMapsPlaceholdersOnlyWhileActive) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const auto cleanup_mode =
      absl::MakeCleanup([prev_mode]() { SetEagerMode(prev_mode); });

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef preexisting_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor preexisting = MakeTensor(preexisting_buf);
  EXPECT_EQ(GetCapturedPlaceholderInitialBuffer(preexisting_buf), std::nullopt);

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_tracking = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef placeholder,
                          GetBaseBuffer(preexisting.storage()));
  EXPECT_NE(placeholder, preexisting_buf);
  EXPECT_THAT(GetCapturedPlaceholderInitialBuffer(placeholder),
              testing::Optional(preexisting_buf));

  // Capture-created buffers and overwritten pre-existing slots are not
  // pre-existing placeholders.
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef created_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor created = MakeTensor(created_buf);
  EXPECT_EQ(GetCapturedPlaceholderInitialBuffer(created_buf), std::nullopt);
  ASSERT_THAT(AssignBufferAsStorageBase(created_buf, preexisting),
              absl_testing::IsOk());
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef overwritten_slot,
                          PeekBaseBuffer(preexisting.storage()));
  EXPECT_EQ(GetCapturedPlaceholderInitialBuffer(overwritten_slot),
            std::nullopt);

  std::move(end_tracking).Cancel();
  EndTestGraphCapture(capture_stream.device_index, capture_id);
  EXPECT_EQ(GetCapturedPlaceholderInitialBuffer(placeholder), std::nullopt);
}

TEST(
    GraphCaptureStorageTest,
    CreateCapturedHostInputPoisonsPlaceholderPreservesLayoutAndRecordsHostCopy) {
  using absl_testing::StatusIs;
  using testing::ElementsAre;
  using testing::HasSubstr;

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const std::optional<uint64_t> capture_id =
      TryBeginActiveGraphCapture(capture_stream);
  ASSERT_TRUE(capture_id.has_value());
  BeginGraphCaptureStorageTracking(capture_stream, *capture_id);
  absl::Cleanup end_capture = [capture_id] {
    DrainCapturedDeviceWork(/*device_index=*/0);
    EndGraphCaptureStorageTracking(*capture_id);
    EndActiveGraphCapture();
  };

  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  const at::Tensor host =
      at::ones({2, 3}, at::TensorOptions().dtype(at::kFloat));
  const CustomLayout custom_layout{
      .minor_to_major = {0, 1},
      .tiles = {{8, 128}},
  };
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef placeholder,
      CreateCapturedHostInput(host, capture_stream.device_index,
                              custom_layout));

  EXPECT_THAT(placeholder.dimensions(), ElementsAre(2, 3));
  EXPECT_EQ(placeholder.shape().layout(), custom_layout);
  EXPECT_THAT(placeholder.AwaitBuffer().status(),
              StatusIs(error::kFailedPrecondition, HasSubstr("graph capture")));

  const std::vector<StreamWork> drained =
      DrainCapturedDeviceWork(capture_stream.device_index);
  ASSERT_EQ(drained.size(), 1);
  EXPECT_EQ(drained[0].stream_id, capture_stream.stream_id);
  ASSERT_EQ(drained[0].work_items.size(), 1);
  const auto* host_copy =
      std::get_if<CapturedHostCopy>(&drained[0].work_items[0]);
  ASSERT_NE(host_copy, nullptr);
  EXPECT_EQ(host_copy->placeholder, placeholder);

  std::move(end_capture).Cancel();
  const CapturedGraphStorages captured =
      EndGraphCaptureStorageTracking(*capture_id);
  EndActiveGraphCapture();

  const auto it = captured.placeholder_to_host_tensor.find(placeholder);
  ASSERT_NE(it, captured.placeholder_to_host_tensor.end());
  EXPECT_EQ(it->second.unsafeGetTensorImpl(), host.unsafeGetTensorImpl());
}

TEST(GraphCaptureStorageTest,
     RepeatedCrossStreamStorageReadsEmitSingleReadMarker) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  constexpr auto f32_type = mlir::ElementType::F32;
  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  const StreamId fork_stream_id = NextStreamId(/*device_index=*/0);
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef init_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef write_buf,
                          CreateEmptyDeviceBufferRef({4}, f32_type));
  at::Tensor tensor = MakeTensor(init_buf);

  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_capture = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };
  ASSERT_EQ(AssignBufferToAtTensor(write_buf, tensor), absl::OkStatus());

  ASSERT_TRUE(
      TryBeginStreamGraphCapture(capture_stream.device_index, fork_stream_id));
  ExchangeCurrentStreamId(capture_stream.device_index, fork_stream_id);
  for (int i = 0; i < 4; ++i) {
    TT_ASSERT_OK_AND_ASSIGN(const DeviceBufferRef read_buf, GetBuffer(tensor));
    EXPECT_EQ(read_buf, write_buf);
  }

  const std::vector<StreamWork> drained =
      DrainCapturedDeviceWork(capture_stream.device_index);
  int fork_read_marker_count = 0;
  for (const StreamWork& stream_work : drained) {
    if (stream_work.stream_id != fork_stream_id) {
      continue;
    }
    for (const CapturedWorkItem& item : stream_work.work_items) {
      if (std::holds_alternative<StorageReadMarker>(item)) {
        ++fork_read_marker_count;
      }
    }
  }
  EXPECT_EQ(fork_read_marker_count, 1);

  ExchangeCurrentStreamId(capture_stream.device_index,
                          capture_stream.stream_id);
  std::move(end_capture).Cancel();
  EndGraphCaptureStorageTracking(capture_id);
  EndActiveGraphCapture();
}

TEST(GraphCaptureStorageTest,
     ValidateNoOpStorageCopyRejectsClearedCreatedStorageInFxMode) {
  ScopedPythonContextCapturer capturer(OpName::kAdd);
  const EagerMode prev_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalDeferAll);
  const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

  const DeviceStreamId capture_stream{
      .device_index = 0, .stream_id = NextStreamId(/*device_index=*/0)};
  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef untracked_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor untracked = MakeTensor(untracked_buf);

  const uint64_t capture_id = BeginTestGraphCapture(capture_stream);
  absl::Cleanup end_capture = [capture_stream, capture_id] {
    EndTestGraphCapture(capture_stream.device_index, capture_id);
  };
  const StreamId prev_stream = ExchangeCurrentStreamId(
      capture_stream.device_index, capture_stream.stream_id);
  const absl::Cleanup restore_stream = [capture_stream, prev_stream] {
    ExchangeCurrentStreamId(capture_stream.device_index, prev_stream);
  };

  TT_ASSERT_OK_AND_ASSIGN(
      const DeviceBufferRef created_buf,
      CreateEmptyDeviceBufferRef({2}, mlir::ElementType::F32));
  const at::Tensor created = MakeTensor(created_buf);
  ASSERT_TRUE(IsStorageTrackedByActiveGraphCapture(created.storage()));
  ASSERT_FALSE(IsStorageTrackedByActiveGraphCapture(untracked.storage()));

  ASSERT_THAT(internal::ReplaceCapturedStorageDataPtr(
                  created.storage(), c10::DataPtr(nullptr, created.device())),
              absl_testing::IsOk());
  ASSERT_EQ(created.storage().data_ptr().get(), nullptr);

  SetEagerMode(EagerMode::kInternalCompileFxGraph);
  EXPECT_THAT(ValidateNoOpStorageCopyDuringGraphCapture(created.storage(),
                                                        untracked.storage()),
              absl_testing::StatusIs(error::kFailedPrecondition,
                                     testing::HasSubstr("graph capture")));
  EXPECT_THAT(ValidateNoOpStorageCopyDuringGraphCapture(untracked.storage(),
                                                        created.storage()),
              absl_testing::StatusIs(error::kFailedPrecondition,
                                     testing::HasSubstr("graph capture")));
  EXPECT_THAT(ValidateNoOpStorageCopyDuringGraphCapture(untracked.storage(),
                                                        untracked.storage()),
              absl_testing::IsOk());

  SetEagerMode(EagerMode::kInternalDeferAll);
  std::move(end_capture).Cancel();
  EndTestGraphCapture(capture_stream.device_index, capture_id);
}

}  // namespace
}  // namespace torch_tpu
