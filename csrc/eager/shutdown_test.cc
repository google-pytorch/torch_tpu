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

#include <optional>
#include <utility>
#include <vector>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/thread_pool.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/device_buffer.h"
#include "csrc/eager/events_queue.h"
#include "csrc/eager/materialize.h"
#include "csrc/eager/split_traversal.h"
#include "csrc/eager/structured_log_buffer.h"
#include "csrc/eager/tensor_to_buffer.h"
#include "csrc/eager/tpu_hooks.h"
#include "csrc/ops/op_builder_utils.h"
#include "csrc/ops/op_names.h"
#include "csrc/ops/python_context.h"
#include "csrc/pjrt/pjrt_state.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "stablehlo/integrations/cpp/builder/MlirBuilder.h"
#include "xla/future.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOk;
using ::absl_testing::StatusIs;
using ::testing::HasSubstr;

TEST(ShutdownTest, E2EShutdownCompletes) {
  // 1. Set up PjrtBackend initialization to run using TPU.
  PjrtBackend::GetInstance().SetPjRtInitializationOptions(
      {.device_type = "tpu"});

  // 2. Call AddTpuHooks() and RegisterTpuAllocator().
  ASSERT_EQ(AddTpuHooks(), absl::OkStatus());
  RegisterTpuAllocator();

  // 3. Construct a dummy deferred DeviceBufferList and call Materialize() on a
  // list containing it to trigger lazy worker initialization and threads
  // startup.
  ScopedPythonContextCapturer capturer(OpName::kEmpty);
  const Shape shape(Dimensions{8}, mlir::ElementType::F32);
  auto builder = [shape](mlir::MlirBuilder& builder,
                         absl::Span<mlir::MlirOp> inputs)
      -> absl::StatusOr<DynamicMlirOpResults> {
    if (!inputs.empty()) return DynamicMlirOpResults{inputs[0]};
    return DynamicMlirOpResults{
        BuildFillUninitialized(builder, shape.dtype(), shape.dimensions())};
  };

  TT_ASSERT_OK_AND_ASSIGN(
      std::vector<DeviceBufferRef> refs,
      DeviceBufferList::CreateDeferred(OpName::kEmpty, builder,
                                       /*inputs=*/{}, OpParamCacheKeys::Empty(),
                                       {shape}));

  // Trigger materialization. We don't await the result because we just want to
  // start the process and then shutdown.
  ASSERT_EQ(Materialize(refs, MaterializationReason::kExplicitSync),
            absl::OkStatus());

  // Verify FlushStreamForGraphReplay succeeds before shutdown and trigger a
  // fresh unawaited Materialize() right before shutdown so Shutdown() still
  // races with active worker execution while exercising blocked flush failure.
  constexpr c10::DeviceIndex kDeviceIndex = 0;
  constexpr c10::StreamId kStreamId = 0;
  constexpr c10::StreamId kBlockedStreamId = 1;
  EXPECT_THAT(FlushStreamForGraphReplay(kDeviceIndex, kStreamId), IsOk());

  TT_ASSERT_OK_AND_ASSIGN(
      const std::vector<DeviceBufferRef> post_flush_refs,
      DeviceBufferList::CreateDeferred(OpName::kEmpty, builder,
                                       /*inputs=*/{}, OpParamCacheKeys::Empty(),
                                       {shape}));
  ASSERT_EQ(Materialize(post_flush_refs, MaterializationReason::kExplicitSync),
            absl::OkStatus());

  // Queue a pre-gate op followed by an unsignaled cross-stream wait on stream 1
  // without waking the worker yet. Once `FlushStreamForGraphReplay` starts, it
  // wakes the worker to materialize `pre_gate_ref` and then stays blocked on
  // `gate_snapshot` until `ShutDownMaterializationState()` cancels the wait.
  auto [gate_promise, gate_future] = xla::MakePromise<void>();
  bool gate_fulfilled = false;
  EventSnapshot gate_snapshot(kDeviceIndex, kStreamId);
  gate_snapshot.Start(std::move(gate_future));
  std::optional<DeviceBufferRef> pre_gate_ref;
  {
    const auto [prev_device, prev_stream] = GetCurrentDeviceStreamId();
    ExchangeCurrentStreamId(kDeviceIndex, kBlockedStreamId);
    const absl::Cleanup restore_stream = [prev_device, prev_stream] {
      ExchangeCurrentStreamId(prev_device, prev_stream);
    };
    TT_ASSERT_OK_AND_ASSIGN(
        const std::vector<DeviceBufferRef> pre_gate_refs,
        DeviceBufferList::CreateDeferred(OpName::kEmpty, builder,
                                         /*inputs=*/{},
                                         OpParamCacheKeys::Empty(), {shape}));
    RecordDeferredOpCreated(pre_gate_refs[0].device_buffer_list());
    pre_gate_ref.emplace(pre_gate_refs[0]);
  }
  ASSERT_THAT(InsertGraphBreak(kDeviceIndex, kBlockedStreamId,
                               {pre_gate_ref->device_buffer_list()},
                               MaterializationReason::kExplicitSync,
                               GraphSplitMode::kSplitGraph),
              IsOk());
  InsertStreamWait(kDeviceIndex, kBlockedStreamId, gate_snapshot);
  ASSERT_FALSE(pre_gate_ref->GetMaterializationFuture().IsKnownReady());
  absl::Notification queued_flush_done;
  absl::Status queued_flush_status;
  {
    torch_tpu::ThreadPool pool("shut_test", /*num_threads=*/1);
    const absl::Cleanup fulfill_gate = [&gate_promise, &gate_fulfilled] {
      if (!gate_fulfilled) {
        gate_fulfilled = true;
        gate_promise.Set(absl::OkStatus());
      }
    };
    pool.Schedule([&queued_flush_done, &queued_flush_status]() {
      queued_flush_status =
          FlushStreamForGraphReplay(kDeviceIndex, kBlockedStreamId);
      queued_flush_done.Notify();
    });
    // `pre_gate_ref` only materializes after FlushStreamForGraphReplay() has
    // woken the worker and entered WaitUntilIdle() behind `gate_snapshot`.
    ASSERT_THAT(pre_gate_ref->GetMaterializationFuture().Await(), IsOk());
    ASSERT_FALSE(queued_flush_done.HasBeenNotified());
    EXPECT_THAT(FlushStreamForGraphReplay(kDeviceIndex, kStreamId), IsOk());
    EXPECT_FALSE(queued_flush_done.HasBeenNotified());

    // 4. Call ShutDownMaterializationState().
    ShutDownMaterializationState();
    queued_flush_done.WaitForNotification();
    EXPECT_THAT(queued_flush_status,
                StatusIs(error::kCancelled, HasSubstr("shutting down")));
  }
  EXPECT_THAT(FlushStreamForGraphReplay(kDeviceIndex, kStreamId),
              StatusIs(error::kCancelled, HasSubstr("shutting down")));

  // Clean up backend to avoid impacting other tests in the same process.
  PjrtBackend::GetInstance().Shutdown();
}

}  // namespace
}  // namespace torch_tpu
