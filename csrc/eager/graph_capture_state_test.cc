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

#include "csrc/eager/graph_capture_state.h"

#include <optional>
#include <thread>  // NOLINT(build/c++11)
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "csrc/common/error_utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/events_queue.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

// Reserves the given stream for a graph capture and begins the capture, as
// TpuGraphImpl::capture_begin() does.
bool TryBeginStreamGraphCapture(const DeviceIndex device_index,
                                const StreamId stream_id) {
  if (!TryReserveStreamGraphCapture(device_index, stream_id)) {
    return false;
  }
  ActivateStreamGraphCapture(device_index, stream_id);
  return true;
}
// Begins a graph capture on a new stream of device 0 on the current thread,
// and returns the stream.
DeviceStreamId BeginCaptureOnNewStream() {
  const DeviceStreamId stream{.device_index = 0,
                              .stream_id = NextStreamId(/*device_index=*/0)};
  EXPECT_TRUE(
      TryBeginStreamGraphCapture(stream.device_index, stream.stream_id));
  SetCurrentThreadGraphCaptureStream(stream);
  return stream;
}

// Ends the graph capture on `stream`, and clears the index.
void EndCapture(const DeviceStreamId stream) {
  EndStreamGraphCapture(stream.device_index, stream.stream_id);
  ClearCurrentThreadGraphCaptureStream();
}

TEST(GraphCaptureStateTest, ThreadsCaptureNoGraphByDefault) {
  EXPECT_FALSE(IsCurrentThreadCapturingGraph());
  EXPECT_FALSE(GetCurrentThreadGraphCaptureStream().has_value());

  const absl::Status error = TT_ERROR(error::kInternal) << "unrelated error";
  EXPECT_EQ(InvalidateCurrentThreadGraphCapture(error), error);
}

TEST(GraphCaptureStateTest, TracksTheCaptureOfTheCurrentThread) {
  const DeviceStreamId stream = BeginCaptureOnNewStream();
  const absl::Cleanup end_capture = [stream] { EndCapture(stream); };

  EXPECT_TRUE(IsCurrentThreadCapturingGraph());
  const std::optional<DeviceStreamId> capture_stream =
      GetCurrentThreadGraphCaptureStream();
  ASSERT_TRUE(capture_stream.has_value());
  EXPECT_EQ(capture_stream->device_index, stream.device_index);
  EXPECT_EQ(capture_stream->stream_id, stream.stream_id);

  // Other threads do not own the capture, even if they record its stream.
  std::thread other_thread([stream] {
    EXPECT_FALSE(IsCurrentThreadCapturingGraph());
    SetCurrentThreadGraphCaptureStream(stream);
    EXPECT_FALSE(IsCurrentThreadCapturingGraph());
    EXPECT_FALSE(
        IsStreamCapturedByCurrentThread(stream.device_index, stream.stream_id));
  });
  other_thread.join();
  EXPECT_TRUE(IsCurrentThreadCapturingGraph());
}

TEST(GraphCaptureStateTest, InvalidationKeepsTheFirstErrorUntilCaptureEnds) {
  const DeviceStreamId stream = BeginCaptureOnNewStream();
  absl::Cleanup end_capture = [stream] { EndCapture(stream); };

  const absl::Status first_error = TT_ERROR(error::kInternal) << "first";
  const absl::Status second_error = TT_ERROR(error::kInternal) << "second";
  EXPECT_EQ(InvalidateCurrentThreadGraphCapture(first_error), first_error);
  EXPECT_EQ(InvalidateCurrentThreadGraphCapture(second_error), second_error);

  // An invalidated capture is still in progress until it ends.
  EXPECT_TRUE(IsCurrentThreadCapturingGraph());
  EXPECT_TRUE(IsStreamCapturing(stream.device_index, stream.stream_id));
  EXPECT_EQ(GetStreamGraphCaptureError(stream.device_index, stream.stream_id),
            first_error);

  std::move(end_capture).Invoke();
  EXPECT_FALSE(IsCurrentThreadCapturingGraph());
  EXPECT_TRUE(
      GetStreamGraphCaptureError(stream.device_index, stream.stream_id).ok());
}

TEST(GraphCaptureStateTest, ForgetsCapturesThatEnded) {
  const DeviceStreamId stream = BeginCaptureOnNewStream();
  EndStreamGraphCapture(stream.device_index, stream.stream_id);

  // The index is cleared lazily once the capture of its stream has ended.
  EXPECT_FALSE(IsCurrentThreadCapturingGraph());
  EXPECT_FALSE(GetCurrentThreadGraphCaptureStream().has_value());

  // A new capture on the same stream by another thread does not make the
  // current thread an owner again.
  std::thread other_thread([stream] {
    ASSERT_TRUE(
        TryBeginStreamGraphCapture(stream.device_index, stream.stream_id));
  });
  other_thread.join();
  SetCurrentThreadGraphCaptureStream(stream);
  EXPECT_FALSE(IsCurrentThreadCapturingGraph());
  EndCapture(stream);
}

TEST(GraphCaptureStateTest, ValidatesTheCaptureStream) {
  using absl_testing::IsOk;
  using absl_testing::StatusIs;
  using testing::AllOf;
  using testing::HasSubstr;

  const DeviceStreamId capture_stream = BeginCaptureOnNewStream();
  const absl::Cleanup end_capture = [capture_stream] {
    EndCapture(capture_stream);
  };
  EXPECT_THAT(ValidateGraphCaptureStream(capture_stream, capture_stream),
              IsOk());

  const StreamId forked_stream_id = NextStreamId(/*device_index=*/0);
  const DeviceStreamId uncaptured_stream{.device_index = 0,
                                         .stream_id = forked_stream_id};
  const absl::Status other_stream_status =
      ValidateGraphCaptureStream(capture_stream, uncaptured_stream);
  EXPECT_THAT(
      other_stream_status,
      StatusIs(error::kFailedPrecondition,
               AllOf(HasSubstr("operations captured into a graph must run on "
                               "the stream the capture began on"),
                     HasSubstr("or a stream forked from it"))));

  ASSERT_TRUE(TryBeginStreamGraphCapture(/*device_index=*/0, forked_stream_id));
  const absl::Cleanup end_forked = [forked_stream_id] {
    EndStreamGraphCapture(/*device_index=*/0, forked_stream_id);
  };
  EXPECT_THAT(ValidateGraphCaptureStream(capture_stream, uncaptured_stream),
              IsOk());

  const absl::Status other_device_status = ValidateGraphCaptureStream(
      capture_stream,
      DeviceStreamId{.device_index = 1, .stream_id = capture_stream.stream_id});
  EXPECT_THAT(other_device_status,
              StatusIs(error::kFailedPrecondition,
                       HasSubstr("but an operation ran on device 1")));
}

struct OrphanCallbackState {
  int call_count = 0;
  bool test_reentrancy = false;
  bool reentered_called = false;
};

OrphanCallbackState& GetOrphanCallbackState() {
  static OrphanCallbackState state;
  return state;
}

void TestEndOrphanedCaptures() {
  OrphanCallbackState& state = GetOrphanCallbackState();
  ++state.call_count;
  if (state.test_reentrancy) {
    const int before_reenter = state.call_count;
    MaybeEndOrphanedGraphCaptures();
    state.reentered_called = (state.call_count > before_reenter);
  }
  RemoveOrphanedGraphCapture();
}

TEST(GraphCaptureStateTest, OrphanedCaptureCounterSkipsAndReentrancyGuard) {
  OrphanCallbackState& state = GetOrphanCallbackState();
  state = OrphanCallbackState{};

  EXPECT_FALSE(HasOrphanedGraphCaptures());
  MaybeEndOrphanedGraphCaptures();
  EXPECT_EQ(state.call_count, 0);

  // While the current thread is capturing a graph,
  // MaybeEndOrphanedGraphCaptures must skip ending orphaned captures.
  const DeviceStreamId stream = BeginCaptureOnNewStream();
  absl::Cleanup end_capture = [stream] { EndCapture(stream); };
  AddOrphanedGraphCapture(&TestEndOrphanedCaptures);
  absl::Cleanup drain_orphans = [] {
    while (HasOrphanedGraphCaptures()) {
      RemoveOrphanedGraphCapture();
    }
  };
  EXPECT_TRUE(HasOrphanedGraphCaptures());

  MaybeEndOrphanedGraphCaptures();
  EXPECT_EQ(state.call_count, 0);
  EXPECT_TRUE(HasOrphanedGraphCaptures());

  // Ending capture lets MaybeEndOrphanedGraphCaptures invoke the callback, and
  // reentrancy inside the callback is ignored.
  std::move(end_capture).Invoke();
  state.test_reentrancy = true;
  MaybeEndOrphanedGraphCaptures();
  EXPECT_EQ(state.call_count, 1);
  EXPECT_FALSE(state.reentered_called);
  EXPECT_FALSE(HasOrphanedGraphCaptures());

  // Adding two orphans requires two removals to clear HasOrphanedGraphCaptures.
  state.test_reentrancy = false;
  AddOrphanedGraphCapture(&TestEndOrphanedCaptures);
  AddOrphanedGraphCapture(&TestEndOrphanedCaptures);
  EXPECT_TRUE(HasOrphanedGraphCaptures());
  MaybeEndOrphanedGraphCaptures();
  EXPECT_EQ(state.call_count, 2);
  EXPECT_TRUE(HasOrphanedGraphCaptures());
  MaybeEndOrphanedGraphCaptures();
  EXPECT_EQ(state.call_count, 3);
  EXPECT_FALSE(HasOrphanedGraphCaptures());
}

}  // namespace
}  // namespace torch_tpu
