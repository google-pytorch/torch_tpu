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

#include <cstdint>
#include <optional>
#include <thread>  // NOLINT(build/c++11)
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/strings/str_cat.h"
#include "csrc/common/error_utils.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

DeviceStreamId NewNonDefaultStream() {
  return DeviceStreamId{.device_index = 0,
                        .stream_id = NextStreamId(/*device_index=*/0)};
}

void EndCapture(const DeviceStreamId stream) {
  EndStreamGraphCapture(stream.device_index, stream.stream_id);
  EndActiveGraphCapture();
}

TEST(GraphCaptureStateTest, NoCaptureActiveByDefault) {
  EXPECT_FALSE(IsGraphCaptureActive());
  EXPECT_FALSE(GetActiveGraphCaptureStream().has_value());
  EXPECT_FALSE(GetActiveGraphCaptureId().has_value());
  EXPECT_TRUE(GetActiveGraphCaptureError().ok());

  const absl::Status error = TT_ERROR(error::kInternal) << "unrelated error";
  EXPECT_EQ(InvalidateActiveGraphCapture(error), error);
  EXPECT_TRUE(GetActiveGraphCaptureError().ok());
}

TEST(GraphCaptureStateTest, AllowsOnlyOneActiveCaptureProcessWide) {
  const DeviceStreamId stream = NewNonDefaultStream();
  const DeviceStreamId other_stream = NewNonDefaultStream();

  // Default stream and invalid device cannot start capture.
  EXPECT_FALSE(TryBeginActiveGraphCapture({.device_index = 0, .stream_id = 0})
                   .has_value());
  EXPECT_FALSE(TryBeginActiveGraphCapture({.device_index = -1, .stream_id = 1})
                   .has_value());

  const std::optional<uint64_t> first_id = TryBeginActiveGraphCapture(stream);
  ASSERT_TRUE(first_id.has_value());
  absl::Cleanup end_capture = [stream] { EndCapture(stream); };

  EXPECT_TRUE(IsGraphCaptureActive());
  EXPECT_EQ(GetActiveGraphCaptureId(), first_id);
  const std::optional<DeviceStreamId> active_stream =
      GetActiveGraphCaptureStream();
  ASSERT_TRUE(active_stream.has_value());
  EXPECT_EQ(active_stream->device_index, stream.device_index);
  EXPECT_EQ(active_stream->stream_id, stream.stream_id);

  // Starting a second capture on another stream or thread fails while active.
  EXPECT_FALSE(TryBeginActiveGraphCapture(other_stream).has_value());
  std::thread([other_stream] {
    EXPECT_TRUE(IsGraphCaptureActive());
    EXPECT_FALSE(TryBeginActiveGraphCapture(other_stream).has_value());
  }).join();

  std::move(end_capture).Invoke();
  EXPECT_FALSE(IsGraphCaptureActive());

  // Sequential captures receive strictly increasing IDs.
  const std::optional<uint64_t> second_id =
      TryBeginActiveGraphCapture(other_stream);
  ASSERT_TRUE(second_id.has_value());
  EXPECT_GT(*second_id, *first_id);
  EndCapture(other_stream);
}

TEST(GraphCaptureStateTest, InvalidationIgnoresOkAndKeepsFirstError) {
  const DeviceStreamId stream = NewNonDefaultStream();
  ASSERT_TRUE(TryBeginActiveGraphCapture(stream).has_value());
  absl::Cleanup end_capture = [stream] { EndCapture(stream); };

  EXPECT_TRUE(InvalidateActiveGraphCapture(absl::OkStatus()).ok());
  EXPECT_TRUE(GetActiveGraphCaptureError().ok());

  const absl::Status first_error = TT_ERROR(error::kInternal) << "first";
  const absl::Status second_error = TT_ERROR(error::kInternal) << "second";
  EXPECT_EQ(InvalidateActiveGraphCapture(first_error), first_error);
  EXPECT_EQ(InvalidateActiveGraphCapture(second_error), second_error);

  // An invalidated capture stays active until it ends.
  EXPECT_TRUE(IsGraphCaptureActive());
  EXPECT_TRUE(IsStreamCapturing(stream.device_index, stream.stream_id));
  EXPECT_EQ(GetActiveGraphCaptureError(), first_error);

  std::move(end_capture).Invoke();
  EXPECT_FALSE(IsGraphCaptureActive());
  EXPECT_TRUE(GetActiveGraphCaptureError().ok());
}

TEST(GraphCaptureStateTest, ForgetsCaptureClearedViaClearAllStreams) {
  const DeviceStreamId stream = NewNonDefaultStream();
  ASSERT_TRUE(TryBeginActiveGraphCapture(stream).has_value());
  (void)InvalidateActiveGraphCapture(TT_ERROR(error::kInternal) << "failed");

  ClearAllStreams();
  EXPECT_FALSE(IsGraphCaptureActive());
  EXPECT_FALSE(GetActiveGraphCaptureStream().has_value());
  EXPECT_FALSE(GetActiveGraphCaptureId().has_value());
  EXPECT_TRUE(GetActiveGraphCaptureError().ok());

  // A new capture can begin cleanly after ClearAllStreams().
  const DeviceStreamId fresh_stream = NewNonDefaultStream();
  ASSERT_TRUE(TryBeginActiveGraphCapture(fresh_stream).has_value());
  EndCapture(fresh_stream);
}

TEST(GraphCaptureStateTest,
     PreservesErrorAfterEndStreamCaptureAndDrainCapturedDeviceWork) {
  {
    const DeviceStreamId stream = NewNonDefaultStream();
    const std::optional<uint64_t> capture_id =
        TryBeginActiveGraphCapture(stream);
    ASSERT_TRUE(capture_id.has_value());
    const absl::Cleanup end_capture = [] { EndActiveGraphCapture(); };

    const absl::Status error = TT_ERROR(error::kInternal) << "capture failed";
    EXPECT_EQ(InvalidateActiveGraphCapture(error), error);

    EndStreamGraphCapture(stream.device_index, stream.stream_id);
    EXPECT_TRUE(IsGraphCaptureActive());
    EXPECT_EQ(GetActiveGraphCaptureId(), capture_id);
    EXPECT_EQ(GetActiveGraphCaptureError(), error);
  }
  EXPECT_FALSE(IsGraphCaptureActive());
  EXPECT_TRUE(GetActiveGraphCaptureError().ok());

  {
    const DeviceStreamId stream = NewNonDefaultStream();
    const std::optional<uint64_t> capture_id =
        TryBeginActiveGraphCapture(stream);
    ASSERT_TRUE(capture_id.has_value());
    const absl::Cleanup end_capture = [] { EndActiveGraphCapture(); };

    const absl::Status error = TT_ERROR(error::kFailedPrecondition)
                               << "drain before error check";
    EXPECT_EQ(InvalidateActiveGraphCapture(error), error);

    EXPECT_EQ(DrainCapturedDeviceWork(stream.device_index).size(), 1);
    EXPECT_TRUE(IsGraphCaptureActive());
    EXPECT_EQ(GetActiveGraphCaptureId(), capture_id);
    EXPECT_EQ(GetActiveGraphCaptureError(), error);
  }
  EXPECT_FALSE(IsGraphCaptureActive());
  EXPECT_TRUE(GetActiveGraphCaptureError().ok());
}

TEST(GraphCaptureStateTest, ValidatesTheCaptureStream) {
  using absl_testing::IsOk;
  using absl_testing::StatusIs;
  using testing::AllOf;
  using testing::HasSubstr;

  const DeviceStreamId capture_stream = NewNonDefaultStream();
  ASSERT_TRUE(TryBeginActiveGraphCapture(capture_stream).has_value());
  const absl::Cleanup end_capture = [capture_stream] {
    EndCapture(capture_stream);
  };
  EXPECT_THAT(ValidateGraphCaptureStream(capture_stream, capture_stream),
              IsOk());

  const StreamId forked_stream_id = NextStreamId(/*device_index=*/0);
  const DeviceStreamId secondary_stream{.device_index = 0,
                                        .stream_id = forked_stream_id};
  const absl::Status other_stream_status =
      ValidateGraphCaptureStream(capture_stream, secondary_stream);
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
  EXPECT_THAT(ValidateGraphCaptureStream(capture_stream, secondary_stream),
              IsOk());

  const absl::Status other_device_status = ValidateGraphCaptureStream(
      capture_stream,
      DeviceStreamId{.device_index = 1, .stream_id = capture_stream.stream_id});
  EXPECT_THAT(other_device_status,
              StatusIs(error::kFailedPrecondition,
                       HasSubstr(absl::StrCat(
                           "but an operation ran on device 1, stream ",
                           capture_stream.stream_id))));
}

TEST(GraphCaptureStateTest, AllowsHostSyncValidationAndDebugChecks) {
  const EagerMode prev_mode = GetEagerMode();
  const absl::Cleanup restore_mode = [prev_mode] { SetEagerMode(prev_mode); };

  SetEagerMode(EagerMode::kDeferAndFuse);
  EXPECT_TRUE(AllowsHostSyncValidation());
  EXPECT_EQ(ShouldRunHostDebugChecks(), GetEnableDebugChecks());

  SetEagerMode(EagerMode::kInternalCompileFxGraph);
  EXPECT_FALSE(AllowsHostSyncValidation());
  EXPECT_FALSE(ShouldRunHostDebugChecks());

  SetEagerMode(EagerMode::kInternalDeferAll);
  EXPECT_FALSE(AllowsHostSyncValidation());
  EXPECT_FALSE(ShouldRunHostDebugChecks());

  SetEagerMode(EagerMode::kDeferNeverAndLaunchBlocking);
  EXPECT_TRUE(AllowsHostSyncValidation());
  EXPECT_EQ(ShouldRunHostDebugChecks(), GetEnableDebugChecks());

  const DeviceStreamId stream = NewNonDefaultStream();
  ASSERT_TRUE(TryBeginActiveGraphCapture(stream).has_value());
  const absl::Cleanup end_capture = [stream] { EndCapture(stream); };

  EXPECT_FALSE(AllowsHostSyncValidation());
  EXPECT_FALSE(ShouldRunHostDebugChecks());

  // Capture suppression is process-wide across threads.
  bool other_thread_allows = true;
  bool other_thread_debug = true;
  std::thread other([&other_thread_allows, &other_thread_debug] {
    other_thread_allows = AllowsHostSyncValidation();
    other_thread_debug = ShouldRunHostDebugChecks();
  });
  other.join();
  EXPECT_FALSE(other_thread_allows);
  EXPECT_FALSE(other_thread_debug);
}

struct ClearHookRecord {
  int calls = 0;
  std::optional<uint64_t> last_capture_id;
};

ClearHookRecord& FirstClearHookRecord() {
  static ClearHookRecord record;
  return record;
}

ClearHookRecord& SecondClearHookRecord() {
  static ClearHookRecord record;
  return record;
}

void RecordFirstClearHook(const std::optional<uint64_t> capture_id) {
  ++FirstClearHookRecord().calls;
  FirstClearHookRecord().last_capture_id = capture_id;
}

void RecordSecondClearHook(const std::optional<uint64_t> capture_id) {
  ++SecondClearHookRecord().calls;
  SecondClearHookRecord().last_capture_id = capture_id;
}

TEST(GraphCaptureStateTest, ClearHooksDeduplicateAndReceiveClearedCaptureId) {
  FirstClearHookRecord() = {};
  SecondClearHookRecord() = {};

  internal::RegisterGraphCaptureClearHook(nullptr);
  internal::RegisterGraphCaptureClearHook(&RecordFirstClearHook);
  internal::RegisterGraphCaptureClearHook(&RecordFirstClearHook);
  internal::RegisterGraphCaptureClearHook(&RecordSecondClearHook);

  ClearAllStreams();
  EXPECT_EQ(FirstClearHookRecord().calls, 1);
  EXPECT_EQ(FirstClearHookRecord().last_capture_id, std::nullopt);
  EXPECT_EQ(SecondClearHookRecord().calls, 1);
  EXPECT_EQ(SecondClearHookRecord().last_capture_id, std::nullopt);

  const DeviceStreamId stream = NewNonDefaultStream();
  const std::optional<uint64_t> capture_id = TryBeginActiveGraphCapture(stream);
  ASSERT_TRUE(capture_id.has_value());

  ClearAllStreams();
  EXPECT_EQ(FirstClearHookRecord().calls, 2);
  EXPECT_EQ(FirstClearHookRecord().last_capture_id, capture_id);
  EXPECT_EQ(SecondClearHookRecord().calls, 2);
  EXPECT_EQ(SecondClearHookRecord().last_capture_id, capture_id);
}

}  // namespace
}  // namespace torch_tpu
