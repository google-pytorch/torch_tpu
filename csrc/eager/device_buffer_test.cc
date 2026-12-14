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

#include "csrc/eager/device_buffer.h"

#include <cstdint>
#include <optional>
#include <utility>

#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "csrc/common/dimension_types.h"
#include "csrc/common/shape.h"
#include "csrc/common/status_test_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "stablehlo/integrations/cpp/builder/AttrTypeBuilderUtil.h"
#include "xla/future.h"

namespace torch_tpu {
namespace {

using absl_testing::StatusIs;
using testing::HasSubstr;

TEST(DeviceBufferRefTest, WeakTest) {
  // Creates a DeviceBufferRef.
  std::optional<DeviceBufferRef> keepalive;
  TT_ASSERT_OK_AND_ASSIGN(
      keepalive, DeviceBufferList::CreatePlaceholder(Dimensions({2, 3}),
                                                     mlir::ElementType::F32));
  ASSERT_TRUE(keepalive.has_value());

  const DeviceBufferList* const list_addr =
      keepalive->device_buffer_list().get();
  const int64_t index = keepalive->index();

  // Make a weak reference to it.
  DeviceBufferRef::Weak weak = keepalive->weak();

  {
    // Check that we can recover the original DeviceBufferRef while it exists.
    EXPECT_FALSE(weak.expired());
    std::optional<DeviceBufferRef> recovered = weak.lock();
    ASSERT_TRUE(recovered.has_value());
    EXPECT_EQ(recovered->device_buffer_list().get(), list_addr);
    EXPECT_EQ(recovered->index(), index);
  }

  // The original DeviceBufferRef is dropped.
  keepalive.reset();

  // Check that the weak reference is now empty.
  EXPECT_TRUE(weak.expired());
  std::optional<DeviceBufferRef> recovered = weak.lock();
  EXPECT_FALSE(recovered.has_value());
}

TEST(DeviceBufferRefTest, PinnedDeviceBufferRefTracksLiveDataPtrs) {
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef ref,
      DeviceBufferList::CreatePendingExecution(
          Shape(Dimensions({4}), mlir::ElementType::F32), /*device_index=*/0,
          /*stream_id=*/0));
  EXPECT_EQ(ref.live_data_ptrs(), 0);
  {
    PinnedDeviceBufferRef pin1(ref);
    EXPECT_EQ(ref.live_data_ptrs(), 1);
    PinnedDeviceBufferRef pin2(pin1);
    EXPECT_EQ(ref.live_data_ptrs(), 2);
    PinnedDeviceBufferRef pin3(std::move(pin2));
    EXPECT_EQ(ref.live_data_ptrs(), 2);
    EXPECT_EQ(pin3.get(), ref);
  }
  EXPECT_EQ(ref.live_data_ptrs(), 0);
}

TEST(DeviceBufferRefTest,
     WrapXlaErrorFutureRetainsKeepaliveUntilErrorResolves) {
  std::optional<DeviceBufferRef> ref;
  TT_ASSERT_OK_AND_ASSIGN(ref,
                          DeviceBufferList::CreatePendingExecution(
                              Shape(Dimensions({4}), mlir::ElementType::F32),
                              /*device_index=*/0, /*stream_id=*/0));
  const DeviceBufferRef::Weak weak = ref->weak();

  auto [promise, future] = xla::MakePromise<void>();
  xla::Future<void> wrapped = WrapXlaErrorFuture(future, "while wrapping error",
                                                 ref->device_buffer_list());
  EXPECT_FALSE(wrapped.IsKnownReady());

  // Settle the pending materialization future before dropping `ref` so only
  // `WrapXlaErrorFuture`'s keepalive keeps the list alive while `future` is
  // pending.
  ref->device_buffer_list()->SetAsError(
      absl::Status(absl::StatusCode::kCancelled,  // STATUS_CODE_OK
                   "test cleanup"));
  ref.reset();
  EXPECT_FALSE(weak.expired());

  bool expired_before_completion_callback = false;
  wrapped.OnReady(
      [&expired_before_completion_callback, &weak](const absl::Status&) {
        expired_before_completion_callback = weak.expired();
      });
  promise.Set(absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                           "async in-place failure"));
  EXPECT_TRUE(expired_before_completion_callback);
  EXPECT_THAT(wrapped.Await(),
              StatusIs(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                       HasSubstr("async in-place failure")));
  EXPECT_TRUE(weak.expired());

  // Default null keepalive also wraps without requiring a keepalive object.
  auto [null_promise, null_future] = xla::MakePromise<void>();
  null_promise.Set(absl::Status(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                                "null keepalive failure"));
  EXPECT_THAT(WrapXlaErrorFuture(null_future, "without keepalive").Await(),
              StatusIs(absl::StatusCode::kInternal,  // STATUS_CODE_OK
                       HasSubstr("null keepalive failure")));
}

TEST(DeviceBufferRefDeathTest, RecordInPlaceWriteRejectsInvalidFuture) {
  TT_ASSERT_OK_AND_ASSIGN(
      DeviceBufferRef ref,
      DeviceBufferList::CreatePendingExecution(
          Shape(Dimensions({4}), mlir::ElementType::F32), /*device_index=*/0,
          /*stream_id=*/0));
  EXPECT_DEATH(ref.RecordInPlaceWrite(xla::Future<void>()),
               "requires a valid ready future");
}

}  // namespace
}  // namespace torch_tpu
