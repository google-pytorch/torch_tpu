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

#include "csrc/eager/tpu_hooks.h"

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "c10/util/Exception.h"
#include "csrc/common/device_type.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/eager/events_queue.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"

namespace torch_tpu {
namespace {

using ::testing::HasSubstr;

class TpuHooksTest : public testing::Test {
 protected:
  static void SetUpTestSuite() { ASSERT_EQ(AddTpuHooks(), absl::OkStatus()); }

  void SetUp() override { ClearAllStreams(); }
};

TEST_F(TpuHooksTest, RecordPreservesPreviousEventWhenMaterializeStreamFails) {
  const c10::impl::DeviceGuardImplInterface* const impl =
      c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
  ASSERT_NE(impl, nullptr);

  const c10::Device device(GetPrivateUse1DeviceType(), /*index=*/0);
  const c10::Stream stream(c10::Stream::DEFAULT, device);
  void* event = nullptr;
  const absl::Cleanup destroy_event = [impl, &event,
                                       device_index = device.index()] {
    if (event != nullptr) {
      impl->destroyEvent(event, device_index);
    }
  };

  impl->record(&event, stream, device.index(), c10::EventFlag::PYTORCH_DEFAULT);
  ASSERT_NE(event, nullptr);
  const void* const original_event = event;
  EXPECT_TRUE(impl->queryEvent(event));

  const EagerMode original_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalCompileFxGraph);
  const absl::Cleanup restore_mode = [original_mode] {
    SetEagerMode(original_mode);
  };

  try {
    impl->record(&event, stream, device.index(),
                 c10::EventFlag::PYTORCH_DEFAULT);
    FAIL() << "expected record() to fail during FX trace";
  } catch (const c10::Error& e) {
    EXPECT_THAT(e.msg(),
                HasSubstr("cannot record EventSnapshot during an FX trace"));
  }

  // The failed re-record must leave the previous EventSnapshot intact and live.
  EXPECT_EQ(event, original_event);
  EXPECT_TRUE(impl->queryEvent(event));
  impl->synchronizeEvent(event);
}

TEST_F(TpuHooksTest,
       RecordLeavesUnrecordedEventNullWhenMaterializeStreamFails) {
  const c10::impl::DeviceGuardImplInterface* const impl =
      c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
  ASSERT_NE(impl, nullptr);

  const c10::Device device(GetPrivateUse1DeviceType(), /*index=*/0);
  const c10::Stream stream(c10::Stream::DEFAULT, device);
  void* event = nullptr;

  const EagerMode original_mode = GetEagerMode();
  SetEagerMode(EagerMode::kInternalCompileFxGraph);
  const absl::Cleanup restore_mode = [original_mode] {
    SetEagerMode(original_mode);
  };

  try {
    impl->record(&event, stream, device.index(),
                 c10::EventFlag::PYTORCH_DEFAULT);
    FAIL() << "expected record() to fail during FX trace";
  } catch (const c10::Error& e) {
    EXPECT_THAT(e.msg(),
                HasSubstr("cannot record EventSnapshot during an FX trace"));
  }

  EXPECT_EQ(event, nullptr);
}

TEST_F(TpuHooksTest, ReRecordReplacesPreviousEventOnSuccess) {
  const c10::impl::DeviceGuardImplInterface* const impl =
      c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
  ASSERT_NE(impl, nullptr);

  const c10::Device device(GetPrivateUse1DeviceType(), /*index=*/0);
  const c10::Stream stream(c10::Stream::DEFAULT, device);
  void* event = nullptr;
  const absl::Cleanup destroy_event = [impl, &event,
                                       device_index = device.index()] {
    if (event != nullptr) {
      impl->destroyEvent(event, device_index);
    }
  };

  impl->record(&event, stream, device.index(), c10::EventFlag::PYTORCH_DEFAULT);
  ASSERT_NE(event, nullptr);
  const void* const first_event = event;
  impl->record(&event, stream, device.index(), c10::EventFlag::PYTORCH_DEFAULT);
  ASSERT_NE(event, nullptr);
  EXPECT_NE(event, first_event);
  EXPECT_TRUE(impl->queryEvent(event));
  impl->synchronizeEvent(event);
}

}  // namespace
}  // namespace torch_tpu
