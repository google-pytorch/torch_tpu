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

#include <initializer_list>
#include <utility>

#include "absl/cleanup/cleanup.h"
#include "absl/status/status.h"
#include "c10/core/Device.h"
#include "c10/core/Stream.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "c10/util/Exception.h"
#include "csrc/common/device_type.h"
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

TEST_F(TpuHooksTest, NullEventBlockQuerySynchronizeAreNoOps) {
  const c10::impl::DeviceGuardImplInterface* const impl =
      c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
  ASSERT_NE(impl, nullptr);

  const c10::Device device(GetPrivateUse1DeviceType(), /*index=*/0);
  const c10::Stream stream(c10::Stream::DEFAULT, device);

  impl->block(nullptr, stream);
  EXPECT_TRUE(impl->queryEvent(nullptr));
  impl->synchronizeEvent(nullptr);
  impl->destroyEvent(nullptr, device.index());
}

TEST_F(TpuHooksTest, NullEventElapsedTimeThrows) {
  const c10::impl::DeviceGuardImplInterface* const impl =
      c10::impl::getDeviceGuardImpl(GetPrivateUse1DeviceType());
  ASSERT_NE(impl, nullptr);

  const c10::Device device(GetPrivateUse1DeviceType(), /*index=*/0);
  const c10::Stream stream(c10::Stream::DEFAULT, device);
  void* recorded = nullptr;
  const absl::Cleanup destroy_event = [impl, &recorded,
                                       device_index = device.index()] {
    if (recorded != nullptr) {
      impl->destroyEvent(recorded, device_index);
    }
  };
  impl->record(&recorded, stream, device.index(),
               c10::EventFlag::PYTORCH_DEFAULT);
  ASSERT_NE(recorded, nullptr);

  for (const auto& [first, second] :
       std::initializer_list<std::pair<void*, void*>>{
           {nullptr, nullptr},
           {recorded, nullptr},
           {nullptr, recorded},
       }) {
    SCOPED_TRACE(testing::Message()
                 << "first=" << first << ", second=" << second);
    try {
      (void)impl->elapsedTime(first, second, device.index());
      FAIL() << "expected elapsedTime() to fail on a null event";
    } catch (const c10::Error& e) {
      EXPECT_THAT(
          e.msg(),
          HasSubstr(
              "both events must be recorded before calculating elapsed time"));
    }
  }
}

}  // namespace
}  // namespace torch_tpu
