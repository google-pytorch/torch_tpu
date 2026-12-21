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

#include "csrc/pjrt/pjrt_state.h"

#include <cstdint>
#include <cstdlib>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/log/absl_check.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/synchronization/notification.h"
#include "absl/time/time.h"
#include "absl/types/span.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/environment.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/thread_pool.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/future.h"
#include "xla/layout.h"
#include "xla/layout_util.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::Return;

// A client whose only working method is a mocked `GetDefaultLayout()`.
class FakePjRtClient : public xla::PjRtClient {
 public:
  MOCK_METHOD(absl::StatusOr<xla::Layout>, GetDefaultLayout,
              (xla::PrimitiveType element_type, absl::Span<const int64_t> dims),
              (override));

  int process_index() const override { return 0; }
  int device_count() const override { return 0; }
  int addressable_device_count() const override { return 0; }
  absl::Span<xla::PjRtDevice* const> devices() const override { return {}; }
  absl::Span<xla::PjRtDevice* const> addressable_devices() const override {
    return {};
  }
  absl::Span<xla::PjRtMemorySpace* const> memory_spaces() const override {
    return {};
  }
  xla::PjRtPlatformId platform_id() const override { return 0; }
  std::string_view platform_name() const override { return "fake"; }
  std::string_view platform_version() const override { return "fake"; }
};

xla::Layout RowMajor() { return xla::LayoutUtil::MakeLayout({1, 0}); }
xla::Layout ColumnMajor() { return xla::LayoutUtil::MakeLayout({0, 1}); }

TEST(DefaultLayoutCacheTest, ReturnsClientDefaultLayout) {
  FakePjRtClient client;
  EXPECT_CALL(client, GetDefaultLayout(xla::BF16, ElementsAre(16, 128)))
      .WillOnce(Return(ColumnMajor()));
  DefaultLayoutCache cache;

  EXPECT_THAT(cache.Get(client, xla::BF16, {16, 128}),
              IsOkAndHolds(ColumnMajor()));
}

TEST(DefaultLayoutCacheTest, QueriesClientOncePerKey) {
  FakePjRtClient client;
  EXPECT_CALL(client, GetDefaultLayout(xla::BF16, ElementsAre(16, 128)))
      .WillOnce(Return(ColumnMajor()));
  DefaultLayoutCache cache;

  EXPECT_THAT(cache.Get(client, xla::BF16, {16, 128}),
              IsOkAndHolds(ColumnMajor()));
  EXPECT_THAT(cache.Get(client, xla::BF16, {16, 128}),
              IsOkAndHolds(ColumnMajor()));
}

TEST(DefaultLayoutCacheTest, KeysByElementTypeAndDims) {
  FakePjRtClient client;
  EXPECT_CALL(client, GetDefaultLayout(xla::BF16, ElementsAre(16, 128)))
      .WillOnce(Return(ColumnMajor()));
  EXPECT_CALL(client, GetDefaultLayout(xla::F32, ElementsAre(16, 128)))
      .WillOnce(Return(RowMajor()));
  EXPECT_CALL(client, GetDefaultLayout(xla::BF16, ElementsAre(128, 16)))
      .WillOnce(Return(RowMajor()));
  DefaultLayoutCache cache;

  EXPECT_THAT(cache.Get(client, xla::BF16, {16, 128}),
              IsOkAndHolds(ColumnMajor()));
  EXPECT_THAT(cache.Get(client, xla::F32, {16, 128}), IsOkAndHolds(RowMajor()));
  EXPECT_THAT(cache.Get(client, xla::BF16, {128, 16}),
              IsOkAndHolds(RowMajor()));
  EXPECT_THAT(cache.Get(client, xla::BF16, {16, 128}),
              IsOkAndHolds(ColumnMajor()));
}

TEST(DefaultLayoutCacheTest, DoesNotCacheErrors) {
  FakePjRtClient client;
  const absl::Status not_ready = TT_ERROR(error::kUnavailable) << "not ready";
  EXPECT_CALL(client, GetDefaultLayout(xla::BF16, ElementsAre(16, 128)))
      .WillOnce(Return(not_ready))
      .WillOnce(Return(ColumnMajor()));
  DefaultLayoutCache cache;

  EXPECT_THAT(cache.Get(client, xla::BF16, {16, 128}),
              StatusIs(error::kUnavailable));
  EXPECT_THAT(cache.Get(client, xla::BF16, {16, 128}),
              IsOkAndHolds(ColumnMajor()));
}

TEST(DefaultLayoutCacheTest, ClearDropsCachedLayouts) {
  FakePjRtClient old_client;
  FakePjRtClient new_client;
  EXPECT_CALL(old_client, GetDefaultLayout(xla::BF16, ElementsAre(16, 128)))
      .WillOnce(Return(ColumnMajor()));
  EXPECT_CALL(new_client, GetDefaultLayout(xla::BF16, ElementsAre(16, 128)))
      .WillOnce(Return(RowMajor()));
  DefaultLayoutCache cache;

  EXPECT_THAT(cache.Get(old_client, xla::BF16, {16, 128}),
              IsOkAndHolds(ColumnMajor()));
  cache.Clear();
  EXPECT_THAT(cache.Get(new_client, xla::BF16, {16, 128}),
              IsOkAndHolds(RowMajor()));
}

TEST(DefaultLayoutCacheTest, ClearsWhenFull) {
  FakePjRtClient client;
  EXPECT_CALL(client, GetDefaultLayout(xla::BF16, ElementsAre(1)))
      .Times(2)
      .WillRepeatedly(Return(RowMajor()));
  EXPECT_CALL(client, GetDefaultLayout(xla::BF16, ElementsAre(2)))
      .WillOnce(Return(RowMajor()));
  EXPECT_CALL(client, GetDefaultLayout(xla::BF16, ElementsAre(3)))
      .WillOnce(Return(RowMajor()));
  DefaultLayoutCache cache(/*max_entries=*/2);

  EXPECT_THAT(cache.Get(client, xla::BF16, {1}), IsOkAndHolds(RowMajor()));
  EXPECT_THAT(cache.Get(client, xla::BF16, {2}), IsOkAndHolds(RowMajor()));
  // The cache is full, so adding {3} drops {1} and {2}.
  EXPECT_THAT(cache.Get(client, xla::BF16, {3}), IsOkAndHolds(RowMajor()));
  EXPECT_THAT(cache.Get(client, xla::BF16, {1}), IsOkAndHolds(RowMajor()));
  EXPECT_THAT(cache.Get(client, xla::BF16, {3}), IsOkAndHolds(RowMajor()));
}

TEST(PjrtBackendTest, InitializationFailsRightAwayWithoutTpuDevice) {
  if (MayReachTpuDevice()) {
    GTEST_SKIP() << "This process may reach a TPU.";
  }
  PjrtBackend& backend = PjrtBackend::GetInstance();
  backend.SetPjRtInitializationOptions({.device_type = "tpu"});

  EXPECT_THAT(
      backend.EnsureInitialized(),
      StatusIs(error::kFailedPrecondition, HasSubstr("no TPU device found")));
  EXPECT_FALSE(backend.IsTpuReachable());
  EXPECT_FALSE(backend.IsInitialized());

  backend.Shutdown();
  EXPECT_TRUE(backend.IsTpuReachable());
  EXPECT_FALSE(backend.InitAttempted());
}

TEST(PjrtBackendTest, ShutdownDrainsRetainedEphemeralBuffers) {
  PjrtBackend& backend = PjrtBackend::GetInstance();
  auto [promise, future] = xla::MakePromise<>();
  absl::Notification shutdown_started;
  absl::Notification shutdown_returned;
  bool buffer_destroyed = false;
  bool shutdown_returned_during_destruction = false;
  // A fake buffer whose deleter runs on this thread, in `promise.Set()`. It
  // waits briefly, so that a `Shutdown()` that does not wait for the deleter
  // would return during it.
  std::shared_ptr<xla::PjRtBuffer> buffer(
      static_cast<xla::PjRtBuffer*>(nullptr),
      [&backend, &shutdown_returned, &buffer_destroyed,
       &shutdown_returned_during_destruction](xla::PjRtBuffer*) {
        // Takes `mutex_` like a runtime callback that calls `GetClient()`. This
        // deadlocks if `Shutdown()` holds `mutex_` while it waits.
        static_cast<void>(backend.IsTpuReachable());
        shutdown_returned_during_destruction =
            shutdown_returned.WaitForNotificationWithTimeout(
                absl::Milliseconds(20));
        buffer_destroyed = true;
      });
  backend.RetainUntilReady(std::move(future), {std::move(buffer)});

  ThreadPool thread("pjrt_state", /*num_threads=*/1);
  thread.Schedule([&backend, &shutdown_started, &shutdown_returned] {
    shutdown_started.Notify();
    backend.Shutdown();
    shutdown_returned.Notify();
  });

  // While the execution is pending, `Shutdown()` waits and the buffer lives.
  shutdown_started.WaitForNotification();
  EXPECT_FALSE(
      shutdown_returned.WaitForNotificationWithTimeout(absl::Milliseconds(20)));
  EXPECT_FALSE(buffer_destroyed);

  // Completing the execution destroys the buffer on this thread, and only then
  // lets `Shutdown()` return.
  promise.Set(absl::OkStatus());
  shutdown_returned.WaitForNotification();
  EXPECT_TRUE(buffer_destroyed);
  EXPECT_FALSE(shutdown_returned_during_destruction);
}

class FakePjRtDeviceDescription final : public xla::PjRtDeviceDescription {
 public:
  FakePjRtDeviceDescription(
      int id, int process_index, std::string device_kind,
      absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute> attributes)
      : id_(id),
        process_index_(process_index),
        device_kind_(std::move(device_kind)),
        attributes_(std::move(attributes)) {}

  int id() const override { return id_; }
  int process_index() const override { return process_index_; }
  std::string_view device_kind() const override { return device_kind_; }
  std::string_view DebugString() const override { return device_kind_; }
  std::string_view ToString() const override { return device_kind_; }
  const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>& Attributes()
      const override {
    return attributes_;
  }

 private:
  int id_;
  int process_index_;
  std::string device_kind_;
  absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute> attributes_;
};

TEST(PjrtStateTest, ExtractPjRtDeviceAttributesReadsAndIgnoresMismatched) {
  const std::vector<int64_t> coords = {1, 2, 0};  // INT_VEC_OK=PjRt variant
  const FakePjRtDeviceDescription full(
      /*id=*/5, /*process_index=*/2, "TPU v5 lite",
      {{"coords", coords},
       {"core_on_chip", int64_t{1}},
       {"slice_index", int64_t{3}}});
  const PjRtDeviceAttributes attrs = ExtractPjRtDeviceAttributes(full);
  EXPECT_EQ(attrs.id, 5);
  EXPECT_EQ(attrs.process_index, 2);
  EXPECT_EQ(attrs.device_kind, "TPU v5 lite");
  EXPECT_EQ(attrs.coords, coords);
  EXPECT_EQ(attrs.core_on_chip, 1);
  EXPECT_EQ(attrs.slice_index, 3);

  const FakePjRtDeviceDescription mismatched(
      /*id=*/0, /*process_index=*/0, "TPU",
      {{"coords", std::string("wrong")}, {"core_on_chip", std::string("bad")}});
  const PjRtDeviceAttributes empty_attrs =
      ExtractPjRtDeviceAttributes(mismatched);
  EXPECT_EQ(empty_attrs.coords, std::nullopt);
  EXPECT_EQ(empty_attrs.core_on_chip, std::nullopt);
  EXPECT_EQ(empty_attrs.slice_index, std::nullopt);
}

TEST(PjrtBackendDeathTest,
     EnsurePjrtPluginInitializedDevicelessRestoresSkipMdsQueryEnv) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT(
      {
        SafeUnsetEnv<kTpuSkipMdsQueryEnvVar>();
        SafeUnsetEnv<kAllowMultipleLibtpuLoadEnvVar>();
        ABSL_CHECK_OK(PjrtBackend::EnsurePjrtPluginInitialized(
            "tpu", PjrtPluginInitMode::kDevicelessCompilation));
        ABSL_CHECK_EQ(std::getenv(kTpuSkipMdsQueryEnvVar), nullptr);
        const char* const allow_multiple =
            std::getenv(kAllowMultipleLibtpuLoadEnvVar);
        ABSL_CHECK_NE(allow_multiple, nullptr);
        ABSL_CHECK_EQ(std::string_view(allow_multiple), "1");
        // Calling a second time once initialized is idempotent.
        ABSL_CHECK_OK(PjrtBackend::EnsurePjrtPluginInitialized(
            "tpu", PjrtPluginInitMode::kDevicelessCompilation));
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");

  EXPECT_EXIT(
      {
        SafeSetEnv<kTpuSkipMdsQueryEnvVar>("");
        ABSL_CHECK_OK(PjrtBackend::EnsurePjrtPluginInitialized(
            "tpu", PjrtPluginInitMode::kDevicelessCompilation));
        const char* const skip_mds = std::getenv(kTpuSkipMdsQueryEnvVar);
        ABSL_CHECK_NE(skip_mds, nullptr);
        ABSL_CHECK_EQ(std::string_view(skip_mds), "");
        std::exit(0);
      },
      testing::ExitedWithCode(0), "");
}

}  // namespace
}  // namespace torch_tpu
