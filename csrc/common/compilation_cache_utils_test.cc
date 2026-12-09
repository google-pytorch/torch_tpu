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

#include "csrc/common/compilation_cache_utils.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/layout.h"
#include "xla/literal.h"
#include "xla/pjrt/pjrt_abi_version.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/proto/pjrt_abi_version.pb.h"
#include "xla/pjrt/scoped_async_tracking_event.h"
#include "xla/runtime/chip_id.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using ::absl_testing::IsOkAndHolds;
using ::absl_testing::StatusIs;
using ::testing::Ne;

// A runtime ABI version that only converts to the proto it was made from.
class FakeRuntimeAbiVersion final : public xla::PjRtRuntimeAbiVersion {
 public:
  explicit FakeRuntimeAbiVersion(xla::PjRtRuntimeAbiVersionProto proto)
      : proto_(std::move(proto)) {}

  absl::Status IsCompatibleWith(
      const xla::PjRtRuntimeAbiVersion&) const override {
    return absl::OkStatus();
  }
  absl::Status IsCompatibleWith(
      const xla::PjRtExecutableAbiVersion&) const override {
    return absl::OkStatus();
  }
  absl::StatusOr<xla::PjRtRuntimeAbiVersionProto> ToProto() const override {
    return proto_;
  }
  xla::PjRtPlatformId platform_id() const override { return proto_.platform(); }

 private:
  xla::PjRtRuntimeAbiVersionProto proto_;
};

class FakeDevice final : public xla::PjRtDevice {
 public:
  explicit FakeDevice(bool multislice) {
    if (multislice) attributes_["slice_index"] = int64_t{0};
  }
  xla::PjRtClient* client() const override { return nullptr; }
  bool IsAddressable() const override { return true; }
  xla::LocalChipId local_hardware_id() const override {
    return xla::LocalChipId(0);
  }
  const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>& Attributes()
      const override {
    return attributes_;
  }
  std::unique_ptr<xla::ScopedAsyncTrackingEvent> CreateAsyncTrackingEvent(
      std::string_view) const override {
    return nullptr;
  }
  absl::Status TransferToInfeed(const xla::LiteralSlice&) override {
    return absl::OkStatus();
  }
  absl::Status TransferFromOutfeed(xla::MutableBorrowingLiteral) override {
    return absl::OkStatus();
  }
  absl::Span<xla::PjRtMemorySpace* const> memory_spaces() const override {
    return {};
  }
  absl::StatusOr<xla::PjRtMemorySpace*> default_memory_space() const override {
    return nullptr;
  }

 private:
  absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute> attributes_;
};

class FakeTopology final : public xla::PjRtTopologyDescription {
 public:
  explicit FakeTopology(absl::StatusOr<uint64_t> fp) : fp_(std::move(fp)) {}
  xla::PjRtPlatformId platform_id() const override { return 0; }
  std::string_view platform_name() const override { return "fake"; }
  std::string_view platform_version() const override { return "fake"; }
  std::vector<std::unique_ptr<const xla::PjRtDeviceDescription>>
  DeviceDescriptions() const override {
    return {};
  }
  absl::StatusOr<uint64_t> Fingerprint() const override { return fp_; }
  const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>& Attributes()
      const override {
    return attrs_;
  }
  absl::StatusOr<xla::Layout> GetDefaultLayout(
      xla::PrimitiveType, absl::Span<const int64_t>) const override {
    return xla::Layout();
  }

 private:
  absl::StatusOr<uint64_t> fp_;
  absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute> attrs_;
};

// A client whose runtime ABI version and topology queries return the given
// values or errors.
class FakePjRtClient final : public xla::PjRtClient {
 public:
  explicit FakePjRtClient(xla::PjRtRuntimeAbiVersionProto runtime_abi)
      : runtime_abi_(std::move(runtime_abi)),
        topology_(TT_ERROR(error::kPythonNotImplementedError)
                  << "no topology") {}
  explicit FakePjRtClient(absl::Status runtime_abi_error)
      : runtime_abi_(std::move(runtime_abi_error)),
        topology_(TT_ERROR(error::kPythonNotImplementedError)
                  << "no topology") {}
  FakePjRtClient(int num_devices, absl::StatusOr<FakeTopology> topology,
                 bool multislice = false)
      : runtime_abi_(TT_ERROR(error::kPythonNotImplementedError) << "no ABI"),
        num_devices_(num_devices),
        device_(multislice),
        topology_(std::move(topology)) {}

  int process_index() const override { return 0; }
  int device_count() const override { return num_devices_; }
  int addressable_device_count() const override { return 0; }
  absl::Span<xla::PjRtDevice* const> devices() const override {
    if (num_devices_ == 0) return {};
    return absl::MakeConstSpan(&device_ptr_, 1);
  }
  absl::Span<xla::PjRtDevice* const> addressable_devices() const override {
    return {};
  }
  absl::Span<xla::PjRtMemorySpace* const> memory_spaces() const override {
    return {};
  }
  xla::PjRtPlatformId platform_id() const override { return 0; }
  std::string_view platform_name() const override { return "fake"; }
  std::string_view platform_version() const override { return "fake"; }

  absl::StatusOr<std::unique_ptr<xla::PjRtRuntimeAbiVersion>>
  RuntimeAbiVersion() const override {
    if (!runtime_abi_.ok()) {
      return runtime_abi_.status();
    }
    return std::make_unique<FakeRuntimeAbiVersion>(*runtime_abi_);
  }

  absl::StatusOr<const xla::PjRtTopologyDescription*> GetTopologyDescription()
      const override {
    if (!topology_.ok()) {
      return topology_.status();
    }
    return &*topology_;
  }

 private:
  absl::StatusOr<xla::PjRtRuntimeAbiVersionProto> runtime_abi_;
  int num_devices_ = 0;
  FakeDevice device_{false};
  xla::PjRtDevice* device_ptr_ = &device_;
  absl::StatusOr<FakeTopology> topology_;
};

xla::PjRtRuntimeAbiVersionProto MakeAbiProto(std::string version) {
  xla::PjRtRuntimeAbiVersionProto proto;
  proto.set_version(std::move(version));
  return proto;
}

TEST(GetPjRtVersionTest, DiffersBetweenRuntimeAbiVersions) {
  // The version is binary data: v1 and v2 differ only after a NUL byte.
  const FakePjRtClient client_v1(MakeAbiProto(std::string("abi\0v1", 6)));
  const FakePjRtClient client_v1_again(MakeAbiProto(std::string("abi\0v1", 6)));
  const FakePjRtClient client_v2(MakeAbiProto(std::string("abi\0v2", 6)));

  TT_ASSERT_OK_AND_ASSIGN(const std::string version_v1,
                          GetPjRtVersion(client_v1));
  EXPECT_THAT(GetPjRtVersion(client_v1_again), IsOkAndHolds(version_v1));
  EXPECT_THAT(GetPjRtVersion(client_v2), IsOkAndHolds(Ne(version_v1)));
}

TEST(GetPjRtVersionTest, DiffersBetweenRuntimeAbiAndNone) {
  const FakePjRtClient client_with_abi(MakeAbiProto("abi"));
  // A plugin without the ABI-version extension reports "unimplemented".
  const FakePjRtClient client_without_abi(
      TT_ERROR(error::kPythonNotImplementedError) << "no ABI");

  TT_ASSERT_OK_AND_ASSIGN(const std::string version_with_abi,
                          GetPjRtVersion(client_with_abi));
  EXPECT_THAT(GetPjRtVersion(client_without_abi),
              IsOkAndHolds(Ne(version_with_abi)));
}

TEST(GetPjRtVersionTest, FailsIfRuntimeAbiQueryFails) {
  const FakePjRtClient client(TT_ERROR(error::kInternal) << "broken");

  EXPECT_THAT(GetPjRtVersion(client), StatusIs(error::kInternal));
}

TEST(GetPjRtVersionTest, DiffersBetweenTopologiesAndMultiSlice) {
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string topo_a,
      GetPjRtVersion(FakePjRtClient(8, FakeTopology(0x1111))));
  EXPECT_THAT(GetPjRtVersion(FakePjRtClient(8, FakeTopology(0x2222))),
              IsOkAndHolds(Ne(topo_a)));

  // Single-slice vs 1-slice MegaScale vs 2-slice MegaScale sharing the same
  // single-slice topology fingerprint.
  TT_ASSERT_OK_AND_ASSIGN(
      const std::string single,
      GetPjRtVersion(FakePjRtClient(8, FakeTopology(0x2400))));
  TT_ASSERT_OK_AND_ASSIGN(const std::string ms1,
                          GetPjRtVersion(FakePjRtClient(8, FakeTopology(0x2400),
                                                        /*multislice=*/true)));
  EXPECT_NE(single, ms1);
  EXPECT_THAT(GetPjRtVersion(FakePjRtClient(16, FakeTopology(0x2400),
                                            /*multislice=*/true)),
              IsOkAndHolds(Ne(ms1)));
}

TEST(GetPjRtVersionTest, DiffersBetweenTopologyAndNone) {
  TT_ASSERT_OK_AND_ASSIGN(const std::string zero_fp,
                          GetPjRtVersion(FakePjRtClient(8, FakeTopology(0))));
  EXPECT_THAT(GetPjRtVersion(FakePjRtClient(
                  8, TT_ERROR(error::kPythonNotImplementedError) << "no topo")),
              IsOkAndHolds(Ne(zero_fp)));
}

TEST(GetPjRtVersionTest, FailsIfTopologyQueryFails) {
  EXPECT_THAT(
      GetPjRtVersion(FakePjRtClient(8, TT_ERROR(error::kInternal) << "broken")),
      StatusIs(error::kInternal));
  EXPECT_THAT(GetPjRtVersion(FakePjRtClient(
                  8, FakeTopology(TT_ERROR(error::kInternal) << "broken"))),
              StatusIs(error::kInternal));
}

}  // namespace
}  // namespace torch_tpu
