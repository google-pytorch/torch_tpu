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

#include "csrc/common/tpu_subslice_utils.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/status_matchers.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_test_utils.h"
#include "csrc/common/tpu_subslice_test_helper.h"
#include "gmock/gmock.h"
#include "gtest/gtest.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/runtime/device_id.h"
#include "xla/service/device_assignment.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {
namespace {

using absl_testing::IsOkAndHolds;
using testing::Eq;

xla::CompileOptions MakeCompileOptions(
    absl::Span<const int64_t> partition_device_ids) {
  xla::CompileOptions options;
  xla::DeviceAssignment da(1, partition_device_ids.size());
  for (size_t p = 0; p < partition_device_ids.size(); ++p) {
    da(0, p) = partition_device_ids[p];
  }
  options.executable_build_options.set_device_assignment(da);
  return options;
}

TEST(TpuSubsliceUtilsTest, SingleSliceSubgroupReturnsSubslicePlacement) {
  FakeTpuClient client({2, 2, 1});
  // Devices 2 and 3 occupy chips (0, 1, 0) and (1, 1, 0), forming a 2x1x1
  // subslice with origin (0, 1, 0).
  const xla::CompileOptions options = MakeCompileOptions({2, 3});
  TT_ASSERT_OK_AND_ASSIGN(std::optional<SubslicePlacement> placement,
                          GetSubslicePlacement(client, options));
  ASSERT_TRUE(placement.has_value());
  EXPECT_EQ(placement->origin, (xla::PjRtDeviceDimensions{0, 1, 0}));
  EXPECT_EQ(placement->bounds, (xla::PjRtDeviceDimensions{2, 1, 1}));
  EXPECT_THAT(placement->subslice_device_assignment,
              testing::ElementsAre(0, 1));
}

TEST(TpuSubsliceUtilsTest, FullSingleSliceReturnsNullopt) {
  FakeTpuClient client({2, 2, 1});
  const xla::CompileOptions options = MakeCompileOptions({0, 1, 2, 3});
  EXPECT_THAT(GetSubslicePlacement(client, options),
              IsOkAndHolds(Eq(std::nullopt)));
}

TEST(TpuSubsliceUtilsTest, MultiSliceWorldAssignmentReturnsNullopt) {
  // In a multi-slice setup, GetTopologyDescription() describes a single slice
  // (4 devices) while a 2-slice world program has 8 partitions with
  // slice-offset device IDs (100000..100003 on slice 0, 200000..200003 on slice
  // 1).
  FakeTpuClient client({2, 2, 1});
  const xla::CompileOptions options = MakeCompileOptions(
      {100000, 100001, 100002, 100003, 200000, 200001, 200002, 200003});
  EXPECT_THAT(GetSubslicePlacement(client, options),
              IsOkAndHolds(Eq(std::nullopt)));
}

TEST(TpuSubsliceUtilsTest,
     MultiSliceSubgroupWithOffsetDeviceIdsReturnsNullopt) {
  // Even when a subgroup has fewer partitions (2) than the single-slice device
  // count (4), multi-slice device IDs outside [0, num_devices) must not be
  // looked up in the single-slice topology description.
  FakeTpuClient client({2, 2, 1});
  EXPECT_THAT(
      GetSubslicePlacement(client, MakeCompileOptions({100000, 200000})),
      IsOkAndHolds(Eq(std::nullopt)));
  EXPECT_THAT(
      GetSubslicePlacement(client, MakeCompileOptions({100000, 100001})),
      IsOkAndHolds(Eq(std::nullopt)));
}

class FailingSubsliceTpuTopologyDescription
    : public FakeTpuTopologyDescription {
 public:
  using FakeTpuTopologyDescription::FakeTpuTopologyDescription;

  absl::StatusOr<std::unique_ptr<xla::PjRtTopologyDescription>> Subslice(
      const xla::PjRtDeviceDimensions& /*chips_per_host_bounds*/,
      const xla::PjRtDeviceDimensions& /*host_bounds*/) const override {
    return TT_ERROR(error::kInvalidArgument) << "subslice unsupported";
  }
};

class FakeCpuTopologyDescription : public FakeTpuTopologyDescription {
 public:
  using FakeTpuTopologyDescription::FakeTpuTopologyDescription;

  xla::PjRtPlatformId platform_id() const override { return xla::CpuId(); }
  std::string_view platform_name() const override { return xla::CpuName(); }
};

TEST(TpuSubsliceUtilsTest, MaybeMakeSubsliceFromTopologyHandlesEdgeCases) {
  const FakeTpuTopologyDescription tpu_topology({2, 2, 1});

  // Valid 2x1x1 subslice returns remapped local device assignment and bounds.
  TT_ASSERT_OK_AND_ASSIGN(
      std::optional<TopologySubslice> subslice,
      MaybeMakeSubsliceFromTopology(tpu_topology, MakeCompileOptions({2, 3})));
  ASSERT_TRUE(subslice.has_value());
  EXPECT_EQ(subslice->origin, (xla::PjRtDeviceDimensions{0, 1, 0}));
  EXPECT_EQ(subslice->bounds, (xla::PjRtDeviceDimensions{2, 1, 1}));
  EXPECT_THAT(FlattenDeviceAssignment(subslice->device_assignment),
              testing::ElementsAre(0, 1));

  // Missing device assignment or single-partition program returns nullopt.
  EXPECT_THAT(
      MaybeMakeSubsliceFromTopology(tpu_topology, xla::CompileOptions()),
      IsOkAndHolds(Eq(std::nullopt)));
  EXPECT_THAT(
      MaybeMakeSubsliceFromTopology(tpu_topology, MakeCompileOptions({0})),
      IsOkAndHolds(Eq(std::nullopt)));

  // Non-TPU topology returns nullopt.
  const FakeCpuTopologyDescription cpu_topology({2, 2, 1});
  EXPECT_THAT(
      MaybeMakeSubsliceFromTopology(cpu_topology, MakeCompileOptions({0, 1})),
      IsOkAndHolds(Eq(std::nullopt)));

  // Non-contiguous box (0 and 3 span 2x2x1 = 4 cores != 2 partitions).
  EXPECT_THAT(
      MaybeMakeSubsliceFromTopology(tpu_topology, MakeCompileOptions({0, 3})),
      IsOkAndHolds(Eq(std::nullopt)));

  // Failing topology Subslice() falls back cleanly to nullopt.
  const FailingSubsliceTpuTopologyDescription failing_topology({2, 2, 1});
  EXPECT_THAT(MaybeMakeSubsliceFromTopology(failing_topology,
                                            MakeCompileOptions({2, 3})),
              IsOkAndHolds(Eq(std::nullopt)));
}

}  // namespace
}  // namespace torch_tpu
