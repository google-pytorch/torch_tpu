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

#ifndef TORCH_TPU_CSRC_COMMON_TPU_SUBSLICE_TEST_HELPER_H_
#define TORCH_TPU_CSRC_COMMON_TPU_SUBSLICE_TEST_HELPER_H_

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/status/statusor.h"
#include "absl/types/span.h"
#include "csrc/common/error_utils.h"
#include "xla/layout.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_common.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_description.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/runtime/device_id.h"
#include "xla/xla_data.pb.h"

namespace torch_tpu {

// Fake single-slice TPU topology that validates logical device IDs in
// `[0, num_devices)` and maps chip coordinates cleanly for subslice unit tests.
class FakeTpuTopologyDescription : public xla::PjRtTopologyDescription {
 public:
  explicit FakeTpuTopologyDescription(
      xla::PjRtDeviceDimensions chip_bounds = {2, 2, 1}, int cores_per_chip = 1)
      : chip_bounds_(chip_bounds), cores_per_chip_(cores_per_chip) {}

  FakeTpuTopologyDescription(const FakeTpuTopologyDescription&) = delete;
  FakeTpuTopologyDescription& operator=(const FakeTpuTopologyDescription&) =
      delete;

  xla::PjRtPlatformId platform_id() const override { return xla::TpuId(); }
  std::string_view platform_name() const override { return xla::TpuName(); }
  std::string_view platform_version() const override { return "test"; }

  std::vector<std::unique_ptr<const xla::PjRtDeviceDescription>>
  DeviceDescriptions() const override {
    return {};
  }

  absl::StatusOr<uint64_t> Fingerprint() const override { return 0; }

  const absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute>& Attributes()
      const override {
    return attributes_;
  }

  absl::StatusOr<xla::Layout> GetDefaultLayout(
      xla::PrimitiveType element_type,
      absl::Span<const int64_t> dims) const override {
    return xla::Layout();
  }

  absl::StatusOr<int> LogicalDeviceCountOfDefaultType() const override {
    return num_devices();
  }

  absl::StatusOr<int> LogicalDeviceCountOfDefaultTypePerChip() const override {
    return cores_per_chip_;
  }

  absl::StatusOr<
      std::pair<xla::PjRtDeviceDimensions, int32_t>>  // STD_PAIR_OK=XLA API.
  ChipCoordAndCoreIndexForLogicalDeviceOfDefaultType(
      xla::GlobalDeviceId device_id) const override {
    const int64_t id = device_id.value();
    if (id < 0 || id >= num_devices()) {
      return TT_ERROR(error::kInvalidArgument) << "invalid device id: " << id;
    }
    const int32_t core = static_cast<int32_t>(id % cores_per_chip_);
    int64_t chip_idx = id / cores_per_chip_;
    const int32_t x = static_cast<int32_t>(chip_idx % chip_bounds_[0]);
    chip_idx /= chip_bounds_[0];
    const int32_t y = static_cast<int32_t>(chip_idx % chip_bounds_[1]);
    const int32_t z = static_cast<int32_t>(chip_idx / chip_bounds_[1]);
    return std::make_pair(xla::PjRtDeviceDimensions{x, y, z}, core);
  }

  absl::StatusOr<xla::GlobalDeviceId>
  LogicalDeviceOfDefaultTypeIdFromChipCoordAndCoreIndex(
      const xla::PjRtDeviceDimensions& chip, int core_index) const override {
    const int64_t chip_idx =
        (chip[2] * chip_bounds_[1] + chip[1]) * chip_bounds_[0] + chip[0];
    return xla::GlobalDeviceId(chip_idx * cores_per_chip_ + core_index);
  }

  absl::StatusOr<std::unique_ptr<xla::PjRtTopologyDescription>> Subslice(
      const xla::PjRtDeviceDimensions& chips_per_host_bounds,
      const xla::PjRtDeviceDimensions& host_bounds) const override {
    return std::make_unique<FakeTpuTopologyDescription>(host_bounds,
                                                        cores_per_chip_);
  }

  int num_devices() const {
    return chip_bounds_[0] * chip_bounds_[1] * chip_bounds_[2] *
           cores_per_chip_;
  }

 private:
  xla::PjRtDeviceDimensions chip_bounds_;
  int cores_per_chip_;
  absl::flat_hash_map<std::string, xla::PjRtDeviceAttribute> attributes_;
};

// Minimal PjRtClient exposing a FakeTpuTopologyDescription for subslice tests.
class FakeTpuClient final : public xla::PjRtClient {
 public:
  explicit FakeTpuClient(xla::PjRtDeviceDimensions chip_bounds = {2, 2, 1})
      : topology_(chip_bounds) {}

  FakeTpuClient(const FakeTpuClient&) = delete;
  FakeTpuClient& operator=(const FakeTpuClient&) = delete;

  int process_index() const override { return 0; }
  int device_count() const override { return topology_.num_devices(); }
  int addressable_device_count() const override { return 1; }
  absl::Span<xla::PjRtDevice* const> devices() const override { return {}; }
  absl::Span<xla::PjRtDevice* const> addressable_devices() const override {
    return {};
  }
  absl::Span<xla::PjRtMemorySpace* const> memory_spaces() const override {
    return {};
  }
  xla::PjRtPlatformId platform_id() const override { return xla::TpuId(); }
  std::string_view platform_name() const override { return xla::TpuName(); }
  std::string_view platform_version() const override { return "test"; }

  absl::StatusOr<const xla::PjRtTopologyDescription*> GetTopologyDescription()
      const override {
    return &topology_;
  }

 private:
  FakeTpuTopologyDescription topology_;
};

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_TPU_SUBSLICE_TEST_HELPER_H_
