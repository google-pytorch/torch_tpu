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

#ifndef TORCH_TPU_CSRC_COMMON_TPU_SUBSLICE_UTILS_H_
#define TORCH_TPU_CSRC_COMMON_TPU_SUBSLICE_UTILS_H_

#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include "absl/status/statusor.h"
#include "xla/pjrt/maybe_owning_mlir_module.h"
#include "xla/pjrt/pjrt_client.h"
#include "xla/pjrt/pjrt_compiler.h"
#include "xla/pjrt/pjrt_device_dimensions.h"
#include "xla/pjrt/pjrt_executable.h"
#include "xla/service/device_assignment.h"

namespace torch_tpu {

// Subslice compilation result constructed from a `PjRtTopologyDescription`.
struct TopologySubslice {
  std::unique_ptr<xla::PjRtTopologyDescription> topology;
  // Chip coordinates (x, y, z) of the subslice origin in the parent slice.
  xla::PjRtDeviceDimensions origin;
  // Chip bounding dimensions (x, y, z) of the subslice box.
  xla::PjRtDeviceDimensions bounds;
  // Device assignment remapped to subslice-local device IDs.
  xla::DeviceAssignment device_assignment;
};

// Chip placement and subslice-local device assignment of a subslice program.
struct SubslicePlacement {
  xla::PjRtDeviceDimensions origin;
  xla::PjRtDeviceDimensions bounds;
  std::vector<int64_t> subslice_device_assignment;  // INT_VEC_OK
};

// Flattens `device_assignment` in row-major `(replica, computation)` order.
[[nodiscard]] std::vector<int64_t> FlattenDeviceAssignment(  // INT_VEC_OK
    const xla::DeviceAssignment& device_assignment);

// Returns the subslice for `options` on `topology`, or nullopt to compile for
// the full slice. Shared between live and deviceless TPU compilation paths.
absl::StatusOr<std::optional<TopologySubslice>> MaybeMakeSubsliceFromTopology(
    const xla::PjRtTopologyDescription& topology,
    const xla::CompileOptions& options);

// Returns the chip origin, bounding dimensions, and subslice-local device
// assignment for `options` on `client`, or nullopt if `options` compiles for
// the full slice.
absl::StatusOr<std::optional<SubslicePlacement>> GetSubslicePlacement(
    const xla::PjRtClient& client, const xla::CompileOptions& options);

// Compiles `module` and loads it. If the device assignment of `options` is one
// replica over every core of a box of chips smaller than the slice, compiles it
// for that subslice and loads it at the subslice origin.
absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
CompileAndLoadMaybeSubslice(xla::PjRtClient& client,
                            xla::MaybeOwningMlirModule module,
                            xla::CompileOptions options);

// Loads a serialized executable at `subslice_origin` (see
// GetSubslicePlacement), or for the full slice if nullopt.
absl::StatusOr<std::unique_ptr<xla::PjRtLoadedExecutable>>
LoadSerializedExecutableAtOrigin(
    xla::PjRtClient& client, std::string_view serialized,
    const std::optional<xla::PjRtDeviceDimensions>& subslice_origin);

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_TPU_SUBSLICE_UTILS_H_
