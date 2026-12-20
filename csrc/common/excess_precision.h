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

#ifndef TORCH_TPU_CSRC_COMMON_EXCESS_PRECISION_H_
#define TORCH_TPU_CSRC_COMMON_EXCESS_PRECISION_H_

#include <optional>
#include <string_view>

#include "xla/client/executable_build_options.h"

namespace torch_tpu {

// Sets whether XLA is allowed to use excess precision for all compilations.
// Throws an error if XLA compilation has already started and `allow` differs
// from the current setting.
void SetAllowExcessPrecision(bool allow);

// Returns whether XLA is allowed to use excess precision for all compilations.
[[nodiscard]] bool GetAllowExcessPrecision();

// Returns whether XLA is allowed to use excess precision without memoizing
// `XLA_FLAGS` or expanding `${RANK}` in process environment variables.
// Intended for offline deviceless compilation before distributed
// initialization.
[[nodiscard]] bool GetAllowExcessPrecisionUnmemoized();

// Parses `--[no]xla_allow_excess_precision[=...]` tokens directly from a raw
// `XLA_FLAGS` string without memoizing or expanding `${RANK}`. Returns `false`
// when `raw_xla_flags` is `std::nullopt` or contains no valid override.
[[nodiscard]] bool ParseAllowExcessPrecisionFromRawXlaFlags(
    std::optional<std::string_view> raw_xla_flags);

// Locks the excess precision setting once XLA compilation has started.
void LockAllowExcessPrecision();

// Returns whether the excess precision setting is locked.
[[nodiscard]] bool IsAllowExcessPrecisionLocked();

// Returns the cached default `xla::ExecutableBuildOptions` instance.
const xla::ExecutableBuildOptions& GetDefaultExecutableBuildOptions();

}  // namespace torch_tpu

#endif  // TORCH_TPU_CSRC_COMMON_EXCESS_PRECISION_H_
