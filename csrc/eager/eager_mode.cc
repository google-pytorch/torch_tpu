/*
 * Copyright 2025 Google LLC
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

#include "csrc/eager/eager_mode.h"

#include <atomic>

#include "absl/log/absl_log.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/context_states.h"
#include "csrc/common/env_vars.h"

namespace torch_tpu {

[[nodiscard]] static EagerMode GetDefaultEagerMode() {
  // Compute the mode once and memoize it.
  static const EagerMode mode = [] {
    const auto launch_blocking =
        GetBooleanEnvOnce<kTorchTpuLaunchBlockingEnvVar>();
    if (launch_blocking.value_or(false)) {
      return EagerMode::kDeferNeverAndLaunchBlocking;
    }

    const auto defer_and_fuse =
        GetBooleanEnvOnce<kTorchTpuDeferAndFuseEnvVar>();
    return defer_and_fuse.value_or(false) ? EagerMode::kDeferAndFuse
                                          : EagerMode::kDeferNever;
  }();
  return mode;
}

// Returns the global base eager mode.
static std::atomic<EagerMode>& GetMutableGlobalEagerMode() {
  static std::atomic<EagerMode> eager_mode = GetDefaultEagerMode();
  return eager_mode;
}

EagerMode GetEagerMode() {
  return GetContextState<EagerModeContextState>([] {
    return GetMutableGlobalEagerMode().load(std::memory_order_relaxed);
  });
}

void SetEagerMode(EagerMode mode) {
  ABSL_VLOG(1) << "SetEagerMode " << static_cast<int>(mode);
  GetMutableGlobalEagerMode().store(mode, std::memory_order_relaxed);
}

[[nodiscard]] static bool GetDefaultInplaceBufferDonation() {
  // Compute the value once and memoize it.
  static const bool value = [] {
    const auto env_var = GetBooleanEnvOnce<
        kTorchTpuInternalDisableInplaceBufferDonationEnvVar>();
    return !env_var.value_or(false);
  }();
  return value;
}

// Returns the global base in-place buffer donation setting.
static std::atomic<bool>& GetMutableGlobalInplaceBufferDonation() {
  static std::atomic<bool> donation_enabled = GetDefaultInplaceBufferDonation();
  return donation_enabled;
}

bool IsInplaceBufferDonationEnabled() {
  return GetMutableGlobalInplaceBufferDonation().load(
      std::memory_order_relaxed);
}

void EnableInplaceBufferDonation(bool enabled) {
  ABSL_VLOG(1) << "EnableInplaceBufferDonation " << enabled;
  GetMutableGlobalInplaceBufferDonation().store(enabled,
                                                std::memory_order_relaxed);
}

namespace {
thread_local bool  // CPP_THREAD_LOCAL_OK=per-thread deviceless tracing flag
    g_deviceless_tracing = false;
}  // namespace

bool IsDevicelessTracing() { return g_deviceless_tracing; }

bool SetDevicelessTracing(bool enabled) {
  const bool prev = g_deviceless_tracing;
  g_deviceless_tracing = enabled;
  return prev;
}

}  // namespace torch_tpu
