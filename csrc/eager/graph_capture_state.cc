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

#include "csrc/eager/graph_capture_state.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/no_destructor.h"
#include "absl/base/optimization.h"
#include "absl/base/thread_annotations.h"
#include "absl/functional/function_ref.h"
#include "absl/status/status.h"
#include "absl/synchronization/mutex.h"
#include "csrc/common/error_utils.h"
#include "csrc/common/status_builder.h"
#include "csrc/eager/current_stream.h"
#include "csrc/eager/eager_mode.h"

namespace torch_tpu {
namespace {

// Fast-path flag so non-capturing queries avoid taking a mutex.
ABSL_CONST_INIT std::atomic<bool> g_graph_capture_active{false};

class ActiveGraphCapture {
 public:
  std::optional<uint64_t> TryBegin(
      const DeviceStreamId stream,
      const absl::FunctionRef<bool()> begin_stream_capture)
      ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    if (root_stream_.has_value()) {
      return std::nullopt;
    }
    if (!begin_stream_capture()) {
      return std::nullopt;
    }
    root_stream_ = stream;
    capture_id_ = ++next_capture_id_;
    capture_error_ = absl::OkStatus();
    g_graph_capture_active.store(true, std::memory_order_release);
    return capture_id_;
  }

  void ClearWithLock(const absl::FunctionRef<void()> clear_streams)
      ABSL_LOCKS_EXCLUDED(mu_) {
    std::optional<uint64_t> cleared_id;
    std::vector<void (*)(std::optional<uint64_t>)> on_clear_hooks;
    {
      absl::MutexLock lock(mu_);
      cleared_id = capture_id_;
      on_clear_hooks = on_clear_hooks_;
      clear_streams();
      ClearLocked();
    }
    for (void (*const on_clear_hook)(std::optional<uint64_t>) :
         on_clear_hooks) {
      on_clear_hook(cleared_id);
    }
  }

  void RegisterClearHook(void (*const hook)(std::optional<uint64_t>))
      ABSL_LOCKS_EXCLUDED(mu_) {
    if (hook == nullptr) {
      return;
    }
    absl::MutexLock lock(mu_);
    if (std::find(on_clear_hooks_.begin(), on_clear_hooks_.end(), hook) ==
        on_clear_hooks_.end()) {
      on_clear_hooks_.push_back(hook);
    }
  }

  void End() ABSL_LOCKS_EXCLUDED(mu_) {
    absl::MutexLock lock(mu_);
    ClearLocked();
  }

  std::optional<DeviceStreamId> RootStream() ABSL_LOCKS_EXCLUDED(mu_) {
    if (ABSL_PREDICT_TRUE(
            !g_graph_capture_active.load(std::memory_order_acquire))) {
      return std::nullopt;
    }
    absl::MutexLock lock(mu_);
    return root_stream_;
  }

  std::optional<uint64_t> CaptureId() ABSL_LOCKS_EXCLUDED(mu_) {
    if (ABSL_PREDICT_TRUE(
            !g_graph_capture_active.load(std::memory_order_acquire))) {
      return std::nullopt;
    }
    absl::MutexLock lock(mu_);
    return capture_id_;
  }

  void Invalidate(absl::Status error) ABSL_LOCKS_EXCLUDED(mu_) {
    if (error.ok() || ABSL_PREDICT_TRUE(!g_graph_capture_active.load(
                          std::memory_order_acquire))) {
      return;
    }
    absl::MutexLock lock(mu_);
    if (root_stream_.has_value() && capture_error_.ok()) {
      capture_error_ = std::move(error);
    }
  }

  absl::Status Error() ABSL_LOCKS_EXCLUDED(mu_) {
    if (ABSL_PREDICT_TRUE(
            !g_graph_capture_active.load(std::memory_order_acquire))) {
      return absl::OkStatus();
    }
    absl::MutexLock lock(mu_);
    return capture_error_;
  }

 private:
  void ClearLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
    root_stream_.reset();
    capture_id_.reset();
    capture_error_ = absl::OkStatus();
    g_graph_capture_active.store(false, std::memory_order_release);
  }

  absl::Mutex mu_;
  std::optional<DeviceStreamId> root_stream_ ABSL_GUARDED_BY(mu_);
  std::optional<uint64_t> capture_id_ ABSL_GUARDED_BY(mu_);
  uint64_t next_capture_id_ ABSL_GUARDED_BY(mu_) = 0;
  absl::Status capture_error_ ABSL_GUARDED_BY(mu_);
  std::vector<void (*)(std::optional<uint64_t>)> on_clear_hooks_
      ABSL_GUARDED_BY(mu_);
};

ActiveGraphCapture& GetActiveGraphCapture() {
  static absl::NoDestructor<ActiveGraphCapture> state;
  return *state;
}

}  // namespace

namespace internal {

std::optional<uint64_t> TryBeginActiveGraphCaptureWithLock(
    const DeviceStreamId stream,
    const absl::FunctionRef<bool()> begin_stream_capture) {
  return GetActiveGraphCapture().TryBegin(stream, begin_stream_capture);
}

void ClearActiveGraphCaptureWithLock(
    const absl::FunctionRef<void()> clear_streams) {
  GetActiveGraphCapture().ClearWithLock(clear_streams);
}

void RegisterGraphCaptureClearHook(
    void (*const hook)(std::optional<uint64_t>)) {
  GetActiveGraphCapture().RegisterClearHook(hook);
}

}  // namespace internal

void EndActiveGraphCapture() { GetActiveGraphCapture().End(); }

std::optional<DeviceStreamId> GetActiveGraphCaptureStream() {
  return GetActiveGraphCapture().RootStream();
}

bool IsGraphCaptureActive() {
  return GetActiveGraphCaptureStream().has_value();
}

bool AllowsHostSyncValidation() {
  const EagerMode mode = GetEagerMode();
  return mode != EagerMode::kInternalCompileFxGraph &&
         mode != EagerMode::kInternalDeferAll && !IsGraphCaptureActive();
}

bool ShouldRunHostDebugChecks() {
  return GetEnableDebugChecks() && AllowsHostSyncValidation();
}

std::optional<uint64_t> GetActiveGraphCaptureId() {
  return GetActiveGraphCapture().CaptureId();
}

absl::Status InvalidateActiveGraphCapture(absl::Status error) {
  GetActiveGraphCapture().Invalidate(error);
  return error;
}

absl::Status GetActiveGraphCaptureError() {
  return GetActiveGraphCapture().Error();
}

absl::Status ValidateGraphCaptureStream(const DeviceStreamId capture_stream,
                                        const DeviceStreamId stream) {
  if (stream.device_index == capture_stream.device_index &&
      stream.stream_id == capture_stream.stream_id) {
    return absl::OkStatus();
  }
  // TODO(cbasile): Support multi-stream fork-join graph capture once
  // event-based stream enrollment lands.
  // DeviceIndex is a char type, so it is cast to int to print as a number.
  return TT_ERROR(error::kPythonNotImplementedError)
         << "multi-stream graph capture is not yet implemented; capture began "
            "on (device "
         << static_cast<int>(capture_stream.device_index) << ", stream "
         << capture_stream.stream_id << "), but an operation ran on device "
         << static_cast<int>(stream.device_index) << ", stream "
         << stream.stream_id;
}

absl::Status TensorAccessedByGraphCaptureError() {
  // Clear the creation-time root op name so callers that later await the
  // placeholder do not see an unrelated op prefix from when it was installed.
  return internal::SetRootOpNamePayload(
      TT_ERROR(error::kFailedPrecondition)
          << "cannot use a tensor accessed by a graph capture in progress",
      "");
}

}  // namespace torch_tpu
