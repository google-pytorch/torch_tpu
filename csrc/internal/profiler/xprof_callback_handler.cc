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

#include "csrc/internal/profiler/xprof_callback_handler.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include "ATen/record_function.h"
#include "absl/base/nullability.h"
#include "absl/status/status.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_replace.h"
#include "absl/strings/strip.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/context_states.h"
#include "torch/csrc/profiler/orchestration/observer.h"
#include "tsl/profiler/lib/profiler_factory.h"
#include "tsl/profiler/lib/profiler_interface.h"
#include "tsl/profiler/lib/traceme.h"
#include "tsl/profiler/lib/traceme_encode.h"
#include "tsl/profiler/protobuf/profiler_options.pb.h"
#include "tsl/profiler/protobuf/xplane.pb.h"

namespace torch_tpu {

namespace {

// Observer context for RecordFunction callbacks.
// Each RecordFunction push creates a TraceMe instance via OnFunctionEnter,
// and OnFunctionExit destroys it, effectively measuring the duration of the
// RecordFunction.
class XProfObserverContext : public at::ObserverContext {
 public:
  explicit XProfObserverContext(tsl::profiler::TraceMe tm)
      : traceme_(std::move(tm)) {}

 private:
  tsl::profiler::TraceMe traceme_;
};

// Returns true if profiling is enabled for the current thread, otherwise
// returns false.
//
// It accommodates the following profiling APIs:
//   1. TSL profiler API `tsl::profiler::ProfilerSession::Create`, and
//   2. native PyTorch profiler API `torch.profiler.profile`, and
//   3. custom TorchTPU profiler API `torch_tpu._internal.profiler.profile`.
//
// TODO(b/509670300): simplify it when the native PyTorch profiler API is fully
// integrated and available.
[[nodiscard]] bool IsProfilerEnabled() {
  // Enable profiling by default if any profiling session is active via global
  // TSL or native PyTorch API. It ensures that PyTorch events are captured even
  // if the user is not using the custom TorchTPU Python context manager.
  const auto get_default_state = [] {
    return (tsl::profiler::TraceMe::Active() ||
            torch::profiler::impl::profilerEnabled())
               ? ProfilerStatus::kEnabled
               : ProfilerStatus::kDisabled;
  };

  // Override the default state with the current thread-local context state.
  return GetContextState<ProfileContextState>(get_default_state) ==
         ProfilerStatus::kEnabled;
}

// Encodes a PyTorch RecordFunction into a TraceMe string.
//
// PyTorch emits `ProfilerStep#<N>` for `torch.profiler.profile.step()`. Because
// `#` is the TraceMe metadata delimiter, passing it verbatim causes XProf's
// annotation parser to truncate the step number and trailing metadata.
// Re-encode it with explicit XProf root (`_r=1`) and `step_num` stats.
[[nodiscard]] std::string EncodeRecordFunction(const at::RecordFunction& fn) {
  const std::string_view name(fn.name());
  std::string_view step_str = name;
  int64_t step_num = 0;
  if (absl::ConsumePrefix(&step_str, "ProfilerStep#") &&
      absl::SimpleAtoi(step_str, &step_num) && step_num >= 0) {
    return tsl::profiler::TraceMeEncode("ProfilerStep",
                                        {{"_r", 1},
                                         {"step_num", step_num},
                                         {"pt_correlation_id", fn.handle()}});
  }
  // Any other `#` would also be parsed as the start of TraceMe metadata, which
  // truncates the name and drops `pt_correlation_id`, so replace it.
  if (absl::StrContains(name, '#')) {
    return tsl::profiler::TraceMeEncode(absl::StrReplaceAll(name, {{"#", "_"}}),
                                        {{"pt_correlation_id", fn.handle()}});
  }
  return tsl::profiler::TraceMeEncode(name,
                                      {{"pt_correlation_id", fn.handle()}});
}

// The callback function that is called when a RecordFunction is pushed.
// It creates a TraceMe instance and returns a XProfObserverContext.
// Returns nullptr if there is no active XProf session, allowing PyTorch to
// bypass state tracking and avoid unnecessary heap allocations.
absl_nullable std::unique_ptr<at::ObserverContext> OnFunctionEnter(
    const at::RecordFunction& fn) {
  // Fast-path check: if
  //   1. no XProf session (local or remote) is active, or
  //   2. profiling is not enabled
  // return immediately to avoid the heap allocation of `XProfObserverContext`.
  if (!tsl::profiler::TraceMe::Active() || !IsProfilerEnabled()) {
    return nullptr;
  }
  return std::make_unique<XProfObserverContext>(
      tsl::profiler::TraceMe([&] {  // REF_CAPTURE_OK=called synchronously
        return EncodeRecordFunction(fn);
      }));
}

// The callback function that is called when a RecordFunction is popped.
void OnFunctionExit(const at::RecordFunction& /*fn*/,
                    at::ObserverContext* /*context_ptr*/) {
  // TraceMe destructor handles the end event.
}

// Session-scoped TSL profiler that activates an `XProfCallbackHandler` for the
// duration of a host-tracing `tsl::ProfilerSession`.
class RecordFunctionTracer : public tsl::profiler::ProfilerInterface {
 public:
  absl::Status Start() override {
    if (!handler_.has_value()) {
      handler_.emplace();
    }
    return absl::OkStatus();
  }

  absl::Status Stop() override {
    handler_.reset();
    return absl::OkStatus();
  }

  absl::Status CollectData(tensorflow::profiler::XSpace* /*space*/) override {
    // Events emitted via `tsl::profiler::TraceMe` are collected into the
    // `/host:CPU` XPlane by XLA's `HostTracer`.
    return absl::OkStatus();
  }

 private:
  std::optional<XProfCallbackHandler> handler_;
};

std::unique_ptr<tsl::profiler::ProfilerInterface> CreateRecordFunctionTracer(
    const tensorflow::ProfileOptions& options) {
  if (options.host_tracer_level() == 0) {
    return nullptr;
  }
  return std::make_unique<RecordFunctionTracer>();
}

}  // namespace

XProfCallbackHandler::XProfCallbackHandler()
    : handle_(at::addGlobalCallback(
          // It is safe for OnFunctionEnter to return nullptr. PyTorch handles
          // null contexts natively and passes them to OnFunctionExit, which
          // safely ignores them.
          at::RecordFunctionCallback(OnFunctionEnter, OnFunctionExit)
              .needsIds(true))) {}

void XProfCallbackHandler::RegisterTracerFactory() {
  [[maybe_unused]] static const bool registered = []() {
    tsl::profiler::RegisterProfilerFactory(&CreateRecordFunctionTracer);
    return true;
  }();
}

namespace {

[[maybe_unused]] const bool kRecordFunctionTracerRegistered = []() {
  XProfCallbackHandler::RegisterTracerFactory();
  return true;
}();

}  // namespace

}  // namespace torch_tpu
