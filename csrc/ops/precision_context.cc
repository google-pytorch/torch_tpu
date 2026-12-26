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

#include "csrc/ops/precision_context.h"

#include <atomic>
#include <optional>
#include <string_view>

#include "ATen/Context.h"
#include "absl/log/absl_check.h"
#include "absl/strings/str_cat.h"
#include "csrc/common/cache_key.h"
#include "csrc/common/context_manager.h"
#include "csrc/common/context_states.h"
#include "csrc/common/to_string.h"
#include "csrc/common/warnings.h"
#include "stablehlo/dialect/StablehloOps.h"

namespace torch_tpu {

static std::atomic<mlir::stablehlo::Precision> g_global_precision{
    mlir::stablehlo::Precision::DEFAULT};  // EXPLICIT_PRECISION_OK=global state

void PySetGlobalPrecision(mlir::stablehlo::Precision precision) {
  g_global_precision.store(precision, std::memory_order_seq_cst);
}

mlir::stablehlo::Precision PyGetGlobalPrecision() {
  return g_global_precision.load(std::memory_order_seq_cst);
}

void PyPushPrecision(mlir::stablehlo::Precision precision) {
  PushContextState<PrecisionContextState>(precision);
}

void PyPopPrecision() { PopContextState<PrecisionContextState>(); }

namespace {

// The resolved precision and the precision source it came from.
struct ResolvedPrecision {
  mlir::stablehlo::Precision precision;
  bool from_global;
  bool has_explicit_context;
};

// Resolves the current python thread's precision. Precedence order:
// 1. Thread-local `PrecisionContextState` (`with torch.tpu.precision(...):`)
// 2. ATen `at::NoTF32Guard` (`HIGHEST` when active)
// 3. Global precision setting (`PyGetGlobalPrecision()`)
[[nodiscard]] ResolvedPrecision ResolvePrecision() {
  const auto state = GetContextState<PrecisionContextState>();
  if (state.has_value()) {
    return {state.value(), /*from_global=*/false,
            /*has_explicit_context=*/true};
  }
  // Use `should_disable_tf32()` rather than
  // `should_disable_fp32_reduced_precision()` for compatibility with the OSS
  // pinned PyTorch release, where `should_disable_fp32_reduced_precision()` is
  // not yet defined.
  if (at::NoTF32Guard::should_disable_tf32()) {
    return {mlir::stablehlo::Precision::HIGHEST,  // EXPLICIT_PRECISION_OK=ATen
                                                  // NoTF32Guard
            /*from_global=*/false, /*has_explicit_context=*/false};
  }
  return {PyGetGlobalPrecision(), /*from_global=*/true,
          /*has_explicit_context=*/false};
}

}  // namespace

// Returns the current python thread's precision (see `ResolvePrecision()`).
// It's unsafe in the sense that it doesn't ensure that the precision is
// included in an op's cache key. Warns once when a non-default global
// precision is in effect.
[[nodiscard]] mlir::stablehlo::Precision PyUnsafeGetPrecision() {
  const ResolvedPrecision resolved = ResolvePrecision();
  if (!resolved.from_global) {
    return resolved.precision;
  }

  const auto current_global_precision = resolved.precision;

  if (current_global_precision !=
      mlir::stablehlo::Precision::DEFAULT) {  // EXPLICIT_PRECISION_OK=root
                                              // usage
    TT_WARN_ONCE(
        WarningCategory::kPerformance,
        absl::StrCat("TPU is using ", ToString(current_global_precision),
                     " precision as requested, but performance may be "
                     "significantly lower. Consider using ",
                     "torch.set_float32_matmul_precision('medium') for better ",
                     "performance."));
  }

  return current_global_precision;
}

int PyGetPrecisionGuardKey() {
  const ResolvedPrecision resolved = ResolvePrecision();
  return (static_cast<int>(resolved.precision) << 1) |
         static_cast<int>(resolved.has_explicit_context);
}

[[nodiscard]] mlir::stablehlo::Precision GetAndAddPrecisionTo(
    OpParamCacheKeys& param_keys, const std::string_view param_name) {
  const auto precision = PyUnsafeGetPrecision();
  ABSL_CHECK_OK(param_keys.SetParam(param_name, precision));  // CRASH_OK
  return precision;
}

[[nodiscard]] mlir::stablehlo::Precision GetAndAddPrecisionWithDefaultTo(
    OpParamCacheKeys& param_keys,
    const mlir::stablehlo::Precision default_precision,
    const std::string_view param_name) {
  const auto state = GetContextState<PrecisionContextState>();
  const mlir::stablehlo::Precision precision =
      state.value_or(default_precision);
  ABSL_CHECK_OK(param_keys.SetParam(param_name, precision));  // CRASH_OK
  return precision;
}

}  // namespace torch_tpu
