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

#include "csrc/common/env_vars.h"

#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "absl/base/attributes.h"
#include "absl/base/const_init.h"
#include "absl/base/no_destructor.h"
#include "absl/base/thread_annotations.h"
#include "absl/cleanup/cleanup.h"
#include "absl/container/flat_hash_set.h"
#include "absl/functional/function_ref.h"
#include "absl/log/absl_check.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/str_replace.h"
#include "absl/synchronization/mutex.h"
#include "csrc/common/symbol_stage.h"
#include "csrc/common/warnings.h"
#include "xla/debug_options_flags.h"

namespace torch_tpu::internal {
namespace {

// Coordinates temporary `XLA_FLAGS` sanitization during deviceless compilation
// with `EnsureRankIsExpandedInEnvVars()` and `GetEnvOnce<kXlaFlagsEnvVar>()`.
// Lock ordering: always acquired before `memoized_env_vars_mutex`.
ABSL_CONST_INIT absl::Mutex xla_flags_mutex(absl::kConstInit);
ABSL_CONST_INIT bool deviceless_sanitizing ABSL_GUARDED_BY(xla_flags_mutex) =
    false;
thread_local int  // CPP_THREAD_LOCAL_OK=per-thread re-entry
    sanitizing_depth_on_this_thread = 0;

bool IsNotSanitizing(bool* sanitizing) { return !*sanitizing; }

void WaitUntilNotSanitizingLocked()
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(xla_flags_mutex) {
  xla_flags_mutex.Await(
      absl::Condition(IsNotSanitizing, &deviceless_sanitizing));
}

ABSL_CONST_INIT absl::Mutex memoized_env_vars_mutex(absl::kConstInit);

// The names of the env vars whose values have been memoized by GetEnvOnce().
// The names are keyed by content rather than by address, as the kFooEnvVar
// arrays may have different addresses in different shared libraries. They
// point to the static kFooEnvVar arrays, so they never dangle.
absl::flat_hash_set<std::string_view>& MemoizedEnvVars()
    ABSL_EXCLUSIVE_LOCKS_REQUIRED(memoized_env_vars_mutex) {
  static absl::NoDestructor<absl::flat_hash_set<std::string_view>>
      memoized_env_vars;
  return *memoized_env_vars;
}

bool IsEnvVarMemoizedLocked(std::string_view name) {
  absl::MutexLock lock(memoized_env_vars_mutex);
  return MemoizedEnvVars().contains(name);
}

// Records that GetEnvOnce() has memoized the value of the env var with the
// given name. Thread-safe.
void MarkEnvVarMemoized(std::string_view name) {
  absl::MutexLock lock(memoized_env_vars_mutex);
  MemoizedEnvVars().insert(name);
}

// Crashes if GetEnvOnce() has memoized the value of the env var with the given
// name. Thread-safe.
void CheckEnvVarNotMemoized(std::string_view name) {
  absl::MutexLock lock(memoized_env_vars_mutex);
  ABSL_CHECK(!MemoizedEnvVars().contains(name))  // CRASH_OK
      << "SafeSetEnv() or SafeUnsetEnv() called on " << name
      << " after its value was memoized by GetEnvOnce(). The new value would "
         "be ignored by GetEnvOnce(). If TorchTPU needs to change the env var "
         "at runtime, read it with std::getenv instead of GetEnvOnce().";
}

bool IsFlagNameChar(const unsigned char c) {
  return absl::ascii_isascii(c) &&
         (c == '-' || c == '_' || absl::ascii_isalnum(c));
}

size_t AdvanceQuotedSpan(const std::string_view flags, size_t cur,
                         const char quote) {
  for (; cur < flags.size() && flags[cur] != quote; ++cur) {
    if (quote == '"' && flags[cur] == '\\' && cur + 1 < flags.size()) {
      ++cur;
    }
  }
  return cur < flags.size() ? cur + 1 : cur;
}

std::string DecodeQuotedXlaFlag(const std::string_view flags,
                                const size_t start, const size_t quote_pos,
                                size_t& pos) {
  const char quote = flags[quote_pos];
  std::string decoded(flags.substr(start, quote_pos - start));
  size_t cur = quote_pos + 1;
  for (; cur < flags.size() && flags[cur] != quote; ++cur) {
    char c = flags[cur];
    if (quote == '"' && c == '\\' && cur + 1 < flags.size()) {
      ++cur;
      c = flags[cur];
    }
    decoded.push_back(c);
  }
  if (cur < flags.size()) {
    ++cur;
  }
  pos = cur;
  return decoded;
}

}  // namespace

void SafeSetEnvImpl(const char* name, const std::string& value) {
  CheckEnvVarNotMemoized(name);
  setenv(name, value.c_str(),  // SETENV_OK=implementing SafeSetEnv().
         /*overwrite=*/1);
}

void SafeUnsetEnvImpl(const char* name) {
  CheckEnvVarNotMemoized(name);
  unsetenv(name);  // SETENV_OK=implementing SafeUnsetEnv().
}

std::optional<std::string_view> NextRawXlaFlagSlice(
    const std::string_view flags, size_t& pos) {
  while (pos < flags.size() &&
         absl::ascii_isspace(static_cast<unsigned char>(flags[pos]))) {
    ++pos;
  }
  if (pos >= flags.size()) {
    return std::nullopt;
  }
  const size_t start = pos;
  if (flags[pos] == '\'' || flags[pos] == '"') {
    pos = AdvanceQuotedSpan(flags, pos + 1, flags[pos]);
    return flags.substr(start, pos - start);
  }
  if (flags[pos] == '-') {
    size_t e = pos;
    while (e < flags.size() &&
           IsFlagNameChar(static_cast<unsigned char>(flags[e]))) {
      ++e;
    }
    if (e < flags.size() && flags[e] == '=' && e + 1 < flags.size() &&
        (flags[e + 1] == '\'' || flags[e + 1] == '"')) {
      pos = AdvanceQuotedSpan(flags, e + 2, flags[e + 1]);
      return flags.substr(start, pos - start);
    }
  }
  while (pos < flags.size() &&
         !absl::ascii_isspace(static_cast<unsigned char>(flags[pos]))) {
    ++pos;
  }
  return flags.substr(start, pos - start);
}

// GetEnvOnce() calls this at most once per env var, so the TT_WARN() calls
// below warn at most once per env var, like TT_WARN_ONCE() in a function
// template would.
std::optional<std::string> ReadEnvForGetEnvOnceUnlocked(
    const char* name, const SymbolStage stage) {
  MarkEnvVarMemoized(name);
  const char* const env_var =  //
      std::getenv(name);       // GETENV_OK=implementing GetEnvOnce().
  if (env_var == nullptr) return std::nullopt;
  if (env_var[0] == '\0') return std::string();

  // The env var is set to a non-empty string. Warn the user if the env var is
  // experimental or deprecated.
  if (stage.is_experimental()) {
    TT_WARN(WarningCategory::kExperimentalApi, "the ", name,
            " environment variable is an experimental feature and may "
            "change or be removed without notice.");
  } else if (stage.is_deprecated()) {
    const auto deprecated_since = stage.version();
    TT_WARN(WarningCategory::kDeprecatedApi, "the ", name,
            " environment variable is deprecated since TorchTPU v",
            deprecated_since, " and will be removed in a future release.");
  }
  return std::string(env_var);
}

// GetEnvOnce() calls this at most once per env var, so the TT_WARN() calls
// below warn at most once per env var, like TT_WARN_ONCE() in a function
// template would.
std::optional<std::string> ReadEnvForGetEnvOnce(const char* name,
                                                const SymbolStage stage) {
  if (std::string_view(name) == kXlaFlagsEnvVar) {
    ABSL_CHECK_EQ(sanitizing_depth_on_this_thread, 0)  // CRASH_OK
        << "Cannot call GetEnvOnce<XLA_FLAGS> synchronously inside "
           "RunWithSanitizedDevicelessXlaFlags(). This is a TorchTPU bug.";
    absl::MutexLock lock(xla_flags_mutex);
    WaitUntilNotSanitizingLocked();
    return ReadEnvForGetEnvOnceUnlocked(name, stage);
  }
  return ReadEnvForGetEnvOnceUnlocked(name, stage);
}

// Like ReadEnvForGetEnvOnce(), called at most once per env var by
// GetBooleanEnvOnce().
std::optional<bool> ParseBooleanEnv(const char* name,
                                    const std::optional<std::string>& env_var) {
  if (!env_var.has_value()) {
    return std::nullopt;
  }
  bool result = false;
  if (absl::SimpleAtob(*env_var, &result)) {
    return result;
  }
  TT_WARN(WarningCategory::kCorrectness, "expected environment variable ", name,
          " to be a Boolean (e.g., '1', '0', 'true', 'false'), got '", *env_var,
          "'");
  return std::nullopt;
}

// Like ReadEnvForGetEnvOnce(), called at most once per env var by
// GetIntegerEnvOnce().
void WarnInvalidIntegerEnv(const char* name, const std::string_view value) {
  TT_WARN(WarningCategory::kCorrectness, "expected environment variable ", name,
          " to be an integer, got '", value, "'");
}

}  // namespace torch_tpu::internal

namespace torch_tpu {

std::string ExpandRankPlaceholder(const std::string_view value,
                                  const int rank) {
  std::string expanded(value);
  if (absl::StrContains(expanded, "${RANK}")) {
    absl::StrReplaceAll({{"${RANK}", absl::StrCat(rank)}}, &expanded);
  }
  return expanded;
}

std::string StripRankPlaceholderTokens(const std::string_view flags) {
  const std::string_view trimmed = absl::StripLeadingAsciiWhitespace(flags);
  if (trimmed.empty()) {
    return "";
  }
  // XLA's `SetArgvFromEnv` treats any non-empty `XLA_FLAGS` whose first
  // non-whitespace character is not `-` as a single flag-file path rather
  // than whitespace-separated flag tokens.
  if (trimmed.front() != '-') {
    return absl::StrContains(flags, "${RANK}") ? "" : std::string(flags);
  }
  std::vector<std::string_view> kept;
  size_t pos = 0;
  while (const std::optional<std::string_view> raw =
             internal::NextRawXlaFlagSlice(flags, pos)) {
    if (absl::StrContains(*raw, "${RANK}")) {
      // If this token is a value argument for a preceding `--flag` without `=`,
      // drop the flag token too so it does not consume the following flag.
      if (!absl::StartsWith(*raw, "-") && !kept.empty() &&
          absl::StartsWith(kept.back(), "-") &&
          !absl::StrContains(kept.back(), '=')) {
        kept.pop_back();
      }
      continue;
    }
    kept.push_back(*raw);
  }
  return absl::StrJoin(kept, " ");
}

std::optional<std::string> ReadXlaFlagsWithoutMemoizing() {
  auto read_raw = []() -> std::optional<std::string> {
    const char* const raw = std::getenv(  // GETENV_OK=must not memoize.
        kXlaFlagsEnvVar);
    if (raw == nullptr) {
      return std::nullopt;
    }
    return std::string(raw);
  };
  // Re-entrant calls on the sanitizing thread read the sanitized `XLA_FLAGS`
  // directly while `deviceless_sanitizing` blocks concurrent external writers.
  if (internal::sanitizing_depth_on_this_thread > 0) {
    return read_raw();
  }
  absl::MutexLock lock(internal::xla_flags_mutex);
  internal::WaitUntilNotSanitizingLocked();
  return read_raw();
}

// Replaces the "${RANK}" placeholder in the given environment variable with the
// given rank.
//
// If the environment variable is not set or does not contain the placeholder,
// this function has no effect.
template <const char* env_var_name>
static bool ExpandRankInEnvVar(const int rank,
                               std::optional<std::string>& pre_expansion) {
  const char* const env_val =
      std::getenv(  // GETENV_OK=need to overwrite the env var below.
          env_var_name);
  if (env_val == nullptr) {
    pre_expansion = std::nullopt;
    return false;
  }
  pre_expansion = std::string(env_val);
  if (!absl::StrContains(*pre_expansion, "${RANK}")) {
    return false;
  }
  SafeSetEnv<env_var_name>(ExpandRankPlaceholder(*pre_expansion, rank));
  return true;
}

namespace {

std::atomic<bool> deviceless_xla_flags_initialized{false};

std::optional<std::string>& PreExpansionXlaFlagsStorage() {
  static absl::NoDestructor<std::optional<std::string>> storage;
  return *storage;
}

std::optional<std::string>& PreExpansionLibtpuInitArgsStorage() {
  static absl::NoDestructor<std::optional<std::string>> storage;
  return *storage;
}

void MarkDevicelessXlaFlagsInitialized() {
  deviceless_xla_flags_initialized.store(true, std::memory_order_release);
}

}  // namespace

void RunWithSanitizedDevicelessXlaFlags(absl::FunctionRef<void()> fn) {
  if (internal::sanitizing_depth_on_this_thread > 0) {
    ++internal::sanitizing_depth_on_this_thread;
    const absl::Cleanup decrement_depth = []() {
      --internal::sanitizing_depth_on_this_thread;
    };
    fn();
    return;
  }

  std::optional<std::string> saved_xla_flags;
  bool sanitizing = false;
  {
    absl::MutexLock lock(internal::xla_flags_mutex);
    internal::WaitUntilNotSanitizingLocked();
    const char* const raw_xla_flags = std::getenv(  // GETENV_OK=temporarily
                                                    // strip unexpanded
                                                    // `${RANK}` tokens during
                                                    // deviceless compile.
        kXlaFlagsEnvVar);
    if (raw_xla_flags != nullptr &&
        absl::StrContains(raw_xla_flags, "${RANK}") &&
        !internal::IsEnvVarMemoizedLocked(kXlaFlagsEnvVar)) {
      saved_xla_flags = std::string(raw_xla_flags);
      const std::string sanitized =
          StripRankPlaceholderTokens(*saved_xla_flags);
      if (sanitized.empty()) {
        SafeUnsetEnv<kXlaFlagsEnvVar>();
      } else {
        SafeSetEnv<kXlaFlagsEnvVar>(sanitized);
      }
      MarkDevicelessXlaFlagsInitialized();
      internal::deviceless_sanitizing = true;
      sanitizing = true;
    }
  }
  if (!sanitizing) {
    fn();
    return;
  }

  ++internal::sanitizing_depth_on_this_thread;
  const absl::Cleanup restore_xla_flags = [&saved_xla_flags]() {
    --internal::sanitizing_depth_on_this_thread;
    absl::MutexLock lock(internal::xla_flags_mutex);
    if (saved_xla_flags.has_value()) {
      SafeSetEnv<kXlaFlagsEnvVar>(*saved_xla_flags);
    }
    internal::deviceless_sanitizing = false;
  };
  fn();
}

std::optional<std::string> NextXlaFlagToken(const std::string_view flags,
                                            size_t& pos) {
  while (pos < flags.size() &&
         absl::ascii_isspace(static_cast<unsigned char>(flags[pos]))) {
    ++pos;
  }
  // Match XLA's ParseArgvFromString, which stops at the first token that does
  // not begin with `-`.
  if (pos >= flags.size() || flags[pos] != '-') {
    return std::nullopt;
  }
  const size_t start = pos;
  size_t e = pos;
  while (e < flags.size() &&
         internal::IsFlagNameChar(static_cast<unsigned char>(flags[e]))) {
    ++e;
  }
  if (e < flags.size() && flags[e] == '=' && e + 1 < flags.size() &&
      (flags[e + 1] == '\'' || flags[e + 1] == '"')) {
    return internal::DecodeQuotedXlaFlag(flags, start, e + 1, pos);
  }
  while (e < flags.size() &&
         !absl::ascii_isspace(static_cast<unsigned char>(flags[e]))) {
    ++e;
  }
  pos = e;
  return std::string(flags.substr(start, pos - start));
}

void EnsureRankIsExpandedInEnvVars() {
  ABSL_CHECK_EQ(internal::sanitizing_depth_on_this_thread, 0)  // CRASH_OK
      << "Cannot call EnsureRankIsExpandedInEnvVars() synchronously inside "
         "RunWithSanitizedDevicelessXlaFlags(). This is a TorchTPU bug.";
  absl::MutexLock lock(internal::xla_flags_mutex);
  internal::WaitUntilNotSanitizingLocked();
  static bool done = false;
  if (done) {
    return;
  }
  done = true;
  const int rank = GetIntegerEnvOnce<kRankEnvVar>().value_or(0);
  const bool expanded_xla_flags =
      ExpandRankInEnvVar<kXlaFlagsEnvVar>(rank, PreExpansionXlaFlagsStorage());
  ExpandRankInEnvVar<kLibtpuInitArgsEnvVar>(
      rank, PreExpansionLibtpuInitArgsStorage());
  if (expanded_xla_flags &&
      deviceless_xla_flags_initialized.load(std::memory_order_acquire)) {
    // Ensure XLA's one-time flags allocation has run, reset flag values to
    // defaults so repeated flags are not duplicated or polluted with stale
    // pre-expansion values, and re-parse the expanded XLA_FLAGS once.
    [[maybe_unused]] const xla::DebugOptions& initialized_debug_opts =
        xla::GetDebugOptionsFromFlags();
    xla::ResetFlagValues();
    xla::ParseDebugOptionFlagsFromEnv(/*reset_envvar=*/true);
  }
}

const std::optional<std::string>& ExpandAndGetXlaFlagsEnvVarOnce() {
  // XLA_FLAGS may reference "${RANK}", so we need to expand it before
  // accessing.
  EnsureRankIsExpandedInEnvVars();
  return GetEnvOnce<kXlaFlagsEnvVar>();
}

const std::optional<std::string>& ExpandAndGetLibtpuInitArgsEnvVarOnce() {
  // LIBTPU_INIT may reference "${RANK}", so we need to expand it before
  // accessing.
  EnsureRankIsExpandedInEnvVars();
  return GetEnvOnce<kLibtpuInitArgsEnvVar>();
}

const std::optional<std::string>& GetPreExpansionXlaFlagsEnvVarOnce() {
  EnsureRankIsExpandedInEnvVars();
  return PreExpansionXlaFlagsStorage();
}

const std::optional<std::string>& GetPreExpansionLibtpuInitArgsEnvVarOnce() {
  EnsureRankIsExpandedInEnvVars();
  return PreExpansionLibtpuInitArgsStorage();
}

}  // namespace torch_tpu
