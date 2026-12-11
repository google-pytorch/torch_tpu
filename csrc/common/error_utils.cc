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

#include "csrc/common/error_utils.h"

#include <dirent.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <ios>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "ATen/core/ATen_fwd.h"
#include "ATen/core/TensorBody.h"
#include "absl/base/no_destructor.h"
#include "absl/container/flat_hash_map.h"
#include "absl/log/absl_check.h"
#include "absl/log/absl_log.h"
#include "absl/numeric/int128.h"
#include "absl/status/status.h"
#include "absl/status/statusor.h"
#include "absl/strings/ascii.h"
#include "absl/strings/match.h"
#include "absl/strings/numbers.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/str_join.h"
#include "absl/strings/strip.h"
#include "absl/strings/substitute.h"
#include "absl/types/span.h"
#include "c10/core/Device.h"
#include "c10/core/DeviceGuard.h"
#include "c10/core/ScalarType.h"
#include "c10/core/WrapDimMinimal.h"
#include "c10/core/impl/DeviceGuardImplInterface.h"
#include "c10/util/ArrayRef.h"  // IWYU pragma: keep for IntArrayRef
#include "c10/util/Exception.h"
#include "c10/util/Optional.h"
#include "c10/util/StringUtil.h"
#include "csrc/common/device_type.h"
#include "csrc/common/env_vars.h"
#include "csrc/common/status_builder.h"
#include "csrc/common/utils.h"
#include "csrc/eager/eager_mode.h"
#include "csrc/ops/python_context.h"
#include "re2/re2.h"
#include "torch/headeronly/core/ScalarType.h"

namespace torch_tpu {
namespace {

// Returns whether `message` starts with one of the words that are allowed to
// start an error message with an uppercase letter. This is an exception to the
// rule that error messages must start with a lowercase letter.
//
// The allowed word must be matched as a whole word. For example, "XLA" matches
// "XLA compiler" and "XLA's", but not "XLAB".
[[nodiscard]] bool StartsWithAllowedUppercaseWord(
    const std::string_view message) {
  static const LazyRE2 kAllowedUppercaseStartingWordPattern = {
      R"(^(TorchTPU|PjRt|XLA|PyTorch|JAX)\b)"};
  return RE2::PartialMatch(message, *kAllowedUppercaseStartingWordPattern);
}

// The same dtype has different names in PyTorch and StableHLO. This struct
// stores the pair of names for a particular dtype.
struct DTypeNames {
  std::string_view torch;
  std::string_view stablehlo;
};

// Maps between PyTorch and StableHLO dtype names.
//
// The order doesn't affect the checks: each StableHLO type name is matched as a
// whole word (see `ValidateNoStableHloTypeName()`), so e.g. "f16" doesn't
// match "bf16".
constexpr std::array<DTypeNames, 19> kDtypeNames{{
    // go/keep-sorted start
    {.torch = "bfloat16", .stablehlo = "bf16"},
    {.torch = "bool", .stablehlo = "pred"},
    {.torch = "complex128", .stablehlo = "complexf64"},
    {.torch = "complex64", .stablehlo = "complexf32"},
    {.torch = "float16", .stablehlo = "f16"},
    {.torch = "float32", .stablehlo = "f32"},
    {.torch = "float64", .stablehlo = "f64"},
    {.torch = "int16", .stablehlo = "i16"},
    {.torch = "int2", .stablehlo = "i2"},
    {.torch = "int32", .stablehlo = "i32"},
    {.torch = "int4", .stablehlo = "i4"},
    {.torch = "int64", .stablehlo = "i64"},
    {.torch = "int8", .stablehlo = "i8"},
    {.torch = "uint16", .stablehlo = "ui16"},
    {.torch = "uint2", .stablehlo = "ui2"},
    {.torch = "uint32", .stablehlo = "ui32"},
    {.torch = "uint4", .stablehlo = "ui4"},
    {.torch = "uint64", .stablehlo = "ui64"},
    {.torch = "uint8", .stablehlo = "ui8"},
    // go/keep-sorted end
}};

// Default message for error message checks' pre-condition violations.
constexpr std::string_view kErrorMessageCheckPreconditionViolated =
    "Error message check pre-condition violated. This indicates a bug in "
    "TorchTPU's error message format checker.";

// The Validate*() functions below each check one error message guideline.
// They return a description of the violation if `message` doesn't follow the
// guideline, or std::nullopt if it does.

// Validates that the message is neither empty nor just whitespace.
std::optional<std::string> ValidateNotBlank(const std::string_view message) {
  if (absl::StripAsciiWhitespace(message).empty()) {
    return "The error message must not be whitespace only.";
  }
  return std::nullopt;
}

// Validates that the message has no leading whitespace.
// Pre-conditions: The message must not be empty.
std::optional<std::string> ValidateNoLeadingWhitespace(
    const std::string_view message) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;

  const size_t num_leading_whitespace =
      message.size() - absl::StripLeadingAsciiWhitespace(message).size();
  if (num_leading_whitespace != 0) {
    return absl::StrCat(
        "The error message must not start with whitespace. Remove the ",
        num_leading_whitespace, " leading whitespace character(s).");
  }
  return std::nullopt;
}

// Validates that the message has no trailing whitespace.
// Pre-conditions: The message must not be empty.
std::optional<std::string> ValidateNoTrailingWhitespace(
    const std::string_view message) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;

  const size_t num_trailing_whitespace =
      message.size() - absl::StripTrailingAsciiWhitespace(message).size();
  if (num_trailing_whitespace != 0) {
    return absl::StrCat(
        "The error message must not end with whitespace. Remove the "
        "trailing ",
        num_trailing_whitespace, " whitespace character(s).");
  }
  return std::nullopt;
}

// Validates that the message doesn't start with an uppercase letter.
// Pre-conditions:
//   - The error message must not be empty.
//   - The error message must not start with whitespace.
//
// The first character of `message` must be lower-case. We intentionally allow
// other characters, e.g. punctuation and numbers.
//
// We also allow the message to start with specific allowed words (e.g.,
// "TorchTPU", "PjRt", "XLA", "PyTorch", "JAX").
//
// Examples (the "ones(): " prefix is just for illustration purposes):
//     [good] ones(): dimensions...
//     [good] ones(): TorchTPU does not support...
//      [bad] ones(): Dimensions...
//                    |
//                    |_ `message` starts from this character.
std::optional<std::string> ValidateNoUppercaseStart(
    const std::string_view message) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;
  ABSL_CHECK(  // CRASH_OK
      !absl::ascii_isspace(message.front()))
      << kErrorMessageCheckPreconditionViolated;

  if (StartsWithAllowedUppercaseWord(message)) {
    return std::nullopt;
  }

  if (absl::ascii_isupper(message.front())) {
    return "The error message must start with a lowercase character.";
  }
  return std::nullopt;
}

// Validates that the message does not start with an op or function call name
// (e.g. "foo()" or "foo(): "). Pre-conditions: The error message must not be
// empty.
//
// TT_KERNEL automatically prefixes the op name (e.g. "op_name(): "). Error
// messages passed to TT_CHECK_THROW should not include an op name prefix.
std::optional<std::string> ValidateDoesNotStartWithOpName(
    const std::string_view message) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;

  // Matches an optionally qualified identifier (e.g. "foo", "torch.foo", or
  // "at::foo") followed by empty call parentheses with optional whitespace
  // (e.g. "()" or "( )") at the beginning of the message.
  static const LazyRE2 kOpNamePrefixPattern = {
      R"(^([a-zA-Z_]\w*(\.|::))*[a-zA-Z_]\w*\s*\(\s*\))"};

  if (RE2::PartialMatch(message, *kOpNamePrefixPattern)) {
    return "The error message should not start with an op name (e.g. 'op()' or "
           "'op(): ') as that is automatically added by TT_KERNEL.";
  }
  return std::nullopt;
}

// Validates that the message ends with an alphanumeric or allowed character.
//
// Pre-conditions:
//   - The error message must not be empty.
//   - The error message must not end with whitespace.
//
// The last character of `message` must be either alphanumeric or other
// allowed characters (see kAllowedCharacters).
std::optional<std::string> ValidateLastChar(const std::string_view message) {
  // Each character allowed to appear at the end must be followed by an
  // explanation.
  //   - ']': covers error messages ending with lists and shapes
  //   - ')': covers error messages ending with tuples and actual parenthesis
  //   - '}': covers error messages ending with shapes in braces
  //   - '>': covers error messages ending with templated types
  //   - "'": covers error messages ending with quoted devices or arbitrary
  //          strings (e.g. 'tpu')
  //   - '"': covers error messages ending with double-quoted strings (e.g.
  //          Python repr of strings containing single quotes)
  constexpr std::string_view kAllowedCharacters = "])}>'\"";

  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;
  ABSL_CHECK(  // CRASH_OK
      !absl::ascii_isspace(message.back()))
      << kErrorMessageCheckPreconditionViolated;

  const char last_char = message.back();
  if (absl::ascii_isalnum(last_char) ||
      absl::StrContains(kAllowedCharacters, last_char)) {
    return std::nullopt;
  }

  return absl::StrCat(
      "The error message must end with either an alpha-numeric character "
      "or one of the following characters: ",
      kAllowedCharacters);
}

// Validates that, if the message states the expected condition or the actual
// value, it's in the "expected ..., got ..." format.
//
// Pre-conditions: The error message must not be empty.
//
// This function is composed of 2 steps:
//
//     1. Identify whether the error message states the expected condition or
//        actual value. We do that by looking for the presence of the following
//        words:
//         - "... expected ..."
//         - "..., got ..." (or ". Got")
//         - "..., but got ..." (or ". But got")
//
//     2. If (1) is true, check that it follows the following format:
//         - expected ..., got ...
std::optional<std::string> ValidateExpectedGotFormat(
    const std::string_view message) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;

  static LazyRE2 kExpectedConditionOrActualValuePattern = {
      R"((.*\bexpected\b.*|.*[.,]\s*\b(?i:got|but got)\b.*))"};
  static LazyRE2 kExpectedGotPattern = {R"(^expected\b.*, got\b.*)"};

  if (RE2::FullMatch(message, *kExpectedConditionOrActualValuePattern) &&
      !RE2::FullMatch(message, *kExpectedGotPattern)) {
    return "The error message states an expected condition or the actual "
           "value (i.e. contains \"expected\", or \", (but) got\" "
           "strings). Therefore, it must be in the following format: "
           "\"expected ..., got ...\".";
  }
  return std::nullopt;
}

// Validates that the message doesn't use the phrase "non-negative" (or its
// variants "nonnegative" and "non negative", case-insensitive). Conditions
// must be stated with ">= 0" instead, e.g. "expected dim to be >= 0, got -1".
//
// Only whole words are matched, so identifiers such as "is_nonnegative" or
// "non_negative_slope" are not flagged.
//
// Pre-conditions: The error message must not be empty.
std::optional<std::string> ValidateNoNonNegative(
    const std::string_view message) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;

  static const LazyRE2 kNonNegativePattern = {R"((?i)(\bnon[-\s]?negative\b))"};

  std::string match;
  if (RE2::PartialMatch(message, *kNonNegativePattern, &match)) {
    return absl::StrCat(
        "The error message must not contain \"non-negative\" (found \"", match,
        "\"). Use \">= 0\" instead, in the format \"expected <X> to be >= 0, "
        "got <value>\", e.g. \"expected dim to be >= 0, got -1\".");
  }
  return std::nullopt;
}

// Validates that the message shows the given dtype by its official PyTorch
// name, as opposed to its StableHLO/XLA type name:
//     - "float32" vs. "f32"
//     - "int32" vs. "si32"
//     - "int64" vs. "si64"
//     - "bool" vs. "pred"
//     - "bfloat16" vs. "bf16".
//
// Pre-conditions: The error message must not be empty.
std::optional<std::string> ValidateNoStableHloTypeName(
    const std::string_view message, const DTypeNames& pair) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;

  const std::string type_name_regex =
      absl::StrCat("\\b", pair.stablehlo, "\\b");

  if (RE2::PartialMatch(message, type_name_regex)) {
    return absl::StrCat(
        "The error message must use the PyTorch dtype names instead of "
        "the StableHLO type names, e.g. it must show '",
        pair.torch, "' instead of '", pair.stablehlo,
        "'. Use ToString(mlir::ElementType) for retrieving the PyTorch "
        "dtype name.");
  }
  return std::nullopt;
}

// Maps the legacy name of each dtype, i.e. the name of its c10::ScalarType
// enumerator (e.g. "Long"), which is what streaming a c10::ScalarType prints,
// to its PyTorch dtype name (e.g. "int64"). Derived from c10 so that it's
// always in sync with it.
[[nodiscard]] const absl::flat_hash_map<std::string, std::string>&
GetLegacyToTorchDtypeNames() {
  static const absl::NoDestructor<absl::flat_hash_map<std::string, std::string>>
      kNames([] {
        absl::flat_hash_map<std::string, std::string> names;
        // The c10::ScalarType enumerators are contiguous, starting at 0, with
        // `Undefined` right after the last valid one.
        for (int i = 0; i < static_cast<int>(c10::ScalarType::Undefined); ++i) {
          const auto scalar_type = static_cast<c10::ScalarType>(i);
          // c10's string for a ScalarType is its legacy name, which is exactly
          // what we need here, so torch_tpu::ToString() doesn't apply.
          const char* const legacy =
              c10::toString(scalar_type);  // C10_TOSTRING_OK=need legacy name
          // Store copies rather than views of c10's strings, since their
          // lifetimes vary across PyTorch versions (e.g. some return the
          // PyTorch name as a temporary std::string).
          names.emplace(legacy,
                        std::string(c10::getDtypeNames(scalar_type).first));
        }
        return names;
      }());
  return *kNames;
}

// Validates that the message shows dtypes by their official PyTorch names, as
// opposed to their legacy c10::ScalarType names, which streaming a
// c10::ScalarType produces:
//     - "int64" vs. "Long"
//     - "float32" vs. "Float"
//     - "bool" vs. "Bool"
//     - "complex64" vs. "ComplexFloat".
//
// Pre-conditions: The error message must not be empty.
//
// The legacy names are matched as whole words and case-sensitively, so the
// PyTorch names (e.g. "bool", "bfloat16") and identifiers that merely contain a
// legacy name (e.g. "IntArrayRef", "kLong") are not flagged.
std::optional<std::string> ValidateNoLegacyScalarTypeName(
    const std::string_view message) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;

  // Captures the legacy name, e.g. "\b(Byte|Char|...)\b".
  static const absl::NoDestructor<RE2> kLegacyNamePattern(absl::StrCat(
      "\\b(",
      absl::StrJoin(GetLegacyToTorchDtypeNames(), "|",
                    [](std::string* out, const auto& legacy_and_torch) {
                      absl::StrAppend(out, legacy_and_torch.first);
                    }),
      ")\\b"));
  ABSL_CHECK(kLegacyNamePattern->ok())  // CRASH_OK
      << kErrorMessageCheckPreconditionViolated;

  std::vector<std::string> replacements;
  std::string_view input = message;
  std::string_view legacy;
  while (RE2::FindAndConsume(&input, *kLegacyNamePattern, &legacy)) {
    const auto it = GetLegacyToTorchDtypeNames().find(legacy);
    ABSL_CHECK(it != GetLegacyToTorchDtypeNames().end())  // CRASH_OK
        << kErrorMessageCheckPreconditionViolated;
    replacements.push_back(
        absl::StrCat("'", it->first, "' with '", it->second, "'"));
  }

  if (!replacements.empty()) {
    return absl::StrCat(
        "The error message must use the PyTorch dtype names instead of the "
        "legacy c10::ScalarType names. Replace ",
        absl::StrJoin(replacements, ", "),
        ". Use ToString(at::ScalarType) for retrieving the PyTorch dtype "
        "name.");
  }
  return std::nullopt;
}

// Validates that the message writes the PyTorch dtype names plainly, i.e.
// without the "torch." prefix and without quotes:
//     - "int32" vs. "torch.int32"
//     - "float32" vs. "'float32'", "\"float32\"" or "`float32`".
//
// Pre-conditions: The error message must not be empty.
//
// Backticks are rejected along with single and double quotes, since they are
// just another way of quoting. Quotes are only flagged when they immediately
// enclose a dtype name (optionally with the "torch." prefix), so quoted strings
// that merely contain one (e.g. "'int32 tensor'") are not flagged. The dtype
// names are matched as whole words, so identifiers that merely start with one
// (e.g. "int32_t", "torch.int32x") are not flagged either.
std::optional<std::string> ValidateNoPrefixedOrQuotedDtypeName(
    const std::string_view message) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;

  // Captures the prefixed or quoted dtype name, e.g. "torch.int32" or
  // "'int32'".
  static const absl::NoDestructor<RE2> kPrefixedOrQuotedNamePattern([] {
    const std::string names =
        absl::StrJoin(GetLegacyToTorchDtypeNames(), "|",
                      [](std::string* out, const auto& legacy_and_torch) {
                        absl::StrAppend(out, legacy_and_torch.second);
                      });
    return absl::Substitute(
        R"re(('(?:torch\.)?(?:$0)'|"(?:torch\.)?(?:$0)"|`(?:torch\.)?(?:$0)`)re"
        R"re(|\btorch\.(?:$0)\b))re",
        names);
  }());
  ABSL_CHECK(kPrefixedOrQuotedNamePattern->ok())  // CRASH_OK
      << kErrorMessageCheckPreconditionViolated;

  std::vector<std::string> replacements;
  std::string_view input = message;
  std::string_view prefixed_or_quoted;
  while (RE2::FindAndConsume(&input, *kPrefixedOrQuotedNamePattern,
                             &prefixed_or_quoted)) {
    // Strip the quotes, if any, and then the "torch." prefix, if any.
    std::string_view name = prefixed_or_quoted;
    if (!absl::StartsWith(name, "torch.")) {
      name = name.substr(1, name.size() - 2);
    }
    absl::ConsumePrefix(&name, "torch.");
    replacements.push_back(absl::StrCat(prefixed_or_quoted, " with ", name));
  }

  if (!replacements.empty()) {
    return absl::StrCat(
        "The error message must write the PyTorch dtype names plainly, without "
        "the 'torch.' prefix or quotes. Replace ",
        absl::StrJoin(replacements, ", "), ".");
  }
  return std::nullopt;
}

// Validates that the message writes the dimensionality of tensors as "<N>D"
// when it's a number (e.g. "0D", "5D"), and as "<n>-D" when it's a single
// letter (e.g. "n-D", "N-D").
//
// Pre-conditions: The error message must not be empty.
//
// Examples:
//     [good] expected a 5D tensor, got 2D
//     [good] expected an n-D tensor, got 0D
//      [bad] expected a 5-dimensional tensor (use "5D")
//      [bad] expected a 5-D tensor (use "5D")
//      [bad] expected a 5d tensor (use "5D")
//      [bad] expected an n-dimensional tensor (use "n-D")
//
// To avoid false positives, the dimensionality must be a standalone token:
// it must be at the start of the message, or preceded by whitespace, an opening
// bracket, a quote or a comma. Hence op names and identifiers (e.g. "conv3d",
// "avg_pool2d", "c10d"), hex numbers (e.g. "0x5d"), decimals (e.g. "1.5d") and
// paths (e.g. "ttl=1d") are not matched. Counts of dimensions (e.g. "5 dims",
// "5 dimensions") are not matched either.
//
// "nD" isn't rejected in favor of "n-D", since it can't be told apart from
// words such as "ID". Similarly, "n dimensional" isn't rejected, since it can't
// be told apart from phrases such as "a dimensional mismatch".
std::optional<std::string> ValidateDimensionalityFormat(
    const std::string_view message) {
  ABSL_CHECK(  // CRASH_OK
      !message.empty())
      << kErrorMessageCheckPreconditionViolated;

  // Captures (1) the whole bad dimensionality token, and either (2) its number
  // or (3) its letter.
  static const LazyRE2 kBadDimensionalityPattern = {
      // Start of a standalone token.
      R"((?:^|[\s(\[{'"`,]))"
      R"(()"
      // Number: 5-d, 5-D, 5-dim, 5-dimension, 5-dimensional, 5 dimensional, 5d.
      R"((\d+)(?:-[dD]|-(?i:dim|dimension|dimensional)| (?i:dimensional)|d))"
      R"(|)"
      // Letter: n-d, n-dim, n-dimension, n-dimensional.
      R"(([A-Za-z])-(?:d|(?i:dim|dimension|dimensional)))"
      R"()\b)"};
  ABSL_CHECK(kBadDimensionalityPattern->ok())  // CRASH_OK
      << kErrorMessageCheckPreconditionViolated;

  std::vector<std::string> replacements;
  std::string_view input = message;
  std::string_view token;
  std::optional<std::string_view> number;
  std::optional<std::string_view> letter;
  while (RE2::FindAndConsume(&input, *kBadDimensionalityPattern, &token,
                             &number, &letter)) {
    replacements.push_back(
        number.has_value()
            ? absl::StrCat("'", token, "' with '", *number, "D'")
            : absl::StrCat("'", token, "' with '", *letter, "-D'"));
  }

  if (!replacements.empty()) {
    return absl::StrCat(
        "The error message must write the dimensionality of tensors as "
        "'<N>D' if it's a number (e.g. '5D'), or as '<n>-D' if it's a letter "
        "(e.g. 'n-D'). Replace ",
        absl::StrJoin(replacements, ", "), ".");
  }
  return std::nullopt;
}

// Result of locating an external error sentinel in an error message.
struct SentinelMatch {
  size_t pos;
  internal::ErrorSentinel sentinel;
};

// Returns the earliest external error sentinel in `message`, or std::nullopt
// if none is present.
[[nodiscard]] std::optional<SentinelMatch> FindSentinel(
    const std::string_view message) {
  std::optional<SentinelMatch> earliest_match;
  for (const internal::ErrorSentinel& sentinel :
       internal::ErrorSentinel::kAll) {
    const size_t pos = message.find(sentinel.Marker());
    if (pos != std::string_view::npos &&
        (!earliest_match.has_value() || pos < earliest_match->pos)) {
      earliest_match = SentinelMatch{.pos = pos, .sentinel = sentinel};
    }
  }
  return earliest_match;
}

// Validates that the external error sentinel at `match.pos` is preceded by a
// non-empty context and has no extra surrounding spaces.
//
// Pre-condition: `message` contains `match.sentinel.Marker()` at `match.pos`.
std::optional<std::string> ValidateSentinelFormat(
    const std::string_view message, const SentinelMatch& match) {
  const internal::ErrorSentinel& sentinel = match.sentinel;
  const std::string marker = sentinel.Marker();
  ABSL_CHECK(  // CRASH_OK
      match.pos < message.size())
      << kErrorMessageCheckPreconditionViolated;
  ABSL_CHECK(  // CRASH_OK
      absl::StartsWith(message.substr(match.pos), marker))
      << kErrorMessageCheckPreconditionViolated;

  const std::string_view context = message.substr(0, match.pos);
  const size_t sentinel_end = match.pos + marker.size();
  const std::string_view external_error = message.substr(sentinel_end);

  if (absl::StripAsciiWhitespace(context).empty()) {
    return absl::StrCat(
        "The TorchTPU context must not be empty when using the error sentinel "
        "for ",
        sentinel.GetSourceAndQuotedMarker(),
        ". Make sure to add a context string before.");
  }

  // We already know that `context` contains at least one non-space character
  // (from the previous check). Hence the find will succeed.
  const size_t leading_spaces_start = context.find_last_not_of(' ') + 1;
  const size_t leading_spaces_count = context.size() - leading_spaces_start;
  if (leading_spaces_count != 0) {
    return absl::StrCat("Expected no spaces before the error sentinel for ",
                        sentinel.GetSourceAndQuotedMarker(),
                        " (it already begins with one), got ",
                        leading_spaces_count, ".");
  }

  // `find_first_not_of()` returns npos if `external_error` is empty or all
  // spaces.
  const size_t trailing_spaces_count =
      std::min(external_error.find_first_not_of(' '), external_error.size());

  if (trailing_spaces_count != 0) {
    return absl::StrCat("Expected no spaces after the error sentinel for ",
                        sentinel.GetSourceAndQuotedMarker(),
                        " (it already ends with one), got ",
                        trailing_spaces_count, ".");
  }

  if (absl::StripAsciiWhitespace(external_error).empty()) {
    return absl::StrCat("The error message after the error sentinel for ",
                        sentinel.GetSourceAndQuotedMarker(),
                        " must not be empty.");
  }

  return std::nullopt;
}

// Result of splitting an error message after leading context prefixes.
struct ContextPrefixSplit {
  std::optional<std::string_view> context_prefix;
  std::string_view remaining;
};

// Splits an error message after any leading context prefixes.
//
// Identifies leading context prefixes of the form "failed to ...: " and splits
// the message after the last prefix.
//
// Returns:
//   A ContextPrefixSplit, where:
//     - context_prefix: The last matched context prefix (e.g.,
//       "failed to materialize: "), or std::nullopt if no prefix is present.
//     - remaining: The substring of `message` after all context prefixes.
[[nodiscard]] ContextPrefixSplit SplitAfterContextPrefixes(
    const std::string_view message) {
  // Matches any string and splits it into two parts: zero or more leading
  // context prefixes of the form "failed to ...: ", and the remaining message.
  static const LazyRE2 kMaybeContextPrefixPattern = {
      R"(^(failed to .*?: )*(?s:(.*)))"};

  std::optional<std::string_view> context_prefix;
  std::string_view remaining;

  ABSL_CHECK(  // CRASH_OK=Full match should always work, since we can always
               // fallback to '.*'.
      RE2::FullMatch(message, *kMaybeContextPrefixPattern, &context_prefix,
                     &remaining))
      << "Could not match regex for detecting context prefixes '"
      << kMaybeContextPrefixPattern->pattern()
      << "' against message: " << message;

  return {context_prefix, remaining};
}

// Returns whether `message` starts with a context prefix.
[[nodiscard]] bool StartsWithContextPrefix(const std::string_view message) {
  return SplitAfterContextPrefixes(message).context_prefix.has_value();
}

// Removes all context prefixes from an error message.
//
// Strips all leading context prefixes of the form "failed to ...: " from the
// error message.
//
// Returns:
//   The substring of `message` after all leading context prefixes, or `message`
//   unchanged if no context prefixes are present.
[[nodiscard]] std::string_view RemoveAllContextPrefixes(
    const std::string_view message) {
  return SplitAfterContextPrefixes(message).remaining;
}

// Strips the matched external error sentinel and anything after it.
[[nodiscard]] std::string_view RemoveExternalError(
    const std::string_view message, const SentinelMatch& match) {
  return message.substr(0, match.pos);
}

// Checks that error messages follow the TorchTPU error handling guidelines
// (go/tt-error-guide).
//
// The checks are split into 3 groups, depending on their needed scope:
//   1. Full Error Message
//   2. No External Error Message: (1), but without the external error.
//   3. TorchTPU Core Error Message: (2), but without the context prefixes.
//
// Example:
//   ErrorFormatChecker().Check(error);
class ErrorFormatChecker {
 public:
  // Checks that the message of `error` follows the guidelines. Crashes with an
  // explanation of all violations if it doesn't. A message that holds text
  // written by the user is reported as written, so it isn't checked.
  void Check(const TtError& error) {
    if (internal::IsUserMessage(error.status())) {
      return;
    }
    const auto& source = error.thrown_from();
    CheckOrDie(error.status().message(), source.file, source.line,
               source.function);
  }

  // Checks that `message` follows the guidelines and crashes via
  // ABSL_LOG(FATAL) with an explanation of all violations if it doesn't.
  void CheckOrDie(const std::string_view message, const std::string_view file,
                  const int line, const std::string_view function) {
    violations_.clear();
    CheckMessage(message);
    if (!violations_.empty()) {
      ABSL_LOG(FATAL)  // CRASH_OK
          << ExplainViolations(message, file, line, function);
    }
  }

 private:
  static constexpr std::string_view kFullMessageContext = "";
  static constexpr std::string_view kNoContextPrefixContext =
      "After removing all context prefixes: ";

  [[nodiscard]] static std::string GetNoExternalErrorContext(
      const internal::ErrorSentinel& sentinel) {
    return absl::StrCat("After removing the error from ", sentinel.Source(),
                        ": ");
  }

  [[nodiscard]] static std::string GetNoPrefixAndNoExternalErrorContext(
      const internal::ErrorSentinel& sentinel) {
    return absl::StrCat(absl::StripSuffix(kNoContextPrefixContext, ": "),
                        " and the error from ", sentinel.Source(), ": ");
  }

  // Runs all checks on `message`, and records the violations found.
  void CheckMessage(const std::string_view message) {
    // The part of the message that is being checked.
    std::string_view to_check = message;
    context_ = std::string(kFullMessageContext);

    // Does this message contain an external error sentinel (XLA, PyTorch, or
    // JAX)?
    const std::optional<SentinelMatch> sentinel_match = FindSentinel(to_check);
    if (sentinel_match.has_value()) {
      // Yes. First check that the sentinel is formatted correctly.
      AppendIfViolation(ValidateSentinelFormat(to_check, *sentinel_match));
      // Remove the external error sentinel and everything after it.
      to_check = RemoveExternalError(to_check, *sentinel_match);
      context_ = GetNoExternalErrorContext(sentinel_match->sentinel);
    }

    // StableHLO type names are not allowed anywhere in the TorchTPU part of the
    // message, including the context prefixes. Hence we check them before
    // removing the context prefixes. (External error messages from OpenXLA,
    // PyTorch, or JAX might contain StableHLO type names, and we don't have
    // control over them.)
    CheckNoStableHloTypeName(to_check);

    // Likewise for the legacy c10::ScalarType names. (External error messages
    // from OpenXLA, PyTorch, or JAX are not under our control.)
    if (!to_check.empty()) {
      AppendIfViolation(ValidateNoLegacyScalarTypeName(to_check));
    }

    // Likewise for the "torch." prefix and quotes around dtype names.
    if (!to_check.empty()) {
      AppendIfViolation(ValidateNoPrefixedOrQuotedDtypeName(to_check));
    }

    // The dimensionality format applies to the whole TorchTPU part of the
    // message, including the context prefixes. (External error messages from
    // OpenXLA, PyTorch, or JAX are not under our control.)
    if (!to_check.empty()) {
      AppendIfViolation(ValidateDimensionalityFormat(to_check));
    }

    const std::string_view no_context_prefixes =
        RemoveAllContextPrefixes(to_check);
    if (no_context_prefixes != to_check) {
      to_check = no_context_prefixes;
      context_ =
          sentinel_match.has_value()
              ? GetNoPrefixAndNoExternalErrorContext(sentinel_match->sentinel)
              : std::string(kNoContextPrefixContext);
    }

    CheckCoreMessage(to_check);
  }

  // Validates that `message` doesn't contain any StableHLO type name.
  void CheckNoStableHloTypeName(const std::string_view message) {
    if (message.empty()) {
      return;
    }
    for (const auto& pair : kDtypeNames) {
      AppendIfViolation(ValidateNoStableHloTypeName(message, pair));
    }
  }

  // Checks the whitespace guidelines on the error message:
  //   - Error message is not blank (i.e. empty or whitespace only).
  //   - Error message has no leading whitespace.
  //   - Error message has no trailing whitespace.
  //
  // The leading and trailing whitespace checks are only run if the message is
  // not blank.
  void CheckWhitespaceFormat(const std::string_view message) {
    if (AppendIfViolation(ValidateNotBlank(message))) {
      return;
    }

    AppendIfViolation(ValidateNoLeadingWhitespace(message));
    AppendIfViolation(ValidateNoTrailingWhitespace(message));
  }

  // Checks the TorchTPU core error message formatting guidelines.
  //
  // Pre-conditions:
  //   - External error messages (XLA compiler, PyTorch, or JAX) have been
  //     removed.
  //   - Context prefixes ("failed to ...: ") must already be stripped.
  //
  // This function applies TorchTPU error guidelines on the core error message,
  // after removing external errors and context prefixes.
  void CheckCoreMessage(const std::string_view message) {
    ABSL_CHECK(!FindSentinel(message).has_value())  // CRASH_OK
        << kErrorMessageCheckPreconditionViolated;
    ABSL_CHECK(!StartsWithContextPrefix(message))  // CRASH_OK
        << kErrorMessageCheckPreconditionViolated;
    CheckWhitespaceFormat(message);

    // The checks below require a message without surrounding whitespace.
    // Whitespace violations (if any) have been recorded above.
    const std::string_view trimmed = absl::StripAsciiWhitespace(message);
    if (trimmed.empty()) {
      return;
    }

    // Makes sure the error message after the context prefixes doesn't start
    // with an upper case letter.
    //
    // Example:
    //   failed to materialize: Expected tensor to be a 1D tensor, got 2D
    //                          |
    //                          |__ upper case letter not allowed.
    AppendIfViolation(ValidateNoUppercaseStart(trimmed));

    AppendIfViolation(ValidateDoesNotStartWithOpName(trimmed));

    AppendIfViolation(ValidateLastChar(trimmed));

    // Only relevant on TorchTPU error messages.
    // - False positives might come from XLA compiler errors.
    // - Context prefixes must be removed so that we can enforce that it
    //   starts with `expected` if applicable.
    AppendIfViolation(ValidateExpectedGotFormat(trimmed));

    // Only relevant on TorchTPU error messages, like the check above: the
    // condition (e.g. "expected dim to be >= 0, got -1") is stated in the core
    // message, whereas XLA compiler errors are not under our control.
    AppendIfViolation(ValidateNoNonNegative(trimmed));
  }

  // If `violation` is set, records it, prefixed by the current context.
  //
  // Returns true if `violation` is set.
  bool AppendIfViolation(const std::optional<std::string>& violation) {
    if (!violation.has_value()) return false;
    violations_.push_back(absl::StrCat(context_, *violation));
    return true;
  }

  // Formats a detailed log message explaining the recorded violations.
  [[nodiscard]] std::string ExplainViolations(
      const std::string_view message, const std::string_view file,
      const int line, const std::string_view function) const {
    return absl::StrCat(
        file, ":", line, ": Bad error message format in function '", function,
        "' (please follow go/tt-error-guide).\n\n"  //
        "Actual error message:\n",
        "  '", message,
        "'\n\n"  //
        "What's wrong with it:\n",
        absl::StrJoin(violations_, /* separator= */ "\n",
                      /* fmt= */
                      [](std::string* out, const std::string& reason) {
                        absl::StrAppend(out, "  - ", reason);
                      }));
  }

  // Describes which part of the error message is being checked. Prepended to
  // the recorded violations.
  std::string context_ = "(invalid context)";

  // The violations found when checking the error message against the
  // guidelines. If empty, the error message conforms to the guidelines.
  std::vector<std::string> violations_;
};

}  // namespace

namespace internal {

std::string_view ErrorSentinel::Source() const {
  switch (source_) {
    case ErrorSource::kXla:
      return "the XLA compiler";
    case ErrorSource::kPyTorch:
      return "PyTorch";
    case ErrorSource::kJax:
      return "JAX";
  }
  ABSL_LOG(FATAL)  // CRASH_OK
      << "Invalid ErrorSource: " << static_cast<int>(source_)
      << ". This is a TorchTPU bug.";
}

std::string ErrorSentinel::Marker() const {
  return absl::StrCat(" -- ", Source(), " failed with: ");
}

std::string ErrorSentinel::GetSourceAndQuotedMarker() const {
  return absl::StrCat(Source(), " \"", Marker(), "\"");
}

absl::Status ImportExternalError(absl::Status status) {
  if (!status.ok() && GetRootOpNamePayload(status).empty()) {
    return SetRootOpNamePayload(std::move(status), GetRootOpName(std::nullopt));
  }
  return status;
}

}  // namespace internal

bool GetEnableDebugChecks() {
  const auto env_var = GetBooleanEnvOnce<kTorchTpuEnableDebugChecksEnvVar>();
  // If the env var is set, respect the user's choice.
  if (env_var.has_value()) {
    return *env_var;
  }
  // Otherwise, enable debug checks if we are in debug eager mode.
  return GetEagerMode() == EagerMode::kDeferNeverAndLaunchBlocking;
}

bool ShouldCheckErrorFormat() {
  if constexpr (TT_IS_INTERNAL_TORCH_TPU) {
    return true;
  }
  return GetBooleanEnvOnce<kTorchTpuInternalCheckErrorFormatEnvVar>().value_or(
      false);
}

void MaybeCheckErrorMessageFormatOrDie(const std::string_view message,
                                       const std::string_view file,
                                       const int line,
                                       const std::string_view function) {
  if (ShouldCheckErrorFormat()) {
    ErrorFormatChecker().CheckOrDie(message, file, line, function);
  }
}

absl::StatusOr<int64_t> SafeAdd(const int64_t x, const int64_t y) {
  if (y == 0) return x;

  if (y > 0) {
    const int64_t upper_bound = std::numeric_limits<int64_t>::max() - y;
    TT_RET_CHECK(x <= upper_bound, error::kInvalidArgument)
        << "sum of " << x << " and " << y << " overflows as int64";
  } else {  // y < 0
    const int64_t lower_bound = std::numeric_limits<int64_t>::min() - y;
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=All callers pass non-negative
                   // addends.
        x >= lower_bound, error::kInvalidArgument)
        << "sum of " << x << " and " << y << " underflows as int64";
  }

  return x + y;
}

absl::StatusOr<int64_t> SafeMultiply(const int64_t x, const int64_t y) {
  const auto product_i128 = absl::int128(x) * y;  // Guaranteed to not overflow.
  const auto product_i64 = static_cast<int64_t>(product_i128);
  TT_RET_CHECK(product_i64 == product_i128, error::kInvalidArgument)
      << "product of " << x << " and " << y << " overflows as int64";
  return product_i64;
}

absl::StatusOr<uint64_t> SafeMultiply(const uint64_t x, const uint64_t y) {
  const auto product_u128 =
      absl::uint128(x) * y;  // Guaranteed to not overflow.
  const auto product_u64 = static_cast<uint64_t>(product_u128);
  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Only called for RNG Philox offset where
                 // num_elements >= 2^57 crashes XLA LLO uint32_t bounds.
      product_u64 == product_u128, error::kInvalidArgument)
      << "product of " << x << " and " << y << " overflows as uint64";
  return product_u64;
}

absl::StatusOr<int64_t> NumElements(absl::Span<const int64_t> dims) {
  int64_t n = 1;
  for (auto d : dims) {
    TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Callers pass tensor/MLIR shapes or
                   // validate non-negative dims first.
        d >= 0, error::kInvalidArgument)
        << "dimension size must be >= 0, got " << d;
    TT_ASSIGN_OR_RETURN(n, SafeMultiply(n, d),
                        _.SetOverride() << "product of dimension sizes ["
                                        << absl::StrJoin(dims, ", ")
                                        << "] overflows as int64");
  }
  return n;
}

absl::StatusOr<int64_t> NumElements(const at::Tensor& tensor) {
  return NumElements(tensor.sizes());
}

absl::StatusOr<int64_t> SafeWrapDim(int64_t dim, int64_t dim_bound) {
  // These `TT_RET_CHECK()` calls mirror `maybe_wrap_dim()` checks. They are
  // needed so that we can emit error messages that follow the TorchTPU
  // guidelines.

  TT_RET_CHECK(  // ERROR_COV_INFEASIBLE=Guaranteed by the origin of the value.
      dim_bound >= 0, error::kIndexError)
      << "expected the dimension upper bound to be >= 0, got " << dim_bound;

  if (dim_bound == 0) {
    // 0-D tensor, i.e. scalar.
    //
    // Internally, `maybe_wrap_dim()` calls itself, but setting the upper
    // bound to 1. Therefore, in this case, `dim` should be either 0 or -1.
    TT_RET_CHECK(dim == 0 || dim == -1, error::kIndexError)
        << "expected dimension to be either 0 or -1 for a shape with 0 "
           "dimensions, got "
        << dim;
  } else {
    TT_RET_CHECK(dim >= -dim_bound && dim < dim_bound, error::kIndexError)
        << "expected dimension to be in range [" << -dim_bound << ", "
        << dim_bound - 1 << "], got " << dim;
  }

  try {
    return at::maybe_wrap_dim(  // MAYBE_WRAP_DIM_OK=implementing SafeWrapDim.
        dim, dim_bound);
  } catch (const c10::Error& e) {
    return WrapPyTorchError(e, error::kIndexError,
                            /* context= */ "failed to wrap dimension");
  }
}

void CheckDeviceIsTpu(const c10::optional<at::Device> device_opt,
                      const std::string_view op_name) {
  ABSL_CHECK(device_opt.has_value());       // CRASH_OK
  ABSL_CHECK_EQ(device_opt.value().type(),  // CRASH_OK
                GetPrivateUse1DeviceType());
  if (device_opt->has_index() &&
      c10::impl::hasDeviceGuardImpl(GetPrivateUse1DeviceType())) {
    c10::DeviceGuard device_guard(*device_opt);
  }
}

bool IsXlaOomError(const absl::Status& status) {
  return absl::IsResourceExhausted(status) ||
         (absl::IsInternal(status) &&
          // Some XLA OOM errors are reported as internal errors with this
          // word in the message.
          absl::StrContains(status.message(), "allocation_size"));
}

absl::Status TranslateXlaTensorOomError(absl::Status status,
                                        std::string_view dtype,
                                        absl::Span<const int64_t> dims) {
  if (status.ok()) {
    return status;
  }

  TT_RET_CHECK(!IsXlaOomError(status), error::kResourceExhausted)
      << "the TPU ran out of memory while allocating tensor " << dtype << "["
      << absl::StrJoin(dims, ", ") << "]";

  // From this point, we know that the given status is not an XLA OOM error.
  return status;
}

namespace {

absl::Status WrapExternalError(const absl::Status& status,
                               const std::string_view message,
                               const std::string_view context,
                               const internal::ErrorSentinel& sentinel) {
  if (status.ok()) {
    return absl::OkStatus();
  }

  StatusBuilder builder(internal::ImportExternalError(status));
  builder.SetOverride();

  const std::string_view trimmed_message = absl::StripAsciiWhitespace(message);

  if (trimmed_message.empty()) {
    return std::move(builder) << context << ": " << sentinel.Source()
                              << " produced no error message";
  }

  return std::move(builder) << context << sentinel.Marker() << trimmed_message;
}

}  // namespace

absl::Status WrapXlaError(const absl::Status& status,
                          const std::string_view context) {
  return WrapExternalError(status, status.message(), context,
                           internal::ErrorSentinel::kXla);
}

absl::Status WrapJaxError(const absl::Status& status,
                          const std::string_view context) {
  return WrapExternalError(status, status.message(), context,
                           internal::ErrorSentinel::kJax);
}

absl::Status WrapPyTorchError(const c10::Error& error,
                              const absl::StatusCode error_code,
                              const std::string_view context) {
  ABSL_CHECK(error_code != error::kOk)  // CRASH_OK
      << "WrapPyTorchError() must not be called with error::kOk. This is a "
         "TorchTPU bug.";

  return WrapExternalError(absl::Status(error_code, ""),
                           error.what_without_backtrace(), context,
                           internal::ErrorSentinel::kPyTorch);
}

namespace {

// Returns true if `message` indicates a VFIO collision. If a device node is
// present, writes it to `*device_path`, otherwise clears it. `device_path`
// must not be null.
bool MatchVfioCollisionMessage(std::string_view message,
                               std::string* device_path) {
  // Matches libtpu error messages and extracts the optional device path.
  // /dev/accel* is supported for future TPU generations.
  static const LazyRE2 kVfioCollisionRe = {
      R"(Couldn't open (?:iommu group|vfio container))"
      R"((?: (/dev/(?:vfio|accel)[^\s:]+))?)"};
  return RE2::PartialMatch(message, *kVfioCollisionRe, device_path);
}

// Returns true if `status` is a VFIO device-collision error, i.e. libtpu
// couldn't open a device node because another process holds it.
bool IsVfioDeviceCollisionError(const absl::Status& status) {
  std::string unused_device_path;  // Match requires a non-null destination.
  return !status.ok() &&
         MatchVfioCollisionMessage(status.message(), &unused_device_path);
}

// Upper bound on the process cmdline included in error messages.
constexpr size_t kMaxProcessNameLen = 128;

// Returns the command line for `pid` read from <proc_root>/<pid>/cmdline, or
// an empty string if unreadable.
std::string ReadProcessName(std::string_view proc_root, int pid) {
  std::ifstream cmdline_file(absl::StrCat(proc_root, "/", pid, "/cmdline"),
                             std::ios::binary);
  std::string cmdline((std::istreambuf_iterator<char>(cmdline_file)),
                      std::istreambuf_iterator<char>());
  // cmdline arguments are separated by null bytes ('\0').
  std::replace(cmdline.begin(), cmdline.end(), '\0', ' ');
  return std::string(
      absl::StripAsciiWhitespace(cmdline).substr(0, kMaxProcessNameLen));
}

// Resolves symlinks in `path`, returning `path` unchanged on failure.
// /proc/<pid>/fd symlinks point to canonical paths, so `path` must be
// resolved before comparison.
std::string CanonicalizeDevicePath(std::string_view path) {
  const std::string path_str(path);
  char resolved[PATH_MAX];
  if (realpath(path_str.c_str(), resolved) != nullptr) {
    return std::string(resolved);
  }
  return path_str;
}

// Extracts the device node path (e.g. "/dev/vfio/0") from `message`, or
// std::nullopt if none is found.
std::optional<std::string> ExtractVfioDevicePath(std::string_view message) {
  std::string device_path;
  if (MatchVfioCollisionMessage(message, &device_path) &&
      !device_path.empty()) {
    return device_path;
  }
  return std::nullopt;
}

// Information about a process holding a device node open.
struct DeviceHolder {
  int pid = 0;
  std::string name;
};

// Returns processes under `proc_root` holding `device_path` open.
std::vector<DeviceHolder> FindProcessesHoldingDevice(
    std::string_view device_path, std::string_view proc_root) {
  std::vector<DeviceHolder> holders;
  const std::string compare_path = CanonicalizeDevicePath(device_path);
  const int self_pid = getpid();

  std::unique_ptr<DIR, decltype(&closedir)> proc_dir(
      opendir(std::string(proc_root).c_str()), &closedir);
  if (proc_dir == nullptr) {
    return holders;
  }

  while (const dirent* proc_entry = readdir(proc_dir.get())) {
    int pid = 0;
    if (!absl::SimpleAtoi(proc_entry->d_name, &pid) || pid == self_pid) {
      continue;
    }
    const std::string fd_dir = absl::StrCat(proc_root, "/", pid, "/fd");
    std::unique_ptr<DIR, decltype(&closedir)> fds(opendir(fd_dir.c_str()),
                                                  &closedir);
    if (fds == nullptr) {
      continue;  // Skip processes we lack permission to inspect.
    }
    while (const dirent* fd_entry = readdir(fds.get())) {
      const std::string fd_path = absl::StrCat(fd_dir, "/", fd_entry->d_name);
      char link_target[PATH_MAX];
      const ssize_t len =
          readlink(fd_path.c_str(), link_target, sizeof(link_target) - 1);
      if (len <= 0) {
        continue;
      }
      if (std::string_view(link_target, len) == compare_path) {
        holders.push_back({pid, ReadProcessName(proc_root, pid)});
        break;
      }
    }
  }
  return holders;
}

// Formats the user-facing device-collision error message with colliding
// processes and remediation steps.
std::string FormatVfioCollisionMessage(
    std::optional<std::string_view> device_path,
    absl::Span<const DeviceHolder> holders) {
  std::string msg = "[TorchTPU] Failed to acquire a TPU device node";
  if (device_path.has_value()) {
    absl::StrAppend(&msg, " '", *device_path, "'");
  }
  absl::StrAppend(&msg,
                  " because it is already opened by another process on this "
                  "host.");
  if (!holders.empty()) {
    absl::StrAppend(&msg, "\n\nColliding process(es):\n");
    for (const DeviceHolder& holder : holders) {
      absl::StrAppend(&msg, "  - PID ", holder.pid);
      if (!holder.name.empty()) {
        absl::StrAppend(&msg, " (", holder.name, ")");
      }
      absl::StrAppend(&msg, "\n");
    }
  }
  absl::SubstituteAndAppend(
      &msg,
      "\n\nRemediation:\nWhen running multiple processes on a single TPU host, "
      "each process must be allocated a distinct device. Please set the $0 "
      "environment variable for each process, e.g.:\n  Process 0: export "
      "$0=0\n  Process 1: export $0=1",
      kTpuVisibleDevicesEnvVar);
  return msg;
}

}  // namespace

absl::Status internal::AdaptVfioDeviceCollisionError(
    absl::Status status, std::string_view proc_root) {
  if (!IsVfioDeviceCollisionError(status)) {
    return status;
  }
  const std::optional<std::string> device_path =
      ExtractVfioDevicePath(status.message());
  std::vector<DeviceHolder> holders;
  if (device_path.has_value()) {
    holders = FindProcessesHoldingDevice(*device_path, proc_root);
  }
  return StatusBuilder(std::move(status)).SetOverride()
         << FormatVfioCollisionMessage(device_path, holders);
}

absl::Status AdaptVfioDeviceCollisionError(absl::Status status) {
  return internal::AdaptVfioDeviceCollisionError(std::move(status), "/proc");
}

enum class ExceptionType {
  kTtError,
  kC10Error,
};

// Returns the error message for a Status error.
// Arguments:
// - status: the error Status.
// - thrown_from: the source location where the exception is thrown.
// - exception_type: the type of the exception to be thrown.
static std::string MakeErrorMessage(const absl::Status& status,
                                    const c10::SourceLocation& thrown_from,
                                    const ExceptionType exception_type) {
  if (status.ok()) {
    return "";
  }
  const auto root_op_name = internal::GetRootOpNamePayload(status);
  const std::optional<bool> show_cpp_trace_env = TorchShowCppStacktraces();
  const bool add_cpp_trace =
      exception_type == ExceptionType::kTtError
          ?
          // When throwing a TtError to PyTorch, since TtError is not a subclass
          // of c10::Error, PyTorch won't automatically add the C++ stack trace
          // to the error message even if TORCH_SHOW_CPP_STACKTRACES is set
          // to 1. Therefore we include the C++ stack trace in the error message
          // ourselves when needed. In particular:
          //
          // - For internal torch_tpu, we always add the C++ trace unless
          //   TORCH_SHOW_CPP_STACKTRACES is set to 0.
          // - For external torch_tpu, we add the C++ trace only if
          //   TORCH_SHOW_CPP_STACKTRACES is not set.
          (TT_IS_INTERNAL_TORCH_TPU ? show_cpp_trace_env != false
                                    : show_cpp_trace_env == true)
          // When throwing a c10::Error, PyTorch will add the C++ stack trace
          // if TORCH_SHOW_CPP_STACKTRACES is set to 1. Therefore we don't need
          // to add the C++ stack trace ourselves normally. However, for
          // internal torch_tpu, we add the C++ trace when
          // TORCH_SHOW_CPP_STACKTRACES is not set (PyTorch won't add it
          // automatically in this case), so that Google developers can easily
          // debug torch_tpu bugs.
          : TT_IS_INTERNAL_TORCH_TPU && show_cpp_trace_env == std::nullopt;
  const std::string message =
      absl::StrCat(internal::GetMessageWithCppErrorTrace(status),
                   add_cpp_trace ?
                                 // Leverage c10::Error to generate a string
                                 // with the C++ stack trace.
                       c10::Error(thrown_from, "").what()
                                 : "");
  return root_op_name.empty() ? message
                              : absl::StrCat(root_op_name, "(): ", message);
}

TtError::TtError(absl::Status status, c10::SourceLocation thrown_from)
    // The std::runtime_error message is used when the TtError reaches PyTorch
    // without being translated to a c10::Error (e.g. by TT_KERNEL or
    // RunWithApiErrorHandling). That only happens when error format checking
    // is disabled (`!ShouldCheckErrorFormat()`); otherwise `what()` aborts.
    : std::runtime_error(
          MakeErrorMessage(status, thrown_from, ExceptionType::kTtError)),
      status_(std::move(status)),
      thrown_from_(std::move(thrown_from)) {
  ABSL_CHECK(!status_.ok())  // CRASH_OK
      << "TtError must be constructed from a non-OK status.";
}

const char* TtError::what() const noexcept {
  if (ShouldCheckErrorFormat()) {
    ABSL_LOG(FATAL)  // CRASH_OK=Enforcement guard for untranslated TtError.
        << "TtError escaped without passing through "
           "TranslateToC10ErrorAndThrow: "
        << std::runtime_error::what()
        << ". Wrap the PyTorch/Python boundary with TT_KERNEL, "
           "PyBindModule, RunWithApiErrorHandling, or "
           "TranslateTtErrorToC10Error.";
  }
  return std::runtime_error::what();
}

void TranslateToC10ErrorAndThrow(const TtError& e) {
  if (ShouldCheckErrorFormat()) {
    // Check that the error message format follows the TorchTPU guidelines
    // (go/tt-error-guide).
    ErrorFormatChecker().Check(e);
  }

  const std::string message =
      MakeErrorMessage(e.status(), e.thrown_from(), ExceptionType::kC10Error);

  // Map the error code to the corresponding c10::Error subclass to be
  // consistent with PyTorch CPU's error handling. These different c10::Error
  // subclasses will be translated to different Python exception types by
  // PyTorch (e.g. RuntimeError, IndexError, ValueError, etc).
  // TODO(wan): handle more error codes.
  switch (e.status().code()) {
    case error::kPythonIndexError:
      throw  // Translates to Python IndexError.
          c10::IndexError(e.thrown_from(), message);
    case error::kPythonNotImplementedError:
      throw  // Translates to Python NotImplementedError.
          c10::NotImplementedError(e.thrown_from(), message);
    case error::kResourceExhausted:
      throw  // Translates to Python torch.OutOfMemoryError.
          c10::OutOfMemoryError(e.thrown_from(), message);
    default:
      // Fallback: unhandled error codes translate to c10::Error (Python
      // RuntimeError). If a status code corresponds to a dedicated PyTorch
      // exception type (e.g. c10::OutOfMemoryError, c10::IndexError, or
      // c10::ValueError), add an explicit case above instead of relying on
      // this default fallback.
      throw  // Translates to Python RuntimeError.
          c10::Error(e.thrown_from(), message);
  }
}

}  // namespace torch_tpu
