# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Sanitizes environment-specific file paths in serialized golden exceptions.

When GPU op tests record exceptions into golden archives (which are published
and replayed across CI and developer environments), raw exception messages often
embed machine- and build-specific directory prefixes in Python tracebacks, C++
kernel registration lines, and assertion paths.

This module normalizes those paths to package-relative paths (`torch_tpu/...` or
`torch/...`) or basenames so golden archives stay portable, reproducible, and
free of local workspace or build-directory details, while preserving exception
types, URLs, and error diagnostics needed for test replay.
"""

import re
from typing import Final

# Matches a file path containing a `torch_tpu/` or `torch/` root and captures
# the package-relative suffix to keep after stripping leading directories.
# Example:
#   "/workspace/deps/torch_tpu/tests/op_testing.py"
#   -> captures "torch_tpu/tests/op_testing.py"
_PRESERVED_PATH_ROOT_REGEX: Final[re.Pattern[str]] = re.compile(
    r"^(?:.*/)?((?:torch_tpu|torch)/.+)$"
)

# Matches `/dev/null` (with optional `:line` and trailing punctuation) so it is
# kept intact instead of being shortened to `null`.
# Example: "/dev/null:0." -> kept as "/dev/null:0."
_DEV_NULL_PATH_REGEX: Final[re.Pattern[str]] = re.compile(
    r"/dev/null(?::\d+)*[.;,)]*"
)

# Collapses consecutive slashes before path matching and normalization.
_MULTI_SLASH_REGEX: Final[re.Pattern[str]] = re.compile(r"/+")

# Substrings inside a kept `torch/` or `torch_tpu/` suffix that mark a
# workspace wrapper, virtualenv, dependency install, or build tree rather than
# Torch or TorchTPU source files.
_DISALLOWED_PRESERVED_PATH_MARKERS: Final[tuple[str, ...]] = (
    ".runfiles/",
    "/site-packages/",
    "/dist-packages/",
    ".venv/",
    "-out/",
    "/third_party/",
)

# Matches a URL so `_EXCEPTION_PATH_TOKEN_REGEX` leaves it untouched instead
# of treating its slashes as a file path.
# Example: "https://github.com/pytorch/pytorch/issues/12345"
_URL_TOKEN_PATTERN: Final[str] = r"[A-Za-z][A-Za-z0-9+.-]*://[^\s\"'<>()\[\]]+"

# Matches a quoted Python traceback file path.
# Example: 'File "/workspace/deps/torch/nn/functional.py"'
_TRACEBACK_FILE_PATH_PATTERN: Final[str] = (
    r'File "(?P<file_path>[^"\n]+/[^"\n]+)"'
)

# Matches a PyTorch C++ dispatcher registration path.
# Example: "registered at out/opt/bin/deps/torch/aten/RegisterCPU_0.cpp:12"
_REGISTERED_AT_PATH_PATTERN: Final[str] = (
    r"registered at (?P<reg_path>[^\s\"'<>()\[\]]+/[^\s\"'<>()\[\]]+)"
)

# Matches a deep bare file path (3+ segments if absolute, 4+ if relative),
# with optional `-I`/`-L` compiler flags, `nvcc` `(line[, col]):` locations,
# and repeated slashes, while skipping code expressions like `a/b.cpu()` and
# `a/b/c/d+e()`.
# Example: "out/opt/bin/deps/torch/c10/core/ScalarType.cpp:42"
_BARE_PATH_PATTERN: Final[str] = (
    r"(?<![A-Za-z0-9_.+/-])(?P<flag>-[IL])?(?P<bare_path>"
    r"(?:/+(?:[A-Za-z0-9_.+-]+/+){2,}|(?:[A-Za-z0-9_.+-]+/+){3,})"
    r"[A-Za-z0-9_.+-]*[A-Za-z0-9_+-](?::\d+)?)"
    r"(?![A-Za-z0-9_+-]|\((?!\d+(?:,\s*\d+)?\):)"
    r"|/+[A-Za-z0-9_.+-]|\.[A-Za-z0-9_])"
)

# Combined single-pass matcher for path-like tokens in exception messages
# (URLs come first so they are skipped before bare-path matching).
_EXCEPTION_PATH_TOKEN_REGEX: Final[re.Pattern[str]] = re.compile(
    "|".join((
        _URL_TOKEN_PATTERN,
        _TRACEBACK_FILE_PATH_PATTERN,
        _REGISTERED_AT_PATH_PATTERN,
        _BARE_PATH_PATTERN,
    ))
)


def _normalize_exception_path(path: str) -> str:
  """Shortens a matched file path to a package-relative path or basename.

  Collapses repeated slashes first and leaves `/dev/null` (including optional
  `:line` suffixes) untouched. If `path` contains `torch_tpu/` or `torch/` (and
  the kept suffix does not contain any `_DISALLOWED_PRESERVED_PATH_MARKERS`
  substring), returns the suffix starting at that package root (e.g.
  `"/workspace/deps/torch/nn/functional.py"` -> `"torch/nn/functional.py"`).
  Otherwise, drops all parent directories and returns only the filename (e.g.
  `"/env/sympy/core/expr.py"` -> `"expr.py"`).
  """
  normalized = _MULTI_SLASH_REGEX.sub("/", path)
  if _DEV_NULL_PATH_REGEX.fullmatch(normalized) is not None:
    return normalized
  match = _PRESERVED_PATH_ROOT_REGEX.match(normalized)
  if match is not None:
    candidate = match.group(1)
    if not any(
        marker in candidate for marker in _DISALLOWED_PRESERVED_PATH_MARKERS
    ):
      return candidate
  return normalized.rsplit("/", 1)[-1]


def _replace_exception_path_match(match: re.Match[str]) -> str:
  """Rewrites a single `_EXCEPTION_PATH_TOKEN_REGEX` match."""
  file_path = match.group("file_path")
  if file_path is not None:
    return f'File "{_normalize_exception_path(file_path)}"'
  reg_path = match.group("reg_path")
  if reg_path is not None:
    return f"registered at {_normalize_exception_path(reg_path)}"
  bare_path = match.group("bare_path")
  if bare_path is not None:
    return (match.group("flag") or "") + _normalize_exception_path(bare_path)
  return match.group(0)


def sanitize_exception_message(message: str) -> str:
  """Normalizes file paths inside an exception message for golden storage.

  Rewrites `File "..."`, `registered at ...`, and deep bare paths (preserving
  optional `-I`/`-L` flags) using `_normalize_exception_path`, while leaving
  URLs, `/dev/null`, and non-path text untouched.

  Args:
    message: Raw exception message string to normalize.

  Returns:
    Exception message with matched file paths shortened to package-relative
    paths or basenames.

  Example:
    'File "/workspace/deps/torch_tpu/tests/op_testing.py", line 10'
    -> 'File "torch_tpu/tests/op_testing.py", line 10'
  """
  return _EXCEPTION_PATH_TOKEN_REGEX.sub(_replace_exception_path_match, message)
