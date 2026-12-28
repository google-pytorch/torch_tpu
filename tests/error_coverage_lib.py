# Copyright 2025 Google LLC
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

"""Measures error message test coverage for torch_tpu.

Scans the torch_tpu C++ sources for error macros, runs the error tests in
coverage mode, and computes the per-file coverage. If it's infeasible to test an
error macro (e.g. because the function never returns an error Status), please
add an `// ERROR_COV_INFEASIBLE=<why>` comment on the same line as the error
macro so that it will be excluded from the coverage report.

This works the same way in google3 (Blaze) and in OSS (Bazel). All file paths
are in the canonical form returned by `canonicalize_path()`, so that both
builds compute the same keys.
"""

import ast
import bisect
import collections
from collections.abc import Iterable, Mapping, MutableSet, Sequence, Set
import concurrent.futures
import contextlib
import dataclasses
import io
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tokenize

from absl import logging
from tests import repo_paths
import yaml

# The error tests to run in coverage mode, relative to the repository root.
# They must be data dependencies of the target that runs them.
# TODO(wan): Add *_cov versions of tests/distributed:device_mesh_errors_test and
# tests/distributed:handshake_errors_test, and run them in error_coverage_test.
_COLLECTIVE_COV_TEST_BINARY = "tests/distributed/collective_errors_test_cov"
_SINGLE_CHIP_COV_TEST_BINARIES = (
    # go/keep-sorted start
    "tests/errors_test_cov",
    "tests/tpu_errors_test_cov",
    # go/keep-sorted end
)
# CI runners cap test actions to 4 CPUs by default (NPROC=4), so running more
# than 4 single-chip shards concurrently increases CPU contention and peak
# memory.
_MAX_SINGLE_CHIP_WORKERS = 4

COV_TEST_BINARIES = (
    _COLLECTIVE_COV_TEST_BINARY,
    *_SINGLE_CHIP_COV_TEST_BINARIES,
)

# The environment variables for running the error tests in coverage mode. They
# ensure the needed info in stdout while skipping addr2line symbolization
# (coverage only parses the `C++ error trace` and `Exception raised from`
# header, not the symbolized C++ call stack frames), and enable the error
# message format checks in all builds (including OSS), so that error messages
# that don't follow the error message guidelines crash the error tests. Keep in
# sync with `TEST_COV_ENV` in build_files/build_defs.bzl.
COV_ENV = {
    "TORCH_DISABLE_ADDR2LINE": "1",
    "TORCH_SHOW_CPP_STACKTRACES": "1",
    "TORCH_TPU_ENABLE_DEBUG_CHECKS": "1",
    "TORCH_TPU_INTERNAL_CHECK_ERROR_FORMAT": "1",
    "TORCH_TPU_INTERNAL_COLLECT_PY_ERROR_COV": "1",
}

# The environment variables that blaze/bazel set for the test that runs the
# error tests, which the error tests must not act on: the test filter
# (`--test_filter`) and sharding variables would make them run only some of
# their test cases, and the output files belong to the parent test.
_PARENT_TEST_RUNNER_ENV_VARS = (
    # go/keep-sorted start
    "TESTBRIDGE_TEST_ONLY",
    "TESTBRIDGE_TEST_RUNNER_FAIL_FAST",
    "TEST_PREMATURE_EXIT_FILE",
    "TEST_SHARD_INDEX",
    "TEST_SHARD_STATUS_FILE",
    "TEST_TOTAL_SHARDS",
    "XML_OUTPUT_FILE",
    # go/keep-sorted end
)

# These macros create a new error from scratch (as opposed to
# transforming/plumbing an existing error). We focus on coverage for such macros
# for now.
_NEED_TO_COVER_MACROS = (
    "TT_ERROR",
    "TT_RET_CHECK",
    "TT_CHECK_THROW",
    "PY_RAISE",
)

# The prefix of paths in google3, e.g. in `__FILE__`.
_G3_PREFIX = repo_paths.G3_REPO_PATH + "/"

# The prefix of the internal files, which Copybara doesn't export. Their error
# macros aren't checked, so that google3 and OSS can share the baseline.
_INTERNAL_PREFIX = "google/"

# The internal overlay prefix that Copybara moves to the package root in OSS.
_OSS_OVERLAY_PREFIX = "oss/torch_tpu/"

# Non-library Python prefixes excluded from Python error coverage. Matches
# `custom_lint_rules.METADATA` (`CheckPythonRawRaise`) and `py_style_test.py`.
_EXCLUDED_PY_PREFIXES = (
    "docs/",
    "examples/",
    "google/",
    "oss/bazel/",
    "oss/ci/",
    "oss/tools/",
    "perflab/",
    "prototypes/",
    "tests/",
)

_EXCLUDED_PY_DIR_NAMES = frozenset({"benchmarks", "examples"})


def canonicalize_path(path: str) -> str:
  """Returns the path relative to the google3 package root.

  This equals the OSS path for `csrc/` and shipped Python modules, which
  Copybara doesn't move: google3 paths (`third_party/py/torch_tpu/csrc/...`,
  `third_party/py/torch_tpu/_internal/...`) and OSS paths (`csrc/...`,
  `src/torch_tpu/_internal/...`, `./csrc/...`) of the same file have the same
  canonical form. So do internal `oss/torch_tpu/X` overlays and their exported
  path `X`.

  Args:
    path: A path relative to the google3 root or to the repository root.
  """
  # In OSS, `__FILE__` of a header is relative to the current directory, e.g.
  # `./csrc/common/aten_utils.h`.
  path = path.replace("\\", "/").removeprefix("./")
  path = path.removeprefix(_G3_PREFIX)
  if path.endswith(".py"):
    path = path.removeprefix("src/torch_tpu/")
  if path.startswith("oss/torch_tpu/csrc/") or (
      path.startswith(_OSS_OVERLAY_PREFIX) and path.endswith(".py")
  ):
    path = path.removeprefix(_OSS_OVERLAY_PREFIX)
  return path


def _get_cpp_files(repo_root: str) -> Sequence[str]:
  """Returns the paths of the C++ files in the repository."""
  cpp_files = []
  for root, dirs, files in os.walk(repo_root):
    # Prune directories that aren't part of the repository (e.g. virtual
    # environments) and build output symlinks (e.g. blaze-*, bazel-*) in-place
    # so os.walk does not recurse into them.
    dirs[:] = [
        d
        for d in dirs
        if not repo_paths.is_ignored_dir(d)
        and not d.startswith(("blaze-", "bazel-"))
    ]
    for file in files:
      if file.endswith((".cc", ".h")):
        cpp_files.append(os.path.join(root, file))
  return cpp_files


def is_library_py_rel_path(rel_path: str) -> bool:
  """Returns whether `rel_path` (relative to repo root) is a library `.py`."""
  if not rel_path.endswith(".py"):
    return False
  if rel_path == "oss/noxfile.py" or rel_path.startswith(_EXCLUDED_PY_PREFIXES):
    return False
  parts = rel_path.split("/")
  if any(part in _EXCLUDED_PY_DIR_NAMES for part in parts[:-1]):
    return False
  base = parts[-1]
  if (
      base.endswith(("_test.py", "_test_utils.py"))
      or base in ("test_utils.py", "test_fixtures.py")
      or base.startswith("test_")
  ):
    return False
  return True


def iter_library_py_files(repo_root: str) -> Sequence[tuple[str, str]]:
  """Returns sorted `(canonical_path, abs_path)` pairs for library `.py` files."""
  found: list[tuple[str, str]] = []
  for root, dirs, files in os.walk(repo_root):
    dirs[:] = [
        d
        for d in dirs
        if not repo_paths.is_ignored_dir(d)
        and not d.startswith(("blaze-", "bazel-"))
    ]
    for file in files:
      if not file.endswith(".py"):
        continue
      abs_path = os.path.join(root, file)
      rel_path = os.path.relpath(abs_path, repo_root).replace("\\", "/")
      if is_library_py_rel_path(rel_path):
        found.append((canonicalize_path(rel_path), abs_path))
  return sorted(found)


def _get_py_files(repo_root: str) -> Sequence[str]:
  """Returns the paths of shipped library Python files in the repository."""
  return [abs_path for _, abs_path in iter_library_py_files(repo_root)]


class ErrorMacroLine:
  """Represents a line (or line span) containing an error macro or Python raise."""

  def __init__(
      self,
      line_num: int,
      cov_feasible: bool,
      macro: str,
      end_line_num: int | None = None,
  ):
    """Creates an ErrorMacroLine object.

    Args:
      line_num: The 1-based start line number of the error macro or `raise`.
      cov_feasible: Whether the error site is feasible to test.
      macro: The name of the error macro (or `"PY_RAISE"` for Python raises).
      end_line_num: Optional 1-based inclusive end line number (for multiline
        Python `raise` statements).
    """

    self.line_num = line_num
    self.cov_feasible = cov_feasible
    self.macro = macro
    self.end_line_num = end_line_num


def collect_except_handler_vars(tree: ast.AST) -> Mapping[int, Set[str]]:
  """Maps `id(ast.Raise)` to enclosing `except ... as var` handler names."""
  bound_by_raise: dict[int, set[str]] = {}

  def _visit(node: ast.AST, bound: frozenset[str]) -> None:
    if isinstance(node, ast.ExceptHandler):
      next_bound = bound | ({node.name} if node.name else frozenset())
      for child in ast.iter_child_nodes(node):
        _visit(child, next_bound)
      return
    if isinstance(node, ast.Raise):
      bound_by_raise[id(node)] = set(bound)
    for child in ast.iter_child_nodes(node):
      _visit(child, bound)

  _visit(tree, frozenset())
  return bound_by_raise


def is_generated_pywrap_shim(source: str) -> bool:
  """Returns True for Bazel rules_pywrap generated `.py` extension shims."""
  return (
      "def __try_import():" in source
      and "Could not import original test/binary location" in source
  )


def _parse_min_torch_version(
    py_file: str,
    comments: Mapping[int, str],
    start: int,
    end: int,
) -> tuple[int, int] | None:
  """Extracts `ERROR_COV_MIN_TORCH_VERSION=<major>.<minor>` from raise lines.

  Returns:
    A `(major, minor)` version tuple, or `None` if no marker appears on lines
    `start` through `end`.

  Raises:
    ValueError: If any marker on lines `start` through `end` is malformed or
      conflicts with another marker on the same `raise` statement.
  """
  min_version: tuple[int, int] | None = None
  for ln in range(start, end + 1):
    comment = comments.get(ln, "")
    for key_match in _COV_MIN_TORCH_VERSION_KEY_RE.finditer(comment):
      match = _COV_MIN_TORCH_VERSION_RE.match(comment, key_match.start())
      if match is None:
        raise ValueError(
            f"Malformed ERROR_COV_MIN_TORCH_VERSION comment in {py_file}:{ln}:"
            f" {comment!r}. Expected"
            " ERROR_COV_MIN_TORCH_VERSION=<major>.<minor>."
        )
      parsed = (int(match.group(1)), int(match.group(2)))
      if min_version is not None and parsed != min_version:
        raise ValueError(
            "Conflicting ERROR_COV_MIN_TORCH_VERSION markers in"
            f" {py_file}:{start}-{end}: {min_version} vs {parsed}."
        )
      min_version = parsed
  return min_version


def _scan_py_error_locs(
    py_file: str,
    *,
    torch_version: tuple[int, ...] | None = None,
) -> tuple[list[ErrorMacroLine], bool]:
  """Scans a Python library file for non-bare `raise` statements via AST.

  Args:
    py_file: The Python file path to scan.
    torch_version: Optional PyTorch version tuple (e.g. `(2, 17, 0)`). When
      provided, raises annotated with `# ERROR_COV_MIN_TORCH_VERSION=<M>.<m>`
      where `torch_version < (M, m)` are skipped.

  Returns:
    A tuple `(locs, has_skipped_coverable)` where `locs` lists active error
    sites sorted by line number and `has_skipped_coverable` is True if any
    raise was skipped due to `ERROR_COV_MIN_TORCH_VERSION`.
  """
  if py_file.endswith(("_test.py", "_test_utils.py")):
    return [], False
  with open(py_file, "r", encoding="utf-8") as f:
    source = f.read()
  if is_generated_pywrap_shim(source):
    return [], False
  tree = ast.parse(source, filename=py_file)
  except_vars = collect_except_handler_vars(tree)
  comments: dict[int, str] = {}
  for tok in tokenize.generate_tokens(io.StringIO(source).readline):
    if tok.type == tokenize.COMMENT:
      comments[tok.start[0]] = tok.string

  locs: list[ErrorMacroLine] = []
  has_skipped_coverable = False
  for node in ast.walk(tree):
    if not isinstance(node, ast.Raise) or node.exc is None:
      continue
    if isinstance(node.exc, ast.Name) and node.exc.id in except_vars.get(
        id(node), set()
    ):
      continue
    start = node.lineno
    end = node.end_lineno or start
    min_version = _parse_min_torch_version(py_file, comments, start, end)
    if (
        torch_version is not None
        and min_version is not None
        and torch_version < min_version
    ):
      has_skipped_coverable = True
      continue
    cov_feasible = not any(
        _COV_INFEASIBLE_RE.match(comments.get(ln, ""))
        for ln in range(start, end + 1)
    )
    locs.append(ErrorMacroLine(start, cov_feasible, "PY_RAISE", end))
  locs.sort(key=lambda loc: loc.line_num)
  return locs, has_skipped_coverable


def get_py_error_locs(
    py_file: str,
    *,
    torch_version: tuple[int, ...] | None = None,
) -> Sequence[ErrorMacroLine]:
  """Scans a Python library file for non-bare `raise` statements via AST.

  Args:
    py_file: The Python filepath to scan.
    torch_version: Optional PyTorch version tuple (e.g. `(2, 17, 0)`). When
      provided, `raise` statements annotated with `#
      ERROR_COV_MIN_TORCH_VERSION=<major>.<minor>` above `torch_version` are
      excluded. When `None`, no version filtering is applied.

  Returns:
    Active `ErrorMacroLine` entries sorted by 1-based line number, or an empty
    sequence if `py_file` is a test file or generated pywrap shim.
  """
  return _scan_py_error_locs(py_file, torch_version=torch_version)[0]


@dataclasses.dataclass(frozen=True)
class RepoErrorMacros:
  """Error macro scan results across a torch_tpu repository.

  Attributes:
    file_to_locs: Active error sites per canonical C++ or Python file path.
    version_gated_files: Canonical paths of existing files that had at least one
      coverable error site excluded for the requested PyTorch version that is
      active on newer PyTorch versions.
  """

  file_to_locs: Mapping[str, Sequence[ErrorMacroLine]]
  version_gated_files: Set[str]


def scan_repo_error_macros(
    repo_root: str,
    *,
    torch_version: tuple[int, ...] | None = None,
) -> RepoErrorMacros:
  """Scans all torch_tpu C++ and library Python files for error sites.

  Args:
    repo_root: The repository root, e.g. from
      `repo_paths.get_repo_root_in_runfiles()`.
    torch_version: Optional PyTorch version tuple (e.g. `(2, 16, 0)`). When
      provided, error sites inside inactive `TT_TORCH_VERSION_GE(...)`
      preprocessor branches in C++ files or annotated with `#
      ERROR_COV_MIN_TORCH_VERSION=<major>.<minor>` above `torch_version` in
      Python files are excluded, and files with any skipped coverable sites are
      recorded in `version_gated_files`.

  Returns:
    A `RepoErrorMacros` containing active error sites per canonical path and the
    canonical paths of files with version-gated coverable sites.

  Raises:
    ValueError: If two files have the same canonical path.
  """
  cpp_files = _get_cpp_files(repo_root)
  py_files = _get_py_files(repo_root)
  file_to_locs: dict[str, Sequence[ErrorMacroLine]] = {}
  version_gated_files: set[str] = set()
  canonical_to_file: dict[str, str] = {}
  with concurrent.futures.ThreadPoolExecutor() as executor:
    cpp_results = list(
        executor.map(
            lambda f: (
                f,
                _scan_file_error_macros(f, torch_version=torch_version),
            ),
            cpp_files,
        )
    )
    py_results = list(
        executor.map(
            lambda f: (
                f,
                _scan_py_error_locs(f, torch_version=torch_version),
            ),
            py_files,
        )
    )
    for src_file, (locs, has_skipped_coverable) in cpp_results + py_results:
      if not locs and not has_skipped_coverable:
        continue
      path = canonicalize_path(os.path.relpath(src_file, repo_root))
      if path.startswith(_INTERNAL_PREFIX):
        continue
      if locs:
        if path in canonical_to_file:
          raise ValueError(
              f"{canonical_to_file[path]} and {src_file} have the same"
              f" canonical path {path}."
          )
        canonical_to_file[path] = src_file
        file_to_locs[path] = locs
      if has_skipped_coverable:
        version_gated_files.add(path)
  return RepoErrorMacros(
      file_to_locs=file_to_locs,
      version_gated_files=frozenset(version_gated_files),
  )


def get_file_to_locs(repo_root: str) -> Mapping[str, Sequence[ErrorMacroLine]]:
  """Scans all torch_tpu C++ and library Python files for error sites.

  Args:
    repo_root: The repository root, e.g. from
      `repo_paths.get_repo_root_in_runfiles()`.

  Returns:
    The error sites in each C++ or library Python file that has any, keyed by
    the canonical path of the file. Internal files (under `google/`) are
    skipped.

  Raises:
    ValueError: If two files have the same canonical path.
  """
  return scan_repo_error_macros(repo_root).file_to_locs


class SourceLoc:
  """Represents a source location in a C++ file."""

  def __init__(self, path: str, line_number: int):
    self.path = path
    self.line_number = line_number

  def __str__(self):
    return f"{self.path}:{self.line_number}"

  def __repr__(self):
    return self.__str__()

  def __lt__(self, other):
    """Compares two SourceLoc objects."""
    if not isinstance(other, SourceLoc):
      raise TypeError("Can only compare SourceLoc objects.")
    return self.path < other.path or (
        self.path == other.path and self.line_number < other.line_number
    )

  def __eq__(self, other):
    """Compares two SourceLoc objects."""
    if not isinstance(other, SourceLoc):
      raise TypeError("Can only compare SourceLoc objects.")
    return self.path == other.path and self.line_number == other.line_number

  def __hash__(self):
    return hash((self.path, self.line_number))


# Matches one of the torch_tpu error macros.
_TT_ERROR_API_RE = re.compile(
    r"\b(TT_ERROR|TT_RET_CHECK|TT_ASSIGN_OR_RETURN|TT_ASSIGN_OR_THROW|"
    r"TT_RETURN_IF_ERROR|TT_THROW_IF_ERROR|TT_CHECK_THROW)\("
)


# Matches an ERROR_COV_INFEASIBLE comment.
_COV_INFEASIBLE_RE = re.compile(r".*\bERROR_COV_INFEASIBLE\s*=.+")

# Matches an ERROR_COV_MIN_TORCH_VERSION marker on a Python `raise` statement.
_COV_MIN_TORCH_VERSION_KEY_RE = re.compile(r"\bERROR_COV_MIN_TORCH_VERSION\b")
_COV_MIN_TORCH_VERSION_RE = re.compile(
    r"\bERROR_COV_MIN_TORCH_VERSION\s*=\s*(\d+)\.(\d+)(?![.\w])"
)

# Matches C++ string/char literals and single-line or multiline comments.
_CPP_COMMENT_OR_LITERAL_RE = re.compile(
    r'"(?:\\.|[^"\\\n])*"|\'(?:\\.|[^\'\\\n])*\'|//[^\n]*|/\*.*?\*/',
    re.DOTALL,
)

# Matches preprocessor conditional directives.
_PP_DIRECTIVE_RE = re.compile(
    r"^#\s*(ifdef|ifndef|if|elifdef|elifndef|elif|else|endif)\b(.*)$"
)

_TORCH_VERSION_GE_RE = re.compile(
    r"\bTT_TORCH_VERSION_GE\s*\(\s*(\d+)\s*,\s*(\d+)\s*\)"
)

# Matches C++ logical negation (`!`), excluding inequality (`!=`).
_LOGICAL_NOT_RE = re.compile(r"!(?!=)")

# Sentinel newer than any real PyTorch version, used to tell whether an inactive
# branch belongs to a newer PyTorch version (as opposed to a legacy `#else` or
# `!TT_TORCH_VERSION_GE(...)` fallback).
_FUTURE_TORCH_VERSION = (sys.maxsize, 0)


def _eval_bool_ast(node: ast.AST) -> bool | None:
  """Evaluates a boolean Python AST node using three-valued logic.

  Returns `True` or `False` when `node` resolves definitively, or `None` for
  unknown subexpressions (such as unresolved identifiers or unsupported nodes).
  """
  if isinstance(node, ast.Constant) and isinstance(node.value, bool):
    return node.value
  if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
    operand = _eval_bool_ast(node.operand)
    return None if operand is None else not operand
  if isinstance(node, ast.BoolOp):
    values = [_eval_bool_ast(child) for child in node.values]
    if isinstance(node.op, ast.And):
      if False in values:
        return False
      return True if all(values) else None
    if isinstance(node.op, ast.Or):
      if True in values:
        return True
      return False if all(value is False for value in values) else None
  return None


def _eval_version_expr(
    expr: str, torch_version: tuple[int, ...]
) -> bool | None:
  """Evaluates a C++ `#if`/`#elif` expression with three-valued logic.

  Args:
    expr: Preprocessor condition expression following `#if` or `#elif`.
    torch_version: Active PyTorch version tuple (e.g. `(2, 16, 0)`).

  Returns:
    `True` or `False` when the expression resolves definitively from
    `torch_version`, or `None` when it cannot be determined from `torch_version`
    alone (e.g. expressions without `TT_TORCH_VERSION_GE`, unresolved macros, or
    unsupported syntax).
  """
  if "TT_TORCH_VERSION_GE" not in expr:
    return None
  py_expr = _TORCH_VERSION_GE_RE.sub(
      lambda match: str(
          torch_version >= (int(match.group(1)), int(match.group(2)))
      ),
      expr,
  )
  py_expr = (
      _LOGICAL_NOT_RE.sub(" not ", py_expr)
      .replace("&&", " and ")
      .replace("||", " or ")
  )
  try:
    tree = ast.parse(py_expr.strip(), mode="eval").body
  except SyntaxError:
    return None
  return _eval_bool_ast(tree)


@dataclasses.dataclass
class _CondFrame:
  """State of an active C++ preprocessor conditional block."""

  parent_active: bool
  branch_active: bool
  known_taken: bool


def _update_cond_stack(
    cond_stack: list[_CondFrame],
    directive: str,
    torch_version: tuple[int, ...],
) -> None:
  """Updates `cond_stack` for a joined C++ preprocessor directive."""
  match = _PP_DIRECTIVE_RE.match(directive)
  if match is None:
    return
  kind = match.group(1)
  expr = match.group(2).strip()
  parent_active = not cond_stack or cond_stack[-1].branch_active

  if kind in ("if", "ifdef", "ifndef"):
    val = _eval_version_expr(expr, torch_version) if kind == "if" else None
    cond_stack.append(
        _CondFrame(
            parent_active, parent_active and val is not False, val is True
        )
    )
    return

  if not cond_stack:
    return
  frame = cond_stack[-1]
  if kind == "endif":
    cond_stack.pop()
  elif kind == "else":
    frame.branch_active = frame.parent_active and not frame.known_taken
    frame.known_taken = True
  else:  # elif / elifdef / elifndef
    val = (
        _eval_version_expr(expr, torch_version)
        if kind == "elif" and not frame.known_taken
        else None
    )
    frame.branch_active = (
        frame.parent_active and not frame.known_taken and val is not False
    )
    frame.known_taken = frame.known_taken or val is True


def _scan_file_error_macros(
    cpp_file: str,
    *,
    torch_version: tuple[int, ...] | None = None,
) -> tuple[list[ErrorMacroLine], bool]:
  """Scans a C++ file for active error macros and skipped coverable macros."""
  # LINT.IfChange(non_test_cpp_excludes)
  if cpp_file.endswith(("_test.cc", "_test_helper.h")):
    return [], False
  # LINT.ThenChange(../build_files/build_defs.bzl:non_test_cpp_excludes)
  macro_lines: list[ErrorMacroLine] = []
  has_skipped_coverable = False
  in_preprocessor = False
  directive_parts: list[str] = []
  cond_stack: list[_CondFrame] = []
  future_cond_stack: list[_CondFrame] = []

  with open(cpp_file, "r") as f:
    raw_text = f.read()
  code_text = _CPP_COMMENT_OR_LITERAL_RE.sub(
      lambda match: (
          match.group(0)
          if match.group(0)[0] in ('"', "'")
          else "\n" * match.group(0).count("\n") + " "
      ),
      raw_text,
  )
  for line_num, (raw_line, code_line) in enumerate(
      zip(raw_text.split("\n"), code_text.split("\n"), strict=True), start=1
  ):
    code_line = code_line.strip()

    if in_preprocessor or code_line.startswith("#"):
      # C++ splices trailing `\` continuations before stripping comments, so
      # inspect `raw_line` to keep `#define` blocks containing `/* ... \ ... */`
      # comments inside the preprocessor directive.
      continued = raw_line.rstrip().endswith("\\")
      part = code_line[:-1].rstrip() if code_line.endswith("\\") else code_line
      directive_parts.append(part)
      if continued:
        in_preprocessor = True
      else:
        in_preprocessor = False
        if torch_version is not None:
          joined_directive = " ".join(directive_parts)
          _update_cond_stack(cond_stack, joined_directive, torch_version)
          _update_cond_stack(
              future_cond_stack, joined_directive, _FUTURE_TORCH_VERSION
          )
        directive_parts.clear()
      continue

    if not code_line or code_line.startswith('"'):
      continue

    match = _TT_ERROR_API_RE.search(code_line)
    if match:
      macro_name = match.group(1)
      is_active = not cond_stack or cond_stack[-1].branch_active
      if is_active:
        # If we cannot find the ERROR_COV_INFEASIBLE comment, we assume the
        # error macro is feasible to test.
        cov_feasible = _COV_INFEASIBLE_RE.match(raw_line) is None
        macro_lines.append(ErrorMacroLine(line_num, cov_feasible, macro_name))
      elif macro_name in _NEED_TO_COVER_MACROS and (
          not future_cond_stack or future_cond_stack[-1].branch_active
      ):
        has_skipped_coverable = True
  return macro_lines, has_skipped_coverable


def get_error_macro_locs(
    cpp_file: str,
    *,
    torch_version: tuple[int, ...] | None = None,
) -> list[ErrorMacroLine]:
  """Scans a C++ file for error macros.

  Args:
    cpp_file: The C++ filepath to scan.
    torch_version: Optional PyTorch version tuple. When provided, error macros
      inside inactive `TT_TORCH_VERSION_GE(...)` preprocessor branches are
      excluded.

  Returns:
    The 1-based line numbers of the error macros found in the file, or an empty
    list if the file is a test file. The numbers are 1-based and sorted in
    ascending order.
  """
  return _scan_file_error_macros(cpp_file, torch_version=torch_version)[0]


# Matches the covered locations output by the errors_test_cov target.
# Group 1: file path.
# Group 2: line number.
_COVERED_LOCS_RE = re.compile(r"Covered ([/\w\.]+):(\d+)")


def parse_cov_output(cov_output: str) -> Set[SourceLoc]:
  """Parses the coverage output from the coverage target.

  Args:
    cov_output: The stdout of the coverage target.

  Returns:
    The set of covered source locations, with canonical paths.
  """
  return {
      SourceLoc(canonicalize_path(path), int(line_num))
      for path, line_num in _COVERED_LOCS_RE.findall(cov_output)
  }


_PROC_TERMINATE_TIMEOUT_S = 5.0


def get_visible_tpu_chips(
    device_count: int = 0,
    env: Mapping[str, str] | None = None,
) -> Sequence[str]:
  """Returns unique visible TPU chip IDs from `env` or `device_count`.

  Args:
    device_count: Maximum number of TPU devices available on the host. Used to
      generate chip IDs `("0", ..., str(device_count - 1))` when neither
      visibility env var is set (or valid), and to cap parsed env chip lists
      when positive.
    env: Environment mapping to inspect for `TPU_VISIBLE_DEVICES` and
      `TPU_VISIBLE_CHIPS`. Passing `None` falls back to `os.environ`.

  Returns:
    A sequence of unique non-negative integer chip ID strings.
  """
  source_env = os.environ if env is None else env
  for var in ("TPU_VISIBLE_DEVICES", "TPU_VISIBLE_CHIPS"):
    raw = source_env.get(var, "")
    tokens = [chip.strip() for chip in raw.split(",") if chip.strip()]
    if tokens and all(chip.isascii() and chip.isdigit() for chip in tokens):
      chips = tuple(dict.fromkeys(tokens))
      return chips[:device_count] if device_count > 0 else chips
  if device_count > 0:
    return tuple(str(i) for i in range(device_count))
  return ()


def _signal_process_group(
    proc: subprocess.Popen[bytes], signum: signal.Signals
) -> None:
  """Sends `signum` to the process group led by `proc`."""
  try:
    os.killpg(proc.pid, signum)
  except ProcessLookupError:
    # The process group has already exited; nothing left to signal.
    pass


def _terminate_processes(
    procs_cond: threading.Condition,
    active_procs: Set[subprocess.Popen[bytes]],
) -> None:
  """Sends SIGTERM then SIGKILL to active process groups until drained."""
  with procs_cond:
    for proc in active_procs:
      _signal_process_group(proc, signal.SIGTERM)
    deadline = time.monotonic() + _PROC_TERMINATE_TIMEOUT_S
    while active_procs:
      remaining = deadline - time.monotonic()
      if remaining <= 0:
        break
      procs_cond.wait(timeout=remaining)
    for proc in active_procs:
      _signal_process_group(proc, signal.SIGKILL)


def _run_cov_binary(
    test_path: str,
    env: Mapping[str, str],
    label: str,
    *,
    procs_cond: threading.Condition | None = None,
    active_procs: MutableSet[subprocess.Popen[bytes]] | None = None,
    cancelled: threading.Event | None = None,
) -> str:
  """Runs one coverage test binary and returns its stdout."""
  logging.info("Running test executable (%s): %s", label, test_path)
  start = time.monotonic()
  with procs_cond if procs_cond is not None else contextlib.nullcontext():
    if cancelled is not None and cancelled.is_set():
      return ""
    # Lead a new session/process group so terminating a stalled shard kills any
    # child workers (e.g. `mp.spawn`) holding stdout/stderr pipes open.
    proc = subprocess.Popen(
        [test_path, "--test_mode=cov"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        start_new_session=True,
    )
    if active_procs is not None:
      active_procs.add(proc)
  try:
    raw_stdout, raw_stderr = proc.communicate()
  finally:
    if procs_cond is not None and active_procs is not None:
      with procs_cond:
        active_procs.discard(proc)
        procs_cond.notify_all()
  elapsed = time.monotonic() - start
  stdout = raw_stdout.decode("utf-8")
  if proc.returncode != 0:
    if cancelled is not None and cancelled.is_set():
      return ""
    raise RuntimeError(
        f"{test_path} ({label}) failed with return code {proc.returncode}.\n"
        f"STDOUT:\n{stdout}\nSTDERR:\n{raw_stderr.decode('utf-8')}"
    )
  logging.info(
      "%s (%s) finished in %.1fs (%d bytes stdout, %d bytes stderr).",
      test_path,
      label,
      elapsed,
      len(raw_stdout),
      len(raw_stderr),
  )
  return stdout


def run_cov_tests(
    repo_root: str,
    *,
    visible_tpu_chips: Sequence[str] = (),
) -> str:
  """Runs the error tests in coverage mode and returns their stdout.

  When `visible_tpu_chips` provides at least one chip per single-chip suite,
  the multi-chip collective suite runs first with full visibility and the
  single-chip suites are then run concurrently (and sharded when 4+ chips are
  available) across distinct chips.

  Args:
    repo_root: The repository root in the runfiles, which contains
      `COV_TEST_BINARIES`.
    visible_tpu_chips: Visible TPU chip IDs to partition single-chip runs
      across.

  Returns:
    The combined stdout of all the error tests.

  Raises:
    FileNotFoundError: If an error test isn't in the runfiles.
    RuntimeError: If an error test fails.
  """
  test_paths: dict[str, str] = {}
  for binary in COV_TEST_BINARIES:
    test_path = os.path.join(repo_root, binary)
    if not os.path.exists(test_path):
      raise FileNotFoundError(
          f"Test executable not found: {test_path!r}. Check the data"
          " dependencies of the target."
      )
    test_paths[binary] = test_path

  base_env = {
      name: value
      for name, value in os.environ.items()
      if name not in _PARENT_TEST_RUNNER_ENV_VARS
  }
  base_env.update(COV_ENV)

  max_parallel = min(len(visible_tpu_chips), _MAX_SINGLE_CHIP_WORKERS)
  if max_parallel < len(_SINGLE_CHIP_COV_TEST_BINARIES):
    return "".join(
        _run_cov_binary(test_paths[binary], base_env, "serial")
        for binary in COV_TEST_BINARIES
    )

  outputs = [
      _run_cov_binary(
          test_paths[_COLLECTIVE_COV_TEST_BINARY], base_env, "collective"
      )
  ]

  shards_per_binary = max_parallel // len(_SINGLE_CHIP_COV_TEST_BINARIES)
  tasks: list[tuple[str, dict[str, str], str]] = []
  with tempfile.TemporaryDirectory(
      dir=base_env.get("TEST_TMPDIR") or None
  ) as tmp_root:
    chip_idx = 0
    for binary in _SINGLE_CHIP_COV_TEST_BINARIES:
      for shard_idx in range(shards_per_binary):
        chip = visible_tpu_chips[chip_idx]
        chip_idx += 1
        shard_tmp = os.path.join(tmp_root, f"chip_{chip}")
        os.makedirs(shard_tmp, exist_ok=True)
        task_env = dict(base_env)
        task_env["TPU_VISIBLE_DEVICES"] = chip
        task_env["TPU_VISIBLE_CHIPS"] = chip
        task_env["TEST_TMPDIR"] = shard_tmp
        task_env["TMPDIR"] = shard_tmp
        task_env["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(
            shard_tmp, "torchinductor"
        )
        if shards_per_binary > 1:
          task_env["TEST_TOTAL_SHARDS"] = str(shards_per_binary)
          task_env["TEST_SHARD_INDEX"] = str(shard_idx)
        label = f"shard {shard_idx + 1}/{shards_per_binary} on chip {chip}"
        tasks.append((test_paths[binary], task_env, label))

    procs_cond = threading.Condition()
    active_procs: set[subprocess.Popen[bytes]] = set()
    cancelled = threading.Event()
    shard_outputs = [""] * len(tasks)
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=len(tasks)
    ) as executor:
      future_to_idx = {
          executor.submit(
              _run_cov_binary,
              test_path,
              task_env,
              label,
              procs_cond=procs_cond,
              active_procs=active_procs,
              cancelled=cancelled,
          ): idx
          for idx, (test_path, task_env, label) in enumerate(tasks)
      }
      try:
        for future in concurrent.futures.as_completed(future_to_idx):
          idx = future_to_idx[future]
          shard_outputs[idx] = future.result()
      except BaseException:
        with procs_cond:
          cancelled.set()
        _terminate_processes(procs_cond, active_procs)
        raise
    outputs.extend(shard_outputs)

  return "".join(outputs)


class CoverageForFile:
  """Represents the coverage for a single C++ file."""

  def __init__(
      self,
      cpp_file: str,
      locs: list[int],
      covered_locs: list[int],
      infeasible_locs: list[int],
  ):
    """Initializes the coverage for a single C++ file.

    Args:
      cpp_file: The C++ filepath.
      locs: The 1-based line numbers of the error macros found in the file.
      covered_locs: The 1-based line numbers of the error macros covered by the
        error tests.
      infeasible_locs: The 1-based line numbers of the error macros that are
        infeasible to test.
    """

    self.cpp_file = cpp_file
    self.locs = sorted(locs)
    self.covered_locs = sorted(covered_locs)
    self.infeasible_locs = sorted(infeasible_locs)
    # Locations of error macros that are not covered by the error tests.
    self.not_covered_locs = sorted(set(locs) - set(covered_locs))
    # Locations of error macros that we should add tests for.
    self.to_cover_locs = sorted(
        set(self.not_covered_locs) - set(infeasible_locs)
    )
    # Locations of error macros that are marked as infeasible to test but
    # actually tested.
    self.infeasible_and_covered_locs = sorted(
        set(self.infeasible_locs) & set(self.covered_locs)
    )

  def ratio(self) -> float:
    """Returns the coverage ratio as a float in the range [0, 1]."""
    return len(self.covered_locs) / len(self.locs) if self.locs else 1.0

  def __str__(self):
    msg = (
        f"{self.cpp_file}:"
        f" {len(self.covered_locs)}/{len(self.locs)} ({100*self.ratio():.1f}%)"
        " error macros covered"
    )
    if self.infeasible_locs:
      msg += f" ({len(self.infeasible_locs)} error macros infeasible to cover)"
    return msg

  def __repr__(self):
    return self.__str__()

  def __lt__(self, other):
    """Compares two CoverageForFile objects.

    Sorts by the number of to-be-covered locations in ascending order.
    Breaks ties by the number of covered locations in descending order.

    With this ordering, smaller CoverageForFile objects in general need less
    work.

    Args:
      other: The other CoverageForFile object to compare to.

    Returns:
      True if self is less than other, False otherwise.
    """
    if not isinstance(other, CoverageForFile):
      raise TypeError("Can only compare CoverageForFile objects.")

    return (len(self.to_cover_locs), -len(self.covered_locs)) < (
        len(other.to_cover_locs),
        -len(other.covered_locs),
    )

  def to_dict(self) -> Mapping[str, int]:
    """Returns the serialized statistics map for the file."""
    stats = {
        "infeasible": len(self.infeasible_locs),
        "total": len(self.locs),
    }
    if self.cpp_file.endswith(".py") and self.to_cover_locs:
      stats["not_covered"] = len(self.to_cover_locs)
    return stats


def sub_coverage_report(
    file_path: str, lines: Iterable[int], status: str
) -> str:
  """Generates a human-readable report for lines with a given status.

  Args:
    file_path: The C++ file path.
    lines: A list of 1-based line numbers to report.
    status: The status of the lines (e.g. "covered").

  Returns:
    A human-readable report for the given lines.
  """
  report = []
  for loc in lines:
    report.append(f"  {file_path}:{loc}: {status}")
  return "\n".join(report)


def coverage_report(coverage: CoverageForFile) -> str:
  """Generates a human-readable report for a single file's error coverage."""
  report = [
      str(coverage),
      sub_coverage_report(coverage.cpp_file, coverage.covered_locs, "covered"),
      sub_coverage_report(
          coverage.cpp_file, coverage.infeasible_locs, "infeasible to cover"
      ),
      sub_coverage_report(
          coverage.cpp_file, coverage.to_cover_locs, "TO BE COVERED"
      ),
  ]
  return "\n".join(report)


def _need_to_cover(loc: ErrorMacroLine) -> bool:
  """Returns whether the loc.macro needs to be covered."""
  return loc.macro in _NEED_TO_COVER_MACROS


def get_per_file_coverage(
    file_to_locs: Mapping[str, Sequence[ErrorMacroLine]],
    covered_raw_locs: Set[SourceLoc],
) -> Sequence[CoverageForFile]:
  """Returns the covered error macro locations for each file."""
  file_to_covered_raw_locs: dict[str, set[int]] = collections.defaultdict(set)
  for raw_loc in covered_raw_locs:
    file_to_covered_raw_locs[raw_loc.path].add(raw_loc.line_number)

  result = []
  for cpp_file, locs in file_to_locs.items():
    covered_locs: set[int] = set()
    covered_raw_lines = file_to_covered_raw_locs.get(cpp_file)
    if covered_raw_lines:
      loc_line_nums = [loc.line_num for loc in locs]
      for line_num in covered_raw_lines:
        idx = bisect.bisect_right(loc_line_nums, line_num) - 1
        if idx >= 0:
          loc = locs[idx]
          if loc.end_line_num is not None and line_num > loc.end_line_num:
            continue
          if _need_to_cover(loc):
            covered_locs.add(loc.line_num)

    need_to_cover_locs = [l.line_num for l in locs if _need_to_cover(l)]
    if not need_to_cover_locs:
      continue

    result.append(
        CoverageForFile(
            cpp_file,
            locs=need_to_cover_locs,
            covered_locs=sorted(covered_locs),
            infeasible_locs=[
                l.line_num
                for l in locs
                if not l.cov_feasible and _need_to_cover(l)
            ],
        )
    )
  return result


# The baseline coverage data, relative to the repository root.
COVERAGE_DATA_PATH = "tests/error_coverage_data.yaml"


# The order of the per-file statistics in the coverage data file, from the most
# to the least important.
_STATS_ORDER = ("not_covered", "total", "infeasible")


class _FlowDict(dict):
  """A dict that PyYAML dumps in the inline (flow) style."""


def _stats_sort_key(key: str) -> tuple[int, str]:
  """Orders the keys by _STATS_ORDER, then any unknown keys alphabetically."""
  if key in _STATS_ORDER:
    return _STATS_ORDER.index(key), ""
  return len(_STATS_ORDER), key


def _represent_flow_dict(
    dumper: yaml.SafeDumper, data: _FlowDict
) -> yaml.MappingNode:
  return dumper.represent_mapping(
      "tag:yaml.org,2002:map",
      sorted(data.items(), key=lambda item: _stats_sort_key(item[0])),
      flow_style=True,
  )


yaml.add_representer(_FlowDict, _represent_flow_dict, Dumper=yaml.SafeDumper)


def load_coverage_data(path: str) -> Mapping[str, Mapping[str, int]]:
  """Loads a coverage data file.

  Args:
    path: The coverage data file.

  Returns:
    The coverage statistics of each file, keyed by its canonical path.

  Raises:
    FileNotFoundError: If the coverage data file doesn't exist.
    ValueError: If the coverage data file isn't a mapping.
  """
  with open(path) as f:
    data = yaml.safe_load(f) or {}
  if not isinstance(data, dict):
    raise ValueError(f"{path} must be a mapping, got {type(data).__name__}.")
  return data


def dump_coverage_data(data: Mapping[str, Mapping[str, int]]) -> str:
  """Returns the coverage data as YAML, with one line per file, sorted."""
  return yaml.safe_dump(
      {path: _FlowDict(stats) for path, stats in sorted(data.items())},
      # Prevent line breaks - we want one line per entry.
      width=float("inf"),
  )


# The license header of the coverage data files, which the OSS lint requires.
_COVERAGE_DATA_HEADER = """\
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

"""


def format_coverage_data_file(data: Mapping[str, Mapping[str, int]]) -> str:
  """Returns the contents of a coverage data file, with the license header."""
  return _COVERAGE_DATA_HEADER + dump_coverage_data(data)


def update_command(repo_root: str) -> str:
  """Returns the command that prints the new coverage data.

  Args:
    repo_root: The repository root in the runfiles, which tells whether this
      runs in google3 (Blaze) or in OSS (Bazel).
  """
  if repo_root.endswith(repo_paths.G3_REPO_PATH):
    return (
        "blaze test -c opt"
        f" //{repo_paths.G3_REPO_PATH}/tests:error_coverage_test"
        " --test_arg=--print_coverage_data --test_output=all"
    )
  # Like the OSS presubmit, run with the newest supported dependencies on 8 TPU
  # v5e chips.
  return (
      "cp requirements/requirements_3_14_latest.txt"
      " requirements/requirements_3_14.txt && bazel test"
      " --config=ci_tpu_v5_newest_deps"
      ' --run_under="$(pwd)/ci/tools/parallel_accelerator_execute.sh"'
      " //tests:error_coverage_test --test_arg=--print_coverage_data"
      " --test_output=all"
  )


def _update_instructions(repo_root: str) -> str:
  """Returns how to update the coverage data file.

  Args:
    repo_root: The repository root in the runfiles, which tells whether this
      runs in google3 (Blaze) or in OSS (Bazel).
  """
  if repo_root.endswith(repo_paths.G3_REPO_PATH):
    # The updater is internal, so it can't be the update_command() for OSS.
    updater = (
        f"//{repo_paths.G3_REPO_PATH}/google/tools:update_error_coverage_data"
    )
    return f"""\
To update {COVERAGE_DATA_PATH}, run:

blaze run -c opt {updater}"""
  return f"""\
To update {COVERAGE_DATA_PATH}, run this command, which prints the new coverage \
data between BEGIN_YAML and END_YAML, and paste the data into \
{COVERAGE_DATA_PATH}, below the license header:

{update_command(repo_root)}"""


@dataclasses.dataclass(frozen=True)
class CoverageCheckResult:
  """The result of checking the coverage against the coverage data file.

  Attributes:
    regressions: Files with uncovered (and feasible to cover) error macros. The
      error tests need to cover them.
    outdated: Outdated entries of the coverage data file: entries of files that
      no longer have error macros to cover. The coverage data file needs to be
      updated.
    infeasible_but_covered: `file:line` of the error macros that are marked as
      infeasible to test but actually tested. If their tests were removed,
      nothing would notice, so their ERROR_COV_INFEASIBLE comments need to be
      removed.
    warnings: Other differences, which can't hide a regression.
  """

  regressions: list[str]
  outdated: list[str]
  infeasible_but_covered: list[str]
  warnings: list[str]


def check_coverage(
    expected_coverages: Mapping[str, Mapping[str, int]],
    actual_coverages: Sequence[CoverageForFile],
    *,
    ignored_outdated_files: Set[str] = frozenset(),
) -> CoverageCheckResult:
  """Checks the actual coverage against the coverage data file.

  Every feasible error macro in every file must be covered:

  - If a file has any uncovered error macros (`actual_remaining > 0`), it's a
    coverage regression, whether or not the file has an entry in the coverage
    data file.

  Entries of files that no longer have error macros to cover (e.g. deleted
  files) are outdated, unless they appear in `ignored_outdated_files` (for
  example, files whose coverable macros are all gated out for the active
  PyTorch version, which produce a warning instead). This assumes that every
  file in the coverage data file exists in both google3 and OSS: the internal
  files under `google/`, which Copybara doesn't export, are never in it.

  Error macros marked as ERROR_COV_INFEASIBLE but covered are reported too, as
  their tests could be removed unnoticed.

  Differences in the `total` and `infeasible` counts, and files that are
  missing from the coverage data file but fully covered, are only warnings, as
  they can't hide a regression.

  Args:
    expected_coverages: The coverage data file contents, keyed by canonical
      path.
    actual_coverages: The actual coverage of each file that has error macros to
      cover, from `get_per_file_coverage()`.
    ignored_outdated_files: Canonical paths of existing files whose coverable
      macros are all excluded for the active PyTorch version.

  Returns:
    The regressions, outdated entries, infeasible but covered error macros, and
    warnings.
  """
  regressions = []
  outdated = []
  infeasible_but_covered = []
  warnings = []
  for actual_coverage in sorted(actual_coverages, key=lambda c: c.cpp_file):
    file_path = actual_coverage.cpp_file
    actual_remaining = len(actual_coverage.to_cover_locs)
    report = sub_coverage_report(
        file_path, actual_coverage.to_cover_locs, "TO BE COVERED"
    )

    infeasible_but_covered.extend(
        f"{file_path}:{line}"
        for line in actual_coverage.infeasible_and_covered_locs
    )

    if file_path not in expected_coverages:
      if actual_remaining > 0:
        regressions.append(
            f"{file_path} has an error coverage regression.\nThis file or its"
            " error macros may be newly added, and"
            f" {actual_remaining} such macros in it are"
            f" uncovered:\n{report}\nMake sure all {actual_remaining} of them"
            " are covered."
        )
      else:
        warnings.append(
            f"{file_path!r} is missing from {COVERAGE_DATA_PATH}. All its error"
            " macros are covered."
        )
      continue

    expected_file_data = expected_coverages[file_path]
    expected_not_covered = (
        expected_file_data.get("not_covered", 0)
        if file_path.endswith(".py")
        else 0
    )
    if not file_path.endswith(".py") and "not_covered" in expected_file_data:
      regressions.append(
          f"{file_path} has a forbidden `not_covered` entry in"
          f" {COVERAGE_DATA_PATH}. C++ files must have 0 uncovered feasible"
          " error macros."
      )
    elif actual_remaining > expected_not_covered:
      if file_path.endswith(".py"):
        regressions.append(
            f"{file_path} has an error coverage regression.\n"
            f"{actual_remaining} Python raise site(s) in the file are"
            f" uncovered (baseline allows {expected_not_covered}):\n{report}\n"
            "Make sure new raise sites are covered, or marked with"
            " `# ERROR_COV_INFEASIBLE=<why>` if they cannot be triggered via"
            " normal user Python code through public APIs."
        )
      else:
        regressions.append(
            f"{file_path} has an error coverage regression.\n"
            f"{actual_remaining} error macros in the file are uncovered:\n"
            f"{report}\nMake sure all {actual_remaining} of them are covered,"
            " or marked with `// ERROR_COV_INFEASIBLE=<why>` if they cannot be"
            " triggered via normal user Python code through public APIs."
        )
    elif actual_remaining < expected_not_covered:
      warnings.append(
          f"In {file_path!r}: not_covered improved from"
          f" {expected_not_covered} to {actual_remaining}. Update"
          f" {COVERAGE_DATA_PATH} to lock in the improvement."
      )

    expected_total = expected_file_data.get("total", 0)
    expected_infeasible = expected_file_data.get("infeasible", 0)
    actual_total = len(actual_coverage.locs)
    actual_infeasible = len(actual_coverage.infeasible_locs)
    if (
        actual_total != expected_total
        or actual_infeasible != expected_infeasible
    ):
      warnings.append(
          f"In {file_path!r}: statistics out of sync! Expected"
          f" total={expected_total}, infeasible={expected_infeasible}. Actual"
          f" total={actual_total}, infeasible={actual_infeasible}."
      )

  actual_paths = {coverage.cpp_file for coverage in actual_coverages}
  for file_path in sorted(expected_coverages):
    if file_path not in actual_paths:
      if file_path in ignored_outdated_files:
        warnings.append(
            f"{file_path!r} has no active error macros for this PyTorch"
            " version; skipping outdated check."
        )
      else:
        outdated.append(
            f"{file_path}: the file no longer exists or has no error macros to"
            " cover. Delete its entry."
        )

  return CoverageCheckResult(
      regressions=regressions,
      outdated=outdated,
      infeasible_but_covered=infeasible_but_covered,
      warnings=warnings,
  )


def failure_message(result: CoverageCheckResult, repo_root: str) -> str | None:
  """Returns the test failure message for `result`, or None if it passes.

  Args:
    result: The result of `check_coverage()`.
    repo_root: The repository root in the runfiles, which tells whether this
      runs in google3 (Blaze) or in OSS (Bazel).
  """
  sections = []
  if result.regressions:
    joined_regressions = "\n\n".join(result.regressions)
    sections.append(
        "TT_ERROR, TT_RET_CHECK, and TT_CHECK_THROW macros need to be covered"
        " in tests/errors_test.py (preferred), tests/tpu_errors_test.py (if the"
        " error occurs on TPU only) or"
        " tests/distributed/collective_errors_test.py (for collectives).\n\n"
        f"{joined_regressions}\n\n"
        "Please avoid introducing new regressions. If it's infeasible to test"
        " an error macro (e.g. because the function never returns an error"
        " Status), please add an `// ERROR_COV_INFEASIBLE=<why>` comment on"
        " the same line as the macro."
    )
  if result.outdated:
    joined_outdated = "\n".join(f"- {entry}" for entry in result.outdated)
    sections.append(
        f"{COVERAGE_DATA_PATH} is outdated. Please update it:\n\n"
        f"{joined_outdated}"
    )
  if result.infeasible_but_covered:
    joined_locs = "\n".join(f"- {loc}" for loc in result.infeasible_but_covered)
    sections.append(
        "These error macros are marked as infeasible to test, but the error"
        " tests cover them. If their tests were removed, nothing would notice."
        " Please remove the ERROR_COV_INFEASIBLE comment of each, and update"
        f" {COVERAGE_DATA_PATH}:\n\n"
        f"{joined_locs}"
    )
  if not sections:
    return None
  if result.outdated or result.infeasible_but_covered:
    sections.append(_update_instructions(repo_root))
  return "\n\n".join(sections)
