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

"""AST-based style checks for TorchTPU Python library code.

Enforces that Python `raise` statements in shipped TorchTPU library modules go
through `torch_tpu._internal.errors.tt_error()`, catching multiline raises,
indirect variable raises, and empty `RAW_RAISE_OK` suppressions that line-based
regexes cannot reliably detect.
"""

import ast
from collections.abc import Mapping, Sequence
import io
import os
import re
import textwrap
import tokenize
import types

from absl.testing import absltest
from tests import repo_paths

# Directory prefixes excluded from library Python error-style checks. Matches
# the exclusions in `custom_lint_rules.METADATA` (`CheckPythonRawRaise`).
_EXCLUDED_PREFIXES = (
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

_EXCLUDED_DIR_NAMES = frozenset({"benchmarks", "examples"})

_RAW_RAISE_OK_RE = re.compile(r"\bRAW_RAISE_OK\b")
_RAW_RAISE_OK_WITH_REASON_RE = re.compile(r"\bRAW_RAISE_OK\s*=\s*\S+")

# Legacy files with pre-existing raw `raise` statements awaiting migration to
# `torch_tpu._internal.errors.tt_error()` (https://github.com/google-pytorch/torch_tpu/issues/7401).
# Maps canonical repo path -> maximum allowed raw `raise` count.
# Do NOT add new files or increase counts; lower or remove entries as files are
# migrated.
_LEGACY_RAW_RAISE_MAX_COUNTS: Mapping[str, int] = types.MappingProxyType({
    "_internal/compile/_backend.py": 6,
    "_internal/compile/compiler.py": 1,
    "_internal/compile/dynamic/dynamic_executable.py": 6,
    "_internal/compile/dynamic/dynamic_view_pass.py": 1,
    "_internal/compile/dynamic/graph_transform_context.py": 3,
    "_internal/compile/dynamic/graph_transformations.py": 1,
    "_internal/compile/dynamic/output_sym_shape.py": 3,
    "_internal/compile/dynamic/sym_bounds_manager.py": 3,
    "_internal/compile/dynamic/sym_utils.py": 1,
    "_internal/compile/dynamic/symbol_bounds.py": 4,
    "_internal/compile/dynamic/view_decomposition.py": 7,
    "_internal/compile/dynamic/view_ops_passes.py": 4,
    "_internal/compile/dynamic/wide_plane_bounds.py": 1,
    "_internal/compile/flex_attention.py": 2,
    "_internal/compile/fx_passes/mark_activation_checkpoints.py": 1,
    "_internal/compile/fx_passes/sink_get_attr_constants.py": 1,
    "_internal/compile/meta_registration_overrides.py": 1,
    "_internal/compile/nested_compile_region.py": 2,
    "_internal/compile/scan.py": 4,
    "_internal/compile/split_compiler.py": 14,
    "_internal/compile/torch_tpu_compiled_executable.py": 2,
    "_internal/device/_device_module.py": 24,
    "_internal/device_utils/annotations.py": 1,
    "_internal/distributed/_distributed_module.py": 1,
    "_internal/distributed/device_mesh.py": 11,
    "_internal/distributed/device_utils.py": 12,
    "_internal/distributed/distributed.py": 6,
    "_internal/distributed/gpu_env.py": 2,
    "_internal/distributed/handshake.py": 15,
    "_internal/distributed/handshake_consensus.py": 4,
    "_internal/distributed/handshake_messages.py": 7,
    "_internal/distributed/largest_common_spanning_subgraph.py": 7,
    "_internal/distributed/process_group_utils.py": 10,
    "_internal/distributed/torchcomm_tpu.py": 36,
    "_internal/export/export.py": 1,
    "_internal/ops/collectives.py": 1,
    "_internal/ops/scaled_grouped_mm/kernels/rowwise_scaled_grouped_mm_kernel.py": (
        9
    ),
    "_internal/ops/scaled_grouped_mm/kernels/scaled_grouped_mm_generate.py": 3,
    "_internal/ops/scaled_mm/kernels/blockwise128_scaled_mm_kernel.py": 1,
    "_internal/ops/scaled_mm/kernels/blockwise_scaled_mm_kernel.py": 5,
    "_internal/ops/scaled_mm/kernels/scaled_mm_generate.py": 6,
    "_internal/ops/splash_attention.py": 14,
    "_internal/optim/adamw.py": 3,
    "_internal/optimizers/muon.py": 4,
    "_internal/optimizers/single_trace_trainer.py": 6,
    "_internal/pallas/__init__.py": 1,
    "_internal/pallas/pallas.py": 25,
    "_internal/pallas/verify/findings.py": 15,
    "_internal/pallas/verify/fx_verifier.py": 8,
    "_internal/pallas/verify/interpret_verifier.py": 2,
    "_internal/pallas/verify/jaxpr_model.py": 2,
    "_internal/pallas/verify/verifier.py": 12,
    "_internal/performance/micro/qwen3_explore.py": 1,
    "_internal/performance/micro/utils.py": 1,
    "_internal/precision/precision.py": 1,
    "_internal/profiler/_api.py": 2,
    "_internal/profiler/_impl.py": 5,
    "_internal/profiler/named_scope.py": 4,
    "_internal/profiler/profiler_config.py": 4,
    "_internal/public_api.py": 7,
    "_internal/stream/streams.py": 6,
    "_internal/utils/annotations.py": 9,
    "_internal/utils/tracer_utils.py": 4,
    "_internal/utils/utils.py": 1,
    "_loader.py": 4,
    "_versioned_so_loader.py": 5,
})


def _canonicalize_py_path(rel_path: str) -> str:
  rel_path = rel_path.replace("\\", "/").removeprefix("./")
  if rel_path.startswith("src/torch_tpu/"):
    rel_path = rel_path.removeprefix("src/torch_tpu/")
  if rel_path.startswith("oss/torch_tpu/"):
    rel_path = rel_path.removeprefix("oss/torch_tpu/")
  return rel_path


def _is_library_py_file(rel_path: str) -> bool:
  if not rel_path.endswith(".py"):
    return False
  if rel_path == "oss/noxfile.py" or rel_path.startswith(_EXCLUDED_PREFIXES):
    return False
  parts = rel_path.split("/")
  if any(part in _EXCLUDED_DIR_NAMES for part in parts[:-1]):
    return False
  base = parts[-1]
  if (
      base.endswith(("_test.py", "_test_utils.py"))
      or base in ("test_utils.py", "test_fixtures.py")
      or base.startswith("test_")
  ):
    return False
  return True


def _collect_except_handler_vars(tree: ast.AST) -> dict[int, set[str]]:
  """Maps `id(ast.Raise)` to the set of enclosing `except ... as var` names."""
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


def _collect_sanctioned_error_aliases(
    tree: ast.AST,
) -> tuple[set[str], set[str]]:
  """Finds local module aliases and direct function imports of `_internal.errors`."""
  module_aliases: set[str] = set()
  direct_funcs: set[str] = set()
  for node in ast.walk(tree):
    if isinstance(node, ast.ImportFrom) and node.module:
      if node.module == "torch_tpu._internal":
        for alias in node.names:
          if alias.name == "errors":
            module_aliases.add(alias.asname or alias.name)
      elif node.module == "torch_tpu._internal.errors":
        for alias in node.names:
          if alias.name == "tt_error":
            direct_funcs.add(alias.asname or alias.name)
    elif isinstance(node, ast.Import):
      for alias in node.names:
        if alias.name == "torch_tpu._internal.errors" and alias.asname:
          module_aliases.add(alias.asname)
  return module_aliases, direct_funcs


def _is_sanctioned_raise_call(
    exc: ast.expr, module_aliases: set[str], direct_funcs: set[str]
) -> bool:
  if not isinstance(exc, ast.Call):
    return False
  func = exc.func
  if isinstance(func, ast.Name) and func.id in direct_funcs:
    return True
  if (
      isinstance(func, ast.Attribute)
      and func.attr == "tt_error"
      and isinstance(func.value, ast.Name)
      and func.value.id in module_aliases
  ):
    return True
  return False


def check_source_for_raw_raises(
    source: str, filename: str
) -> tuple[Sequence[int], Sequence[str]]:
  """Checks Python source for raw `raise` statements and bad suppressions.

  Args:
    source: Python source text.
    filename: Canonical file path for diagnostics.

  Returns:
    `(raw_raise_lines, suppression_errors)` where `raw_raise_lines` are 1-based
    line numbers of unsuppressed raw `raise` statements, and
    `suppression_errors` are malformed `RAW_RAISE_OK` comment diagnostics.
  """
  tree = ast.parse(source, filename=filename)
  except_vars = _collect_except_handler_vars(tree)
  module_aliases, direct_funcs = _collect_sanctioned_error_aliases(tree)

  comments: dict[int, str] = {}
  suppression_errors: list[str] = []
  for tok in tokenize.generate_tokens(io.StringIO(source).readline):
    if tok.type == tokenize.COMMENT:
      line_no = tok.start[0]
      comments[line_no] = tok.string
      if _RAW_RAISE_OK_RE.search(
          tok.string
      ) and not _RAW_RAISE_OK_WITH_REASON_RE.search(tok.string):
        suppression_errors.append(
            f"{filename}:{line_no}: RAW_RAISE_OK must include a non-empty"
            " reason (`# RAW_RAISE_OK=<reason>`)."
        )

  raw_raise_lines: list[int] = []
  for node in ast.walk(tree):
    if not isinstance(node, ast.Raise) or node.exc is None:
      continue
    # Allow pure re-raising of a caught exception handler variable.
    if isinstance(node.exc, ast.Name) and node.exc.id in except_vars.get(
        id(node), set()
    ):
      continue
    if _is_sanctioned_raise_call(node.exc, module_aliases, direct_funcs):
      continue
    start = node.lineno
    end = node.end_lineno or start
    if any(
        _RAW_RAISE_OK_WITH_REASON_RE.search(comments.get(ln, ""))
        for ln in range(start, end + 1)
    ):
      continue
    raw_raise_lines.append(start)

  return sorted(raw_raise_lines), suppression_errors


def _is_generated_pywrap_shim(source: str) -> bool:
  """Returns True for Bazel rules_pywrap generated `.py` extension shims.

  In OSS Bazel builds, `rules_pywrap` generates a `.py` loader wrapper
  (`pybind_extension.py.tpl`) alongside each `pybind_extension` in runfiles.
  These generated shims are not checked-in source files.
  """
  return (
      "def __try_import():" in source
      and "Could not import original test/binary location" in source
  )


def _iter_library_py_files(repo_root: str) -> list[tuple[str, str]]:
  """Returns sorted `(canonical_path, abs_path)` pairs for library `.py` files."""
  found: list[tuple[str, str]] = []
  for root, dirs, files in os.walk(repo_root):
    dirs[:] = [
        d
        for d in dirs
        if not repo_paths.is_ignored_dir(d)
        and not d.startswith(("blaze-", "bazel-"))
    ]
    for name in files:
      if not name.endswith(".py"):
        continue
      abs_path = os.path.join(root, name)
      raw_rel = os.path.relpath(abs_path, repo_root).replace("\\", "/")
      if not _is_library_py_file(raw_rel):
        continue
      canonical = _canonicalize_py_path(raw_rel)
      found.append((canonical, abs_path))
  return sorted(found)


class PyStyleTest(absltest.TestCase):  # ABSLTEST_OK=pure AST style test

  def test_check_source_allows_sanctioned_and_suppressed_raises(self):
    src = textwrap.dedent("""\
        from torch_tpu._internal import errors as tt_errors

        def ok(x):
          if x < 0:
            raise tt_errors.tt_error(
                ValueError, "expected x to be >= 0, got -1"
            )
          try:
            return 1 / x
          except ZeroDivisionError as exc:
            if x == 0:
              raise
            raise exc from None

        def suppressed():
          raise ImportError("protocol")  # RAW_RAISE_OK=sys.path_hooks protocol
        """)
    raw_lines, sup_errs = check_source_for_raw_raises(src, "sample.py")
    self.assertEmpty(raw_lines)
    self.assertEmpty(sup_errs)

  def test_check_source_flags_multiline_and_indirect_raw_raises(self):
    src = textwrap.dedent("""\
        def bad():
          err = ValueError("oops")
          raise err

        def bad_multiline():
          raise (
              TypeError("bad")
          )

        def bad_suppression():
          raise ValueError("oops")  # RAW_RAISE_OK
        """)
    raw_lines, sup_errs = check_source_for_raw_raises(src, "sample.py")
    self.assertEqual(raw_lines, [3, 6, 11])
    self.assertLen(sup_errs, 1)
    self.assertIn("RAW_RAISE_OK must include a non-empty reason", sup_errs[0])

  def test_generated_pywrap_shim_is_detected(self):
    shim = textwrap.dedent("""\
        def __try_import():
          raise RuntimeError(
              "Could not import original test/binary location"
          )
        """)
    self.assertTrue(_is_generated_pywrap_shim(shim))
    self.assertFalse(_is_generated_pywrap_shim("raise ValueError('oops')\n"))

  def test_no_new_raw_raises_in_library_code(self):
    repo_root = repo_paths.get_repo_root_in_runfiles()
    violations: list[str] = []
    seen_files: set[str] = set()

    for canonical, abs_path in _iter_library_py_files(repo_root):
      with open(abs_path, encoding="utf-8") as f:
        source = f.read()
      if _is_generated_pywrap_shim(source):
        continue
      seen_files.add(canonical)
      raw_lines, sup_errs = check_source_for_raw_raises(source, canonical)
      violations.extend(sup_errs)
      max_allowed = _LEGACY_RAW_RAISE_MAX_COUNTS.get(canonical, 0)
      if len(raw_lines) > max_allowed:
        lines_str = ", ".join(str(ln) for ln in raw_lines)
        violations.append(
            f"{canonical}: found {len(raw_lines)} raw `raise` statement(s) "
            f"(max allowed legacy count: {max_allowed}) at line(s) {lines_str}."
            " Use `raise tt_errors.tt_error(ExcType, msg)` from "
            "`torch_tpu._internal.errors` or add `# RAW_RAISE_OK=<reason>`."
        )

    stale_entries = sorted(set(_LEGACY_RAW_RAISE_MAX_COUNTS) - seen_files)
    for stale in stale_entries:
      violations.append(
          f"_LEGACY_RAW_RAISE_MAX_COUNTS contains stale entry {stale!r}."
      )

    self.assertEmpty(
        violations,
        "Python raw `raise` style violations found:\n"
        + "\n".join(f"  - {v}" for v in violations),
    )


if __name__ == "__main__":
  absltest.main()
