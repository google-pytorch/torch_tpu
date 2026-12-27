#!/usr/bin/env python3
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

"""Print a PyTorch-version value from the canonical `pytorch_versions.bzl`.

`//bazel:pytorch_versions.bzl` is the single source of truth for the PyTorch
versions the multi-ABI wheel targets. It is data-only Starlark (plain
assignments), which is also valid Python, so shell tooling -- namely
`requirements/lock_environments.sh` -- can read the same lists from it through
this helper instead of hardcoding the versions a second time.

Each element is printed on its own line (a bare string value prints as a single
line), which is convenient for a shell `for` loop.
"""

import argparse
import ast
from collections.abc import Mapping, Sequence, Set
import pathlib
from typing import Final

# The canonical Starlark file sits next to this script under the same stem.
_BZL_PATH: Final[pathlib.Path] = pathlib.Path(__file__).with_suffix(".bzl")

# The names a caller may ask for, matching the assignments in the .bzl.
_KNOWN_NAMES: Final[Set[str]] = frozenset({
    "DEFAULT_TORCH_VERSION",
    "EXTRA_PYTORCH_VERSIONS",
    "GLUE_TORCH_VERSIONS",
    "INTERMEDIATE_PATCH_VERSIONS",
    "NIGHTLY_TORCH_VERSION",
    "SENTINEL_TORCH_VERSION",
    "WHEEL_TORCH_VERSIONS",
})


def _eval_data_node(node: ast.expr, env: Mapping[str, object]) -> object:
  """Evaluates a data-only Starlark expression (literals, names, and `+`)."""
  if isinstance(node, ast.Constant) and isinstance(node.value, str):
    return node.value
  if isinstance(node, ast.Name):
    if node.id not in env:
      raise ValueError(f"Unknown name in data-only .bzl file: {node.id!r}")
    return env[node.id]
  if isinstance(node, ast.List):
    return [_eval_data_node(elt, env) for elt in node.elts]
  if isinstance(node, ast.Tuple):
    return tuple(_eval_data_node(elt, env) for elt in node.elts)
  if isinstance(node, ast.Dict):
    result: dict[object, object] = {}
    for k, v in zip(node.keys, node.values, strict=True):
      if k is None:
        raise ValueError("Dict unpacking is not supported in data-only .bzl")
      result[_eval_data_node(k, env)] = _eval_data_node(v, env)
    return result
  if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
    left = _eval_data_node(node.left, env)
    right = _eval_data_node(node.right, env)
    if isinstance(left, list) and isinstance(right, list):
      return left + right
    if isinstance(left, str) and isinstance(right, str):
      return left + right
    raise ValueError(
        f"Unsupported '+' operands in data-only .bzl: {left!r} + {right!r}"
    )
  raise ValueError(
      f"Unsupported expression {type(node).__name__} in data-only .bzl"
  )


def _load_bzl_assignments(bzl_path: pathlib.Path) -> Mapping[str, object]:
  """Parses top-level assignments from a data-only `.bzl` file without `exec`."""
  tree = ast.parse(bzl_path.read_text(encoding="utf-8"), filename=str(bzl_path))
  namespace: dict[str, object] = {}
  for idx, node in enumerate(tree.body):
    if (
        idx == 0
        and isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    ):
      continue
    if not isinstance(node, ast.Assign):
      raise ValueError(
          f"Unsupported top-level statement {type(node).__name__} in {bzl_path}"
      )
    value = _eval_data_node(node.value, namespace)
    for target in node.targets:
      if not isinstance(target, ast.Name):
        raise ValueError(f"Unsupported assignment target in {bzl_path}")
      namespace[target.id] = value
  return namespace


def read_value(
    name: str,
    bzl_path: pathlib.Path = _BZL_PATH,
    python_version: str | None = None,
) -> Sequence[str]:
  """Reads the value bound to `name` in the canonical `.bzl` file.

  Args:
    name: the constant to read, one of `_KNOWN_NAMES`.
    bzl_path: the data-only `.bzl` file to read it from.
    python_version: optional Python version (e.g. `"3.15"` or `"3.15t"`) used to
      resolve per-Python-version overrides from `WHEEL_TORCH_VERSIONS_BY_PYTHON`
      when reading `DEFAULT_TORCH_VERSION` or `WHEEL_TORCH_VERSIONS`.

  Returns:
    The value as a sequence of strings. A scalar (e.g.
    `DEFAULT_TORCH_VERSION`) is returned as a one-element sequence so every
    caller can treat the result uniformly.

  Raises:
    TypeError: if the value bound to `name` is not a string or a list.
  """
  namespace = _load_bzl_assignments(bzl_path)
  if python_version is not None:
    py_key = python_version.removesuffix("t")
    by_python = namespace.get("WHEEL_TORCH_VERSIONS_BY_PYTHON", {})
    if not isinstance(by_python, Mapping):
      raise TypeError(
          f"WHEEL_TORCH_VERSIONS_BY_PYTHON in {bzl_path} is not a mapping:"
          f" {by_python!r}"
      )
    if py_key in by_python:
      py_versions = by_python[py_key]
      if not isinstance(py_versions, list) or not all(
          isinstance(v, str) for v in py_versions
      ):
        raise TypeError(
            f"WHEEL_TORCH_VERSIONS_BY_PYTHON[{py_key!r}] in {bzl_path} is not a"
            f" list of strings: {py_versions!r}"
        )
      if name == "WHEEL_TORCH_VERSIONS":
        return tuple(py_versions)
      if name == "DEFAULT_TORCH_VERSION":
        if not py_versions:
          raise ValueError(
              f"WHEEL_TORCH_VERSIONS_BY_PYTHON[{py_key!r}] in {bzl_path} is"
              " empty"
          )
        return (py_versions[0],)
  value = namespace[name]
  if isinstance(value, str):
    return (value,)
  if isinstance(value, list) and all(isinstance(v, str) for v in value):
    return tuple(value)
  raise TypeError(
      f"{name} in {bzl_path} is not a string or list of strings: {value!r}"
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "name",
      nargs="?",
      default="EXTRA_PYTORCH_VERSIONS",
      choices=sorted(_KNOWN_NAMES),
      help="Which value to print (default: EXTRA_PYTORCH_VERSIONS).",
  )
  parser.add_argument(
      "--python-version",
      default=None,
      help=(
          "Optional Python version (e.g. 3.15) to apply"
          " WHEEL_TORCH_VERSIONS_BY_PYTHON overrides."
      ),
  )
  args = parser.parse_args()

  for line in read_value(args.name, python_version=args.python_version):
    print(line)


if __name__ == "__main__":
  main()
