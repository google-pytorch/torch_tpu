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
"""Checks that `torch` dependencies cap versions to the multi-ABI wheel bounds.

Intended for release gates (such as release candidate checks and release-branch
wheel builds): `main` intentionally leaves `torch` unbounded, while released
wheels only ship C++ ABI glues for the versions in `bazel/pytorch_versions.bzl`.

Only `<=max_supported` (or `==max_supported` when a single version is supported
for a Python version) satisfies the upper bound, matching the exact highest
supported version in `bazel/pytorch_versions.bzl`.

Usage:
  python3 -m ci.tools.check_release_torch_pin
  python3 -m ci.tools.check_release_torch_pin --wheel dist/torch_tpu-*.whl
"""

import argparse
import ast
from collections.abc import Mapping, Sequence, Set
import dataclasses
import email.parser
import pathlib
import sys
import tomllib
from typing import Final
import zipfile

from bazel import pytorch_versions
from packaging import requirements
from packaging import specifiers
from packaging import utils
from packaging import version as packaging_version

_REPO_ROOT: Final[pathlib.Path] = pathlib.Path(__file__).absolute().parents[2]
_DEFAULT_PYPROJECT_PATH: Final[pathlib.Path] = _REPO_ROOT / "pyproject.toml"
_DEFAULT_PYTORCH_VERSIONS_PATH: Final[pathlib.Path] = (
    _REPO_ROOT / "bazel" / "pytorch_versions.bzl"
)
_DEFAULT_SUPPORTED_PYTHON_VERSIONS_PATH: Final[pathlib.Path] = (
    _REPO_ROOT / "bazel" / "supported_python_versions.bzl"
)

_UPPER_BOUND_OPERATORS: Final[Set[str]] = frozenset({"<=", "<", "==", "~="})


@dataclasses.dataclass(frozen=True)
class WheelTorchBounds:
  """Supported PyTorch release versions per Python major.minor version.

  Attributes:
    wheel_versions_by_python: Mapping from Python `major.minor` version strings
      (without the free-threaded `t` suffix) to the non-empty set of PyTorch
      versions shipped as ABI glues for that Python version.
    intermediate_patch_versions: Released PyTorch versions served by an older
      ABI glue without a dedicated glue of their own.
  """

  wheel_versions_by_python: Mapping[str, Set[packaging_version.Version]]
  intermediate_patch_versions: Set[packaging_version.Version]

  def __post_init__(self) -> None:
    if not self.wheel_versions_by_python:
      raise ValueError("wheel_versions_by_python must not be empty.")
    for py_ver, versions in self.wheel_versions_by_python.items():
      if not versions:
        raise ValueError(
            f"wheel_versions_by_python[{py_ver!r}] must not be empty."
        )

  def supported_versions_for_python(
      self, python_version: str
  ) -> Set[packaging_version.Version]:
    """Returns all released PyTorch versions supported on `python_version`."""
    wheel_versions = self.wheel_versions_by_python[python_version]
    min_version = min(wheel_versions)
    max_version = max(wheel_versions)
    intermediate = {
        v
        for v in self.intermediate_patch_versions
        if v >= min_version
        and (v.major, v.minor) <= (max_version.major, max_version.minor)
    }
    return frozenset(wheel_versions | intermediate)


def _read_bzl_string_list(path: pathlib.Path, name: str) -> Sequence[str]:
  """Reads a list-of-strings assignment `name` from a data-only `.bzl` file."""
  tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
  for node in tree.body:
    if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == name
        for target in node.targets
    ):
      value = ast.literal_eval(node.value)
      if not isinstance(value, list) or not all(
          isinstance(v, str) for v in value
      ):
        raise TypeError(f"{name} in {path} is not a list of strings: {value!r}")
      return tuple(value)
  raise KeyError(f"{name} not found in {path}")


def load_wheel_torch_bounds(
    pytorch_versions_path: pathlib.Path = _DEFAULT_PYTORCH_VERSIONS_PATH,
    supported_python_versions_path: pathlib.Path = (
        _DEFAULT_SUPPORTED_PYTHON_VERSIONS_PATH
    ),
) -> WheelTorchBounds:
  """Loads multi-ABI PyTorch wheel bounds from the canonical `.bzl` files."""
  raw_supported_python = _read_bzl_string_list(
      supported_python_versions_path, "SUPPORTED_PYTHON_VERSIONS"
  )
  supported_py_keys = {v.removesuffix("t") for v in raw_supported_python}

  wheel_versions_by_python: dict[str, Set[packaging_version.Version]] = {}
  for py_key in supported_py_keys:
    raw_versions = pytorch_versions.read_value(
        "WHEEL_TORCH_VERSIONS",
        bzl_path=pytorch_versions_path,
        python_version=py_key,
    )
    wheel_versions_by_python[py_key] = frozenset(
        packaging_version.Version(v) for v in raw_versions
    )

  raw_intermediate = pytorch_versions.read_value(
      "INTERMEDIATE_PATCH_VERSIONS", bzl_path=pytorch_versions_path
  )
  intermediate = frozenset(
      packaging_version.Version(v) for v in raw_intermediate
  )
  return WheelTorchBounds(
      wheel_versions_by_python=wheel_versions_by_python,
      intermediate_patch_versions=intermediate,
  )


def _has_upper_bound(spec_set: specifiers.SpecifierSet) -> bool:
  """Returns whether `spec_set` contains an upper-bounding operator."""
  return bool({spec.operator for spec in spec_set} & _UPPER_BOUND_OPERATORS)


def _caps_at_or_below(
    spec: specifiers.Specifier, max_supported: packaging_version.Version
) -> bool:
  """Returns whether `spec` forbids PyTorch releases above `max_supported`."""
  if spec.operator not in ("<=", "==") or spec.version.endswith(".*"):
    return False
  return packaging_version.Version(spec.version) <= max_supported


def find_release_torch_pin_violations(
    dependencies: Sequence[str],
    bounds: WheelTorchBounds,
) -> Sequence[str]:
  """Returns violations when `dependencies` fail to cap `torch` at wheel bounds."""
  torch_reqs = [
      req
      for dep in dependencies
      if utils.canonicalize_name((req := requirements.Requirement(dep)).name)
      == "torch"
  ]
  if not torch_reqs:
    return ("No 'torch' dependency found.",)

  violations: list[str] = []
  for py_ver in sorted(bounds.wheel_versions_by_python):
    marker_env = {
        "python_version": py_ver,
        "python_full_version": f"{py_ver}.0",
        "extra": "",
    }
    matching_reqs = [
        req
        for req in torch_reqs
        if req.marker is None or req.marker.evaluate(marker_env)
    ]
    if not matching_reqs:
      violations.append(
          f"No 'torch' dependency applies to supported Python {py_ver}."
      )
      continue

    supported = bounds.supported_versions_for_python(py_ver)
    max_supported = max(supported)

    url_reqs = [req for req in matching_reqs if req.url is not None]
    for req in url_reqs:
      violations.append(
          f"Python {py_ver}: '{req}' uses a direct URL instead of a version"
          f" constraint capped at '<={max_supported}'."
      )
    if url_reqs:
      continue

    combined_spec = specifiers.SpecifierSet()
    for req in matching_reqs:
      combined_spec &= req.specifier

    spec_desc = ", ".join(f"'{req}'" for req in matching_reqs)
    has_upper_bound = _has_upper_bound(combined_spec)
    if not has_upper_bound:
      violations.append(
          f"Python {py_ver}: {spec_desc} has no upper bound; cap with"
          f" '<={max_supported}' to match bazel/pytorch_versions.bzl."
      )

    missing_supported = sorted(v for v in supported if v not in combined_spec)
    if missing_supported:
      missing_str = ", ".join(str(v) for v in missing_supported)
      violations.append(
          f"Python {py_ver}: {spec_desc} excludes supported wheel PyTorch"
          f" version(s) {missing_str}."
      )

    if has_upper_bound and not any(
        _caps_at_or_below(s, max_supported) for s in combined_spec
    ):
      violations.append(
          f"Python {py_ver}: {spec_desc} allows PyTorch versions above"
          f" multi-ABI wheel bound {max_supported}; cap with"
          f" '<={max_supported}'."
      )

  return tuple(violations)


def read_pyproject_dependencies(
    pyproject_path: pathlib.Path,
) -> Sequence[str]:
  """Reads `[project].dependencies` from `pyproject_path`."""
  data = tomllib.loads(pyproject_path.read_text(encoding="utf-8"))
  return tuple(data["project"]["dependencies"])


def read_wheel_requires_dist(wheel_path: pathlib.Path) -> Sequence[str]:
  """Reads `Requires-Dist` headers from `.dist-info/METADATA` in `wheel_path`."""
  with zipfile.ZipFile(wheel_path, "r") as zf:
    metadata_names = [
        name
        for name in zf.namelist()
        if name.count("/") == 1 and name.endswith(".dist-info/METADATA")
    ]
    if len(metadata_names) != 1:
      raise ValueError(
          f"Expected exactly one top-level .dist-info/METADATA in {wheel_path},"
          f" got {metadata_names}"
      )
    msg = email.parser.Parser().parsestr(
        zf.read(metadata_names[0]).decode("utf-8")
    )
  return tuple(msg.get_all("Requires-Dist") or ())


def _format_annotation_path(path: pathlib.Path) -> str:
  """Returns `path` relative to `_REPO_ROOT` when inside it, for GH annotations."""
  if path.is_relative_to(_REPO_ROOT):
    return path.relative_to(_REPO_ROOT).as_posix()
  return path.as_posix()


def parse_args(args: Sequence[str] | None = None) -> argparse.Namespace:
  """Parses command-line arguments."""
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--wheel",
      dest="wheels",
      action="extend",
      nargs="+",
      type=pathlib.Path,
      default=[],
      help="Optional path(s) to built .whl files to check (repeatable).",
  )
  return parser.parse_args(args)


def check_release_torch_pins(
    pyproject_path: pathlib.Path = _DEFAULT_PYPROJECT_PATH,
    pytorch_versions_path: pathlib.Path = _DEFAULT_PYTORCH_VERSIONS_PATH,
    supported_python_versions_path: pathlib.Path = (
        _DEFAULT_SUPPORTED_PYTHON_VERSIONS_PATH
    ),
    wheels: Sequence[pathlib.Path] = (),
) -> int:
  """Validates `pyproject_path` and `wheels`, printing `::error` annotations.

  Returns:
    Exit code `0` when all targets pass, or `1` when any violation is found.
  """
  bounds = load_wheel_torch_bounds(
      pytorch_versions_path=pytorch_versions_path,
      supported_python_versions_path=supported_python_versions_path,
  )

  targets: list[tuple[pathlib.Path, Sequence[str]]] = [
      (pyproject_path, read_pyproject_dependencies(pyproject_path)),
  ]
  for wheel_path in wheels:
    targets.append((wheel_path, read_wheel_requires_dist(wheel_path)))

  has_violations = False
  for source_path, deps in targets:
    annotation_path = _format_annotation_path(source_path)
    for violation in find_release_torch_pin_violations(deps, bounds):
      print(f"::error file={annotation_path}::{violation}", file=sys.stderr)
      has_violations = True

  return 1 if has_violations else 0


def main(args: Sequence[str] | None = None) -> int:
  """Runs the release torch upper-bound check and returns an exit code."""
  parsed = parse_args(args)
  return check_release_torch_pins(wheels=parsed.wheels)


if __name__ == "__main__":
  sys.exit(main())
