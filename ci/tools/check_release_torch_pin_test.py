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

"""Unit tests for `ci.tools.check_release_torch_pin`."""

from collections.abc import Sequence
import pathlib
import sys
import textwrap
from typing import Final
import zipfile

from ci.tools import check_release_torch_pin as pin_check
from packaging import version as packaging_version
import pytest

_SAMPLE_BOUNDS: Final[pin_check.WheelTorchBounds] = pin_check.WheelTorchBounds(
    wheel_versions_by_python={
        "3.11": frozenset({
            packaging_version.Version("2.11.0"),
            packaging_version.Version("2.15.0"),
        }),
        "3.14": frozenset({
            packaging_version.Version("2.11.0"),
            packaging_version.Version("2.15.0"),
        }),
        "3.15": frozenset({packaging_version.Version("2.15.0")}),
    },
    intermediate_patch_versions=frozenset(
        {packaging_version.Version("2.12.1")}
    ),
)

_SAMPLE_PYTORCH_VERSIONS_BZL: Final[str] = textwrap.dedent("""\
    DEFAULT_TORCH_VERSION = "2.11.0"
    EXTRA_PYTORCH_VERSIONS = ["2.15.0"]
    WHEEL_TORCH_VERSIONS = [DEFAULT_TORCH_VERSION] + EXTRA_PYTORCH_VERSIONS
    WHEEL_TORCH_VERSIONS_BY_PYTHON = {"3.15": ["2.15.0"]}
    INTERMEDIATE_PATCH_VERSIONS = ["2.12.1"]
""")

_SAMPLE_SUPPORTED_PYTHON_BZL: Final[str] = textwrap.dedent("""\
    SUPPORTED_PYTHON_VERSIONS = ["3.11", "3.14", "3.15", "3.14t", "3.15t"]
""")

_VALID_PYPROJECT: Final[str] = textwrap.dedent("""\
    [project]
    name = "torch_tpu"
    version = "0.3.1"
    dependencies = [
        "torch<=2.15.0,>=2.11.0; python_version < '3.15'",
        "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
    ]
""")


def _write_wheel(
    path: pathlib.Path,
    requires_dist: Sequence[str],
    metadata_paths: Sequence[str] = ("torch_tpu-0.3.1.dist-info/METADATA",),
) -> None:
  headers = [
      "Metadata-Version: 2.1",
      "Name: torch_tpu",
      "Version: 0.3.1",
      *(f"Requires-Dist: {req}" for req in requires_dist),
  ]
  content = "\n".join(headers) + "\n"
  with zipfile.ZipFile(path, "w") as zf:
    for metadata_path in metadata_paths:
      zf.writestr(metadata_path, content)


def test_load_wheel_torch_bounds_reads_bzl_and_strips_freethreaded(
    tmp_path: pathlib.Path,
) -> None:
  pytorch_bzl = tmp_path / "pytorch_versions.bzl"
  python_bzl = tmp_path / "supported_python_versions.bzl"
  pytorch_bzl.write_text(_SAMPLE_PYTORCH_VERSIONS_BZL, encoding="utf-8")
  python_bzl.write_text(_SAMPLE_SUPPORTED_PYTHON_BZL, encoding="utf-8")

  bounds = pin_check.load_wheel_torch_bounds(pytorch_bzl, python_bzl)
  assert bounds == _SAMPLE_BOUNDS
  assert bounds.supported_versions_for_python("3.14") == {
      packaging_version.Version("2.11.0"),
      packaging_version.Version("2.12.1"),
      packaging_version.Version("2.15.0"),
  }
  assert bounds.supported_versions_for_python("3.15") == {
      packaging_version.Version("2.15.0"),
  }


def test_bounds_rejects_empty_entries() -> None:
  with pytest.raises(ValueError, match="wheel_versions_by_python"):
    pin_check.WheelTorchBounds({}, frozenset())
  with pytest.raises(ValueError, match=r"\['3.15'\]"):
    pin_check.WheelTorchBounds({"3.15": frozenset()}, frozenset())


@pytest.mark.parametrize(
    ("pytorch_bzl_text", "python_bzl_text", "exc_type", "match"),
    (
        (
            textwrap.dedent("""\
                WHEEL_TORCH_VERSIONS = ["2.11.0"]
                WHEEL_TORCH_VERSIONS_BY_PYTHON = {"3.15": []}
                INTERMEDIATE_PATCH_VERSIONS = []
            """),
            _SAMPLE_SUPPORTED_PYTHON_BZL,
            ValueError,
            r"\['3.15'\]",
        ),
        (
            _SAMPLE_PYTORCH_VERSIONS_BZL,
            "SUPPORTED_PYTHON_VERSIONS = [3.14]\n",
            TypeError,
            "list of strings",
        ),
        (
            _SAMPLE_PYTORCH_VERSIONS_BZL,
            "SUPPORTED_PYTHON_VERSIONS = __import__('os').listdir('.')\n",
            ValueError,
            None,
        ),
        (
            "WHEEL_TORCH_VERSIONS = __import__('os').listdir('.')\n",
            _SAMPLE_SUPPORTED_PYTHON_BZL,
            ValueError,
            "Unsupported expression",
        ),
        (
            (
                'WHEEL_TORCH_VERSIONS = ["2.11.0"]\nWHEEL_TORCH_VERSIONS +='
                ' ["2.12.0"]\n'
            ),
            _SAMPLE_SUPPORTED_PYTHON_BZL,
            ValueError,
            "Unsupported top-level statement",
        ),
        (
            'WHEEL_TORCH_VERSIONS = ["2.11.0"] + "2.12.0"\n',
            _SAMPLE_SUPPORTED_PYTHON_BZL,
            ValueError,
            r"\['2\.11\.0'\] \+ '2\.12\.0'",
        ),
    ),
)
def test_load_wheel_torch_bounds_rejects_invalid_bzl(
    tmp_path: pathlib.Path,
    pytorch_bzl_text: str,
    python_bzl_text: str,
    exc_type: type[Exception],
    match: str | None,
) -> None:
  pytorch_bzl = tmp_path / "pytorch_versions.bzl"
  python_bzl = tmp_path / "supported_python_versions.bzl"
  pytorch_bzl.write_text(pytorch_bzl_text, encoding="utf-8")
  python_bzl.write_text(python_bzl_text, encoding="utf-8")
  with pytest.raises(exc_type, match=match):
    pin_check.load_wheel_torch_bounds(pytorch_bzl, python_bzl)


def test_live_repo_parses_bounds_and_pyproject() -> None:
  bounds = pin_check.load_wheel_torch_bounds()
  deps = pin_check.read_pyproject_dependencies(
      pathlib.Path(__file__).absolute().parents[2] / "pyproject.toml"
  )
  assert bounds.wheel_versions_by_python
  assert any(dep.startswith("torch") for dep in deps)


@pytest.mark.parametrize(
    "deps",
    (
        (
            "torch<=2.15.0,>=2.11.0; python_version < '3.15'",
            "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
            "numpy>=2",
        ),
        (
            "torch>=2.11.0,<=2.15.0; python_version < '3.15'",
            "torch==2.15.0; python_version >= '3.15'",
        ),
        # PEP 508 splits are AND-ed per Python version.
        (
            "torch>=2.11.0; python_version < '3.15'",
            "torch>=2.15.0; python_version >= '3.15'",
            "torch<=2.15.0",
        ),
        # Optional extras and python_full_version markers.
        (
            "torch<=2.15.0,>=2.11.0; python_full_version < '3.15.0'",
            "torch<=2.15.0,>=2.15.0; python_full_version >= '3.15.0'",
            "torch>=2.16.0; extra == 'future'",
        ),
    ),
)
def test_validate_accepts_upper_bounds_matching_wheel_bounds(
    deps: Sequence[str],
) -> None:
  assert pin_check.find_release_torch_pin_violations(deps, _SAMPLE_BOUNDS) == ()


def test_validate_uses_intermediate_patch_above_highest_glue() -> None:
  bounds = pin_check.WheelTorchBounds(
      wheel_versions_by_python={
          "3.11": frozenset({
              packaging_version.Version("2.11.0"),
              packaging_version.Version("2.14.0"),
          }),
          "3.14": frozenset({
              packaging_version.Version("2.11.0"),
              packaging_version.Version("2.15.0"),
          }),
      },
      intermediate_patch_versions=frozenset(
          {packaging_version.Version("2.15.1")}
      ),
  )
  assert (
      pin_check.find_release_torch_pin_violations(
          (
              "torch<=2.14.0,>=2.11.0; python_version < '3.14'",
              "torch<=2.15.1,>=2.11.0; python_version >= '3.14'",
          ),
          bounds,
      )
      == ()
  )
  violations = pin_check.find_release_torch_pin_violations(
      (
          "torch<=2.14.0,>=2.11.0; python_version < '3.14'",
          "torch<=2.15.0,>=2.11.0; python_version >= '3.14'",
      ),
      bounds,
  )
  assert any("2.15.1" in v for v in violations), violations


@pytest.mark.parametrize(
    ("deps", "expected_substrings"),
    (
        (
            (
                "torch>=2.11.0; python_version < '3.15'",
                "torch>=2.15.0; python_version >= '3.15'",
            ),
            ("has no upper bound",),
        ),
        (
            (
                "torch<=2.15.0,>=2.11.0; python_version < '3.15'",
                "torch>=2.15.0; python_version >= '3.15'",
            ),
            ("has no upper bound",),
        ),
        (
            (
                "torch!=2.15.1,>=2.11.0; python_version < '3.15'",
                "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
            ),
            ("has no upper bound",),
        ),
        (
            ("torch>=2.16.0",),
            ("has no upper bound", "excludes supported wheel PyTorch"),
        ),
        (
            (
                (
                    "torch>=2.11.0,<2.16.0,===not-a-version; python_version <"
                    " '3.15'"
                ),
                "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
            ),
            ("above multi-ABI wheel bound 2.15.0",),
        ),
        (
            (
                "torch>=2.11.0,<2.15.1; python_version < '3.15'",
                "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
            ),
            ("above multi-ABI wheel bound 2.15.0",),
        ),
        (
            (
                "torch<=2.16.0,>=2.11.0; python_version < '3.15'",
                "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
            ),
            ("above multi-ABI wheel bound 2.15.0",),
        ),
        (
            (
                "torch<=2.15.2,!=2.15.1,>=2.11.0; python_version < '3.15'",
                "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
            ),
            ("above multi-ABI wheel bound 2.15.0",),
        ),
        (
            (
                "torch<=2.15.0,>=2.11.0; python_version < '3.15'",
                "torch==2.15.*; python_version >= '3.15'",
            ),
            ("above multi-ABI wheel bound 2.15.0",),
        ),
        (
            (
                "torch<=2.15.0,>=2.11.0; python_version < '3.15'",
                "torch~=2.15.0; python_version >= '3.15'",
            ),
            ("above multi-ABI wheel bound 2.15.0",),
        ),
        (
            (
                "torch<=2.14.0,>=2.11.0; python_version < '3.15'",
                "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
            ),
            ("excludes supported wheel PyTorch version(s) 2.15.0",),
        ),
        (
            (
                "torch==2.15.0; python_version < '3.15'",
                "torch==2.15.0; python_version >= '3.15'",
            ),
            ("excludes supported wheel PyTorch version(s) 2.11.0, 2.12.1",),
        ),
        (
            (
                "torch @ https://example.com/torch-2.16.0.whl",
                "torch<=2.15.0",
            ),
            ("direct URL",),
        ),
        (
            ("torch<=2.15.0,>=2.11.0; python_version < '3.15'",),
            ("No 'torch' dependency applies to supported Python 3.15",),
        ),
        (
            ("numpy>=2",),
            ("No 'torch' dependency found",),
        ),
    ),
)
def test_validate_rejects_missing_or_mismatched_upper_bounds(
    deps: Sequence[str],
    expected_substrings: Sequence[str],
) -> None:
  violations = pin_check.find_release_torch_pin_violations(deps, _SAMPLE_BOUNDS)
  assert violations
  for expected in expected_substrings:
    assert any(expected in v for v in violations), violations


@pytest.mark.parametrize(
    "metadata_paths",
    (
        (),
        (
            "torch_tpu-0.3.1.dist-info/METADATA",
            "other-0.3.1.dist-info/METADATA",
        ),
        ("nested/torch_tpu-0.3.1.dist-info/METADATA",),
    ),
)
def test_read_wheel_requires_dist_rejects_invalid_metadata_count(
    tmp_path: pathlib.Path,
    metadata_paths: Sequence[str],
) -> None:
  wheel_path = tmp_path / "bad.whl"
  _write_wheel(wheel_path, ("torch<=2.15.0",), metadata_paths=metadata_paths)
  with pytest.raises(ValueError, match="Expected exactly one top-level"):
    pin_check.read_wheel_requires_dist(wheel_path)


def test_parse_args_accepts_multiple_and_repeated_wheels() -> None:
  assert pin_check.parse_args([]).wheels == []
  assert pin_check.parse_args(["--wheel", "a.whl", "b.whl"]).wheels == [
      pathlib.Path("a.whl"),
      pathlib.Path("b.whl"),
  ]
  assert pin_check.parse_args(
      ["--wheel", "a.whl", "--wheel", "b.whl"]
  ).wheels == [
      pathlib.Path("a.whl"),
      pathlib.Path("b.whl"),
  ]


def test_check_release_torch_pins_checks_pyproject_and_wheels(
    tmp_path: pathlib.Path, capsys: pytest.CaptureFixture[str]
) -> None:
  pytorch_bzl = tmp_path / "pytorch_versions.bzl"
  python_bzl = tmp_path / "supported_python_versions.bzl"
  pyproject = tmp_path / "pyproject.toml"
  wheel_a = tmp_path / "torch_tpu-0.3.1-cp314-cp314-manylinux_2_31_x86_64.whl"
  wheel_b = tmp_path / "torch_tpu-0.3.1-cp315-cp315-manylinux_2_31_x86_64.whl"

  pytorch_bzl.write_text(_SAMPLE_PYTORCH_VERSIONS_BZL, encoding="utf-8")
  python_bzl.write_text(_SAMPLE_SUPPORTED_PYTHON_BZL, encoding="utf-8")
  pyproject.write_text(_VALID_PYPROJECT, encoding="utf-8")
  valid_deps = (
      "torch<=2.15.0,>=2.11.0; python_version < '3.15'",
      "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
  )
  _write_wheel(wheel_a, valid_deps)
  _write_wheel(wheel_b, valid_deps)

  assert (
      pin_check.check_release_torch_pins(pyproject, pytorch_bzl, python_bzl)
      == 0
  )
  assert (
      pin_check.check_release_torch_pins(
          pyproject, pytorch_bzl, python_bzl, wheels=(wheel_a, wheel_b)
      )
      == 0
  )

  # Failing wheel reports wheel path.
  _write_wheel(
      wheel_b,
      (
          "torch>=2.11.0; python_version < '3.15'",
          "torch<=2.15.0,>=2.15.0; python_version >= '3.15'",
      ),
  )
  assert (
      pin_check.check_release_torch_pins(
          pyproject, pytorch_bzl, python_bzl, wheels=(wheel_a, wheel_b)
      )
      == 1
  )
  assert f"::error file={wheel_b.as_posix()}::" in capsys.readouterr().err

  # Failing pyproject.toml reports pyproject path.
  pyproject.write_text(
      textwrap.dedent("""\
          [project]
          name = "torch_tpu"
          version = "0.3.1"
          dependencies = ["torch>=2.11.0"]
      """),
      encoding="utf-8",
  )
  assert (
      pin_check.check_release_torch_pins(pyproject, pytorch_bzl, python_bzl)
      == 1
  )
  assert f"::error file={pyproject.as_posix()}::" in capsys.readouterr().err


if __name__ == "__main__":
  sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
