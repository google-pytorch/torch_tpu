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

"""Nox configuration for torch_tpu automation environments.

NOTE: This file must remain in the OSS repository root so that `nox` discovers
it in the working directory by default without requiring `-f`.

Nox manages isolated execution environments (backed here by `uv`), so
contributors do not need to manually install tools like `clang-format` and
`ruff` via OS-specific package managers. Run `nox -l` to list the available
sessions.

Details on configuration can be found at: https://nox.thea.codes/
"""

from collections.abc import Mapping, Sequence
import os
import pathlib
import sys
from typing import Final

import nox

nox.options.default_venv_backend = "uv"
nox.options.sessions = ["lint"]
os.environ.setdefault("UV_HTTP_RETRIES", "10")
os.environ.setdefault("UV_HTTP_TIMEOUT", "120")

# The extra index URL (if any) that satisfies the `torch` dependency for each
# variant. `cuda` resolves directly from PyPI, and `local` installs no torch
# from an index at all: it uses the torch wheel file in dist/local/ that the
# torch_tpu wheel was built against (--config=local_torch builds).
_EXTRA_TORCH_PYPI_INDEXES: Final[Mapping[str, str | None]] = {
    "cpu": "https://download.pytorch.org/whl/cpu",
    "cuda": None,
    "local": None,
    "nightly": "https://download.pytorch.org/whl/nightly/cpu",
    "nightly-pinned": "https://download.pytorch.org/whl/nightly/cpu",
}


def _torch_index_args(variant: str) -> Sequence[str]:
  """Return the `uv pip install` index arguments for a torch variant."""
  index = _EXTRA_TORCH_PYPI_INDEXES[variant]
  if index is None:
    return ()
  # --index-strategy unsafe-best-match lets the "+cpu" local build or newer
  # nightly prerelease resolve from the PyTorch extra index while PyPI stays the
  # primary index for non-torch runtime and PEP 517 build-system dependencies
  # (the PyTorch indexes carry setuptools>=78 alongside an outdated
  # packaging<24.2, which breaks source builds on 3.14t).
  return (
      "--extra-index-url",
      index,
      "--index-strategy",
      "unsafe-best-match",
  )


# The lock the wheel's nightly glue is built against (see MODULE.bazel's
# pypi_torch_nightly hub); the nightly-pinned variant installs exactly this
# snapshot.
_NIGHTLY_REQUIREMENTS: Final[pathlib.Path] = (
    pathlib.Path(__file__).parent
    / "requirements"
    / "requirements_torch_nightly.txt"
)


def _pinned_nightly_torch() -> str:
  """The torch version pinned in the nightly requirements lock."""
  for line in _NIGHTLY_REQUIREMENTS.read_text().splitlines():
    if line.startswith("torch=="):
      return line.removeprefix("torch==").strip()
  raise ValueError(f"No torch pin found in {_NIGHTLY_REQUIREMENTS}")


@nox.session
def lint(session: nox.Session) -> None:
  """Run linting checks (excluding formatting auto-fixed by Copybara)."""
  session.install("google-re2", "ruff")
  session.run("ci/tools/ruff_lint.sh", "lint", external=True)
  session.run("ci/tools/buildifier_lint.sh", "lint", external=True)
  session.run("python3", "ci/tools/check_directory_layout.py", external=True)
  session.run("python3", "-m", "ci.tools.check_agent_skills", external=True)
  # Repository-specific rules from ci/custom_lint_rules.METADATA (e.g. use
  # torch_tpu_cc_library instead of cc_library); only changed lines are checked.
  session.run(
      "python", "-m", "ci.tools.custom_linter", "--root", ".", external=False
  )


@nox.session
def format(session: nox.Session) -> None:  # pylint: disable=redefined-builtin
  """Apply automatic formatting fixes."""
  session.install("clang-format", "ruff")
  session.run("ci/tools/clang_format.sh", "format", external=True)
  session.run("ci/tools/ruff_lint.sh", "fix", external=True)
  session.run("ci/tools/buildifier_lint.sh", "format", external=True)
  # Custom convention rules have no autofix.


@nox.session(venv_backend="none")
def buildifier_check(session: nox.Session) -> None:
  """Run Buildifier non-auto-fixable lint check on modified Bazel files."""
  session.run("ci/tools/buildifier_lint.sh", "lint", external=True)


@nox.session(venv_backend="none")
def buildifier(session: nox.Session) -> None:
  """Apply Buildifier formatting fixes to modified Bazel files."""
  session.run("ci/tools/buildifier_lint.sh", "format", external=True)


# Use venv_backend="none" to allow running the script directly in the host.
# The script relies exclusively on Python standard libraries, so creating
# a virtual env adds unnecessary overhead with no benefits.
@nox.session(venv_backend="none")
def check_agent_skills(session: nox.Session) -> None:
  """Validate agent skill names and directories under .agents/skills/."""
  session.run("python3", "-m", "ci.tools.check_agent_skills", external=True)


@nox.session(venv_backend="none")
def check_directory_layout(session: nox.Session) -> None:
  """Validate repository directory layout against expected manifests."""
  session.run("python3", "ci/tools/check_directory_layout.py", external=True)


@nox.session(venv_backend="none")
def actionlint(session: nox.Session) -> None:
  """Runs static checkers on GitHub Actions workflows with actionlint."""
  session.run("ci/tools/actionlint.sh", external=True)


# These scripts need PyYAML (see ci/tools/list_ci_tests.py), `packaging` (see
# ci/tools/check_release_torch_pin.py), and google-re2 (see
# ci/tools/custom_linter/metadata.py) on top of the Python standard library, so
# library, so this session runs in a managed virtual env instead of on the
# host interpreter: the GitHub-hosted runner images do not guarantee them for
# the system Python, and PEP 668 forbids installing them there.
@nox.session
def test_ci_tools(session: nox.Session) -> None:
  """Run unit tests for CI scripts, custom lint scripts, and test generation tools."""
  session.install("google-re2", "packaging", "pyyaml", "pytest")
  session.run(
      "python",
      "-m",
      "unittest",
      "ci/tools/resolve_base_sha_test.py",
      "ci/tools/lint_scripts_test.py",
      "ci/tools/compile_lock_test.py",
      "ci/tools/oot_impacted_targets_test.py",
      "ci/tools/check_directory_layout_test.py",
      "ci/tools/check_agent_skills_test.py",
      "ci/tools/check_dependency_caveats_test.py",
      "ci/tools/list_ci_tests_test.py",
      "ci/tools/run_bazel_diff_test.py",
      "ci/tools/gen_torch_tests_test.py",
      "ci/tools/testing/fakes_test.py",
      "tools/assign_quality_champion_test.py",
      "tools/enforce_pr_assignee_test.py",
  )
  session.run(
      "python",
      "-m",
      "pytest",
      "ci/tools/bazelrc_test.py",
      "ci/tools/check_release_torch_pin_test.py",
      "ci/tools/custom_linter/tests",
  )


@nox.session
def check_release_torch_pin(session: nox.Session) -> None:
  """Release-only: verify torch is capped to wheel bounds (fails on main).

  Checks pyproject.toml and any --wheel paths against
  bazel/pytorch_versions.bzl. Intended only for release branches and staged
  release candidates; main intentionally leaves torch unbounded above.
  """
  session.install("packaging")
  session.run(
      "python",
      "-m",
      "ci.tools.check_release_torch_pin",
      *session.posargs,
  )


# Use venv_backend="none" to allow running the script directly in the host.
# The script relies exclusively on Python standard libraries, so creating
# a virtual env adds unnecessary overhead with no benefits.
@nox.session(venv_backend="none")
def refresh_compile_commands(session: nox.Session) -> None:
  """Refresh compile_commands.json for clangd."""
  session.run(
      "tools/setup_clangd.py",
      *session.posargs,
      external=True,
  )


def _load_pytorch_versions() -> Mapping[str, object]:
  """Load the torch-version source of truth from bazel/pytorch_versions.bzl.

  That file is deliberately data-only (plain assignments, no `load()`)
  precisely so that it can be parsed as Python as well as Starlark.

  Returns:
    A dictionary equivalent to globals() executed in bazel/pytorch_version.bzl
  """
  namespace: dict[str, object] = {}
  bzl = pathlib.Path(__file__).parent / "bazel" / "pytorch_versions.bzl"
  exec(bzl.read_text(), namespace)  # pylint: disable=exec-used
  return namespace


def _version_key(version: str) -> Sequence[int]:
  """Parse a dotted version string into an integer tuple for comparisons."""
  return tuple(map(int, version.split(".")))


_PYTORCH_VERSIONS: Final[Mapping[str, object]] = _load_pytorch_versions()
_WHEEL_TORCH_VERSIONS: Final[Sequence[str]] = _PYTORCH_VERSIONS[
    "WHEEL_TORCH_VERSIONS"
]
_WHEEL_TORCH_VERSIONS_BY_PYTHON: Final[Mapping[str, Sequence[str]]] = (
    _PYTORCH_VERSIONS["WHEEL_TORCH_VERSIONS_BY_PYTHON"]
)
_EXTRA_PYTORCH_VERSIONS: Final[Sequence[str]] = _PYTORCH_VERSIONS[
    "EXTRA_PYTORCH_VERSIONS"
]
_INTERMEDIATE_PATCH_VERSIONS: Final[Sequence[str]] = _PYTORCH_VERSIONS[
    "INTERMEDIATE_PATCH_VERSIONS"
]
# Every non-default released PyTorch version the wheel supports (both extra
# versions with their own glue and intermediate patches served by an older
# glue), so older glues in EXTRA_PYTORCH_VERSIONS keep smoke-test coverage even
# after _newest_supported_torch() moves to a newer release.
_TESTED_TORCH_VERSIONS: Final[Sequence[str]] = sorted(
    {*_EXTRA_PYTORCH_VERSIONS, *_INTERMEDIATE_PATCH_VERSIONS},
    key=_version_key,
)
# Every released PyTorch version the wheel supports: the default version plus
# every version in _TESTED_TORCH_VERSIONS.
_ALL_RELEASED_TORCH_VERSIONS: Final[Sequence[str]] = sorted(
    {*_WHEEL_TORCH_VERSIONS, *_INTERMEDIATE_PATCH_VERSIONS},
    key=_version_key,
)


def _newest_supported_torch() -> str:
  """Return the newest PyTorch version the wheel ships a glue for."""
  return max(_WHEEL_TORCH_VERSIONS, key=_version_key)


def _dist_wheel(session: nox.Session) -> pathlib.Path:
  wheels = sorted(pathlib.Path("dist").glob("torch_tpu-*.whl"))
  if len(wheels) != 1:
    session.error(
        "Expected exactly one torch_tpu wheel in dist/, found:"
        f" {[str(wheel) for wheel in wheels]}"
    )
  return wheels[0]


def _local_torch_wheel(session: nox.Session) -> pathlib.Path:
  """The torch wheel a local-torch (--config=local_torch) build compiled against.

  The local-torch CI downloads it into dist/local/ before building -- a
  directory reserved for the local-torch flow, unlike dist/ itself, which
  other processes also drop wheels into -- so the smoke test installs the
  torch_tpu wheel with the exact torch it was built from rather than
  whatever torch wheel happens to be lying around.

  Args:
    session: the nox session the checks run in.

  Returns:
    The path to the torch wheel in dist/local/.
  """
  wheels = sorted(pathlib.Path("dist", "local").glob("torch-*.whl"))
  if len(wheels) != 1:
    session.error(
        "Expected exactly one torch wheel in dist/local/, found:"
        f" {[str(wheel) for wheel in wheels]}"
    )
  return wheels[0]


@nox.session
@nox.parametrize(
    "device, torch_variant",
    [
        ("cpu", "cpu"),
        ("cpu", "cuda"),
        ("cpu", "local"),
        ("cpu", "nightly"),
        ("cpu", "nightly-pinned"),
        ("tpu", "cpu"),
        ("tpu", "nightly"),
        ("tpu", "nightly-pinned"),
    ],
    ids=[
        "cpu-cpu",
        "cpu-cuda",
        "cpu-local",
        "cpu-nightly",
        "cpu-nightly-pinned",
        "tpu-cpu",
        "tpu-nightly",
        "tpu-nightly-pinned",
    ],
)
def smoke_test(session: nox.Session, device: str, torch_variant: str) -> None:
  """Install a pre-built wheel with a specific torch variant and smoke test it.

  The wheel from `dist/`, the torch variant, and the test dependencies are
  all installed in a single `uv` invocation so the resolver sees the full
  dependency set together, then the autoload smoke test for the given device
  is run against the resulting environment.

  Args:
    session: the nox session the checks run in.
    device: the accelerator the smoke test targets (`cpu` or `tpu`).
    torch_variant: the torch build to install, a `_EXTRA_TORCH_PYPI_INDEXES`
      key.
  """
  install_args: list[str] = list(_torch_index_args(torch_variant))
  if torch_variant == "local":
    # The exact torch wheel the torch_tpu wheel was built against
    # (--config=local_torch), installed from the file rather than an index.
    install_args.append(str(_local_torch_wheel(session)))
  elif torch_variant == "nightly":
    # The *latest* nightly, deliberately unpinned: it can drift
    # ABI-incompatibly from the snapshot the nightly glue was built against,
    # so a failure here is the signal to refresh the nightly lock.
    install_args.append("--prerelease=allow")
  elif torch_variant == "nightly-pinned":
    # The exact snapshot the nightly glue was built against, so this is
    # deterministic and must pass -- unlike the unpinned variant it never
    # fails from upstream drift.
    install_args += ["--prerelease=allow", f"torch=={_pinned_nightly_torch()}"]
  elif torch_variant == "cpu":
    # Pin the "+cpu" local version so unsafe-best-match selects the CPU build
    # from the PyTorch CPU index rather than the CUDA wheel on PyPI.
    install_args.append(f"torch=={_newest_supported_torch()}+cpu")
  else:
    # Pin so the session is deterministic and exercises the newest glue as an
    # exact match. Releases without an exact glue are covered by the
    # intermediate_patch_abi sessions; the nightly variants exercise the
    # nightly glue (or, on a release-channel wheel without one, the dispatch
    # loader's fallback to the newest release glue).
    install_args.append(f"torch=={_newest_supported_torch()}")
  _install_and_run_smoke_tests(session, device, *install_args)


@nox.session
def wheel_test(session: nox.Session) -> None:
  """Run structural, metadata, and symbol-isolation checks on the built wheel."""
  wheel = _dist_wheel(session)
  session.install(
      str(wheel),
      "pytest>=9",
      f"torch=={_newest_supported_torch()}+cpu",
      *_torch_index_args("cpu"),
  )
  env = {
      "WHEEL_PATH": str(wheel.resolve()),
      "PYPROJECT_PATH": str(
          (pathlib.Path(__file__).parent / "pyproject.toml").resolve()
      ),
  }
  session.run(
      "pytest",
      "--capture=sys",
      "ci/wheel/pywrap_split_test.py",
      "ci/wheel/wheel_single_source_test.py",
      "ci/wheel/wheel_structure_test.py",
      *session.posargs,
      env=env,
  )


def _session_python_version(session: nox.Session) -> str:
  """Return the major.minor(t) Python version string for `session`."""
  if isinstance(session.python, str):
    return session.python
  return (
      os.environ.get("PYTHON_VERSION")
      or f"{sys.version_info.major}.{sys.version_info.minor}"
  )


def _skip_if_torch_unsupported_on_python(
    session: nox.Session, torch_version: str
) -> None:
  """Skip the session if `torch_version` does not support the active Python."""
  python_version = _session_python_version(session).removesuffix("t")
  py_torch_versions = _WHEEL_TORCH_VERSIONS_BY_PYTHON.get(python_version)
  if py_torch_versions:
    min_torch = min(py_torch_versions, key=_version_key)
    if _version_key(torch_version) < _version_key(min_torch):
      session.skip(
          f"PyTorch {torch_version} does not support Python {python_version}"
          f" (requires >= {min_torch})"
      )


@nox.session
@nox.parametrize("torch_version", _TESTED_TORCH_VERSIONS)
def intermediate_patch_abi(session: nox.Session, torch_version: str) -> None:
  """Run the smoke tests against an intermediate PyTorch release.

  The wheel ships a glue only for the PyTorch releases that broke ABI
  compatibility with the previous glue; the dispatch loader serves every other
  release from the newest older glue (e.g. a torch 2.12.0 install from the
  2.11.0 glue). This session proves that compatibility in practice: it
  installs the intermediate release alongside the built wheel and runs the
  CPU smoke tests against it. The glue is linked with `-z now`, so an
  ABI-incompatible glue fails the autoload import outright with an
  undefined-symbol error -- which means the release broke ABI and needs a
  glue of its own in WHEEL_TORCH_VERSIONS.

  Args:
    session: the nox session the checks run in.
    torch_version: the intermediate PyTorch release to install and test.
  """
  _skip_if_torch_unsupported_on_python(session, torch_version)
  _install_and_run_smoke_tests(
      session,
      "cpu",
      f"torch=={torch_version}+cpu",
      *_torch_index_args("cpu"),
  )


@nox.session
@nox.parametrize("torch_version", _ALL_RELEASED_TORCH_VERSIONS)
def tpu_smoke_all_versions(session: nox.Session, torch_version: str) -> None:
  """Run the TPU smoke tests against every supported PyTorch release.

  Installs the wheel in dist/ with each released PyTorch version in
  WHEEL_TORCH_VERSIONS and INTERMEDIATE_PATCH_VERSIONS and runs the TPU smoke
  suite against it. Because this session is parametrized over torch_version,
  `nox -s tpu_smoke_all_versions` tests every supported release sequentially
  on a single TPU runner.

  Args:
    session: the nox session the checks run in.
    torch_version: the PyTorch release to install and test.
  """
  _skip_if_torch_unsupported_on_python(session, torch_version)
  _install_and_run_smoke_tests(
      session,
      "tpu",
      f"torch=={torch_version}+cpu",
      *_torch_index_args("cpu"),
  )


@nox.session
@nox.parametrize("torch_variant", ["cpu", "cuda"])
@nox.parametrize("torch_version", _ALL_RELEASED_TORCH_VERSIONS)
def cpu_smoke_all_versions(
    session: nox.Session, torch_variant: str, torch_version: str
) -> None:
  """Run the CPU smoke tests against every supported PyTorch release and variant.

  Installs the wheel in dist/ with each released PyTorch version in
  WHEEL_TORCH_VERSIONS and INTERMEDIATE_PATCH_VERSIONS, for both the PyTorch CPU
  wheel (+cpu) and the default PyPI CUDA wheel, and runs the CPU smoke suite
  against it.

  Args:
    session: the nox session the checks run in.
    torch_variant: the torch build to install (`cpu` or `cuda`).
    torch_version: the PyTorch release to install and test.
  """
  _skip_if_torch_unsupported_on_python(session, torch_version)
  torch_spec = (
      f"torch=={torch_version}+cpu"
      if torch_variant == "cpu"
      else f"torch=={torch_version}"
  )
  _install_and_run_smoke_tests(
      session,
      "cpu",
      torch_spec,
      *_torch_index_args(torch_variant),
  )


@nox.session
def dep_upper_bounds(session: nox.Session) -> None:
  """Run smoke tests against dependency upper bounds from requirements_<ver>_latest.txt."""
  python_version = _session_python_version(session)
  version_und = python_version.replace(".", "_")
  req_file = (
      pathlib.Path(__file__).parent
      / "requirements"
      / f"requirements_{version_und}_latest.txt"
  )
  if not req_file.exists():
    session.error(f"Requirements file {req_file} does not exist")
  _install_and_run_smoke_tests(
      session,
      "cpu",
      "-r",
      str(req_file),
      # Use pypi for non torch dependencies.
      *_torch_index_args("cpu"),
  )


def _smoke_test_files(device: str) -> Sequence[str]:
  """The test files each smoke session runs against the installed wheel.

  These are a few tests that are supposed to run relatively quickly but will
  exercise the compile pipeline just to find any *obvious* ABI compatibility
  issues.

  Args:
    device: The device that the tests are running on (e.g. "cpu", "tpu")

  Returns:
    A sequence of paths to test files, which can be passed to pytest
  """
  smoke_test_files: Mapping[str, Sequence[str]] = {
      "common": (
          "tests/import_test.py",
          "tests/execution_mode_test.py",
      ),
      "tpu": (
          "tests/autoload_tpu_test.py",
          # A test that runs quickly and does something useful with a TPU
          "tests/internal_sync_test.py",
      ),
  }

  return (*smoke_test_files["common"], *smoke_test_files.get(device, ()))


def _install_and_run_smoke_tests(
    session: nox.Session, device: str, *install_args: str
) -> None:
  """Install the dist/ wheel plus install_args, then run the smoke tests."""
  session.install(str(_dist_wheel(session)), "pytest>=9", *install_args)
  # sys-level capture (not the fd-level default): fd capture swallows
  # C-level stderr, so when a native extension aborts the process at import
  # the abort message is lost with it -- only the faulthandler traceback
  # survives. Smoke tests exist to catch exactly those crashes; keep the
  # real stderr fd open so their messages reach the CI log.
  session.run(
      "pytest",
      "--capture=sys",
      *_smoke_test_files(device),
      *session.posargs,
  )
