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

# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///

"""Calculates impacted Bazel tests using bazel-diff and runs them."""

import argparse
from collections.abc import Sequence
import dataclasses
import enum
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys
import tempfile
from typing import Final

_BAZEL_DIFF_VERSION: Final[str] = "v46.1.0"
_BAZEL_DIFF_URL: Final[str] = (
    f"https://github.com/Tinder/bazel-diff/releases/download/{_BAZEL_DIFF_VERSION}/"
    "bazel-diff_deploy.jar"
)
_BAZEL_DIFF_JAR: Final[pathlib.Path] = pathlib.Path("/tmp/bazel-diff.jar")

# The repositories that dominate a cold `bazel build`, fetched together before
# it by `_prefetch_repos`.
_PREFETCH_REPOS: Final[Sequence[str]] = (
    # The LLVM C++ toolchain: a 2 GB download, ~60 s on CI runners. Its name
    # follows `--repo_env=LLVM_VERSION` in .bazelrc.
    "@@rules_ml_toolchain++toolchain_ext+llvm20_linux_x86_64",
    # XLA's LLVM sources (llvm-raw), which @llvm-project is generated from.
    "@llvm-project",
    # Any pip hub, so that the pip module extension (~35 s) runs alongside.
    "@pypi",
)


class Mode(enum.StrEnum):
  """Execution modes.

  `calculate` and `test` split the work across two GitHub Actions jobs, so the
  diff is computed on a cheap CPU runner and a scarce accelerator runner is only
  claimed when its config selects at least one impacted test. `all` keeps the
  original single-job behavior for local runs and postsubmits.
  """

  CALCULATE = "calculate"
  TEST = "test"
  ALL = "all"


# Global Bazel configuration file patterns (one regex per entry). Files matching
# these patterns represent Bazel configuration; if these change, the whole cache
# is invalidated.
#
# `requirements/` holds the resolved dependency locks that `MODULE.bazel` feeds
# to `pip.parse`, so a change there moves the inputs of essentially every Python
# target and selecting targets would cost more than running everything. It is
# also what makes it safe for a job to repin a lock in its checkout before
# calling this script: the `git checkout` calls below abort on a dirty file
# whose content differs between the two commits, and matching here returns
# before any checkout happens. Narrowing this entry would break such a job.
GLOBAL_BAZEL_CONFIGS: Final[Sequence[str]] = (
    # go/keep-sorted start
    r"MODULE\.bazel",
    r"REPO\.bazel",
    r"WORKSPACE",
    r"WORKSPACE\.bzlmod",
    r"\.bazelrc",
    r"\.bazelversion",
    r"requirements/.*",
    # go/keep-sorted end
)
_GLOBAL_BAZEL_CONFIGS_REGEX: Final[re.Pattern[str]] = re.compile(
    r"^(" + "|".join(GLOBAL_BAZEL_CONFIGS) + r")$"
)

# CI definitions shared by every job (one regex per entry), plus, handled
# separately below, the workflow file that defines the running job itself.
#
# bazel-diff cannot see any of this: these files are not in the build graph, so
# changing them leaves every target's hash identical and the job reports zero
# impacted targets and passes without running a single test. That is the worst
# possible outcome for a change to CI, which is precisely the kind of change
# that needs its own test suite run to be believed.
#
# TODO: make the trigger logic more precise to avoid unnecessary full runs.
SHARED_CI_PATHS: Final[Sequence[str]] = (
    # go/keep-sorted start
    r"\.github/actions/.*",
    r"\.github/workflows/presubmit_runner\.yml",
    # go/keep-sorted end
)
_SHARED_CI_PATHS_REGEX: Final[re.Pattern[str]] = re.compile(
    r"^(" + "|".join(SHARED_CI_PATHS) + r")$"
)

# Documentation and repository metadata (one regex per entry). These files don't
# change any code, so changes to them should not trigger tests to run.
# ci/tools/check_docs_only_diff.py, which decides whether a PR runs any build or
# test at all, uses this list too (via is_doc_or_metadata_file).
DOC_OR_METADATA_PATTERNS: Final[Sequence[str]] = (
    # go/keep-sorted start
    r"(.*/)?OWNERS",
    r".*\.gif",
    r".*\.jpeg",
    r".*\.jpg",
    r".*\.md",
    r".*\.png",
    r".*\.svg",
    r".*\.webp",
    r"LICENSE.*",
    r"\.clang.*",
    r"\.gitignore",
    r"\.vscode/.*",
    # go/keep-sorted end
)
_DOC_OR_METADATA_REGEX: Final[re.Pattern[str]] = re.compile(
    r"^(" + "|".join(DOC_OR_METADATA_PATTERNS) + r")$"
)
# Exceptions to DOC_OR_METADATA_PATTERNS that are Bazel inputs (one regex per
# entry): README.md is the wheel's PyPI description (//:README.md), and the
# Markdown under docs/, examples/ and src/torch_tpu/ is checked by
# //tests:markdown_tables_test, //tests/api tests and the examples' doc tests.
BAZEL_INPUT_DOC_PATTERNS: Final[Sequence[str]] = (
    # go/keep-sorted start
    r"(docs|examples|src/torch_tpu)/.*\.md",
    r"README\.md",
    # go/keep-sorted end
)
_BAZEL_INPUT_DOC_REGEX: Final[re.Pattern[str]] = re.compile(
    r"^(" + "|".join(BAZEL_INPUT_DOC_PATTERNS) + r")$"
)

# The OpInfo matrix tests (tagged as "ops-test") are by far the most expensive
# tests in CI: they sweep the whole op_db across dtypes and TPU generations.
# They also depend on the monolithic pywrap_torch_tpu library, so bazel-diff
# marks them impacted by almost any change. Run them only for changes to the
# operator lowerings and the harness they actually exercise.
# One regex per entry.
#
# Every entry must match at least one file in the repository.
OPS_TEST_PATHS: Final[Sequence[str]] = (
    # go/keep-sorted start
    r"csrc/ops/.*",
    r"src/torch_tpu/_internal/ops/.*",
    r"tests/dynamism_test_utils\.py",
    r"tests/goldens\.pin",
    r"tests/op_testing\.py",
    r"tests/ops_test\.py",
    r"tests/ops_test_data\.py",
    # go/keep-sorted end
)
_OPS_TEST_PATHS_REGEX: Final[re.Pattern[str]] = re.compile(
    r"^(" + "|".join(OPS_TEST_PATHS) + r")$"
)


@dataclasses.dataclass(frozen=True)
class BazelDiffOptions:
  """Parsed command-line options for running bazel-diff."""

  workspace_dir: pathlib.Path
  base_sha: str
  current_sha: str
  bazel_config: str
  extra_bazel_flags: str
  test_all: bool
  workflow_ref: str
  mode: Mode = Mode.ALL
  impacted_targets_file: pathlib.Path | None = None


def parse_args(argv: Sequence[str]) -> BazelDiffOptions:
  """Parses command-line arguments."""
  default_ws = os.environ.get("GITHUB_WORKSPACE", ".")
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
      "--workspace-dir",
      default=default_ws,
      help="Path to the repository workspace directory.",
  )
  parser.add_argument(
      "--base-sha",
      default="",
      help="Base commit SHA for diff comparison.",
  )
  parser.add_argument(
      "--current-sha",
      default="HEAD",
      help="Current commit SHA (defaults to HEAD).",
  )
  parser.add_argument(
      "--bazel-config",
      default="",
      help="Bazel --config flag to use.",
  )
  parser.add_argument(
      "--extra-bazel-flags",
      default="",
      help="Additional flags for the Bazel test command.",
  )
  parser.add_argument(
      "--test-all",
      default="false",
      help=(
          "Set to 'true' to bypass bazel-diff target selection and run all"
          " tests."
      ),
  )
  parser.add_argument(
      "--workflow-ref",
      default=os.environ.get("GITHUB_WORKFLOW_REF", ""),
      help=(
          "Ref of the workflow defining the running job, in the form"
          " '<owner>/<repo>/.github/workflows/<file>@<ref>'. Defaults to"
          " $GITHUB_WORKFLOW_REF, which GitHub Actions sets automatically."
      ),
  )
  parser.add_argument(
      "--mode",
      default=Mode.ALL,
      type=Mode,
      choices=list(Mode),
      help=(
          "Execution mode: 'calculate' computes the impacted targets for"
          " --bazel-config and reports via $GITHUB_OUTPUT whether that config"
          " selects any test, 'test' only runs tests from a precomputed targets"
          " file, and 'all' does both in one invocation."
      ),
  )
  parser.add_argument(
      "--impacted-targets-file",
      default="",
      help=(
          "Path (relative to the workspace) of a precomputed impacted targets"
          " file to test instead of recomputing the diff."
      ),
  )
  ns = parser.parse_args(argv)
  return BazelDiffOptions(
      workspace_dir=pathlib.Path(ns.workspace_dir),
      base_sha=ns.base_sha,
      current_sha=ns.current_sha or "HEAD",
      bazel_config=ns.bazel_config,
      extra_bazel_flags=ns.extra_bazel_flags,
      test_all=(str(ns.test_all).lower() == "true"),
      workflow_ref=ns.workflow_ref,
      mode=ns.mode,
      impacted_targets_file=(
          pathlib.Path(ns.impacted_targets_file)
          if ns.impacted_targets_file
          else None
      ),
  )


def is_global_bazel_config_modified(changed_files: Sequence[str]) -> bool:
  """Returns True if any changed file matches GLOBAL_BAZEL_CONFIGS."""
  return any(_GLOBAL_BAZEL_CONFIGS_REGEX.search(f) for f in changed_files)


def workflow_path_from_ref(workflow_ref: str) -> str:
  """Extracts the repo-relative workflow path from a GITHUB_WORKFLOW_REF value.

  Args:
    workflow_ref: Value of the form
      `<owner>/<repo>/.github/workflows/<file>@<git-ref>`, or the empty string
      when running outside GitHub Actions.

  Returns:
    The repo-relative path (e.g. `.github/workflows/presubmit.yml`), or the
    empty string if `workflow_ref` does not contain one. The owner and repo
    names are stripped by searching for the `.github/` segment rather than by
    splitting on a fixed number of slashes, since a repo name may itself
    contain a slash-like structure in forks.
  """
  path = workflow_ref.split("@", 1)[0]
  marker = "/.github/"
  index = path.find(marker)
  if index == -1:
    return ""
  return path[index + len("/") :]


def is_ci_definition_modified(
    changed_files: Sequence[str], workflow_ref: str
) -> bool:
  """Returns True if a changed file defines how the running job tests.

  Args:
    changed_files: Repo-relative paths changed by the PR.
    workflow_ref: `GITHUB_WORKFLOW_REF` for the running job, used to identify
      the job's own workflow file. Workflow files *other* than that one are
      deliberately ignored: an edit to the nightly workflow says nothing about
      whether the presubmit jobs still work, and forcing every job to a full run
      on any workflow edit would be needlessly expensive.

  Returns:
    True if the job's own definition, or CI infrastructure shared by all jobs,
    was modified.
  """
  if any(_SHARED_CI_PATHS_REGEX.search(f) for f in changed_files):
    return True
  workflow_path = workflow_path_from_ref(workflow_ref)
  return bool(workflow_path) and workflow_path in changed_files


def is_doc_or_metadata_file(path: str) -> bool:
  """Returns True if path is a documentation, image, or repo metadata file."""
  return bool(_DOC_OR_METADATA_REGEX.search(path)) and not (
      _BAZEL_INPUT_DOC_REGEX.search(path)
  )


def are_all_files_doc_or_metadata(changed_files: Sequence[str]) -> bool:
  """Returns True if all paths in changed_files are doc/metadata."""
  return all(is_doc_or_metadata_file(f) for f in changed_files)


def should_run_ops_tests(changed_files: Sequence[str]) -> bool:
  """Returns True if any changed file matches OPS_TEST_PATHS."""
  return any(_OPS_TEST_PATHS_REGEX.search(f) for f in changed_files)


def list_files_at_commit(sha: str) -> Sequence[str]:
  """Returns the repo-relative paths of every file in commit sha."""
  out = subprocess.check_output(
      ["git", "ls-tree", "-r", "--name-only", "--full-tree", sha],
      text=True,
  )
  return out.splitlines()


def filter_ops_test_targets(
    impacted_targets: Sequence[str],
    ops_test_targets: Sequence[str],
) -> Sequence[str]:
  """Subtracts ops-test targets from impacted_targets, preserving order."""
  # bazel-diff under Bzlmod outputs canonical labels prefixed with "@@//"
  # (e.g. "@@//tests:ops_test"), whereas `bazel query` outputs apparent labels
  # starting with "//" (e.g. "//tests:ops_test"). Normalize both before matching.
  ops_set = {t.removeprefix("@@") for t in ops_test_targets}
  return [t for t in impacted_targets if t.removeprefix("@@") not in ops_set]


def read_targets_file(path: pathlib.Path) -> Sequence[str]:
  """Reads a newline-delimited targets file, stripping empty lines."""
  return list(
      filter(
          None, map(str.strip, path.read_text(encoding="utf-8").splitlines())
      )
  )


def config_selects_tests(
    bazel_config: str,
    extra_bazel_flags: str,
    targets_file: pathlib.Path,
) -> bool:
  """Asks Bazel whether `bazel_config` selects any test among the targets.

  bazel-diff reports every impacted target (source files, libraries, binaries),
  and each runner's config applies its own `--test_tag_filters`, so a non-empty
  target set does not mean a given runner has work. Rather than predicting the
  filtering in Python, this lets Bazel apply the config (including `--config=`
  inheritance and repeated flags) itself. Analysis needs no accelerator, so this
  is safe to run on a CPU runner.

  The exit code of `bazel test --nobuild` cannot be used for this: Bazel 8.x
  exits with code 1 ("Couldn't start the build. Unable to run tests") whenever
  any target survives loading, whether or not a test is left, which is also the
  code of a real loading or analysis error. Instead this runs
  `bazel build --nobuild --build_tests_only`, which keeps only the tests that
  pass the config's test filters (`--test_tag_filters` and friends also apply
  to `--build_tests_only`), and reads the configured test targets from the
  Build Event Protocol.

  Args:
    bazel_config: Bazel --config name of the runner being evaluated.
    extra_bazel_flags: Additional raw flags the runner passes to `bazel test`.
    targets_file: File listing the impacted targets, one per line.

  Returns:
    True if the config selects at least one test, False otherwise.

  Raises:
    RuntimeError: If the targets fail to load or analyze under the config. An
      error must never be read as "no tests selected", since that would skip
      the runner and let presubmit pass without running anything.
  """
  config_flag = f"--config={shlex.quote(bazel_config)} " if bazel_config else ""
  with tempfile.TemporaryDirectory() as tmp_dir:
    bep_file = pathlib.Path(tmp_dir) / "bep.json"
    cmd = (
        f"bazel build {config_flag}{extra_bazel_flags} --nobuild"
        " --build_tests_only --skip_incompatible_explicit_targets"
        f" --target_pattern_file={shlex.quote(os.fspath(targets_file))}"
        f" --build_event_json_file={shlex.quote(os.fspath(bep_file))}"
    )
    sys.stdout.flush()
    res = subprocess.run(["bash", "-c", cmd], check=False)
    if res.returncode != 0:
      raise RuntimeError(
          f"Could not determine whether --config={bazel_config} selects any"
          " impacted test: analyzing the impacted targets failed with exit"
          f" code {res.returncode}."
      )
    tests = configured_test_targets(bep_file)
  print(f"--config={bazel_config} selects {len(tests)} impacted test(s).")
  for test in tests:
    print(f"  {test}")
  return bool(tests)


def configured_test_targets(bep_file: pathlib.Path) -> Sequence[str]:
  """Returns the runnable test targets in a Build Event Protocol JSON file.

  Bazel posts `TargetConfigured` for every analyzed top-level target before it
  checks platform compatibility, so a test that is incompatible under the
  config (`target_compatible_with`) still gets one, `testSize` included. With
  `--skip_incompatible_explicit_targets` the skip is reported separately, as a
  `TargetCompleted` event aborted with reason `SKIPPED`. Such tests must not
  count: `bazel test` would skip them too and find nothing to run.

  Args:
    bep_file: File written by `--build_event_json_file`, one JSON event per
      line.

  Returns:
    Labels of the configured targets that are tests and were not skipped.
    Bazel only sets `testSize` on the `TargetConfigured` event of test rules.

  Raises:
    RuntimeError: If the BEP file is empty or truncated (missing a
      `lastMessage: true` event).
  """
  tests: list[str] = []
  skipped: set[str] = set()
  saw_last_message = False
  for line in bep_file.read_text(encoding="utf-8").splitlines():
    if not line.strip():
      continue
    event = json.loads(line)
    if event.get("lastMessage") is True:
      saw_last_message = True
    event_id = event.get("id", {})
    target_id = event_id.get("targetConfigured")
    if target_id and event.get("configured", {}).get("testSize"):
      tests.append(target_id["label"])
    completed_id = event_id.get("targetCompleted")
    if completed_id and event.get("aborted", {}).get("reason") == "SKIPPED":
      skipped.add(completed_id["label"])
  if not saw_last_message:
    raise RuntimeError(
        f"BEP file {bep_file} is empty or truncated (missing lastMessage"
        " event)."
    )
  return [test for test in tests if test not in skipped]


def resolve_mode(opts: BazelDiffOptions) -> Mode:
  """Validates mode-specific options and returns the execution mode.

  Args:
    opts: The parsed command-line options.

  Returns:
    The requested execution mode.

  Raises:
    ValueError: If `--bazel-config` is missing, or `--impacted-targets-file` is
      passed outside `test` mode. Every mode needs `--bazel-config`:
      `calculate` hashes and filters with the runner's config, and the other
      modes test with it.
  """
  if not opts.bazel_config:
    raise ValueError("--bazel-config is required.")
  if opts.impacted_targets_file is not None and opts.mode != Mode.TEST:
    raise ValueError(
        "--impacted-targets-file can only be used with --mode=test."
    )
  return opts.mode


def write_github_output(has_impacted_targets: bool, is_full_run: bool) -> None:
  """Reports the diff outcome to the downstream test job via `$GITHUB_OUTPUT`.

  `has_impacted_targets` lets the workflow skip claiming the runner entirely,
  and `is_full_run` tells it to test `//...` instead of downloading a targets
  artifact that was never uploaded.

  Args:
    has_impacted_targets: Whether this config selects any test to run.
    is_full_run: Whether the runner must test everything.
  """
  github_output = os.environ.get("GITHUB_OUTPUT")
  print(
      f"has_impacted_targets={str(has_impacted_targets).lower()},"
      f" is_full_run={str(is_full_run).lower()}"
  )
  if not github_output:
    return
  with open(github_output, "a", encoding="utf-8") as f:
    f.write(f"has_impacted_targets={str(has_impacted_targets).lower()}\n")
    f.write(f"is_full_run={str(is_full_run).lower()}\n")


def resolve_base_sha(
    workspace_dir: pathlib.Path, current_sha: str, base_sha: str
) -> str:
  """Resolves effective base SHA via ci/tools/resolve_base_sha.sh."""
  resolve_script = workspace_dir / "ci" / "tools" / "resolve_base_sha.sh"
  res = subprocess.run(
      ["bash", os.fspath(resolve_script), current_sha, base_sha],
      capture_output=True,
      text=True,
      check=True,
  )
  return res.stdout.strip()


def get_changed_files(base_sha: str, current_sha: str) -> Sequence[str]:
  """Fetches base_sha if needed, prints diff summary, and returns changed files."""
  subprocess.run(
      ["git", "fetch", "--depth=1", "origin", base_sha],
      stderr=subprocess.DEVNULL,
      check=False,
  )
  changed_files_out = subprocess.run(
      # --no-renames lists both paths of a rename, e.g. a Bazel input renamed
      # to a docs-only name.
      ["git", "diff", "--name-only", "--no-renames", base_sha, current_sha],
      capture_output=True,
      text=True,
      check=True,
  ).stdout
  changed_files = list(
      filter(None, map(str.strip, changed_files_out.splitlines()))
  )
  print(f"BASE_SHA={base_sha}")
  print(f"CURRENT_SHA={current_sha}")
  print("CHANGED_FILES:")
  status_res = subprocess.run(
      ["git", "diff", "--name-status", base_sha, current_sha],
      check=False,
  )
  if status_res.returncode != 0:
    for f in changed_files:
      print(f)
  print("")
  print("Diff stat:")
  subprocess.run(
      ["git", "diff", "--stat", base_sha, current_sha],
      check=False,
  )
  print("")
  return changed_files


def run_bazel_diff(
    *args: str | os.PathLike[str],
) -> subprocess.CompletedProcess[bytes]:
  """Executes bazel-diff jar with the given CLI arguments."""
  cmd = [
      "java",
      "-jar",
      os.fspath(_BAZEL_DIFF_JAR),
      *(os.fspath(a) for a in args),
  ]
  return subprocess.run(cmd, check=True)


def _bazel_analysis_command(bazel_config: str) -> Sequence[str]:
  """Builds the `bazel cquery` command used for full-repo analysis checks."""
  cmd = ["bazel", "cquery"]
  if bazel_config:
    cmd.append(f"--config={bazel_config}")
  cmd.extend(["--output=label", "//..."])
  return cmd


def _run_bazel_analysis_check(bazel_config: str) -> int:
  """Analyzes every target the way bazel-diff's `generate-hashes` does.

  A full `bazel test` run is not a substitute for this check: the CI configs
  set `--build_tests_only` and, for the wheel tests, `--test_lang_filters`,
  which drop non-matching targets, such as Starlark analysis tests, before they
  are analyzed. bazel-diff's cquery applies no such filters, so a target that
  fails analysis would pass the PR that introduced it and then break
  bazel-diff's base hash generation for every later PR.

  Args:
    bazel_config: Bazel --config name to pass (or empty string for none). As
      with bazel-diff's `--cqueryCommandOptions`, no other flags are passed.

  Returns:
    The exit code of the `bazel cquery` command.
  """
  cmd = _bazel_analysis_command(bazel_config)
  print("--- Analyzing All Targets (as bazel-diff does) ---")
  sys.stdout.flush()
  # Only failures matter; the label of every configured target is noise.
  res = subprocess.run(cmd, stdout=subprocess.DEVNULL, check=False)
  if res.returncode != 0:
    print(
        f"Bazel analysis failed with exit code {res.returncode}. bazel-diff"
        " analyzes every target when computing hashes, so merging this change"
        " would break bazel-diff for all subsequent PRs."
    )
  return res.returncode


def _bazel_command(
    subcommand: str,
    bazel_config: str,
    extra_bazel_flags: str,
    target_args: Sequence[str],
) -> str:
  """Builds a `bazel <subcommand>` shell command string (e.g. build or test)."""
  target_str = " ".join(shlex.quote(arg) for arg in target_args)
  config_flag = f"--config={shlex.quote(bazel_config)} " if bazel_config else ""
  return f"bazel {subcommand} {config_flag}{extra_bazel_flags} {target_str}"


def _prefetch_repos(bazel_config: str, extra_bazel_flags: str) -> None:
  """Fetches the slowest external repositories in parallel, best effort.

  On a cold runner, `bazel build` evaluates the pip extension first and only
  then fetches the LLVM toolchain, because toolchain resolution waits for
  loading to finish. One `bazel fetch` of `_PREFETCH_REPOS` runs them side by
  side, and the build then reuses the fetched repositories. A failed prefetch
  only costs time, so it is reported and the build goes on.

  Args:
    bazel_config: Bazel --config name to pass (or empty string for none). The
      fetch must use the build's config so that the repositories match.
    extra_bazel_flags: Additional raw flags string passed to Bazel.
  """
  cmd = _bazel_command(
      "fetch",
      bazel_config,
      extra_bazel_flags,
      [f"--repo={repo}" for repo in _PREFETCH_REPOS],
  )
  sys.stdout.flush()
  res = subprocess.run(["bash", "-c", cmd], check=False)
  if res.returncode != 0:
    print(
        f"Prefetching repositories failed with exit code {res.returncode};"
        " continuing with the build."
    )


def _run_bazel_test(
    bazel_config: str,
    extra_bazel_flags: str,
    target_args: Sequence[str],
    allow_no_tests: bool = False,
) -> int:
  """Builds and runs Bazel tests via bash so extra_bazel_flags shell expansions are preserved.

  Splitting `bazel build` and `bazel test` into two invocations allows TPU CI
  configs (`ci_tpu_*`) to build on RBE (`tensorflow-testing`) during `build`
  and then switch to the `ml-oss-rbe-testing` remote cache during `test` so
  locally executed TPU `TestRunner` results can be cached and shared across
  runners.

  Args:
    bazel_config: Bazel --config name to pass (or empty string for none).
    extra_bazel_flags: Additional raw flags string passed to Bazel.
    target_args: Target patterns or `--target_pattern_file` flags to test.
    allow_no_tests: Whether Bazel's exit code 4 ("no test targets were found")
      counts as success. Defaults to False so full-run callers (`//...`) and
      precomputed-target callers fail if zero tests are selected; only callers
      that have not verified whether the config selects any test pass True.

  Returns:
    The exit code of the Bazel build/test commands (0 if successful, or if exit
    code 4 'no tests found' is returned and `allow_no_tests` is set).
  """
  build_cmd = _bazel_command(
      "build", bazel_config, extra_bazel_flags, target_args
  )
  sys.stdout.flush()
  build_res = subprocess.run(["bash", "-c", build_cmd], check=False)
  if build_res.returncode != 0:
    print(f"Bazel build failed with exit code {build_res.returncode}.")
    return build_res.returncode

  test_cmd = _bazel_command(
      "test", bazel_config, extra_bazel_flags, target_args
  )
  sys.stdout.flush()
  res = subprocess.run(["bash", "-c", test_cmd], check=False)
  if res.returncode == 4 and allow_no_tests:
    print("Bazel returned Exit Code 4 (No tests found). Treating as success!")
    return 0
  if res.returncode != 0:
    print(f"Bazel test failed with exit code {res.returncode}.")
  return res.returncode


def _run_precomputed_targets(
    opts: BazelDiffOptions, workspace_dir: pathlib.Path
) -> int:
  """Runs tests from a targets file computed by an upstream `calculate` job.

  Args:
    opts: The parsed command-line options.
    workspace_dir: The resolved repository workspace directory.

  Returns:
    The exit code of the Bazel test command.

  Raises:
    ValueError: If no targets file was given, or it lists no targets.
    FileNotFoundError: If the targets file does not exist.
  """
  if opts.test_all:
    print("Full test run requested in test mode. Running all tests.")
    return _run_bazel_test(opts.bazel_config, opts.extra_bazel_flags, ["//..."])

  # The upstream `calculate` job only lets this job run when it found tests, so
  # a missing or empty file, or Bazel finding no tests, means the hand-off
  # broke. Fail loudly instead of reporting a green run that tested nothing.
  if not opts.impacted_targets_file:
    raise ValueError(
        "--impacted-targets-file is required in test mode unless --test-all is"
        " set."
    )

  targets_path = workspace_dir / opts.impacted_targets_file
  if not targets_path.is_file():
    raise FileNotFoundError(
        f"Precomputed impacted targets file not found: {targets_path}"
    )
  impacted_targets = read_targets_file(targets_path)
  if not impacted_targets:
    raise ValueError(
        f"Precomputed impacted targets file ({opts.impacted_targets_file}) is"
        " empty, but the calculate job reported tests to run."
    )

  print(
      f"Using precomputed impacted targets from {opts.impacted_targets_file}"
      f" ({len(impacted_targets)} target(s))."
  )
  print("--- Impacted Targets List ---")
  for target in impacted_targets:
    print(target)
  print("-----------------------------")
  return _run_bazel_test(
      opts.bazel_config,
      opts.extra_bazel_flags,
      [
          "--skip_incompatible_explicit_targets",
          f"--target_pattern_file={os.fspath(targets_path)}",
      ],
  )


def _run_full_test_suite(opts: BazelDiffOptions, mode: Mode) -> int:
  """Analyzes every target on HEAD and runs or signals the full test suite."""
  # bazel-diff is skipped here, so nothing else would analyze the targets that
  # `bazel test` filters out. Catch analysis failures now rather than in the
  # base hash generation of the next PR. In calculate mode this runs on the CPU
  # runner, so a broken target fails before claiming an accelerator runner.
  analysis_rc = _run_bazel_analysis_check(opts.bazel_config)
  if analysis_rc != 0:
    return analysis_rc
  if mode == Mode.CALCULATE:
    print("Signaling a full test run to the test job.")
    write_github_output(has_impacted_targets=True, is_full_run=True)
    return 0
  return _run_bazel_test(opts.bazel_config, opts.extra_bazel_flags, ["//..."])


def _try_generate_base_hashes(
    opts: BazelDiffOptions,
    workspace_dir: pathlib.Path,
    base_sha: str,
    base_hashes: pathlib.Path,
) -> bool:
  """Generates base-branch target hashes, returning False if base_sha is broken.

  Args:
    opts: Parsed command-line options.
    workspace_dir: Resolved repository workspace directory.
    base_sha: Base commit SHA to check out and hash.
    base_hashes: Output path for the base hashes JSON file.

  Returns:
    True if `base_hashes` was generated, or False if `base_sha` itself fails
    Bazel analysis (for example, after an unvalidated commit lands on `main`) so
    the caller should fall back to a full test run on `opts.current_sha`.

  Raises:
    subprocess.CalledProcessError: If `bazel-diff` fails even though `base_sha`
      passes Bazel analysis, or if checking out `base_sha` or `opts.current_sha`
      fails.
  """
  cquery_args = (f"--cqueryCommandOptions=--config={opts.bazel_config}",)
  print("--- Generating Base Hashes ---")
  print(f"PR detected. Fetching exact base SHA: {base_sha}")
  subprocess.run(
      ["git", "fetch", "--depth=1", "origin", base_sha],
      stderr=subprocess.DEVNULL,
      check=False,
  )
  subprocess.run(["git", "checkout", base_sha], check=True)
  try:
    try:
      run_bazel_diff(
          "generate-hashes",
          "-w",
          workspace_dir,
          base_hashes,
          "--useCquery",
          *cquery_args,
      )
    except subprocess.CalledProcessError:
      if _run_bazel_analysis_check(opts.bazel_config) == 0:
        raise
      print(
          f"Base SHA {base_sha} failed Bazel analysis; falling back to a full"
          " test run on current SHA."
      )
      return False
  finally:
    # Never leave the checkout parked on the base SHA; a later job step (or a
    # local run) would otherwise operate on the wrong tree.
    print(f"Checking out current SHA: {opts.current_sha}")
    subprocess.run(["git", "checkout", opts.current_sha], check=True)
  return True


def main(argv: Sequence[str]) -> int:
  sys.stdout.reconfigure(line_buffering=True)
  opts = parse_args(argv)

  workspace_dir = opts.workspace_dir
  if not workspace_dir.is_dir():
    raise ValueError(f"Workspace directory does not exist: {workspace_dir}")
  workspace_dir = workspace_dir.resolve()
  os.chdir(workspace_dir)

  mode = resolve_mode(opts)
  print(f"Running bazel-diff in '{mode}' mode.")

  # The diff was already computed by an upstream job, so skip straight to
  # testing the targets it handed us.
  if mode == Mode.TEST:
    return _run_precomputed_targets(opts, workspace_dir)

  # Resolve effective base SHA via centralized helper. If CURRENT_SHA is a merge
  # commit (synthetic PR merge), resolves to CURRENT_SHA^1 to isolate PR
  # changes.
  base_sha = resolve_base_sha(workspace_dir, opts.current_sha, opts.base_sha)
  current_sha = opts.current_sha
  test_all = opts.test_all
  run_ops_tests = True

  # Ensure that OPS_TEST_PATHS patterns are keep-to-date with file names in the
  # repository. Postsubmits (without a base SHA) do not select tests so ignored.
  if base_sha:
    repo_files = list_files_at_commit(current_sha)
    unmatched = [
        pattern
        for pattern in OPS_TEST_PATHS
        if not any(re.fullmatch(pattern, repo_file) for repo_file in repo_files)
    ]
    if unmatched:
      print(
          "ERROR: Found entries in OPS_TEST_PATHS that match no existing file: "
          f"[{', '.join(unmatched)}]. Please remove or update them.",
          file=sys.stderr,
      )
      return 1

  # Check if global Bazel configurations were modified. If so, bypass bazel-diff
  # to guarantee a full build validation.
  #
  # We intentionally do not use bazel-diff's native `--seed-filepaths` flag for
  # handling changes to global configuration files. It forces bazel-diff to
  # calculate the entire repository graph, serialize all targets (5000+) to
  # impacted_targets.txt, and feed them back to Bazel. This introduces a slight
  # performance regression.
  if base_sha and not test_all:
    changed_files = get_changed_files(base_sha, current_sha)

    if is_global_bazel_config_modified(changed_files):
      print("Global Bazel configurations modified.")
      print("Forcing a full test run to ensure global configuration validity.")
      test_all = True

    if is_ci_definition_modified(changed_files, opts.workflow_ref):
      print("CI definitions for this job modified.")
      print(
          "Forcing a full test run: bazel-diff sees no impacted targets for a"
          " CI-only change, so this job would otherwise pass without running"
          " any tests."
      )
      test_all = True

    # Check if all modified files are documentation, images, or repo metadata.
    # If so, they do not affect any build or test targets, so we can skip Bazel
    # entirely.
    if are_all_files_doc_or_metadata(changed_files):
      print("All modified files are documentation or repository metadata.")
      print(
          "No test targets impacted by these changes. Skipping Bazel entirely!"
      )
      if mode == Mode.CALCULATE:
        write_github_output(has_impacted_targets=False, is_full_run=False)
      return 0

    run_ops_tests = should_run_ops_tests(changed_files)
    if run_ops_tests:
      print("Operator lowering or OpInfo harness modified; keeping ops-test.")

  # If BASE_SHA is empty (e.g., workflow_dispatch, postsubmit, nightly on main)
  # or label "ci:disable-bazel-diff" is applied, diff-based testing is invalid.
  # Fall back to running all tests.
  if not base_sha or test_all:
    print(
        "No BASE_SHA provided (not a PR), bazel-diff disabled via PR label or"
        " global configuration files modified. Skipping bazel-diff and running"
        " all tests."
    )
    return _run_full_test_suite(opts, mode)

  # On a cold runner, bazel-diff's first `bazel mod graph` and `cquery` fetch
  # the same slow repositories as a build, one after another: the cquery only
  # starts the LLVM toolchain download once loading is done. Fetch them all at
  # once first, with the cquery's config. The base and current commits share
  # MODULE.bazel and its locks here (a change to them forces a full run
  # above), so the fetched repositories serve both hash generations.
  _prefetch_repos(opts.bazel_config, "")

  print("Downloading bazel-diff...")
  subprocess.run(
      [
          "curl",
          "-fLo",
          os.fspath(_BAZEL_DIFF_JAR),
          "--retry",
          "5",
          "--retry-connrefused",
          _BAZEL_DIFF_URL,
      ],
      check=True,
  )

  print(f"Computing impacted targets between {base_sha} and {current_sha}...")

  # Every mode hashes with the runner's own config, so the `calculate` job sees
  # exactly the configured graph the test job will build.
  cquery_args = (f"--cqueryCommandOptions=--config={opts.bazel_config}",)

  base_hashes = workspace_dir / "base_hashes.json"
  if not _try_generate_base_hashes(opts, workspace_dir, base_sha, base_hashes):
    return _run_full_test_suite(opts, mode)

  print("--- Generating PR Hashes ---")
  pr_hashes = workspace_dir / "pr_hashes.json"
  run_bazel_diff(
      "generate-hashes",
      "-w",
      workspace_dir,
      pr_hashes,
      "--useCquery",
      *cquery_args,
  )

  print("--- Determining Impacted Targets ---")
  impacted_targets_file = workspace_dir / "impacted_targets.txt"
  run_bazel_diff(
      "get-impacted-targets",
      "-sh",
      base_hashes,
      "-fh",
      pr_hashes,
      "-w",
      workspace_dir,
      "-o",
      impacted_targets_file,
  )

  impacted_targets = read_targets_file(impacted_targets_file)

  # When no files under OPS_TEST_PATHS were modified, query Bazel for all
  # targets tagged "ops-test" and subtract them from the impacted target list.
  # Their generated *_build_test targets remain in impacted_targets.txt so the
  # test binaries are still compiled on every PR.
  if not run_ops_tests and impacted_targets:
    print(
        "No operator lowering or OpInfo harness changes; dropping ops-test"
        " targets."
    )
    query_res = subprocess.run(
        ["bazel", "query", r'attr(tags, "\bops-test\b", //tests/...)'],
        capture_output=True,
        text=True,
        check=True,
    )
    ops_test_targets = list(
        filter(None, map(str.strip, query_res.stdout.splitlines()))
    )
    if ops_test_targets:
      impacted_targets = filter_ops_test_targets(
          impacted_targets, ops_test_targets
      )
      impacted_targets_file.write_text(
          "\n".join(impacted_targets) + ("\n" if impacted_targets else ""),
          encoding="utf-8",
      )

  if impacted_targets:
    print(f"Found {len(impacted_targets)} impacted target(s).")
    print("--- Impacted Targets List ---")
    for target in sorted(impacted_targets):
      print(target)
    print("-----------------------------")

  if mode == Mode.CALCULATE:
    # bazel-diff reports source files, libraries and binaries alongside test
    # rules, and this runner's config applies its own tag filters, so a
    # non-empty target set does not mean this runner has work. Let Bazel decide
    # with the runner's own config; any error raises and fails the job.
    has_tests = bool(impacted_targets) and config_selects_tests(
        opts.bazel_config, opts.extra_bazel_flags, impacted_targets_file
    )
    if not has_tests:
      print(f"--config={opts.bazel_config} selects no impacted test.")
    write_github_output(has_impacted_targets=has_tests, is_full_run=False)
    return 0

  if not impacted_targets:
    print("No tests impacted by these changes. Skipping Bazel entirely!")
    return 0

  print("--- Running Impacted Bazel Tests ---")
  # bazel-diff feeds the impacted targets as explicit labels, and Bazel treats
  # an explicitly requested target whose target_compatible_with is unsatisfied
  # as a hard error -- unlike the wildcard //... runs everywhere else, which
  # skip it. --skip_incompatible_explicit_targets restores the wildcard
  # behavior, so config-gated tests are skipped rather than failing presubmit.
  return _run_bazel_test(
      opts.bazel_config,
      opts.extra_bazel_flags,
      [
          "--skip_incompatible_explicit_targets",
          f"--target_pattern_file={os.fspath(impacted_targets_file)}",
      ],
      allow_no_tests=True,
  )


if __name__ == "__main__":
  sys.exit(main(sys.argv[1:]))
