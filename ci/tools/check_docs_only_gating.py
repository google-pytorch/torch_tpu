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

"""Checks that PR-triggered CI jobs skip their work on docs-only PRs.

Only workflows triggered by `pull_request` are checked. In them, a *gate job*
has a step `uses: ./.github/actions/docs-only-check`, whose `should_build`
output is re-exported as the job output `should_build`. Every other job must be
gated, where a job is gated if its `if:`

1. references `needs.<G>.outputs.should_build` for a gate job `<G>` in its
   `needs`; or
2. lists a gated job `<D>` in its `needs`, since GitHub skips a job whose needs
   were skipped. A status function (`always()`, `cancelled()`, `failure()`)
   overrides that, so with one the `if:` must also require
   `needs.<D>.result == 'success'`.

Jobs that must run on docs-only PRs anyway (e.g. linters, which check
Markdown too, and aggregators that always report a result) and jobs that only
run when someone labels the PR go in `ALLOWLIST` with the reason.

Run from the repository root: `python3 -m ci.tools.check_docs_only_gating`.
"""

import argparse
from collections.abc import Mapping, Sequence
import functools
import pathlib
import re
import sys
import types
from typing import Any, Final

import yaml

_GATE_ACTION = "./.github/actions/docs-only-check"
_STATUS_FUNCTION_RE = re.compile(r"\b(always|cancelled|failure)\(\)")

# Ungated PR jobs, as "<workflow file>:<job id>": "<reason>".
ALLOWLIST: Final[Mapping[str, str]] = types.MappingProxyType({
    # go/keep-sorted start
    "build_wheel.yml:wheel_tests_passed": (
        "Aggregator checked by Copybara; must report a result on every PR."
    ),
    "lint.yml:run_code_linters": (
        "Lints Markdown and agent skills too, so docs-only PRs need it."
    ),
    "lint.yml:run_tests": (
        "Validates license headers and commit messages, which docs-only PRs"
        " have too."
    ),
    "lint.yml:test_ci_tools": (
        "Takes seconds on a GitHub-hosted runner; a gate job would cost about"
        " as much."
    ),
    "local_torch.yml:build_and_test_wheel": (
        "Only runs on PRs labeled `ci:local-torch`."
    ),
    "nightly_tpu.yml:run_tests": "Only runs on PRs labeled `ci:tpu-nightly`.",
    "nightly_unpinned_deps.yml:run_tests": (
        "Only runs on PRs labeled `ci:unpinned-deps`."
    ),
    "on_pr_close.yaml:cancel_runs": "Cleans up after closed PRs.",
    "on_pr_close.yaml:cleanup_runs": "Cleans up after closed PRs.",
    "out-of-tree-ci.yml:compute_impacted": (
        "Only runs on PRs labeled for the out-of-tree CI"
        " (`ci:crcr-nightly`, `ciflow/crcr*`), via `resolve_sha`."
    ),
    "out-of-tree-ci.yml:report_zero_impact": (
        "Only runs on PRs labeled for the out-of-tree CI"
        " (`ci:crcr-nightly`, `ciflow/crcr*`), via `resolve_sha`."
    ),
    "out-of-tree-ci.yml:resolve_sha": (
        "Only runs on PRs labeled for the out-of-tree CI"
        " (`ci:crcr-nightly`, `ciflow/crcr*`)."
    ),
    "out-of-tree-ci.yml:run_tests": (
        "Only runs on PRs labeled for the out-of-tree CI"
        " (`ci:crcr-nightly`, `ciflow/crcr*`), via `resolve_sha`."
    ),
    "postsubmit.yml:build_wheels": (
        "Its `if:` only allows schedule and workflow_dispatch events, so it"
        " never runs on PRs."
    ),
    "postsubmit.yml:run_tests": "Only runs on PRs labeled `ci:postsubmit`.",
    "presubmit.yml:presubmit_tests_passed": (
        "Aggregator checked by Copybara; must report a result on every PR."
    ),
    "tsan.yml:run_tests": "Only runs on PRs labeled `ci:tsan`.",
    "upstream_examples.yaml:run_examples": (
        "Only runs on PRs labeled `ci:torch-examples`."
    ),
    "upstream_tests.yaml:run_tests": (
        "Only runs on PRs labeled `ci:torch-tests`."
    ),
    # go/keep-sorted end
})


def _is_pr_triggered(workflow: Mapping[Any, Any]) -> bool:
  # PyYAML parses the bare key `on` as the boolean True.
  triggers = workflow.get(True, workflow.get("on"))
  if isinstance(triggers, str):
    return triggers == "pull_request"
  return "pull_request" in (triggers or ())


def _needs(job: Mapping[str, Any]) -> Sequence[str]:
  needs = job.get("needs") or []
  return [needs] if isinstance(needs, str) else list(needs)


def _is_gate(job: Mapping[str, Any]) -> bool:
  return any(
      step.get("uses") == _GATE_ACTION for step in job.get("steps") or ()
  )


def _ungated_jobs(
    workflow: Mapping[Any, Any],
) -> tuple[Sequence[str], Sequence[str]]:
  """Returns the ungated jobs and the gate jobs of a workflow."""
  jobs = workflow.get("jobs") or {}
  gates = [job_id for job_id, job in jobs.items() if _is_gate(job)]

  @functools.cache
  def is_gated(job_id: str) -> bool:
    job = jobs.get(job_id) or {}
    condition = str(job.get("if", ""))
    needs = _needs(job)
    if any(
        f"needs.{gate}.outputs.should_build" in condition
        for gate in needs
        if gate in gates
    ):
      return True
    return any(
        not _STATUS_FUNCTION_RE.search(condition)
        or re.search(
            rf"needs\.{re.escape(dep)}\.result\s*==\s*'success'", condition
        )
        for dep in needs
        if is_gated(dep)
    )

  ungated = [
      job_id
      for job_id, job in jobs.items()
      if job_id not in gates and not is_gated(job_id)
  ]
  return ungated, gates


def check_workflows(
    workflows_dir: pathlib.Path, allowlist: Mapping[str, str] = ALLOWLIST
) -> Sequence[str]:
  """Returns one error per ungated job or stale allowlist entry.

  Args:
    workflows_dir: Directory holding the GitHub Actions workflow files.
    allowlist: Ungated jobs to accept, as `"<workflow file>:<job id>":
      "<reason>"` (e.g. `"lint.yml:run_tests": "..."`).
  """
  errors = []
  allowlisted = set()
  for path in sorted(workflows_dir.glob("*.y*ml")):
    workflow = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not _is_pr_triggered(workflow):
      continue
    ungated, gates = _ungated_jobs(workflow)
    gate = gates[0] if gates else "<gate>"
    for job_id in ungated:
      key = f"{path.name}:{job_id}"
      if key in allowlist:
        allowlisted.add(key)
        continue
      errors.append(
          f"{path}: job `{job_id}` runs on docs-only PRs. Add"
          f" `needs: {gate}` and `if: needs.{gate}.outputs.should_build =="
          " 'true'`, or allowlist it with a reason in"
          " ci/tools/check_docs_only_gating.py."
      )
  for key in sorted(allowlist.keys() - allowlisted):
    errors.append(
        f"Stale allowlist entry `{key}` in ci/tools/check_docs_only_gating.py:"
        " the job no longer exists or is gated. Remove it."
    )
  return errors


def _default_repo_root() -> pathlib.Path:
  script_root = pathlib.Path(__file__).resolve().parents[2]
  if (script_root / "ci").is_dir():
    return script_root
  return pathlib.Path.cwd()


def main(argv: Sequence[str] | None = None) -> int:
  """Runs the check and prints its errors.

  Args:
    argv: Command-line arguments without the program name, or None to read them
      from `sys.argv[1:]`.

  Returns:
    The exit code: 0 if every PR-triggered job is gated or allowlisted, else 1.
  """
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument(
      "--repo-root",
      type=pathlib.Path,
      default=_default_repo_root(),
      help="Path to the repository root directory.",
  )
  args = parser.parse_args(argv)

  errors = check_workflows(args.repo_root / ".github" / "workflows")
  for error in errors:
    print(error, file=sys.stderr)
  if errors:
    return 1
  print("PR-triggered CI jobs honor the docs-only gate.")
  return 0


if __name__ == "__main__":
  sys.exit(main())
