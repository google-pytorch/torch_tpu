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

"""Decides whether a CI run can skip its builds and tests.

Workflows call this through the `.github/actions/docs-only-check` composite
action rather than directly, and ci/tools/check_docs_only_gating.py checks that
every expensive pull-request job is gated on its result.

Non-PR events (push to main, schedule, workflow_dispatch) and PRs with a
force-build label always build. A PR whose changed files are all documentation
or repository metadata that no Bazel target reads (see
`run_bazel_diff.is_doc_or_metadata_file`) skips its builds and tests.

Inputs (environment variables):
  EVENT_NAME     The GitHub event name (e.g. "pull_request", "push").
  BASE_SHA       The base commit SHA for the PR diff. Optional; resolved from
                 HEAD_SHA when empty (see ci/tools/resolve_base_sha.sh).
  HEAD_SHA       The commit SHA being evaluated.
  FORCE_BUILD    "true" if an override label is present.
  GITHUB_OUTPUT  Path to the GitHub Actions step output file.

Appends `should_build=true` or `should_build=false` to $GITHUB_OUTPUT.

Run from the repository root: `python3 -m ci.tools.check_docs_only_diff`.
"""

import os
import pathlib
from typing import Final

from ci.tools import run_bazel_diff

_REPO_ROOT: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parents[2]


def should_build(
    event_name: str, force_build: bool, base_sha: str, head_sha: str
) -> bool:
  """Returns whether the run must build and test, printing the reason."""
  if event_name != "pull_request" or force_build:
    print("Non-PR event or force-build label detected. Triggering full build.")
    return True
  diff_base = run_bazel_diff.resolve_base_sha(_REPO_ROOT, head_sha, base_sha)
  if not diff_base:
    print("No base SHA available. Defaulting to build.")
    return True
  changed_files = run_bazel_diff.get_changed_files(diff_base, head_sha)
  if not changed_files:
    print("No changed files detected. Defaulting to build.")
    return True
  non_doc_files = [
      path
      for path in changed_files
      if not run_bazel_diff.is_doc_or_metadata_file(path)
  ]
  if not non_doc_files:
    print(
        "All modified files are documentation or repo metadata. Skipping"
        " builds and tests."
    )
    return False
  print("Found changes requiring builds and tests:")
  print("\n".join(non_doc_files))
  return True


def main() -> None:
  build = should_build(
      event_name=os.environ["EVENT_NAME"],
      force_build=os.environ.get("FORCE_BUILD") == "true",
      base_sha=os.environ.get("BASE_SHA", ""),
      head_sha=os.environ["HEAD_SHA"],
  )
  with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as f:
    f.write(f"should_build={str(build).lower()}\n")


if __name__ == "__main__":
  main()
