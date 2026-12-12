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

"""Unit tests for check_docs_only_gating.py."""

import pathlib
import tempfile
import textwrap
import unittest

from ci.tools import check_docs_only_gating

_GATE_JOB = """\
  check_diff:
    runs-on: ubuntu-latest
    outputs:
      should_build: ${{ steps.docs.outputs.should_build }}
    steps:
      - id: docs
        uses: ./.github/actions/docs-only-check
"""


class CheckDocsOnlyGatingTest(unittest.TestCase):

  def setUp(self):
    super().setUp()
    temp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(temp_dir.cleanup)
    self.workflows_dir = pathlib.Path(temp_dir.name)

  def _check(self, jobs: str, allowlist=None, trigger="pull_request"):
    indented_jobs = textwrap.indent(textwrap.dedent(jobs), "  ")
    (self.workflows_dir / "ci.yml").write_text(
        f"on: {trigger}\njobs:\n{_GATE_JOB}{indented_jobs}"
    )
    return check_docs_only_gating.check_workflows(
        self.workflows_dir, allowlist or {}
    )

  def test_gated_job_passes(self):
    self.assertEqual(
        self._check("""\
          build:
            runs-on: linux-x86-n4-16
            needs: check_diff
            if: needs.check_diff.outputs.should_build == 'true'
        """),
        [],
    )

  def test_ungated_job_fails(self):
    errors = self._check("""\
      build:
        runs-on: linux-x86-n4-16
    """)
    self.assertEqual(len(errors), 1)
    self.assertIn("ci.yml: job `build`", errors[0])
    self.assertIn("`needs: check_diff`", errors[0])

  def test_should_build_of_non_needed_gate_fails(self):
    self.assertEqual(
        len(self._check("""\
          build:
            runs-on: linux-x86-n4-16
            if: needs.check_diff.outputs.should_build == 'true'
        """)),
        1,
    )

  def test_transitively_gated_job_passes(self):
    self.assertEqual(
        self._check("""\
          build:
            runs-on: linux-x86-n4-16
            needs: check_diff
            if: needs.check_diff.outputs.should_build == 'true'
          test:
            runs-on: linux-x86-tpu7x-56-1tpu
            needs: build
        """),
        [],
    )

  def test_always_bypasses_transitive_gate(self):
    errors = self._check("""\
      build:
        runs-on: linux-x86-n4-16
        needs: check_diff
        if: needs.check_diff.outputs.should_build == 'true'
      test:
        runs-on: linux-x86-n4-16
        needs: build
        if: always()
    """)
    self.assertEqual(len(errors), 1)
    self.assertIn("job `test`", errors[0])

  def test_always_with_required_success_passes(self):
    self.assertEqual(
        self._check("""\
          build:
            runs-on: linux-x86-n4-16
            needs: check_diff
            if: needs.check_diff.outputs.should_build == 'true'
          test:
            runs-on: linux-x86-n4-16
            needs: build
            if: always() && needs.build.result == 'success'
        """),
        [],
    )

  def test_label_opt_in_passes(self):
    self.assertEqual(
        self._check("""\
          build:
            runs-on: ${{ matrix.runner }}
            if: contains(github.event.pull_request.labels.*.name, 'ci:tsan')
        """),
        [],
    )

  def test_negated_label_fails(self):
    self.assertEqual(
        len(self._check("""\
          build:
            runs-on: linux-x86-n4-16
            if: "!contains(github.event.pull_request.labels.*.name, 'x')"
        """)),
        1,
    )

  def test_ungated_reusable_workflow_call_fails(self):
    self.assertEqual(
        len(self._check("""\
          run_tests:
            uses: ./.github/workflows/presubmit_runner.yml
        """)),
        1,
    )

  def test_non_pr_workflow_is_skipped(self):
    self.assertEqual(
        self._check(
            """\
              build:
                runs-on: linux-x86-n4-16
            """,
            trigger="[push, schedule]",
        ),
        [],
    )

  def test_allowlisted_job_passes(self):
    self.assertEqual(
        self._check(
            """\
              build:
                runs-on: linux-x86-n4-16
            """,
            allowlist={"ci.yml:build": "Checks Markdown links."},
        ),
        [],
    )

  def test_cheap_job_still_needs_gate(self):
    self.assertEqual(
        len(self._check("""\
          lint:
            runs-on: ubuntu-latest
        """)),
        1,
    )

  def test_stale_allowlist_entries_fail(self):
    errors = self._check(
        """\
          build:
            runs-on: linux-x86-n4-16
            needs: check_diff
            if: needs.check_diff.outputs.should_build == 'true'
        """,
        allowlist={"ci.yml:build": "Gated.", "ci.yml:gone": "Removed."},
    )
    self.assertEqual(len(errors), 2)
    self.assertIn("Stale allowlist entry `ci.yml:build`", errors[0])
    self.assertIn("Stale allowlist entry `ci.yml:gone`", errors[1])

  def test_real_workflows_pass(self):
    workflows_dir = (
        pathlib.Path(__file__).resolve().parents[2] / ".github" / "workflows"
    )
    self.assertEqual(check_docs_only_gating.check_workflows(workflows_dir), [])


if __name__ == "__main__":
  unittest.main()
