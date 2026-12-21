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

"""Unit tests for `ruff_lint.sh` and `buildifier_lint.sh`."""

import os
import pathlib
import stat
import subprocess
import tempfile
from typing import Final
import unittest

_CI_TOOLS_DIR: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parent
_RUFF_LINT_SCRIPT: Final[pathlib.Path] = _CI_TOOLS_DIR / "ruff_lint.sh"
_BUILDIFIER_LINT_SCRIPT: Final[pathlib.Path] = (
    _CI_TOOLS_DIR / "buildifier_lint.sh"
)


class LintScriptsTest(unittest.TestCase):
  """Validates working-tree diffing and fail-closed git checks in lint scripts."""

  def setUp(self):
    super().setUp()
    self.tmp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp_dir.cleanup)
    self.repo_dir = pathlib.Path(self.tmp_dir.name) / "repo"
    self.bin_dir = pathlib.Path(self.tmp_dir.name) / "bin"
    self.repo_dir.mkdir()
    self.bin_dir.mkdir()

    for tool in ("ruff", "buildifier"):
      stub = self.bin_dir / tool
      stub.write_text(f'#!/bin/bash\necho "STUB_{tool.upper()}: $*"\nexit 1\n')
      stub.chmod(stub.stat().st_mode | stat.S_IEXEC)

    self.env = os.environ.copy()
    self.env["GIT_CONFIG_GLOBAL"] = "/dev/null"
    self.env["GIT_CONFIG_SYSTEM"] = "/dev/null"
    self.env["LC_ALL"] = "C"
    self.env["PATH"] = f"{self.bin_dir}:{self.env.get('PATH', '')}"

    self._run_git("init", "-b", "main")
    self._run_git("config", "user.name", "Test User")
    self._run_git("config", "user.email", "test@example.com")
    self._run_git("config", "commit.gpgsign", "false")

    (self.repo_dir / "a.py").write_text("x = 1\n")
    (self.repo_dir / "BUILD").write_text("# initial\n")
    (self.repo_dir / "MYBUILD_NOTES.txt").write_text("notes\n")
    self._run_git("add", "a.py", "BUILD", "MYBUILD_NOTES.txt")
    self._run_git("commit", "-m", "Initial commit")
    self.base_sha = self._run_git("rev-parse", "HEAD")

  def _run_git(self, *args: str) -> str:
    res = subprocess.run(
        ["git", *args],
        cwd=self.repo_dir,
        env=self.env,
        capture_output=True,
        text=True,
        check=True,
    )
    return res.stdout.strip()

  def _run_script(
      self,
      script: pathlib.Path,
      *args: str,
      base_sha: str | None = None,
      include_stubs: bool = True,
  ) -> subprocess.CompletedProcess[str]:
    env = self.env.copy()
    if not include_stubs:
      env["PATH"] = os.environ.get("PATH", "")
    env["BASE_SHA"] = self.base_sha if base_sha is None else base_sha
    return subprocess.run(
        ["bash", str(script), *args],
        cwd=self.repo_dir,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )

  def test_ruff_lint_checks_uncommitted_tracked_edits(self):
    (self.repo_dir / "a.py").write_text("import os\nx = 1\n")
    res = self._run_script(_RUFF_LINT_SCRIPT, "lint")
    self.assertEqual(res.returncode, 1)
    self.assertIn("STUB_RUFF:", res.stdout)

  def test_invalid_base_sha_fails_closed(self):
    for script in (_RUFF_LINT_SCRIPT, _BUILDIFIER_LINT_SCRIPT):
      with self.subTest(script=script.name):
        res = self._run_script(script, "lint", base_sha="deadbeefdeadbeef")
        self.assertEqual(res.returncode, 2)
        self.assertIn("BASE_SHA=<ref>", res.stderr)

  def test_buildifier_lint_checks_modified_bazel_file(self):
    (self.repo_dir / "BUILD").write_text("# updated\n")
    res = self._run_script(_BUILDIFIER_LINT_SCRIPT, "lint")
    self.assertEqual(res.returncode, 1)
    self.assertIn("STUB_BUILDIFIER:", res.stderr)

  def test_buildifier_lint_allows_grep_no_match(self):
    (self.repo_dir / "MYBUILD_NOTES.txt").write_text("updated notes\n")
    res = self._run_script(_BUILDIFIER_LINT_SCRIPT, "lint")
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    self.assertNotIn("STUB_BUILDIFIER:", res.stdout)
    self.assertNotIn("STUB_BUILDIFIER:", res.stderr)

  def test_missing_or_invalid_mode_exits_with_usage_error(self):
    for script in (_RUFF_LINT_SCRIPT, _BUILDIFIER_LINT_SCRIPT):
      for mode_args in ((), ("invalid_mode",)):
        with self.subTest(script=script.name, mode_args=mode_args):
          res = self._run_script(
              script,
              *mode_args,
              base_sha="deadbeefdeadbeef",
              include_stubs=False,
          )
          self.assertEqual(res.returncode, 2)
          self.assertIn("Unknown mode", res.stderr)
          self.assertNotIn("Base commit", res.stderr)
          self.assertNotIn("Attempting to install", res.stdout)


if __name__ == "__main__":
  unittest.main()
