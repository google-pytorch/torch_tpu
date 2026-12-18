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

"""Unit tests for `requirements/compile_lock.sh`."""

import os
import pathlib
import stat
import subprocess
import tempfile
from typing import Final
import unittest

_OSS_ROOT: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parents[2]
_COMPILE_LOCK_SCRIPT: Final[pathlib.Path] = (
    _OSS_ROOT / "requirements" / "compile_lock.sh"
)


class CompileLockTest(unittest.TestCase):
  """Validates `requirements/compile_lock.sh` flag forwarding and path handling."""

  def setUp(self):
    super().setUp()
    self.tmp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp_dir.cleanup)
    self.bin_dir = pathlib.Path(self.tmp_dir.name) / "bin"
    self.bin_dir.mkdir()

    uv_stub = self.bin_dir / "uv"
    uv_stub.write_text('#!/bin/bash\necho "UV_CWD=$PWD"\nprintf "%s\\n" "$@"\n')
    uv_stub.chmod(uv_stub.stat().st_mode | stat.S_IEXEC)

    self.env = os.environ.copy()
    self.env["PATH"] = f"{self.bin_dir}:{self.env.get('PATH', '')}"

  def _run(
      self,
      *args: str,
      cwd: pathlib.Path | None = None,
  ) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(_COMPILE_LOCK_SCRIPT), *args],
        cwd=cwd or _OSS_ROOT,
        env=self.env,
        capture_output=True,
        text=True,
        check=False,
    )

  def _parsed_output(
      self, res: subprocess.CompletedProcess[str]
  ) -> tuple[str, list[str]]:
    lines = res.stdout.splitlines()
    self.assertTrue(lines and lines[0].startswith("UV_CWD="), res.stdout)
    return lines[0].removeprefix("UV_CWD="), lines[1:]

  def test_highest_resolution_passes_shared_overrides(self):
    res = self._run("--python-version", "3.14", "--resolution", "highest")
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    uv_cwd, argv = self._parsed_output(res)
    self.assertEqual(uv_cwd, str(_OSS_ROOT))
    self.assertEqual(
        argv,
        [
            "pip",
            "compile",
            "pyproject.toml",
            "--all-extras",
            "--python-version",
            "3.14",
            "--python-platform",
            "x86_64-manylinux_2_31",
            "--overrides",
            "requirements/overrides_3_15.txt",
            "--resolution",
            "highest",
            "--generate-hashes",
            "--output-file",
            "requirements/requirements_3_14.txt",
        ],
    )

  def test_equals_flag_syntax_does_not_duplicate_output_file(self):
    res = self._run(
        "--python-version=3.14",
        "--output-file=/tmp/custom_reqs.txt",
        "--resolution=highest",
    )
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    uv_cwd, argv = self._parsed_output(res)
    self.assertEqual(uv_cwd, str(_OSS_ROOT))
    self.assertEqual(
        argv,
        [
            "pip",
            "compile",
            "pyproject.toml",
            "--all-extras",
            "--python-version",
            "3.14",
            "--python-platform",
            "x86_64-manylinux_2_31",
            "--overrides",
            "requirements/overrides_3_15.txt",
            "--resolution=highest",
            "--generate-hashes",
            "--output-file",
            "/tmp/custom_reqs.txt",
        ],
    )

  def test_relative_output_file_preserved_from_caller_cwd(self):
    caller_dir = pathlib.Path(self.tmp_dir.name) / "subdir"
    caller_dir.mkdir()
    res = self._run(
        "--python-version",
        "3.14",
        "--output-file",
        "out.txt",
        cwd=caller_dir,
    )
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    uv_cwd, argv = self._parsed_output(res)
    self.assertEqual(uv_cwd, str(_OSS_ROOT))
    self.assertEqual(
        argv,
        [
            "pip",
            "compile",
            "pyproject.toml",
            "--all-extras",
            "--python-version",
            "3.14",
            "--python-platform",
            "x86_64-manylinux_2_31",
            "--overrides",
            "requirements/overrides_3_15.txt",
            "--generate-hashes",
            "--output-file",
            str(caller_dir / "out.txt"),
        ],
    )

  def test_python_3_15_includes_constraints_file(self):
    res = self._run("--python-version", "3.15", "--resolution", "highest")
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    uv_cwd, argv = self._parsed_output(res)
    self.assertEqual(uv_cwd, str(_OSS_ROOT))
    self.assertEqual(
        argv,
        [
            "pip",
            "compile",
            "pyproject.toml",
            "--all-extras",
            "--python-version",
            "3.15",
            "--python-platform",
            "x86_64-manylinux_2_31",
            "--overrides",
            "requirements/overrides_3_15.txt",
            "--constraint",
            "requirements/constraints_3_15.txt",
            "--resolution",
            "highest",
            "--generate-hashes",
            "--output-file",
            "requirements/requirements_3_15.txt",
        ],
    )

  def test_missing_python_version_exits_with_code_2(self):
    res = self._run("--resolution", "highest")
    self.assertEqual(res.returncode, 2)
    self.assertIn("--python-version is required", res.stderr)


if __name__ == "__main__":
  unittest.main()
