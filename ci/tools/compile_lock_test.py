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

import json
import os
import pathlib
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import Any, Final
import unittest

_OSS_ROOT: Final[pathlib.Path] = pathlib.Path(__file__).resolve().parents[2]
_SRC_COMPILE_LOCK_SCRIPT: Final[pathlib.Path] = (
    _OSS_ROOT / "requirements" / "compile_lock.sh"
)

_FAKE_UV_SCRIPT: Final[str] = f"""#!{sys.executable}
import json
import os
import pathlib
import sys

args = sys.argv[1:]
if args[:2] != ["pip", "compile"]:
  sys.exit(f"unexpected subcommand: {{args[:2]!r}}")

i = 2
inputs = []
overrides = []
constraints = []
output_files = []
flags = {{}}
bool_flags = []

while i < len(args):
  arg = args[i]
  if arg in ("--all-extras", "--generate-hashes", "--no-sources"):
    bool_flags.append(arg)
    i += 1
  elif arg.startswith("--") and "=" in arg:
    key, val = arg.split("=", 1)
    if key == "--output-file":
      output_files.append(val)
    elif key == "--overrides":
      overrides.append(val)
    elif key == "--constraint":
      constraints.append(val)
    else:
      flags[key] = val
    i += 1
  elif arg.startswith("--"):
    if i + 1 >= len(args):
      sys.exit(f"missing value for {{arg}}")
    val = args[i + 1]
    if arg == "--output-file":
      output_files.append(val)
    elif arg == "--overrides":
      overrides.append(val)
    elif arg == "--constraint":
      constraints.append(val)
    else:
      flags[arg] = val
    i += 2
  else:
    inputs.append(arg)
    i += 1

if len(output_files) != 1:
  sys.exit(f"expected exactly one --output-file, got {{output_files!r}}")

for req_path in inputs + overrides + [c for c in constraints if c != "-"]:
  if not pathlib.Path(req_path).is_file():
    sys.exit(f"referenced input file does not exist from {{os.getcwd()}}: {{req_path}}")

stdin_constraints = sys.stdin.read() if "-" in constraints else ""

out_arg = output_files[0]
out_path = pathlib.Path(out_arg)
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps({{
    "cwd": os.getcwd(),
    "inputs": inputs,
    "overrides": overrides,
    "constraints": constraints,
    "stdin_constraints": stdin_constraints,
    "bool_flags": sorted(bool_flags),
    "flags": flags,
    "output_file_arg": out_arg,
}}))
"""


class CompileLockTest(unittest.TestCase):
  """Validates `requirements/compile_lock.sh` using a hermetic stateful fake uv."""

  def setUp(self):
    super().setUp()
    self.tmp_dir = tempfile.TemporaryDirectory()
    self.addCleanup(self.tmp_dir.cleanup)
    tmp_root = pathlib.Path(self.tmp_dir.name)

    self.repo_dir = tmp_root / "repo"
    req_dir = self.repo_dir / "requirements"
    req_dir.mkdir(parents=True)
    (self.repo_dir / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    (req_dir / "overrides_3_15.txt").write_text("torchax>=0.0.14.dev20261002\n")
    (req_dir / "constraints_3_15.txt").write_text("# py3.15 constraints\n")

    self.script = req_dir / "compile_lock.sh"
    shutil.copy2(_SRC_COMPILE_LOCK_SCRIPT, self.script)

    self.bin_dir = tmp_root / "bin"
    self.bin_dir.mkdir()
    uv_fake = self.bin_dir / "uv"
    uv_fake.write_text(_FAKE_UV_SCRIPT)
    uv_fake.chmod(uv_fake.stat().st_mode | stat.S_IEXEC)

    self.env = os.environ.copy()
    self.env["PATH"] = f"{self.bin_dir}:{self.env.get('PATH', '')}"

  def _run(
      self,
      *args: str,
      cwd: pathlib.Path | None = None,
      stdin_text: str | None = None,
  ) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["bash", str(self.script), *args],
        cwd=cwd or self.repo_dir,
        env=self.env,
        input=stdin_text,
        capture_output=True,
        text=True,
        check=False,
    )

  def _read_lock_record(self, path: pathlib.Path) -> dict[str, Any]:
    self.assertTrue(path.is_file(), f"expected lockfile to be written: {path}")
    return json.loads(path.read_text())

  def test_highest_resolution_passes_shared_overrides(self):
    res = self._run("--python-version", "3.14", "--resolution", "highest")
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    record = self._read_lock_record(
        self.repo_dir / "requirements" / "requirements_3_14.txt"
    )
    self.assertEqual(record["cwd"], str(self.repo_dir.resolve()))
    self.assertEqual(record["inputs"], ["pyproject.toml"])
    self.assertEqual(record["overrides"], ["requirements/overrides_3_15.txt"])
    self.assertEqual(record["constraints"], [])
    self.assertEqual(record["flags"]["--python-version"], "3.14")
    self.assertEqual(
        record["flags"]["--python-platform"], "x86_64-manylinux_2_31"
    )
    self.assertEqual(record["flags"]["--resolution"], "highest")
    self.assertIn("--all-extras", record["bool_flags"])
    self.assertIn("--generate-hashes", record["bool_flags"])
    self.assertEqual(
        record["output_file_arg"], "requirements/requirements_3_14.txt"
    )

  def test_relative_output_from_repo_root_stays_relative(self):
    res = self._run(
        "--python-version",
        "3.14",
        "--output-file",
        "requirements/requirements_3_14_latest.txt",
        "--resolution",
        "highest",
    )
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    record = self._read_lock_record(
        self.repo_dir / "requirements" / "requirements_3_14_latest.txt"
    )
    self.assertEqual(
        record["output_file_arg"], "requirements/requirements_3_14_latest.txt"
    )

  def test_equals_flag_syntax_does_not_duplicate_output_file(self):
    custom_out = pathlib.Path(self.tmp_dir.name) / "custom_reqs.txt"
    res = self._run(
        "--python-version=3.14",
        f"--output-file={custom_out}",
        "--resolution=highest",
    )
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    record = self._read_lock_record(custom_out)
    self.assertEqual(record["flags"]["--python-version"], "3.14")
    self.assertEqual(record["flags"]["--resolution"], "highest")
    self.assertEqual(record["output_file_arg"], str(custom_out))

  def test_relative_output_file_preserved_from_caller_subdir(self):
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
    record = self._read_lock_record(caller_dir / "out.txt")
    self.assertEqual(
        record["output_file_arg"], str(caller_dir.resolve() / "out.txt")
    )

  def test_python_3_15_includes_constraints_file(self):
    res = self._run("--python-version", "3.15", "--resolution", "highest")
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    record = self._read_lock_record(
        self.repo_dir / "requirements" / "requirements_3_15.txt"
    )
    self.assertEqual(
        record["constraints"], ["requirements/constraints_3_15.txt"]
    )

  def test_stdin_constraint_forwarded(self):
    res = self._run(
        "--python-version",
        "3.14",
        "--resolution",
        "highest",
        "--constraint",
        "-",
        stdin_text="torch==2.15.0\n",
    )
    self.assertEqual(res.returncode, 0, msg=res.stderr)
    record = self._read_lock_record(
        self.repo_dir / "requirements" / "requirements_3_14.txt"
    )
    self.assertEqual(record["constraints"], ["-"])
    self.assertEqual(record["stdin_constraints"], "torch==2.15.0\n")

  def test_missing_python_version_exits_with_code_2(self):
    res = self._run("--resolution", "highest")
    self.assertEqual(res.returncode, 2)
    self.assertIn("--python-version is required", res.stderr)


if __name__ == "__main__":
  unittest.main()
