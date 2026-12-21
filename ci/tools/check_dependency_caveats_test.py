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

"""Unit tests for the check_dependency_caveats CI tool."""

import os
import subprocess
import unittest
from unittest import mock

from ci.tools import check_dependency_caveats as caveats
from ci.tools.testing import fakes


def _fake_uv_compile(call: fakes.FakeCall) -> fakes.FakeResult:
  """Simulates non-root `uv`, failing on `--output-file /dev/null`."""
  if (
      "--output-file" in call.args
      and call.args[call.args.index("--output-file") + 1] == os.devnull
  ):
    return fakes.FakeResult(
        returncode=2,
        stderr='error: Permission denied (os error 13) at path "/dev/.tmp"\n',
    )
  return fakes.FakeResult(stdout="flax==0.12.3\n")


class CheckDependencyCaveatsTest(unittest.TestCase):

  def test_check_caveat_returns_resolved_without_writing_to_devnull(self):
    runner = fakes.FakeSubprocessRunner()
    runner.on(["uv", "pip", "compile"], _fake_uv_compile)
    caveat = caveats.DependencyCaveat(name="flax", requirement="flax>=0.12.3")

    with mock.patch.object(subprocess, "run", runner):
      status = caveats.check_caveat(
          caveat,
          python_version="3.15",
          python_platform="x86_64-manylinux_2_31",
      )

    self.assertIs(status, caveats.CaveatStatus.RESOLVED)


if __name__ == "__main__":
  unittest.main()
