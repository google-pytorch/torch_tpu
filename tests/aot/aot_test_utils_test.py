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

"""CPU unit tests for `aot_test_utils`."""

import os
import pathlib
import subprocess
import tempfile
import time
from unittest import mock

from absl.testing import absltest
import torch
import torch_tpu  # noqa: F401
from tests.aot import aot_test_utils


def _sleep_and_record_pid_cmd(pid_file: pathlib.Path) -> list[str]:
  return [
      "sh",
      "-c",
      (
          f'tmp="{pid_file}.tmp"; echo $$ > "$tmp" && mv "$tmp" "{pid_file}";'
          " exec sleep 60"
      ),
  ]


def _wait_for_pid_file(pid_file: pathlib.Path, timeout_s: float = 15.0) -> int:
  deadline = time.monotonic() + timeout_s
  while time.monotonic() < deadline:
    if pid_file.is_file():
      text = pid_file.read_text().strip()
      if text:
        return int(text)
    time.sleep(0.02)
  raise AssertionError(f"Timed out waiting for PID in {pid_file}")


class AotTestUtilsTest(
    absltest.TestCase  # ABSLTEST_OK=CPU-only unit tests for aot_test_utils.
):
  """Tests version parsing and subprocess lifecycle guards in `aot_test_utils`."""

  def test_torch_version_tuple_and_capabilities(self) -> None:
    with mock.patch.object(torch, "__version__", "2.11.1+cpu"):
      self.assertEqual(aot_test_utils.torch_version_tuple(), (2, 11))
      self.assertFalse(aot_test_utils.supports_aot_zip_load())
      self.assertFalse(aot_test_utils.supports_aot_dir_load())

    with mock.patch.object(torch, "__version__", "2.12.0+cu124"):
      self.assertEqual(aot_test_utils.torch_version_tuple(), (2, 12))
      self.assertTrue(aot_test_utils.supports_aot_zip_load())
      self.assertFalse(aot_test_utils.supports_aot_dir_load())

    with mock.patch.object(torch, "__version__", "2.13.0a0+gitabcdef"):
      self.assertEqual(aot_test_utils.torch_version_tuple(), (2, 13))
      self.assertTrue(aot_test_utils.supports_aot_zip_load())
      self.assertTrue(aot_test_utils.supports_aot_dir_load())

    with mock.patch.object(torch, "__version__", "3"):
      self.assertEqual(aot_test_utils.torch_version_tuple(), (3, 0))

    with mock.patch.object(torch, "__version__", "dev"):
      self.assertEqual(aot_test_utils.torch_version_tuple(), (0, 0))

  def test_spawn_rank_processes_invalid_world_size(self) -> None:
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=zero-worker guard
        ValueError, "expected world_size >= 1, got 0"
    ):
      aot_test_utils.spawn_rank_processes(lambda _rank: ["true"], world_size=0)

  def test_spawn_rank_processes_reaps_started_siblings_on_launch_error(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      pid_file = pathlib.Path(tmpdir) / "rank0.pid"

      def _cmd_for_rank(rank: int) -> list[str]:
        if rank == 0:
          return _sleep_and_record_pid_cmd(pid_file)
        _wait_for_pid_file(pid_file)
        return ["/nonexistent/binary/that/fails/launch"]

      with self.assertRaises(OSError):  # ASSERT_RAISES_OK=failed launch
        aot_test_utils.spawn_rank_processes(_cmd_for_rank, world_size=2)
      pid = int(pid_file.read_text().strip())
      with self.assertRaises(ProcessLookupError):  # ASSERT_RAISES_OK=reaped
        os.kill(pid, 0)

  def test_spawn_rank_processes_terminates_siblings_on_nonzero_exit(
      self,
  ) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
      pid_file = pathlib.Path(tmpdir) / "rank0.pid"

      def _cmd_for_rank(rank: int) -> list[str]:
        if rank == 0:
          return _sleep_and_record_pid_cmd(pid_file)
        _wait_for_pid_file(pid_file)
        return ["sh", "-c", "exit 7"]

      rcs = aot_test_utils.spawn_rank_processes(_cmd_for_rank, world_size=2)
      self.assertLen(rcs, 2)
      self.assertEqual(rcs[1], 7)
      self.assertNotEqual(rcs[0], 0)
      pid = int(pid_file.read_text().strip())
      with self.assertRaises(ProcessLookupError):  # ASSERT_RAISES_OK=reaped
        os.kill(pid, 0)

  def test_spawn_rank_processes_terminates_all_on_timeout(self) -> None:
    spawned: list[subprocess.Popen[bytes]] = []
    real_popen = subprocess.Popen

    def _recording_popen(*args, **kwargs):
      proc = real_popen(*args, **kwargs)
      spawned.append(proc)
      return proc

    with mock.patch.object(
        subprocess, "Popen", autospec=True, side_effect=_recording_popen
    ):
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=timeout guard
          TimeoutError, "Timed out after"
      ):
        aot_test_utils.spawn_rank_processes(
            lambda _rank: ["sh", "-c", "exec sleep 60"],
            world_size=2,
            timeout_s=0.3,
        )
    self.assertLen(spawned, 2)
    for proc in spawned:
      self.assertIsNotNone(proc.poll())
      with self.assertRaises(ProcessLookupError):  # ASSERT_RAISES_OK=reaped
        os.kill(proc.pid, 0)


if __name__ == "__main__":
  absltest.main()
