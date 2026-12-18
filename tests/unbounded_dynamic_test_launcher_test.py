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

"""Unit tests for unbounded_dynamic_test_launcher."""

from collections.abc import Callable, Mapping, Sequence
import os
import tempfile
from unittest import mock
import xml.etree.ElementTree as ET

from absl.testing import absltest
from tests import unbounded_dynamic_test_launcher as launcher

_Mode = launcher.UnboundedDynamicKernelTestMode


class _FakeChildRunner:
  """Records fake child invocations for two-phase orchestration tests."""

  def __init__(
      self,
      handlers: Sequence[Callable[[Sequence[str], Mapping[str, str]], int]],
  ) -> None:
    self._handlers = list(handlers)
    self.invocations: list[tuple[tuple[str, ...], dict[str, str]]] = []

  def __call__(self, cmd: Sequence[str], env: Mapping[str, str]) -> int:
    idx = len(self.invocations)
    self.invocations.append((tuple(cmd), dict(env)))
    return self._handlers[idx](cmd, env)


def _write_entries(path: str, entries: Sequence[str]) -> None:
  with open(path, "w", encoding="utf-8") as handle:
    handle.write("\n".join(entries) + "\n")


class UnboundedDynamicTestLauncherTest(
    absltest.TestCase  # ABSLTEST_OK=pure stdlib launcher unit test without torch
):

  def test_should_bypass(self):
    self.assertFalse(launcher._should_bypass({}))
    self.assertTrue(
        launcher._should_bypass(
            {launcher.PHASE_ENV_VAR: launcher.PHASE_PRIMARY}
        )
    )
    self.assertTrue(
        launcher._should_bypass(
            {launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR: "none"}
        )
    )

  def test_validate_hits(self):
    with mock.patch.dict(os.environ, {}, clear=True):
      self.assertIsNone(
          launcher.validate_hits(
              1, mode=_Mode.REQUIRED, enforce_hits=True, test_name="t"
          )
      )
      self.assertIn(
          "No unbounded dynamic kernel served t",
          launcher.validate_hits(
              0, mode=_Mode.REQUIRED, enforce_hits=True, test_name="t"
          )
          or "",
      )
      self.assertIsNone(
          launcher.validate_hits(
              0, mode=_Mode.REQUIRED, enforce_hits=False, test_name="t"
          )
      )
      self.assertIsNone(
          launcher.validate_hits(
              0, mode=_Mode.OPTIONAL, enforce_hits=True, test_name="t"
          )
      )

    with mock.patch.dict(
        os.environ,
        {launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR: "none"},
        clear=True,
    ):
      self.assertIsNone(
          launcher.validate_hits(
              0, mode=_Mode.REQUIRED, enforce_hits=True, test_name="t"
          )
      )
      self.assertIn(
          "static fallback pass",
          launcher.validate_hits(
              2, mode=_Mode.REQUIRED, enforce_hits=True, test_name="t"
          )
          or "",
      )

    with mock.patch.dict(
        os.environ,
        {launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR: "all"},
        clear=True,
    ):
      self.assertIsNone(
          launcher.validate_hits(
              1, mode=_Mode.OPTIONAL, enforce_hits=True, test_name="t"
          )
      )
      self.assertIn(
          "No unbounded dynamic kernel served t",
          launcher.validate_hits(
              0, mode=_Mode.OPTIONAL, enforce_hits=True, test_name="t"
          )
          or "",
      )

  def test_record_primary_run_writes_only_in_primary_phase(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      static_manifest = os.path.join(tmp_dir, "static.txt")
      all_manifest = os.path.join(tmp_dir, "all.txt")
      base_env = {
          launcher.STATIC_MANIFEST_ENV_VAR: static_manifest,
          launcher.ALL_MANIFEST_ENV_VAR: all_manifest,
      }
      with mock.patch.dict(
          os.environ,
          {**base_env, launcher.PHASE_ENV_VAR: launcher.PHASE_FOLLOWUP},
          clear=True,
      ):
        launcher.record_primary_run(
            "TestOps.test_ignored", had_hits=True, mode=_Mode.OPTIONAL
        )
      self.assertEmpty(launcher._read_manifest(static_manifest))
      self.assertEmpty(launcher._read_manifest(all_manifest))

      with mock.patch.dict(
          os.environ,
          {**base_env, launcher.PHASE_ENV_VAR: launcher.PHASE_PRIMARY},
          clear=True,
      ):
        launcher.record_primary_run(
            "TestOps.test_a", had_hits=True, mode=_Mode.NOT_REQUIRED
        )
        launcher.record_primary_run(
            "TestOps.test_b", had_hits=False, mode=_Mode.OPTIONAL
        )
      self.assertEqual(
          launcher._read_manifest(static_manifest), ["TestOps.test_a"]
      )
      self.assertEqual(
          launcher._read_manifest(all_manifest), ["TestOps.test_b"]
      )

  def test_empty_manifests_and_signal_exit_skip_followups(self):
    runner = _FakeChildRunner([lambda _cmd, _env: 0])
    rc = launcher._run_two_phase_orchestration(
        argv=["ops_test.py"], env={"PATH": "/usr/bin"}, run_child=runner
    )
    self.assertEqual(rc, 0)
    self.assertLen(runner.invocations, 1)
    self.assertEqual(
        runner.invocations[0][1][launcher.PHASE_ENV_VAR],
        launcher.PHASE_PRIMARY,
    )
    self.assertNotIn(
        launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR, runner.invocations[0][1]
    )

    def _signal_primary(_cmd, env):
      _write_entries(env[launcher.STATIC_MANIFEST_ENV_VAR], ["TestOps.test_a"])
      _write_entries(env[launcher.ALL_MANIFEST_ENV_VAR], ["TestOps.test_b"])
      return 143

    runner2 = _FakeChildRunner([_signal_primary])
    rc2 = launcher._run_two_phase_orchestration(
        argv=["ops_test.py"], env={}, run_child=runner2
    )
    self.assertEqual(rc2, 143)
    self.assertLen(runner2.invocations, 1)

  def test_static_manifest_spawns_none_child_and_merges_xml_output(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      primary_xml = os.path.join(tmp_dir, "test.xml")
      base_env = {
          "PATH": "/usr/bin",
          "XML_OUTPUT_FILE": primary_xml,
          "TEST_TMPDIR": tmp_dir,
      }

      def _primary(_cmd, env):
        _write_entries(
            env[launcher.STATIC_MANIFEST_ENV_VAR],
            ["TestOps.test_nonzero", "TestOps.test_nonzero"],
        )
        with open(env["XML_OUTPUT_FILE"], "w", encoding="utf-8") as handle:
          handle.write(
              '<?xml version="1.0"?>'
              '<testsuites tests="2" failures="0" errors="0" time="1.500">'
              '<testsuite name="TestOps" tests="2" failures="0" errors="0"'
              ' time="1.500">'
              '<testcase name="test_nonzero" classname="__main__.TestOps"/>'
              '<testcase name="test_abs" classname="__main__.TestOps"/>'
              "</testsuite></testsuites>"
          )
        return 0

      def _followup(_cmd, env):
        with open(env["XML_OUTPUT_FILE"], "w", encoding="utf-8") as handle:
          handle.write(
              '<?xml version="1.0"?>'
              '<testsuites tests="1" failures="1" errors="0" skipped="1"'
              ' time="0.250">'
              '<testsuite name="TestOps" tests="1" failures="1" errors="0"'
              ' skipped="1" time="0.250">'
              '<testcase name="test_nonzero" classname="__main__.TestOps">'
              '<failure message="boom">traceback</failure>'
              "</testcase></testsuite></testsuites>"
          )
        return 1

      runner = _FakeChildRunner([_primary, _followup])
      rc = launcher._run_two_phase_orchestration(
          argv=["ops_test.py"], env=base_env, run_child=runner
      )
      self.assertEqual(rc, 1)
      self.assertLen(runner.invocations, 2)

      followup_cmd, followup_env = runner.invocations[1]
      self.assertEqual(followup_cmd[-1], "TestOps.test_nonzero")
      self.assertNotEqual(followup_env["XML_OUTPUT_FILE"], primary_xml)
      self.assertTrue(followup_env["XML_OUTPUT_FILE"].endswith("static.xml"))
      self.assertEqual(followup_env["PATH"], "/usr/bin")
      self.assertEqual(
          followup_env[launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR], "none"
      )
      self.assertEqual(
          followup_env[launcher.PHASE_ENV_VAR], launcher.PHASE_FOLLOWUP
      )

      root = ET.parse(primary_xml).getroot()
      self.assertEqual(root.attrib["tests"], "3")
      self.assertEqual(root.attrib["failures"], "1")
      self.assertEqual(root.attrib["errors"], "0")
      self.assertEqual(root.attrib["skipped"], "1")
      self.assertEqual(root.attrib["time"], "1.750")
      suites = root.findall("testsuite")
      self.assertEqual(
          [s.attrib["name"] for s in suites],
          [
              "TestOps",
              "TestOps [static]",
          ],
      )
      static_cases = suites[1].findall("testcase")
      self.assertEqual(
          [c.attrib["name"] for c in static_cases], ["test_nonzero [static]"]
      )
      self.assertIsNotNone(static_cases[0].find("failure"))

  def test_merge_followup_xml_handles_missing_empty_and_malformed(self):
    with tempfile.TemporaryDirectory() as tmp_dir:
      primary_xml = os.path.join(tmp_dir, "primary.xml")
      original = (
          '<?xml version="1.0"?>'
          '<testsuites tests="1" failures="0" errors="0" time="1.000">'
          '<testsuite name="TestOps" tests="1" failures="0" errors="0"'
          ' time="1.000"><testcase name="test_abs"/></testsuite></testsuites>'
      )
      with open(primary_xml, "w", encoding="utf-8") as handle:
        handle.write(original)

      launcher._merge_followup_xml(
          primary_xml, os.path.join(tmp_dir, "missing.xml"), "static"
      )
      empty_xml = os.path.join(tmp_dir, "empty.xml")
      open(empty_xml, "w", encoding="utf-8").close()
      launcher._merge_followup_xml(primary_xml, empty_xml, "static")

      bad_xml = os.path.join(tmp_dir, "bad.xml")
      with open(bad_xml, "w", encoding="utf-8") as handle:
        handle.write("<testsuites><unclosed")
      launcher._merge_followup_xml(primary_xml, bad_xml, "all")

      with open(primary_xml, encoding="utf-8") as handle:
        self.assertEqual(handle.read(), original)

  def test_all_manifest_and_both_manifests_run_sequentially(self):
    def _primary_all(_cmd, env):
      _write_entries(env[launcher.ALL_MANIFEST_ENV_VAR], ["TestOps.test_sort"])
      return 0

    runner = _FakeChildRunner([_primary_all, lambda _cmd, _env: 0])
    rc = launcher._run_two_phase_orchestration(
        argv=["ops_test.py"], env={}, run_child=runner
    )
    self.assertEqual(rc, 0)
    self.assertLen(runner.invocations, 2)
    self.assertEqual(
        runner.invocations[1][1][launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR],
        "all",
    )
    self.assertEqual(runner.invocations[1][0][-1], "TestOps.test_sort")

    def _primary_both(_cmd, env):
      _write_entries(
          env[launcher.STATIC_MANIFEST_ENV_VAR], ["TestOps.test_nonzero"]
      )
      _write_entries(env[launcher.ALL_MANIFEST_ENV_VAR], ["TestOps.test_sort"])
      return 0

    runner2 = _FakeChildRunner(
        [_primary_both, lambda _cmd, _env: 0, lambda _cmd, _env: 0]
    )
    rc2 = launcher._run_two_phase_orchestration(
        argv=["ops_test.py"], env={}, run_child=runner2
    )
    self.assertEqual(rc2, 0)
    self.assertLen(runner2.invocations, 3)
    self.assertEqual(
        runner2.invocations[1][1][launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR],
        "none",
    )
    self.assertEqual(
        runner2.invocations[2][1][launcher.UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR],
        "all",
    )

  def test_exit_code_propagation(self):
    def _primary_rc(rc1: int):
      def _handler(_cmd, env):
        _write_entries(
            env[launcher.STATIC_MANIFEST_ENV_VAR], ["TestOps.test_nonzero"]
        )
        _write_entries(
            env[launcher.ALL_MANIFEST_ENV_VAR], ["TestOps.test_sort"]
        )
        return rc1

      return _handler

    runner1 = _FakeChildRunner(
        [_primary_rc(1), lambda _cmd, _env: 2, lambda _cmd, _env: 0]
    )
    self.assertEqual(
        launcher._run_two_phase_orchestration(
            argv=["ops_test.py"], env={}, run_child=runner1
        ),
        1,
    )

    runner2 = _FakeChildRunner(
        [_primary_rc(0), lambda _cmd, _env: 0, lambda _cmd, _env: 3]
    )
    self.assertEqual(
        launcher._run_two_phase_orchestration(
            argv=["ops_test.py"], env={}, run_child=runner2
        ),
        3,
    )


if __name__ == "__main__":
  absltest.main()
