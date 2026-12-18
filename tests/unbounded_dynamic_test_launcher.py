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

"""Two-phase test launcher for unbounded-dynamic + static fallback testing."""

from collections.abc import Callable, Mapping, Sequence
import enum
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

PHASE_ENV_VAR = "_TORCH_TPU_UNBOUNDED_DYNAMIC_TEST_PHASE"
PHASE_PRIMARY = "primary"
PHASE_FOLLOWUP = "followup"
STATIC_MANIFEST_ENV_VAR = "_TORCH_TPU_UNBOUNDED_DYNAMIC_STATIC_MANIFEST"
ALL_MANIFEST_ENV_VAR = "_TORCH_TPU_UNBOUNDED_DYNAMIC_ALL_MANIFEST"
UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR = (
    "TORCH_TPU_INTERNAL_USE_UNBOUNDED_DYNAMIC_KERNELS"
)


class UnboundedDynamicKernelTestMode(enum.Enum):
  """Policy for testing an op's unbounded dynamic kernels in do_test_op()."""

  NOT_REQUIRED = "not_required"
  REQUIRED = "required"
  OPTIONAL = "optional"


def is_followup_phase() -> bool:
  """Returns True when running inside a follow-up child process."""
  return os.environ.get(PHASE_ENV_VAR) == PHASE_FOLLOWUP


def validate_hits(
    hits_delta: int,
    *,
    mode: UnboundedDynamicKernelTestMode,
    enforce_hits: bool,
    test_name: str,
) -> str | None:
  """Returns a failure message if hits_delta violates the kernel policy."""
  kernel_mode = os.environ.get(UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR, "default")
  if kernel_mode == "none":
    if hits_delta != 0:
      return (
          f"Unbounded dynamic kernels ran {hits_delta} time(s) during the"
          " static fallback pass."
      )
    return None
  if enforce_hits and (
      mode == UnboundedDynamicKernelTestMode.REQUIRED
      or (
          kernel_mode == "all"
          and mode == UnboundedDynamicKernelTestMode.OPTIONAL
      )
  ):
    if hits_delta <= 0:
      return (
          f"No unbounded dynamic kernel served {test_name}, which sets"
          f" unbounded_dynamic_kernel_mode={mode.name}."
      )
  return None


def _append_manifest(env_var: str, test_id: str) -> None:
  """Appends a test ID to the manifest file named by env_var."""
  manifest_path = os.environ.get(env_var)
  if not manifest_path:
    return
  with open(manifest_path, "a", encoding="utf-8") as handle:
    handle.write(f"{test_id}\n")


def record_primary_run(
    test_id: str,
    *,
    had_hits: bool,
    mode: UnboundedDynamicKernelTestMode,
) -> None:
  """Records test_id in follow-up manifests during the primary phase."""
  if os.environ.get(PHASE_ENV_VAR) != PHASE_PRIMARY:
    return
  if had_hits:
    _append_manifest(STATIC_MANIFEST_ENV_VAR, test_id)
  if mode == UnboundedDynamicKernelTestMode.OPTIONAL:
    _append_manifest(ALL_MANIFEST_ENV_VAR, test_id)


def _read_manifest(path: str) -> list[str]:
  """Reads ordered unique test IDs from the manifest file."""
  if not path or not os.path.exists(path):
    return []
  with open(path, encoding="utf-8") as handle:
    return list(dict.fromkeys(line.strip() for line in handle if line.strip()))


def _add_xml_counts(target: ET.Element, source: ET.Element) -> None:
  """Adds JUnit aggregate count and time attributes from source into target."""
  for attr in ("tests", "failures", "errors", "skipped"):
    if attr in target.attrib or attr in source.attrib:
      target.attrib[attr] = str(
          int(target.attrib.get(attr, 0)) + int(source.attrib.get(attr, 0))
      )
  if "time" in target.attrib or "time" in source.attrib:
    total = float(target.attrib.get("time", 0.0)) + float(
        source.attrib.get("time", 0.0)
    )
    target.attrib["time"] = f"{total:.3f}"


def _merge_followup_xml(
    primary_xml: str, followup_xml: str, label: str
) -> None:
  """Merges follow-up JUnit XML into primary_xml with a distinct [label]."""
  if (
      not primary_xml
      or not followup_xml
      or not os.path.exists(primary_xml)
      or not os.path.exists(followup_xml)
      or os.path.getsize(primary_xml) == 0
      or os.path.getsize(followup_xml) == 0
  ):
    return
  try:
    primary_tree = ET.parse(primary_xml)
    followup_tree = ET.parse(followup_xml)
  except ET.ParseError:
    return
  primary_root = primary_tree.getroot()
  followup_root = followup_tree.getroot()
  if primary_root is None or followup_root is None:
    return

  followup_suites = (
      [followup_root]
      if followup_root.tag == "testsuite"
      else list(followup_root.findall("testsuite"))
  )
  if not followup_suites:
    return

  for suite in followup_suites:
    for testcase in suite.findall("testcase"):
      if name := testcase.attrib.get("name"):
        testcase.attrib["name"] = f"{name} [{label}]"
    if primary_root.tag == "testsuites":
      if suite_name := suite.attrib.get("name"):
        suite.attrib["name"] = f"{suite_name} [{label}]"
      primary_root.append(suite)
    else:
      for testcase in suite.findall("testcase"):
        primary_root.append(testcase)
    _add_xml_counts(primary_root, suite)

  primary_tree.write(primary_xml, encoding="utf-8", xml_declaration=True)


def _should_bypass(env: Mapping[str, str]) -> bool:
  """Returns True when two-phase execution should be skipped."""
  # Skip orchestration inside spawned children (prevents recursion) and when the
  # caller explicitly pinned the unbounded dynamic kernel mode.
  return PHASE_ENV_VAR in env or UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR in env


def _default_run_child(cmd: Sequence[str], env: Mapping[str, str]) -> int:
  """Runs a child subprocess and normalizes negative signal return codes."""
  rc = subprocess.run(list(cmd), env=dict(env), check=False).returncode
  # Map negative signal return codes (-N) to POSIX 128 + N so sys.exit() does
  # not mask them to 256 - N (e.g., SIGKILL stays 137 for Forge OOM detection).
  return 128 + abs(rc) if rc < 0 else rc


def _run_two_phase_orchestration(
    *,
    argv: Sequence[str],
    env: Mapping[str, str],
    run_child: Callable[
        [Sequence[str], Mapping[str, str]], int
    ] = _default_run_child,
) -> int | None:
  """Orchestrates two-phase execution; returns exit code or None if bypassed."""
  if _should_bypass(env):
    return None
  args = list(argv[1:])

  # Re-execute via sys.executable for plain .py scripts (OSS), or argv[0]
  # directly for Blaze .par binaries where sys.executable may be None.
  abs_argv0 = os.path.abspath(argv[0])
  base_cmd = (
      [sys.executable, abs_argv0] if abs_argv0.endswith(".py") else [abs_argv0]
  )

  # Primary phase: run the shard under the default unbounded dynamic kernel
  # setting. The primary child writes test IDs into two temp manifests: tests
  # that hit a dynamic kernel (for static =none fallback) and OPTIONAL tests
  # (for =all testing).
  with tempfile.TemporaryDirectory(
      dir=env.get("TEST_TMPDIR") or None
  ) as tmp_dir:
    static_manifest = os.path.join(tmp_dir, "static_manifest.txt")
    all_manifest = os.path.join(tmp_dir, "all_manifest.txt")
    primary_env = {
        **env,
        PHASE_ENV_VAR: PHASE_PRIMARY,
        STATIC_MANIFEST_ENV_VAR: static_manifest,
        ALL_MANIFEST_ENV_VAR: all_manifest,
    }
    rc = run_child(base_cmd + args, primary_env)
    # Stop early on signal death (OOM, timeout, crash) instead of launching
    # follow-up children onto a wedged or timed-out TPU.
    if rc >= 128:
      return rc

    # Follow-up phase: spawn follow-up children only for non-empty manifests.
    # Each child writes JUnit XML to a temporary file that is merged back into
    # the primary XML_OUTPUT_FILE under a distinct [static]/[all] label, and
    # receives exact Class.method positional args so unittest runs only the
    # manifest tests (bypassing sharding and -k filters).
    primary_xml = env.get("XML_OUTPUT_FILE", "")
    for mode, label, test_ids in (
        ("none", "static", _read_manifest(static_manifest)),
        ("all", "all", _read_manifest(all_manifest)),
    ):
      if not test_ids:
        continue
      followup_env = dict(env)
      followup_xml = (
          os.path.join(tmp_dir, f"{label}.xml") if primary_xml else ""
      )
      if followup_xml:
        followup_env["XML_OUTPUT_FILE"] = followup_xml
      else:
        followup_env.pop("XML_OUTPUT_FILE", None)
      followup_env[UNBOUNDED_DYNAMIC_KERNELS_ENV_VAR] = mode
      followup_env[PHASE_ENV_VAR] = PHASE_FOLLOWUP
      child_rc = run_child(base_cmd + args + test_ids, followup_env)
      if followup_xml:
        _merge_followup_xml(primary_xml, followup_xml, label)
      if rc == 0 and child_rc != 0:
        rc = child_rc
      if child_rc >= 128:
        return rc
    return rc


def maybe_run_two_phase() -> None:
  """Runs two-phase unbounded-dynamic + static testing unless bypassed."""
  exit_code = _run_two_phase_orchestration(argv=sys.argv, env=os.environ)
  if exit_code is not None:
    sys.exit(exit_code)
