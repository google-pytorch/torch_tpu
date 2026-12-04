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

"""Unit tests for `run-benchmark/numa_bind.py` and `action.yml` NUMA wiring."""

from collections.abc import Sequence
import contextlib
import importlib.util
import io
import os
import pathlib
import subprocess
import sys
import tempfile
import textwrap
import types
from typing import Any
import unittest
from unittest import mock

_ACTION_DIR = pathlib.Path(__file__).absolute().parent
_NUMA_BIND_PATH = _ACTION_DIR / "numa_bind.py"
_ACTION_YML_PATH = _ACTION_DIR / "action.yml"


def _load_numa_bind() -> types.ModuleType:
  spec = importlib.util.spec_from_file_location("numa_bind", _NUMA_BIND_PATH)
  assert spec is not None and spec.loader is not None
  module = importlib.util.module_from_spec(spec)
  sys.modules["numa_bind"] = module
  spec.loader.exec_module(module)
  return module


numa_bind: Any = _load_numa_bind()


class _FakeSysfs:
  """Temporary sysfs + vfio fixture mimicking multi-socket TPU hosts."""

  def __init__(self, root: pathlib.Path) -> None:
    self.root = root
    self.pci_dir = root / "sys" / "bus" / "pci" / "devices"
    self.vfio_dir = root / "dev" / "vfio"
    self.node_dir = root / "sys" / "devices" / "system" / "node"
    self.pci_dir.mkdir(parents=True)
    self.vfio_dir.mkdir(parents=True)
    self.node_dir.mkdir(parents=True)
    self.accessible_vfio_paths: set[pathlib.Path] = set()

  @property
  def paths(self) -> Any:
    return numa_bind.SysfsPaths(
        pci_devices_dir=self.pci_dir,
        vfio_dir=self.vfio_dir,
        sys_node_dir=self.node_dir,
    )

  def add_numa_node(
      self,
      node: int,
      *,
      cpulist: str = "0-55",
      online_text: str | None = None,
  ) -> None:
    nd = self.node_dir / f"node{node}"
    nd.mkdir(parents=True, exist_ok=True)
    (nd / "cpulist").write_text(cpulist + "\n", encoding="utf-8")
    if online_text is not None:
      (self.node_dir / "online").write_text(
          online_text + "\n", encoding="utf-8"
      )

  def add_pci_device(
      self,
      bdf: str,
      *,
      vendor: str = "0x1ae0",
      device: str = "0x0076",
      numa_node: int | None = 0,
      iommu_group: str | None = None,
      vfio_accessible: bool = True,
      create_vfio_entry: bool = True,
  ) -> None:
    dev_dir = self.pci_dir / bdf
    dev_dir.mkdir(parents=True)
    (dev_dir / "vendor").write_text(vendor + "\n", encoding="utf-8")
    (dev_dir / "device").write_text(device + "\n", encoding="utf-8")
    if numa_node is not None:
      (dev_dir / "numa_node").write_text(f"{numa_node}\n", encoding="utf-8")
    if iommu_group is not None:
      os.symlink(
          f"../../../kernel/iommu_groups/{iommu_group}",
          dev_dir / "iommu_group",
      )
      if create_vfio_entry:
        vfio_path = self.vfio_dir / iommu_group
        vfio_path.write_text("", encoding="utf-8")
        if vfio_accessible:
          self.accessible_vfio_paths.add(vfio_path)

  def is_accessible(self, path: pathlib.Path) -> bool:
    return path in self.accessible_vfio_paths


def _extract_step_run_script(action_yml: str, step_name: str) -> str:
  """Extracts the `run: |` bash block for `step_name` without PyYAML."""
  lines = action_yml.splitlines()
  in_step = False
  in_run = False
  run_indent: int | None = None
  collected: list[str] = []
  for line in lines:
    stripped = line.strip()
    if stripped == f"- name: {step_name}":
      in_step = True
      continue
    if not in_step:
      continue
    if not in_run:
      if stripped == "run: |":
        in_run = True
      elif stripped.startswith("- name:"):
        break
      continue
    if not stripped:
      collected.append("")
      continue
    indent = len(line) - len(line.lstrip(" "))
    if run_indent is None:
      run_indent = indent
    if indent < run_indent:
      break
    collected.append(line[run_indent:])
  if not collected:
    raise AssertionError(f"Could not extract run block for step {step_name!r}")
  return "\n".join(collected) + "\n"


def _write_executable(path: pathlib.Path, content: str) -> None:
  path.write_text(content, encoding="utf-8")
  path.chmod(0o755)


class NumaBindTest(unittest.TestCase):  # UNITTEST_OK=Standalone GHA test.

  def test_single_chip_tpu_platform_matching(self) -> None:
    for platform in (
        "v5e_1x1",
        "v6e_1x1",
        "v5p_1x1x1",
        "v7_1x1x1",
        "V7_1X1X1",
        "v8i_1x1x1",
    ):
      with self.subTest(platform=platform):
        self.assertTrue(numa_bind.is_single_chip_tpu_platform(platform))

    for platform in (
        "",
        "b200_1",
        "b200_8",
        "cpu",
        "v7_1x1x1_2tc",
        "v7_1x2x1",
        "v7_2x2x1",
        "v7_2x2x2",
        "v6e_2x2",
    ):
      with self.subTest(platform=platform):
        self.assertFalse(numa_bind.is_single_chip_tpu_platform(platform))

  def test_dual_socket_4tpu_host_selects_socket_by_device_index(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="0-55,112-167", online_text="0-1")
      fs.add_numa_node(1, cpulist="56-111,168-223", online_text="0-1")
      # Non-TPU PCI device (NIC) should be ignored.
      fs.add_pci_device(
          "0000:00:04.0",
          vendor="0x1ae0",
          device="0x0042",
          numa_node=1,
          iommu_group="1",
      )
      # Four TPU v7 devices: 0,1 on NUMA 0; 2,3 on NUMA 1.
      fs.add_pci_device("0000:05:00.0", numa_node=0, iommu_group="10")
      fs.add_pci_device("0000:06:00.0", numa_node=0, iommu_group="11")
      fs.add_pci_device("0000:85:00.0", numa_node=1, iommu_group="20")
      fs.add_pci_device("0000:86:00.0", numa_node=1, iommu_group="21")

      default_res = numa_bind.detect_local_numa_node(
          "v7_1x1x1", {}, fs.paths, char_device_checker=fs.is_accessible
      )
      self.assertEqual(default_res.numa_node, 0)

      idx2_res = numa_bind.detect_local_numa_node(
          "v7_1x1x1",
          {"TPU_VISIBLE_DEVICES": "2"},
          fs.paths,
          char_device_checker=fs.is_accessible,
      )
      self.assertEqual(idx2_res.numa_node, 1)

      chips_fallback = numa_bind.detect_local_numa_node(
          "v7_1x1x1",
          {"TPU_VISIBLE_CHIPS": "3"},
          fs.paths,
          char_device_checker=fs.is_accessible,
      )
      self.assertEqual(chips_fallback.numa_node, 1)

      # TPU_VISIBLE_DEVICES takes precedence over TPU_VISIBLE_CHIPS.
      precedence = numa_bind.detect_local_numa_node(
          "v7_1x1x1",
          {"TPU_VISIBLE_DEVICES": "0", "TPU_VISIBLE_CHIPS": "3"},
          fs.paths,
          char_device_checker=fs.is_accessible,
      )
      self.assertEqual(precedence.numa_node, 0)

  def test_sandbox_filters_inaccessible_vfio_placeholders(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="0-55", online_text="0-1")
      fs.add_numa_node(1, cpulist="56-111", online_text="0-1")
      # Host exposes 4 TPUs in sysfs, but sandbox only grants chip 2 (node 1).
      fs.add_pci_device(
          "0000:05:00.0", numa_node=0, iommu_group="10", vfio_accessible=False
      )
      fs.add_pci_device(
          "0000:06:00.0", numa_node=0, iommu_group="11", vfio_accessible=False
      )
      fs.add_pci_device(
          "0000:85:00.0", numa_node=1, iommu_group="20", vfio_accessible=True
      )
      fs.add_pci_device(
          "0000:86:00.0", numa_node=1, iommu_group="21", vfio_accessible=False
      )

      res = numa_bind.detect_local_numa_node(
          "v7_1x1x1", {}, fs.paths, char_device_checker=fs.is_accessible
      )
      self.assertEqual(res.numa_node, 1)
      self.assertEqual(len(res.selected_devices), 1)
      self.assertEqual(res.selected_devices[0].bdf, "0000:85:00.0")

  def test_non_vfio_fallback_uses_sorted_pci_devices(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="0-31", online_text="0-1")
      fs.add_numa_node(1, cpulist="32-63", online_text="0-1")
      fs.add_pci_device(
          "0000:00:04.0",
          device="0x006f",
          numa_node=1,
          iommu_group=None,
      )
      res = numa_bind.detect_local_numa_node(
          "v6e_1x1", {}, fs.paths, char_device_checker=fs.is_accessible
      )
      self.assertEqual(res.numa_node, 1)

  def test_explicit_vfio_device_paths_and_libtpu_init_args(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="0-55", online_text="0-1")
      fs.add_numa_node(1, cpulist="56-111", online_text="0-1")
      fs.add_pci_device("0000:05:00.0", numa_node=0, iommu_group="10")
      fs.add_pci_device("0000:85:00.0", numa_node=1, iommu_group="20")

      by_env = numa_bind.detect_local_numa_node(
          "v7_1x1x1",
          {"TPU_VISIBLE_DEVICE_PATHS": str(fs.vfio_dir / "20")},
          fs.paths,
          char_device_checker=fs.is_accessible,
      )
      self.assertEqual(by_env.numa_node, 1)

      by_flag = numa_bind.detect_local_numa_node(
          "v7_1x1x1",
          {
              "LIBTPU_INIT_ARGS": (
                  "--foo=1"
                  f" --deepsea_hal_included_devicepaths={fs.vfio_dir / '20'}"
              )
          },
          fs.paths,
          char_device_checker=fs.is_accessible,
      )
      self.assertEqual(by_flag.numa_node, 1)

      unknown = numa_bind.detect_local_numa_node(
          "v7_1x1x1",
          {"TPU_VISIBLE_DEVICE_PATHS": "/dev/vfio/999"},
          fs.paths,
          char_device_checker=fs.is_accessible,
      )
      self.assertIsNone(unknown.numa_node)

  def test_cross_socket_selection_and_invalid_sysfs_fallback(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="0-55", online_text="0-1")
      fs.add_numa_node(1, cpulist="56-111", online_text="0-1")
      fs.add_pci_device("0000:05:00.0", numa_node=0, iommu_group="10")
      fs.add_pci_device("0000:85:00.0", numa_node=1, iommu_group="20")

      cross = numa_bind.detect_local_numa_node(
          "v7_1x1x1",
          {"TPU_VISIBLE_DEVICES": "0,1"},
          fs.paths,
          char_device_checker=fs.is_accessible,
      )
      self.assertIsNone(cross.numa_node)
      self.assertIn("multiple NUMA nodes", cross.reason)

      oob = numa_bind.detect_local_numa_node(
          "v7_1x1x1",
          {"TPU_VISIBLE_DEVICES": "4"},
          fs.paths,
          char_device_checker=fs.is_accessible,
      )
      self.assertIsNone(oob.numa_node)

      bad = numa_bind.detect_local_numa_node(
          "v7_1x1x1",
          {"TPU_VISIBLE_DEVICES": "abc"},
          fs.paths,
          char_device_checker=fs.is_accessible,
      )
      self.assertIsNone(bad.numa_node)

  def test_negative_or_offline_numa_node_skips_cleanly(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="0-55", online_text="0")
      fs.add_pci_device("0000:05:00.0", numa_node=-1, iommu_group="10")
      neg = numa_bind.detect_local_numa_node(
          "v7_1x1x1", {}, fs.paths, char_device_checker=fs.is_accessible
      )
      self.assertIsNone(neg.numa_node)

    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="0-55", online_text="0")
      fs.add_pci_device("0000:85:00.0", numa_node=1, iommu_group="20")
      offline = numa_bind.detect_local_numa_node(
          "v7_1x1x1", {}, fs.paths, char_device_checker=fs.is_accessible
      )
      self.assertIsNone(offline.numa_node)
      self.assertIn("not online", offline.reason)

    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="", online_text="0")
      fs.add_pci_device("0000:05:00.0", numa_node=0, iommu_group="10")
      cpuless = numa_bind.detect_local_numa_node(
          "v7_1x1x1", {}, fs.paths, char_device_checker=fs.is_accessible
      )
      self.assertIsNone(cpuless.numa_node)
      self.assertIn("no CPUs", cpuless.reason)

  def test_skips_non_tpu_and_multi_chip_platforms(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="0-55", online_text="0-1")
      fs.add_pci_device("0000:05:00.0", numa_node=0, iommu_group="10")

      for platform in ("", "b200_1", "v7_1x1x1_2tc", "v7_1x2x1", "v7_2x2x1"):
        with self.subTest(platform=platform):
          res = numa_bind.detect_local_numa_node(
              platform, {}, fs.paths, char_device_checker=fs.is_accessible
          )
          self.assertIsNone(res.numa_node)

  def test_missing_sysfs_returns_none(self) -> None:
    missing = numa_bind.SysfsPaths(
        pci_devices_dir=pathlib.Path("/nonexistent/pci"),
        vfio_dir=pathlib.Path("/nonexistent/vfio"),
        sys_node_dir=pathlib.Path("/nonexistent/node"),
    )
    res = numa_bind.detect_local_numa_node("v7_1x1x1", {}, missing)
    self.assertIsNone(res.numa_node)

  def test_resolve_numactl_mode_full_fallback_and_unavailable(self) -> None:
    calls: list[list[str]] = []

    def fake_ok(
        cmd: Sequence[str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
      calls.append(list(cmd))
      return subprocess.CompletedProcess(cmd, 0, "", "")

    res_full = numa_bind.resolve_numactl_mode(
        1, runner=fake_ok, which=lambda _: "/usr/bin/numactl"
    )
    self.assertEqual(res_full.mode, numa_bind.NumaBindMode.CPUNODE_AND_MEM)
    self.assertEqual(
        calls, [["numactl", "--cpunodebind=1", "--membind=1", "--", "true"]]
    )

    calls.clear()

    def fake_membind_denied(
        cmd: Sequence[str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
      calls.append(list(cmd))
      if any(arg.startswith("--membind=") for arg in cmd):
        return subprocess.CompletedProcess(
            cmd, 1, "", "set_mempolicy: Operation not permitted"
        )
      return subprocess.CompletedProcess(cmd, 0, "", "")

    res_cpu = numa_bind.resolve_numactl_mode(
        0, runner=fake_membind_denied, which=lambda _: "/usr/bin/numactl"
    )
    self.assertEqual(res_cpu.mode, numa_bind.NumaBindMode.CPUNODE_ONLY)
    self.assertEqual(
        calls,
        [
            ["numactl", "--cpunodebind=0", "--membind=0", "--", "true"],
            ["numactl", "--cpunodebind=0", "--", "true"],
        ],
    )

    res_missing = numa_bind.resolve_numactl_mode(0, which=lambda _: None)
    self.assertEqual(res_missing.mode, numa_bind.NumaBindMode.NONE)

    def fake_all_fail(
        cmd: Sequence[str], **_kwargs: Any
    ) -> subprocess.CompletedProcess[str]:
      return subprocess.CompletedProcess(cmd, 1, "", "libnuma: failure")

    res_fail = numa_bind.resolve_numactl_mode(
        0, runner=fake_all_fail, which=lambda _: "/usr/bin/numactl"
    )
    self.assertEqual(res_fail.mode, numa_bind.NumaBindMode.NONE)

  def test_build_numactl_prefix_uses_full_socket_never_taskset(self) -> None:
    full = numa_bind.build_numactl_prefix(
        1, numa_bind.NumaBindMode.CPUNODE_AND_MEM
    )
    self.assertEqual(full, ["numactl", "--cpunodebind=1", "--membind=1", "--"])
    cpu_only = numa_bind.build_numactl_prefix(
        0, numa_bind.NumaBindMode.CPUNODE_ONLY
    )
    self.assertEqual(cpu_only, ["numactl", "--cpunodebind=0", "--"])
    self.assertEqual(
        numa_bind.build_numactl_prefix(0, numa_bind.NumaBindMode.NONE), []
    )

  def test_cli_detect_node_and_resolve_mode(self) -> None:
    with tempfile.TemporaryDirectory() as tmp:
      fs = _FakeSysfs(pathlib.Path(tmp))
      fs.add_numa_node(0, cpulist="0-55", online_text="0-1")
      fs.add_numa_node(1, cpulist="56-111", online_text="0-1")
      fs.add_pci_device("0000:05:00.0", numa_node=0)
      fs.add_pci_device("0000:85:00.0", numa_node=1)

      stdout = io.StringIO()
      stderr = io.StringIO()
      with (
          mock.patch.dict(
              os.environ,
              {"BENCHMARK_PLATFORM": "v7_1x1x1", "TPU_VISIBLE_DEVICES": "1"},
              clear=True,
          ),
          contextlib.redirect_stdout(stdout),
          contextlib.redirect_stderr(stderr),
      ):
        rc = numa_bind.main([
            "--detect-node",
            "--pci-devices-dir",
            str(fs.pci_dir),
            "--vfio-dir",
            str(fs.vfio_dir),
            "--sys-node-dir",
            str(fs.node_dir),
        ])
      self.assertEqual(rc, 0)
      self.assertEqual(stdout.getvalue().strip(), "1")
      self.assertIn("resolved NUMA node 1", stderr.getvalue())

      stdout = io.StringIO()
      stderr = io.StringIO()
      with (
          mock.patch.object(
              numa_bind,
              "resolve_numactl_mode",
              return_value=numa_bind.ProbeResult(
                  numa_bind.NumaBindMode.CPUNODE_AND_MEM, "ok"
              ),
          ),
          contextlib.redirect_stdout(stdout),
          contextlib.redirect_stderr(stderr),
      ):
        rc = numa_bind.main(["--resolve-mode", "--node", "1"])
      self.assertEqual(rc, 0)
      self.assertEqual(stdout.getvalue().strip(), "cpunode_and_mem")

  def test_action_yml_wires_full_socket_numactl_and_forbids_taskset(
      self,
  ) -> None:
    text = _ACTION_YML_PATH.read_text(encoding="utf-8")
    self.assertIn("bind_local_numa:", text)
    self.assertIn("Set up NUMA binding", text)
    self.assertIn("numa_bind.py", text)
    self.assertIn("--cpunodebind=${BENCHMARK_NUMA_NODE}", text)
    self.assertIn("--membind=${BENCHMARK_NUMA_NODE}", text)
    self.assertNotIn("taskset", text)

  def test_action_yml_run_benchmark_step_wraps_command(self) -> None:
    action_text = _ACTION_YML_PATH.read_text(encoding="utf-8")
    run_script = _extract_step_run_script(action_text, "Run benchmark")

    with tempfile.TemporaryDirectory() as tmp:
      root = pathlib.Path(tmp)
      fake_bin = root / "bin"
      fake_bin.mkdir()
      numactl_log = root / "numactl.log"
      py_log = root / "python.log"

      _write_executable(
          fake_bin / "numactl",
          textwrap.dedent(f"""\
              #!/bin/bash
              printf '%s\\n' "$@" > "{numactl_log}"
              while [[ $# -gt 0 ]]; do
                if [[ "$1" == "--" ]]; then
                  shift
                  break
                fi
                shift
              done
              exec "$@"
              """),
      )
      _write_executable(
          fake_bin / "fake_python",
          textwrap.dedent(f"""\
              #!/bin/bash
              printf '%s\\n' "$@" > "{py_log}"
              echo "Ran 1 test in 0.010s"
              """),
      )

      base_env = {
          "PATH": f"{fake_bin}:{os.environ.get('PATH', '/usr/bin:/bin')}",
          "BENCHMARK_REPO_ROOT": str(root),
          "BENCHMARK_PYTHON": str(fake_bin / "fake_python"),
          "SCRIPT": "perflab/torch_benchmarks.py",
          "ARGS": "--min_warmup_steps=10 --count_flops",
          "BIND_LOCAL_NUMA": "true",
      }

      # Full local socket binding (--cpunodebind + --membind).
      subprocess.run(
          ["bash", "-c", run_script],
          env={
              **base_env,
              "BENCHMARK_NUMA_NODE": "1",
              "BENCHMARK_NUMA_MODE": "cpunode_and_mem",
              "TESTBRIDGE_TEST_ONLY": "*dinov2*",
          },
          check=True,
          capture_output=True,
          text=True,
      )
      self.assertEqual(
          numactl_log.read_text(encoding="utf-8").splitlines(),
          [
              "--cpunodebind=1",
              "--membind=1",
              "--",
              str(fake_bin / "fake_python"),
              "perflab/torch_benchmarks.py",
              "--min_warmup_steps=10",
              "--count_flops",
          ],
      )
      self.assertEqual(
          py_log.read_text(encoding="utf-8").splitlines(),
          [
              "perflab/torch_benchmarks.py",
              "--min_warmup_steps=10",
              "--count_flops",
          ],
      )

      # CPU-only fallback mode.
      numactl_log.unlink()
      py_log.unlink()
      subprocess.run(
          ["bash", "-c", run_script],
          env={
              **base_env,
              "BENCHMARK_NUMA_NODE": "0",
              "BENCHMARK_NUMA_MODE": "cpunode_only",
          },
          check=True,
          capture_output=True,
          text=True,
      )
      self.assertEqual(
          numactl_log.read_text(encoding="utf-8").splitlines()[:3],
          ["--cpunodebind=0", "--", str(fake_bin / "fake_python")],
      )

      # Disabled via bind_local_numa=false ignores stale env vars.
      numactl_log.unlink()
      py_log.unlink()
      subprocess.run(
          ["bash", "-c", run_script],
          env={
              **base_env,
              "BIND_LOCAL_NUMA": "false",
              "BENCHMARK_NUMA_NODE": "1",
              "BENCHMARK_NUMA_MODE": "cpunode_and_mem",
          },
          check=True,
          capture_output=True,
          text=True,
      )
      self.assertFalse(numactl_log.exists())
      self.assertEqual(
          py_log.read_text(encoding="utf-8").splitlines()[0],
          "perflab/torch_benchmarks.py",
      )


if __name__ == "__main__":
  unittest.main()
