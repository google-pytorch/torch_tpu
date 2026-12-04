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

"""Detects local NUMA node for single-chip TPU benchmarks in GitHub Actions.

This standalone helper inspects PCIe sysfs (`/sys/bus/pci/devices/...`) and VFIO
permissions (matching `csrc/common/tpu_hardware.cc` without opening any VFIO
device node) so `run-benchmark/action.yml` can bind single-chip TPU benchmarks
to the attached TPU's full local NUMA socket via `numactl --cpunodebind` and
`--membind`.
"""

import argparse
from collections.abc import Callable, Mapping, Sequence
import dataclasses
import enum
import os
import pathlib
import re
import shlex
import shutil
import stat
import subprocess
import sys
from typing import Final

GOOGLE_PCI_VENDOR_ID: Final[str] = "0x1ae0"
# Keep in sync with `TpuSpec::SpecsByPciDeviceId()` in
# `csrc/common/tpu_hardware.cc`.
SUPPORTED_TPU_PCI_DEVICE_IDS: Final[frozenset[str]] = frozenset({
    "0x0062",  # TPU v5p
    "0x0063",  # TPU v5e
    "0x006f",  # TPU v6e
    "0x0076",  # TPU v7 (VF)
    "0x007c",  # TPU v8t
    "0x0083",  # TPU v8i (VF)
})

_SINGLE_CHIP_TPU_PLATFORM_RE: Final[re.Pattern[str]] = re.compile(
    r"^v[0-9]+[a-z]*_1x1(?:x1)?$",
    re.IGNORECASE,
)


class NumaBindMode(enum.StrEnum):
  """Supported `numactl` full-socket binding modes."""

  NONE = ""
  CPUNODE_ONLY = "cpunode_only"
  CPUNODE_AND_MEM = "cpunode_and_mem"


@dataclasses.dataclass(frozen=True)
class SysfsPaths:
  """Filesystem roots inspected for PCIe, VFIO, and NUMA topology."""

  pci_devices_dir: pathlib.Path = pathlib.Path("/sys/bus/pci/devices")
  vfio_dir: pathlib.Path = pathlib.Path("/dev/vfio")
  sys_node_dir: pathlib.Path = pathlib.Path("/sys/devices/system/node")


@dataclasses.dataclass(frozen=True)
class TpuPciDevice:
  """A discovered Google TPU PCIe function and its sysfs NUMA/VFIO metadata."""

  bdf: str
  device_id: str
  numa_node: int | None
  vfio_path: pathlib.Path | None
  vfio_accessible: bool


@dataclasses.dataclass(frozen=True)
class DetectionResult:
  """Result of local NUMA node detection for a benchmark invocation."""

  numa_node: int | None
  reason: str
  selected_devices: tuple[TpuPciDevice, ...] = ()


@dataclasses.dataclass(frozen=True)
class ProbeResult:
  """Result of probing `numactl` availability and policy permissions."""

  mode: NumaBindMode
  reason: str


def is_single_chip_tpu_platform(platform: str) -> bool:
  """Returns True iff `platform` names a single-chip TPU benchmark target."""
  return bool(_SINGLE_CHIP_TPU_PLATFORM_RE.match(platform.strip()))


def _read_trimmed(path: pathlib.Path) -> str | None:
  try:
    return path.read_text(encoding="utf-8").strip()
  except OSError:
    return None


def _parse_int(value: str | None) -> int | None:
  if value is None or not value:
    return None
  try:
    return int(value, 10)
  except ValueError:
    return None


def _parse_id_list(raw: str) -> set[int] | None:
  """Parses Linux kernel range lists such as `0-1`, `0,2`, or `0-1,3`."""
  result: set[int] = set()
  text = raw.strip()
  if not text:
    return result
  for part in text.split(","):
    token = part.strip()
    if not token:
      continue
    if "-" in token:
      bounds = token.split("-", 1)
      start = _parse_int(bounds[0].strip())
      end = _parse_int(bounds[1].strip())
      if start is None or end is None or start < 0 or end < start:
        return None
      result.update(range(start, end + 1))
    else:
      val = _parse_int(token)
      if val is None or val < 0:
        return None
      result.add(val)
  return result


def is_accessible_char_device(path: pathlib.Path) -> bool:
  """Returns True if `path` is a R/W char device without opening it."""
  try:
    st = os.stat(path)
  except OSError:
    return False
  return stat.S_ISCHR(st.st_mode) and os.access(path, os.R_OK | os.W_OK)


def _has_vfio_group_entries(vfio_dir: pathlib.Path) -> bool:
  """Returns True if `vfio_dir` contains any numeric VFIO group entries."""
  try:
    return any(entry.name.isdigit() for entry in vfio_dir.iterdir())
  except OSError:
    return False


def discover_tpu_pci_devices(
    paths: SysfsPaths = SysfsPaths(),
    *,
    char_device_checker: Callable[[pathlib.Path], bool] = (
        is_accessible_char_device
    ),
) -> list[TpuPciDevice]:
  """Scans `paths.pci_devices_dir` for supported Google TPU PCIe devices."""
  try:
    entries = sorted(paths.pci_devices_dir.iterdir(), key=lambda p: p.name)
  except OSError:
    return []

  devices: list[TpuPciDevice] = []
  for entry in entries:
    vendor = _read_trimmed(entry / "vendor")
    if vendor is None or vendor.lower() != GOOGLE_PCI_VENDOR_ID:
      continue
    device_id = _read_trimmed(entry / "device")
    if device_id is None:
      continue
    device_id_lower = device_id.lower()
    if device_id_lower not in SUPPORTED_TPU_PCI_DEVICE_IDS:
      continue

    numa_node = _parse_int(_read_trimmed(entry / "numa_node"))
    vfio_path: pathlib.Path | None = None
    vfio_accessible = False
    try:
      group_target = os.readlink(entry / "iommu_group")
    except OSError:
      group_target = ""
    if group_target:
      group_id = pathlib.PurePosixPath(group_target).name
      if group_id:
        vfio_path = paths.vfio_dir / group_id
        vfio_accessible = char_device_checker(vfio_path)

    devices.append(
        TpuPciDevice(
            bdf=entry.name,
            device_id=device_id_lower,
            numa_node=numa_node,
            vfio_path=vfio_path,
            vfio_accessible=vfio_accessible,
        )
    )
  return devices


def _extract_included_device_paths(env: Mapping[str, str]) -> list[str]:
  """Extracts explicit device paths from TPU env vars or `LIBTPU_INIT_ARGS`."""
  raw_paths = env.get("TPU_VISIBLE_DEVICE_PATHS", "").strip()
  if raw_paths:
    return [p.strip() for p in raw_paths.split(",") if p.strip()]

  raw_init_args = env.get("LIBTPU_INIT_ARGS", "").strip()
  if not raw_init_args:
    return []
  try:
    tokens = shlex.split(raw_init_args)
  except ValueError:
    tokens = raw_init_args.split()

  matched: list[str] = []
  idx = 0
  while idx < len(tokens):
    token = tokens[idx]
    stripped = token.lstrip("-")
    if stripped.startswith("deepsea_hal_included_devicepaths="):
      val = stripped.split("=", 1)[1]
      matched.extend(p.strip() for p in val.split(",") if p.strip())
    elif stripped == "deepsea_hal_included_devicepaths" and idx + 1 < len(
        tokens
    ):
      idx += 1
      matched.extend(p.strip() for p in tokens[idx].split(",") if p.strip())
    idx += 1
  return matched


def _select_devices_by_path(
    devices: Sequence[TpuPciDevice],
    requested_paths: Sequence[str],
) -> tuple[list[TpuPciDevice] | None, str]:
  by_norm_path: dict[str, TpuPciDevice] = {}
  for dev in devices:
    if dev.vfio_path is not None:
      by_norm_path[os.path.normpath(str(dev.vfio_path))] = dev

  selected: list[TpuPciDevice] = []
  for raw_path in requested_paths:
    norm = os.path.normpath(raw_path)
    dev = by_norm_path.get(norm)
    if dev is None:
      return (
          None,
          (
              f"requested TPU device path {raw_path!r} did not match any"
              " discovered VFIO PCIe TPU device"
          ),
      )
    selected.append(dev)
  return selected, ""


def _parse_visible_indices(
    env: Mapping[str, str],
) -> tuple[list[int] | None, str]:
  raw = env.get("TPU_VISIBLE_DEVICES", "").strip()
  source = "TPU_VISIBLE_DEVICES"
  if not raw:
    raw = env.get("TPU_VISIBLE_CHIPS", "").strip()
    source = "TPU_VISIBLE_CHIPS"
  if not raw:
    return [0], ""

  indices: list[int] = []
  for part in raw.split(","):
    val = _parse_int(part.strip())
    if val is None or val < 0:
      return None, f"invalid device index in {source}={raw!r}"
    indices.append(val)
  return indices, ""


def _validate_numa_node(node: int, sys_node_dir: pathlib.Path) -> str | None:
  """Returns an error reason if `node` is offline or CPU-less, else None."""
  if not sys_node_dir.is_dir():
    return None

  online_text = _read_trimmed(sys_node_dir / "online")
  if online_text is not None:
    online_nodes = _parse_id_list(online_text)
    if online_nodes is not None and node not in online_nodes:
      return f"NUMA node {node} is not online (online={online_text!r})"

  node_dir = sys_node_dir / f"node{node}"
  if not node_dir.is_dir():
    return f"sysfs directory {node_dir} does not exist"

  cpulist_path = node_dir / "cpulist"
  if cpulist_path.is_file():
    cpulist = _read_trimmed(cpulist_path)
    if cpulist is not None and not cpulist:
      return f"NUMA node {node} exposes no CPUs ({cpulist_path} is empty)"
  return None


def detect_local_numa_node(
    platform: str,
    env: Mapping[str, str],
    paths: SysfsPaths = SysfsPaths(),
    *,
    char_device_checker: Callable[[pathlib.Path], bool] = (
        is_accessible_char_device
    ),
) -> DetectionResult:
  """Determines the local NUMA node for a single-chip TPU benchmark."""
  if not platform.strip():
    return DetectionResult(
        None, "BENCHMARK_PLATFORM is unset; skipping NUMA binding"
    )
  if not is_single_chip_tpu_platform(platform):
    return DetectionResult(
        None,
        f"platform {platform!r} is not a single-chip TPU target; skipping NUMA"
        " binding",
    )

  all_devices = discover_tpu_pci_devices(
      paths, char_device_checker=char_device_checker
  )
  if not all_devices:
    return DetectionResult(
        None,
        f"no supported Google TPU PCIe devices under {paths.pci_devices_dir}",
    )

  has_vfio = _has_vfio_group_entries(paths.vfio_dir)
  candidates = (
      [d for d in all_devices if d.vfio_accessible] if has_vfio else all_devices
  )
  if not candidates:
    return DetectionResult(
        None,
        f"no accessible VFIO TPU devices found under {paths.vfio_dir}",
    )

  explicit_paths = _extract_included_device_paths(env)
  if explicit_paths:
    selected, err = _select_devices_by_path(candidates, explicit_paths)
    if selected is None:
      return DetectionResult(None, err)
  else:
    indices, err = _parse_visible_indices(env)
    if indices is None:
      return DetectionResult(None, err)
    out_of_range = [i for i in indices if i >= len(candidates)]
    if out_of_range:
      return DetectionResult(
          None,
          f"selected TPU index {out_of_range} out of range for"
          f" {len(candidates)} accessible device(s)",
      )
    selected = [candidates[i] for i in indices]

  nodes = {d.numa_node for d in selected}
  if None in nodes or any(n is not None and n < 0 for n in nodes):
    bdfs = ",".join(d.bdf for d in selected)
    return DetectionResult(
        None,
        f"PCIe sysfs numa_node unavailable (-1 or missing) for {bdfs}",
        tuple(selected),
    )
  valid_nodes = sorted(n for n in nodes if n is not None)
  if len(valid_nodes) != 1:
    return DetectionResult(
        None,
        f"selected TPU devices span multiple NUMA nodes: {valid_nodes}",
        tuple(selected),
    )

  node = valid_nodes[0]
  validation_err = _validate_numa_node(node, paths.sys_node_dir)
  if validation_err is not None:
    return DetectionResult(None, validation_err, tuple(selected))

  summary = ", ".join(
      f"{d.bdf}(dev={d.device_id},vfio={d.vfio_path or 'none'})"
      for d in selected
  )
  return DetectionResult(
      node,
      f"resolved NUMA node {node} for platform={platform} via {summary}",
      tuple(selected),
  )


def build_numactl_prefix(numa_node: int, mode: NumaBindMode) -> list[str]:
  """Builds the `numactl` command prefix for a full local NUMA socket."""
  if mode == NumaBindMode.CPUNODE_AND_MEM:
    return [
        "numactl",
        f"--cpunodebind={numa_node}",
        f"--membind={numa_node}",
        "--",
    ]
  if mode == NumaBindMode.CPUNODE_ONLY:
    return ["numactl", f"--cpunodebind={numa_node}", "--"]
  return []


def resolve_numactl_mode(
    numa_node: int,
    *,
    runner: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
    which: Callable[[str], str | None] = shutil.which,
) -> ProbeResult:
  """Probes whether `numactl` can bind CPU and memory on `numa_node`."""
  if numa_node < 0:
    return ProbeResult(NumaBindMode.NONE, f"invalid NUMA node {numa_node}")
  if which("numactl") is None:
    return ProbeResult(NumaBindMode.NONE, "numactl not found on PATH")

  full_cmd = [
      *build_numactl_prefix(numa_node, NumaBindMode.CPUNODE_AND_MEM),
      "true",
  ]
  try:
    full_proc = runner(
        full_cmd,
        check=False,
        capture_output=True,
        text=True,
    )
  except OSError as exc:
    return ProbeResult(NumaBindMode.NONE, f"failed to execute numactl: {exc}")

  if full_proc.returncode == 0:
    return ProbeResult(
        NumaBindMode.CPUNODE_AND_MEM,
        f"verified numactl --cpunodebind={numa_node} --membind={numa_node}",
    )

  full_err = (full_proc.stderr or "").strip()
  cpu_cmd = [
      *build_numactl_prefix(numa_node, NumaBindMode.CPUNODE_ONLY),
      "true",
  ]
  try:
    cpu_proc = runner(
        cpu_cmd,
        check=False,
        capture_output=True,
        text=True,
    )
  except OSError as exc:
    return ProbeResult(NumaBindMode.NONE, f"failed to execute numactl: {exc}")

  if cpu_proc.returncode == 0:
    detail = full_err or f"exit {full_proc.returncode}"
    return ProbeResult(
        NumaBindMode.CPUNODE_ONLY,
        f"numactl --membind={numa_node} failed ({detail});"
        f" falling back to --cpunodebind={numa_node}",
    )

  cpu_err = (cpu_proc.stderr or "").strip()
  return ProbeResult(
      NumaBindMode.NONE,
      f"numactl failed for node {numa_node}:"
      f" {cpu_err or full_err or f'exit {cpu_proc.returncode}'}",
  )


def main(argv: Sequence[str] | None = None) -> int:
  parser = argparse.ArgumentParser(
      description=(
          "Detect local TPU NUMA node and probe full-socket numactl binding."
      )
  )
  mode_group = parser.add_mutually_exclusive_group(required=True)
  mode_group.add_argument(
      "--detect-node",
      action="store_true",
      help="Print the detected NUMA node integer to stdout, or empty to skip.",
  )
  mode_group.add_argument(
      "--resolve-mode",
      action="store_true",
      help="Probe numactl for --node and print the supported bind mode.",
  )
  parser.add_argument(
      "--node",
      type=int,
      default=None,
      help="NUMA node integer to probe with --resolve-mode.",
  )
  parser.add_argument(
      "--platform",
      default=None,
      help="Override BENCHMARK_PLATFORM (defaults to environment variable).",
  )
  parser.add_argument(
      "--pci-devices-dir",
      type=pathlib.Path,
      default=pathlib.Path("/sys/bus/pci/devices"),
      help="Override /sys/bus/pci/devices for testing.",
  )
  parser.add_argument(
      "--vfio-dir",
      type=pathlib.Path,
      default=pathlib.Path("/dev/vfio"),
      help="Override /dev/vfio for testing.",
  )
  parser.add_argument(
      "--sys-node-dir",
      type=pathlib.Path,
      default=pathlib.Path("/sys/devices/system/node"),
      help="Override /sys/devices/system/node for testing.",
  )
  args = parser.parse_args(argv)

  if args.detect_node:
    env = os.environ  # PY_ENVIRON_OK=Standalone GHA helper, not in torch_tpu.
    platform = (
        args.platform
        if args.platform is not None
        else env.get("BENCHMARK_PLATFORM", "")
    )
    result = detect_local_numa_node(
        platform=platform,
        env=env,
        paths=SysfsPaths(
            pci_devices_dir=args.pci_devices_dir,
            vfio_dir=args.vfio_dir,
            sys_node_dir=args.sys_node_dir,
        ),
    )
    print(f"NUMA detect: {result.reason}", file=sys.stderr)
    if result.numa_node is not None:
      print(result.numa_node)
    return 0

  if args.node is None:
    parser.error("--resolve-mode requires --node")
  probe = resolve_numactl_mode(args.node)
  print(f"NUMA probe: {probe.reason}", file=sys.stderr)
  if probe.mode != NumaBindMode.NONE:
    print(probe.mode.value)
  return 0


if __name__ == "__main__":
  sys.exit(main())
