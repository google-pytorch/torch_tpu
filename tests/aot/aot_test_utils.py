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

"""Shared helpers for public-API AOT example and UX tests."""

import array
from collections.abc import Callable, Mapping, Sequence
import os
import pathlib
import re
import subprocess
import sys
import time

import portpicker
import torch
from tests import repo_paths

_POLL_INTERVAL_S = 0.2
_TERMINATE_GRACE_S = 5.0


def torch_version_tuple() -> tuple[int, int]:
  """Returns `(major, minor)` parsed from `torch.__version__`."""
  parts = torch.__version__.split("+")[0].split(".")
  major_match = re.match(r"(\d+)", parts[0]) if parts else None
  minor_match = re.match(r"(\d+)", parts[1]) if len(parts) > 1 else None
  major = int(major_match.group(1)) if major_match else 0
  minor = int(minor_match.group(1)) if minor_match else 0
  return (major, minor)


def supports_aot_zip_load() -> bool:
  """Returns whether PyTorch supports custom TPU `.pt2` ZIP loading (>=2.12)."""
  return torch_version_tuple() >= (2, 12)


def supports_aot_dir_load() -> bool:
  """Returns whether PyTorch supports unpacked directory loading (>=2.13)."""
  return torch_version_tuple() >= (2, 13)


def write_float32_bin(tensor: torch.Tensor, path: pathlib.Path) -> None:
  """Writes a tensor's flat float32 contents in host byte order to `path`."""
  data = array.array("f", tensor.detach().cpu().contiguous().flatten().tolist())
  path.write_bytes(data.tobytes())


def get_demo_binary_path() -> pathlib.Path:
  """Returns the runfiles path to the `aot_serve_demo` C++ binary."""
  return (
      pathlib.Path(repo_paths.get_repo_root_in_runfiles())
      / "tests/aot/aot_serve_demo"
  )


def python_self_cmd() -> Sequence[str]:
  """Returns the command to re-invoke the current Python test executable."""
  return (
      [sys.executable, sys.argv[0]]
      if sys.argv[0].endswith(".py")
      else [sys.argv[0]]
  )


def _terminate_remaining(procs: Sequence[subprocess.Popen[bytes]]) -> None:
  for proc in procs:
    if proc.poll() is None:
      proc.terminate()
  grace_deadline = time.monotonic() + _TERMINATE_GRACE_S
  for proc in procs:
    if proc.poll() is None:
      remaining = max(0.0, grace_deadline - time.monotonic())
      try:
        proc.wait(timeout=remaining)
      except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def spawn_rank_processes(
    cmd_builder: Callable[[int], Sequence[str]],
    *,
    world_size: int,
    extra_env: Mapping[str, str] | None = None,
    timeout_s: float = 600.0,
) -> Sequence[int]:
  """Spawns `world_size` rank processes and terminates siblings on failure.

  Args:
    cmd_builder: Callable taking a rank index in `[0, world_size)` and returning
      the command argv sequence to execute for that rank.
    world_size: Total number of rank subprocesses to spawn.
    extra_env: Optional extra environment variables merged into each child's
      environment. When `None`, only the inherited process environment plus the
      default rank and rendezvous variables (`RANK`, `LOCAL_RANK`, `WORLD_SIZE`,
      `LOCAL_WORLD_SIZE`, `MASTER_ADDR`, `MASTER_PORT`) are set.
    timeout_s: Maximum wall-clock duration in seconds to wait before terminating
      all children and raising `TimeoutError`.

  Returns:
    Sequence of integer exit codes indexed by rank. If any rank exits with a
    non-zero status, sibling processes are terminated first and all resulting
    exit codes are returned.

  Raises:
    ValueError: If `world_size` is not positive.
    TimeoutError: If the rank processes have not all exited within `timeout_s`
      seconds.
  """
  if world_size <= 0:
    raise ValueError(f"expected world_size >= 1, got {world_size}")
  master_port = str(portpicker.pick_unused_port())
  procs: list[subprocess.Popen[bytes]] = []
  try:
    for rank in range(world_size):
      env = os.environ.copy()
      env.update({
          "RANK": str(rank),
          "LOCAL_RANK": str(rank),
          "WORLD_SIZE": str(world_size),
          "LOCAL_WORLD_SIZE": str(world_size),
          "MASTER_ADDR": "127.0.0.1",
          "MASTER_PORT": master_port,
      })
      if extra_env:
        env.update(extra_env)
      procs.append(subprocess.Popen(cmd_builder(rank), env=env))

    deadline = time.monotonic() + timeout_s
    while True:
      statuses = [proc.poll() for proc in procs]
      if all(rc is not None for rc in statuses):
        return [rc for rc in statuses if rc is not None]
      if any(rc is not None and rc != 0 for rc in statuses):
        _terminate_remaining(procs)
        return [int(proc.wait()) for proc in procs]
      if time.monotonic() >= deadline:
        _terminate_remaining(procs)
        raise TimeoutError(
            f"Timed out after {timeout_s}s waiting for {world_size} rank"
            f" processes (statuses={statuses})"
        )
      time.sleep(_POLL_INTERVAL_S)
  except BaseException:
    _terminate_remaining(procs)
    raise
