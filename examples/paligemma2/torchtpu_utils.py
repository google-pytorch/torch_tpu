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
"""Runtime, topology mesh, and hardware accounting utilities for TorchTPU."""

from collections.abc import Callable
import dataclasses
import importlib
import importlib.util
import os
import statistics
from typing import TypeVar

from absl import logging
import torch
from torch import distributed as dist
from torch.distributed import tensor as dt

_FnT = TypeVar("_FnT", bound=Callable[..., object])

# Cloud TPU v7x (Ironwood) theoretical BF16 peak performance:
# 2,307 TFLOPS per physical dual-TensorCore chip = 1,153.5 TFLOPS per device.
TPU_V7X_PEAK_BF16_TFLOPS_PER_CHIP = 2307.0
TPU_V7X_DEVICES_PER_CHIP = 2
TPU_V7X_PEAK_BF16_TFLOPS_PER_DEVICE = (
    TPU_V7X_PEAK_BF16_TFLOPS_PER_CHIP / TPU_V7X_DEVICES_PER_CHIP
)
H100_PEAK_BF16_TFLOPS_PER_GPU = 989.0
B200_PEAK_BF16_TFLOPS_PER_GPU = 2250.0


@dataclasses.dataclass(frozen=True)
class RuntimeContext:
  """Distributed runtime metadata and hardware peak FLOPs characteristics."""

  rank: int
  world_size: int
  local_rank: int
  device: torch.device
  device_type: str
  dtype: torch.dtype
  hardware_name: str
  devices_per_chip: int
  peak_tflops_per_device: float
  peak_tflops_per_chip: float

  @property
  def num_chips(self) -> float:
    """Physical accelerator chips participating across `world_size`."""
    return self.world_size / max(self.devices_per_chip, 1)


@dataclasses.dataclass(frozen=True)
class StepLatencySummary:
  """Steady-state step latency statistics in milliseconds."""

  mean_ms: float
  median_ms: float
  p50_ms: float
  p90_ms: float
  p99_ms: float


def _ensure_torchtpu_loaded() -> None:
  """Imports `torch_tpu` when installed so PyTorch registers `tpu` backends."""
  if getattr(torch, "tpu", None) is not None:
    return
  if importlib.util.find_spec("torch_tpu") is not None:
    importlib.import_module("torch_tpu")


def _is_tpu_available() -> bool:
  """Returns True when TorchTPU is registered as the active accelerator."""
  _ensure_torchtpu_loaded()
  if not hasattr(torch, "accelerator") or not torch.accelerator.is_available():
    return False
  current_acc = torch.accelerator.current_accelerator()
  return current_acc is not None and current_acc.type == "tpu"


def _query_tpu_hardware_specs() -> tuple[str, int, float, float]:
  """Queries TorchTPU device properties with TPU v7x defaults as fallback."""
  tpu_mod = getattr(torch, "tpu", None)
  if tpu_mod is not None and hasattr(tpu_mod, "get_device_properties"):
    props = tpu_mod.get_device_properties()
    hw_name = getattr(props, "name", "TPU v7x")
    devs_per_chip = int(
        getattr(props, "devices_per_chip", TPU_V7X_DEVICES_PER_CHIP)
    )
    flops_per_dev = float(
        getattr(
            props,
            "bf16_flops_per_device",
            TPU_V7X_PEAK_BF16_TFLOPS_PER_DEVICE * 1e12,
        )
    )
    flops_per_chip = float(
        getattr(
            props,
            "bf16_flops_per_chip",
            flops_per_dev * devs_per_chip,
        )
    )
    if flops_per_dev > 0 and flops_per_chip > 0:
      return (
          hw_name,
          devs_per_chip,
          flops_per_dev / 1e12,
          flops_per_chip / 1e12,
      )
  return (
      "TPU v7x (Ironwood)",
      TPU_V7X_DEVICES_PER_CHIP,
      TPU_V7X_PEAK_BF16_TFLOPS_PER_DEVICE,
      TPU_V7X_PEAK_BF16_TFLOPS_PER_CHIP,
  )


def _query_cuda_hardware_specs(
    local_rank: int,
) -> tuple[str, int, float, float]:
  """Queries CUDA GPU name and selects matching BF16 Tensor Core peak TFLOPS."""
  gpu_name = torch.cuda.get_device_name(local_rank)
  upper_name = gpu_name.upper()
  if "B200" in upper_name or "GB200" in upper_name:
    peak_tflops = B200_PEAK_BF16_TFLOPS_PER_GPU
  else:
    peak_tflops = H100_PEAK_BF16_TFLOPS_PER_GPU
  return gpu_name, 1, peak_tflops, peak_tflops


def setup_distributed(preferred_device: str = "auto") -> RuntimeContext:
  """Initializes `torch.distributed` for TPU (`tpu_dist`), CUDA, or CPU.

  Args:
    preferred_device: Target device selector (`"auto"`, `"tpu"`, `"cuda"`, or
      `"cpu"`).

  Returns:
    A populated `RuntimeContext` describing rank layout and hardware TFLOPS.

  Raises:
    ValueError: If `preferred_device` is not one of the supported strings.
  """
  if preferred_device not in ("auto", "tpu", "cuda", "cpu"):
    raise ValueError(
        f"Unsupported preferred_device={preferred_device!r}; expected one of "
        "'auto', 'tpu', 'cuda', or 'cpu'."
    )

  is_distributed = (
      "RANK" in os.environ and "WORLD_SIZE" in os.environ
  ) or "PMI_RANK" in os.environ
  if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
    rank = int(os.environ["RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ.get("LOCAL_RANK", rank % 8))
  elif "PMI_RANK" in os.environ:
    rank = int(os.environ["PMI_RANK"])
    world_size = int(os.environ["PMI_SIZE"])
    local_rank = rank % 8
  else:
    rank = 0
    world_size = 1
    local_rank = 0

  use_tpu = preferred_device == "tpu" or (
      preferred_device == "auto" and _is_tpu_available()
  )
  if use_tpu:
    _ensure_torchtpu_loaded()
  use_cuda = preferred_device == "cuda" or (
      preferred_device == "auto" and not use_tpu and torch.cuda.is_available()
  )

  if use_tpu:
    backend = "tpu_dist"
    if is_distributed and not dist.is_initialized():
      dist.init_process_group(
          backend=backend,
          rank=rank,
          world_size=world_size,
      )
    device = torch.device("tpu")
    dtype = torch.bfloat16
    hw_name, devs_per_chip, tflops_dev, tflops_chip = (
        _query_tpu_hardware_specs()
    )
  elif use_cuda:
    device_count = torch.cuda.device_count()
    if device_count > 0:
      local_rank = local_rank % device_count
      torch.cuda.set_device(local_rank)
    backend = "nccl"
    if is_distributed and not dist.is_initialized():
      dist.init_process_group(
          backend=backend,
          init_method="env://",
          rank=rank,
          world_size=world_size,
      )
    device = torch.device(f"cuda:{local_rank}")
    dtype = torch.bfloat16
    hw_name, devs_per_chip, tflops_dev, tflops_chip = (
        _query_cuda_hardware_specs(local_rank)
    )
  else:
    backend = "gloo"
    if is_distributed and not dist.is_initialized():
      dist.init_process_group(
          backend=backend,
          init_method="env://",
          rank=rank,
          world_size=world_size,
      )
    device = torch.device("cpu")
    dtype = torch.float32
    hw_name = "CPU"
    devs_per_chip = 1
    tflops_dev = 1.0
    tflops_chip = 1.0

  return RuntimeContext(
      rank=rank,
      world_size=world_size,
      local_rank=local_rank,
      device=device,
      device_type=device.type,
      dtype=dtype,
      hardware_name=hw_name,
      devices_per_chip=devs_per_chip,
      peak_tflops_per_device=tflops_dev,
      peak_tflops_per_chip=tflops_chip,
  )


def synchronize_device(device_type: str) -> None:
  """Blocks until all queued device operations finish for accurate step timing.

  Args:
    device_type: Active PyTorch device type (`"tpu"`, `"cuda"`, or `"cpu"`).
  """
  if device_type == "tpu":
    torch.accelerator.synchronize()
  elif device_type == "cuda":
    torch.cuda.synchronize()


def apply_spmd_safe(fn: _FnT, device_type: str) -> _FnT:
  """Annotates `fn` with `@torch.tpu.distributed.spmd_safe` when on TPU.

  Args:
    fn: Callable whose TPU collective sequence is identical across all ranks.
    device_type: Active PyTorch device type (`"tpu"`, `"cuda"`, or `"cpu"`).

  Returns:
    The decorated callable on TPU, or `fn` unchanged on other backends.
  """
  if device_type != "tpu":
    return fn
  tpu_mod = getattr(torch, "tpu", None)
  dist_mod = getattr(tpu_mod, "distributed", None)
  spmd_decorator = getattr(dist_mod, "spmd_safe", None)
  if spmd_decorator is not None:
    return spmd_decorator(fn)
  return fn


def build_device_mesh(
    device_type: str,
    world_size: int,
    fsdp_mode: str,
    intra_host_size: int = 8,
) -> dt.DeviceMesh:
  """Builds a 1D or topology-aware 2D `DeviceMesh` for SimpleFSDP.

  Args:
    device_type: Active device type (`"tpu"`, `"cuda"`, or `"cpu"`).
    world_size: Total distributed rank count.
    fsdp_mode: One of `"replicate"`, `"fully_shard"`, or `"hybrid_shard"`.
    intra_host_size: Ranks per FSDP shard group in `"hybrid_shard"` mode (8
      TensorCores = 4 physical TPU v7x chips per host).

  Returns:
    A 1D `DeviceMesh` (`("fsdp",)`) for `"replicate"`/`"fully_shard"`, or a 2D
    `DeviceMesh` (`("dp", "fsdp")`) for `"hybrid_shard"`.

  Raises:
    ValueError: If `fsdp_mode` is invalid or `world_size` is not divisible by
      `intra_host_size` when `fsdp_mode == "hybrid_shard"`.
  """
  tpu_mod = getattr(torch, "tpu", None)
  tpu_dist = getattr(tpu_mod, "distributed", None)
  topo_mesh_fn = getattr(tpu_dist, "topology_aware_mesh", None)

  if fsdp_mode in ("replicate", "fully_shard"):
    mesh_shape = (world_size,)
    mesh_names = ("fsdp",)
  elif fsdp_mode == "hybrid_shard":
    if world_size % intra_host_size != 0:
      raise ValueError(
          f"hybrid_shard requires world_size ({world_size}) divisible by "
          f"intra_host_size ({intra_host_size})."
      )
    mesh_shape = (world_size // intra_host_size, intra_host_size)
    mesh_names = ("dp", "fsdp")
  else:
    raise ValueError(
        f"Unsupported fsdp_mode={fsdp_mode!r}; expected 'replicate', "
        "'fully_shard', or 'hybrid_shard'."
    )

  if device_type == "tpu" and world_size > 1 and topo_mesh_fn is not None:
    try:
      rank_layout = topo_mesh_fn(mesh_shape)
    except TypeError:
      rank_layout = topo_mesh_fn("tpu", mesh_shape)
    logging.info(
        "Constructed topology-aware TPU mesh shape=%s names=%s",
        mesh_shape,
        mesh_names,
    )
    return dt.DeviceMesh("tpu", rank_layout, mesh_dim_names=mesh_names)

  rank_layout = torch.arange(world_size, dtype=torch.int64).reshape(mesh_shape)
  return dt.DeviceMesh(device_type, rank_layout, mesh_dim_names=mesh_names)


def summarize_step_latencies(step_times_ms: list[float]) -> StepLatencySummary:
  """Computes mean and percentile step latencies in milliseconds.

  Args:
    step_times_ms: Measured post-warmup step durations in milliseconds.

  Returns:
    A `StepLatencySummary` containing mean, median, P50, P90, and P99 values.
  """
  if not step_times_ms:
    return StepLatencySummary(0.0, 0.0, 0.0, 0.0, 0.0)
  sorted_ms = sorted(step_times_ms)
  count = len(sorted_ms)
  p50 = sorted_ms[min(int(count * 0.50), count - 1)]
  p90 = sorted_ms[min(int(count * 0.90), count - 1)]
  p99 = sorted_ms[min(int(count * 0.99), count - 1)]
  return StepLatencySummary(
      mean_ms=statistics.fmean(sorted_ms),
      median_ms=statistics.median(sorted_ms),
      p50_ms=p50,
      p90_ms=p90,
      p99_ms=p99,
  )
