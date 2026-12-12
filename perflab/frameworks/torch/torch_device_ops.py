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

"""TorchDeviceOps: the torch implementation of the DeviceOps protocol."""

import datetime
from typing import Any

import torch
from torch.distributed import distributed_c10d as c10d
from perflab import device_utils
from perflab.core import common
from perflab.core import device_ops as device_ops_lib
from perflab.core import target as target_lib
from perflab.frameworks import probes

_MB = 2**20
# Exceeds XprofContext's 30s ProfilerLock retry delay
# (probes._XPROF_START_RETRY_DELAY_SECONDS) while failing fast well below the
# 1800s target timeout (perflab/flags.py).
_HOST_BARRIER_TIMEOUT = datetime.timedelta(seconds=300)


def _host_barrier_key(seq: int) -> str:
  """Returns the default-store barrier key prefix for sequence `seq`."""
  return f"perflab_host_barrier:{seq}"


def _store_host_barrier(
    store: torch.distributed.Store,
    world_size: int,
    *,
    barrier_key: str,
    timeout: datetime.timedelta | None = None,
) -> None:
  """Synchronizes `world_size` ranks via `store` without device collectives."""
  if world_size <= 1:
    return
  if timeout is None:
    timeout = _HOST_BARRIER_TIMEOUT
  count_key = f"{barrier_key}:count"
  ready_key = f"{barrier_key}:ready"
  if store.add(count_key, 1) == world_size:
    store.set(ready_key, "1")
    return
  try:
    store.wait([ready_key], timeout)
  except torch.distributed.DistStoreError as e:
    timeout_s = timeout.total_seconds()
    raise RuntimeError(  # RAW_RAISE_OK=benchmark
        f"host barrier {barrier_key!r}: peers did not arrive in {timeout_s:g}"
        " s; a peer rank likely failed or diverged"
    ) from e


class DeviceCountMismatch(RuntimeError):
  """Declared platform wants N devices but the host has M.

  Raised at construction so a misconfigured run fails at startup.
  """


_TORCH_DTYPE_MAP = {
    target_lib.DType.BF16: torch.bfloat16,
    target_lib.DType.FP32: torch.float32,
}


def get_torch_dtype(dtype: target_lib.DType) -> torch.dtype:
  """Get the torch dtype for the given target dtype."""
  if dtype not in _TORCH_DTYPE_MAP:
    raise ValueError(  # RAW_RAISE_OK=benchmark
        f"Unsupported torch dtype: {dtype}"
    )
  return _TORCH_DTYPE_MAP[dtype]


class DistributedCoordinator:
  """Coordinator backed by `torch.distributed` collectives and store barriers."""

  def __init__(self, device: torch.device) -> None:
    """Initializes the coordinator.

    Args:
      device: Local PyTorch device used to allocate scalar collective tensors.
    """
    self._device = device

  def all_max(self, value: int) -> int:
    """Returns the maximum `value` proposed across all ranks."""
    # int32, as TorchTPU's all_reduce only sums and averages 64-bit integers.
    proposal = torch.tensor([value], dtype=torch.int32, device=self._device)
    torch.distributed.all_reduce(proposal, op=torch.distributed.ReduceOp.MAX)
    return int(proposal.item())

  def host_barrier(self) -> None:
    """Blocks on the host until all distributed ranks arrive."""
    world_size = torch.distributed.get_world_size()
    if world_size <= 1:
      return
    store = c10d._get_default_store()  # pylint: disable=protected-access
    rank = torch.distributed.get_rank()
    seq = store.add(f"perflab_host_barrier:seq:{rank}", 1) - 1
    _store_host_barrier(
        store,
        world_size,
        barrier_key=_host_barrier_key(seq),
    )


class TorchDeviceOps:
  """Device primitives for the torch framework.

  On construction it materialises the torch device/dtype from the
  Target and validates the declared device count against the real host unless a
  `DistributedCoordinator` is supplied.
  """

  def __init__(
      self,
      target: target_lib.Target,
      *,
      coordinator: device_ops_lib.Coordinator | None = None,
  ) -> None:
    """Initializes PyTorch device primitives for `target`.

    Args:
      target: Benchmark target specifying platform, device kind, and dtype.
      coordinator: Optional collective coordinator; defaults to
        `SingleProcessCoordinator` when `None`.
    """
    self.target = target
    self._coordinator = (
        coordinator
        if coordinator is not None
        else device_ops_lib.SingleProcessCoordinator()
    )

    self.device = self._materialise_device()
    self.dtype = get_torch_dtype(self.target.dtype)

    # In distributed mode, each worker process only sees its single assigned
    # addressable device (device_count() == 1), so skip the host-level check.
    if not isinstance(self._coordinator, DistributedCoordinator):
      self._validate_device_count()

  @property
  def can_reset_peak(self) -> bool:
    """Whether `reset_peak()` reliably clears the device peak-memory counter."""
    return self.target.device_kind != target_lib.DeviceKind.CPU

  def is_out_of_memory(self, exc: BaseException) -> bool:
    """Returns whether `exc` represents a Torch or device out-of-memory error."""
    return common.is_out_of_memory(exc)

  def to_backend(
      self,
      coordinator: device_ops_lib.Coordinator | None = None,
      *,
      enable_xprof: bool = False,
      capture: bool = True,
  ) -> device_ops_lib.Backend:
    """Builds a capability `Backend` backed directly by this ops instance.

    Args:
      coordinator: Collective coordinator for cross-rank barriers and step-count
        agreement. When `None`, falls back to the coordinator bound at
        construction (defaulting to `SingleProcessCoordinator`).
      enable_xprof: Whether XProf warmup tracing and XProf-based device timing
        are enabled. Ignored when `capture` is `False`; CUDA event/Kineto timing
        remains active regardless of `enable_xprof` when `capture` is `True`.
      capture: Whether this rank captures profiling traces and device-time
        measurements (`True` on single-device and global rank 0; `False` on
        non-rank-0 workers so probes are omitted without breaking lockstep).

    Returns:
      A frozen `Backend` whose capability slots delegate to this instance.
    """
    resolved = coordinator if coordinator is not None else self._coordinator
    tracer = probes.XprofWarmupTracer() if (enable_xprof and capture) else None
    if not capture:
      device_time = None
    elif self.supports_event_device_time():
      device_time = probes.CudaKinetoProbe(self)
    elif enable_xprof:
      device_time = probes.XProfProbe(self.get_device_time_from_xspace)
    else:
      device_time = None
    return device_ops_lib.Backend(
        sync=self,
        coordinator=resolved,
        memory=self,
        compile_counter=self,
        tracer=tracer,
        device_time=device_time,
    )

  def _materialise_device(self) -> torch.device:
    kind = self.target.device_kind.value
    return torch.device(kind)

  def _validate_device_count(self) -> None:
    """The declared-vs-actual check that replaces detection."""
    if self.target.device_kind == target_lib.DeviceKind.CPU:
      return
    expected_local_devices = self.target.platform_spec.topology.nprocs_per_node
    actual_local_devices = torch.accelerator.device_count()
    if actual_local_devices < expected_local_devices:
      raise DeviceCountMismatch(  # RAW_RAISE_OK=benchmark
          f"platform {self.target.platform.value!r} expects"
          f" {expected_local_devices} device(s) but the host has"
          f" {actual_local_devices}. Set BENCHMARK_PLATFORM to match"
          " this machine."
      )

  def await_result(self, out: Any) -> None:  # pylint: disable=unused-argument
    """Block until the work that produced out has completed."""
    if self.target.device_kind != target_lib.DeviceKind.CPU:
      torch.accelerator.synchronize()

  def launch_result(self, out: Any) -> None:  # pylint: disable=unused-argument
    """Start the work that produced out on TPU, without waiting for it.

    TorchTPU defers the ops of the eager_optimized run mode until their result
    is needed, and drops the deferred ops of outputs that are released unread.
    Like `await_result`, this acts on the whole device rather than on out: it
    starts all live deferred work, which includes e.g. the parameter updates of
    a training step, which its output (the loss) does not reach. CUDA and CPU
    start work when it is dispatched, so this is a no-op there.

    Args:
      out: The step's output; unused.
    """
    if self.target.device_kind == target_lib.DeviceKind.TPU:
      device_utils.launch_tpu()

  def check_result(self, out: Any) -> None:
    """Raise if the work that produced out failed.

    A failed TorchTPU execution (e.g. an HBM OOM) does not fail
    torch.accelerator.synchronize(); it only marks its outputs as failed.
    Synchronizing on the outputs raises that failure.

    On CPU (including FakeTensorMode smoke tests), this still validates that the
    step returned at least one CPU tensor so step return-contract regressions
    are caught before reaching TPU. On CUDA, `await_result` already raises on
    failure, so this is a no-op.

    Args:
      out: The step's output. On TPU and CPU it must contain a tensor on the
        target device.

    Raises:
      ValueError: If the target is TPU or CPU and out contains no tensors on the
        target device.
    """
    if self.target.device_kind == target_lib.DeviceKind.CUDA:
      return
    tensors = device_utils.collect_tensors_on(self.device.type, out)
    if not tensors:
      device_label = self.device.type.upper()
      if self.target.device_kind == target_lib.DeviceKind.TPU:
        reason = "a failed TorchTPU execution only marks its outputs as failed"
      else:
        reason = "the TPU run checks the step's outputs to detect failures"
      raise ValueError(  # RAW_RAISE_OK=benchmark
          f"The step returned no {device_label} tensors, so its success can't"
          f" be verified: {reason}. Return the step's {device_label} outputs"
          " (e.g. the logits or the loss) from the step function. Got:"
          f" {type(out).__name__}."
      )
    if self.target.device_kind == target_lib.DeviceKind.TPU:
      device_utils.synchronize("tpu", tensors)

  def reset_peak(self) -> None:
    """Reset the peak-memory counter."""
    if self.target.device_kind != target_lib.DeviceKind.CPU:
      torch.accelerator.synchronize()
      torch.accelerator.reset_peak_memory_stats(self.device)

  def release_cached(self) -> None:
    """Releases the device memory that the allocator caches but doesn't use."""
    if self.target.device_kind != target_lib.DeviceKind.CPU:
      torch.accelerator.synchronize()
      torch.accelerator.empty_cache()

  def peak_mb(self) -> float:
    """Peak device memory in MB since the last reset."""
    if self.target.device_kind == target_lib.DeviceKind.CPU:
      return 0.0
    return torch.accelerator.max_memory_allocated(self.device) / _MB

  def allocated_mb(self) -> float | None:
    """Current allocated device memory in MB, or None on CPU."""
    if self.target.device_kind == target_lib.DeviceKind.CPU:
      return None
    torch.accelerator.synchronize()
    return torch.accelerator.memory_allocated(self.device) / _MB

  def get_device_time_from_xspace(
      self,
      xspace,
      expected_steps: int | None = None,
  ) -> float:
    """Total active device time in seconds from a locally captured XSpace."""
    return device_utils.get_total_device_time_from_xspace(
        xspace, expected_steps=expected_steps
    )

  def supports_event_device_time(self) -> bool:
    """Returns whether this backend can measure per-step device time via device events."""
    return self.target.device_kind == target_lib.DeviceKind.CUDA

  def count(self) -> int:
    """Monotonic count of successfully compiled frames this process."""
    if self.target.platform_spec.kind == target_lib.DeviceKind.TPU:
      return getattr(torch, "tpu")._get_cache_misses()  # pylint: disable=protected-access
    counters = self._dynamo_counters()
    if counters is None:
      return 0
    return int(counters["frames"]["ok"])

  def _dynamo_counters(self):
    """The Dynamo frame counter dict, or None if unavailable."""
    try:
      from torch._dynamo import utils  # pylint: disable=g-import-not-at-top

      return utils.counters
    except Exception:
      return None
