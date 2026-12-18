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

import collections
from collections.abc import Callable, Iterator, Sequence
import contextlib
import datetime
import os
from typing import Any

from absl import logging
import torch
from torch.distributed import distributed_c10d as c10d
from torch_tpu._internal.benchmarks import xprof_adapter
from perflab import device_utils
from perflab import target as target_lib

_MB = 2**20
_NS_PER_SECOND = 1e9
# Exceeds XprofContext's 30s ProfilerLock retry delay
# (measure._XPROF_START_RETRY_DELAY_SECONDS) while failing fast well below the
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
    raise RuntimeError(
        f"host barrier {barrier_key!r}: peers did not arrive in {timeout_s:g}"
        " s; a peer rank likely failed or diverged"
    ) from e


def _merge_intervals(intervals: Sequence[tuple[int, int]]) -> int:
  """Returns the total duration of the union of (start, end) intervals."""
  if not intervals:
    return 0
  sorted_intervals = sorted(intervals)
  cur_start, cur_end = sorted_intervals[0]
  total = 0
  for start, end in sorted_intervals[1:]:
    if start <= cur_end:
      if end > cur_end:
        cur_end = end
    else:
      total += cur_end - cur_start
      cur_start, cur_end = start, end
  total += cur_end - cur_start
  return total


def _cuda_device_time_from_profile(prof: Any) -> float:
  """Computes active CUDA device time in seconds from a torch.profiler run.

  Sums the union of CUDA device execution intervals (excluding pre-launch CPU
  overhead and inter-kernel host idle gaps) per GPU device and returns the max
  across devices, or -1.0 if no CUDA execution events were captured.

  Args:
    prof: A completed `torch.profiler.profile` context.

  Returns:
    Active CUDA device execution time in seconds, or -1.0 if unavailable.
  """
  kineto_results = getattr(
      getattr(prof, "profiler", None), "kineto_results", None
  )
  if kineto_results is None:
    return -1.0

  intervals_by_device: dict[int, list[tuple[int, int]]] = (
      collections.defaultdict(list)
  )
  for event in kineto_results.events():
    if event.device_type() != torch.autograd.DeviceType.CUDA:
      continue
    if getattr(event, "activity_type", lambda: "")() == "gpu_user_annotation":
      continue
    if getattr(event, "is_user_annotation", lambda: False)():
      continue
    if getattr(event, "is_hidden_event", lambda: False)():
      continue
    if event.name() == "Context Sync":
      continue
    start_ns = int(event.start_ns())
    end_ns = int(event.end_ns())
    if end_ns > start_ns:
      device_index = int(getattr(event, "device_index", lambda: 0)())
      intervals_by_device[device_index].append((start_ns, end_ns))

  if not intervals_by_device:
    return -1.0
  max_ns = max(
      _merge_intervals(intervals) for intervals in intervals_by_device.values()
  )
  return float(max_ns) / _NS_PER_SECOND if max_ns > 0 else -1.0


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
    raise ValueError(f"Unsupported torch dtype: {dtype}")
  return _TORCH_DTYPE_MAP[dtype]


class TorchDeviceOps:
  """DeviceOps for the torch framework

  On construction it materialises the torch device/dtype from the
  Target and validates the declared device count against the real host.
  """

  def __init__(
      self,
      target: target_lib.Target,
  ) -> None:
    self.target = target

    self.device = self._materialise_device()
    self.dtype = get_torch_dtype(self.target.dtype)
    self._cupti_teardown_deferred = False

    # In distributed mode, each worker process only sees its single assigned
    # addressable device (device_count() == 1), so skip the host-level check.
    if not torch.distributed.is_initialized():
      self._validate_device_count()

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
      raise DeviceCountMismatch(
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
      raise ValueError(
          f"The step returned no {device_label} tensors, so its success can't"
          f" be verified: {reason}. Return the step's {device_label} outputs"
          " (e.g. the logits or the loss) from the step function. Got:"
          f" {type(out).__name__}."
      )
    if self.target.device_kind == target_lib.DeviceKind.TPU:
      device_utils.synchronize("tpu", tensors)

  def reset_peak_memory(self) -> None:
    """Reset the peak-memory counter."""
    if self.target.device_kind != target_lib.DeviceKind.CPU:
      torch.accelerator.synchronize()
      torch.accelerator.reset_peak_memory_stats(self.device)

  def release_cached_memory(self) -> None:
    """Releases the device memory that the allocator caches but doesn't use."""
    if self.target.device_kind != target_lib.DeviceKind.CPU:
      torch.accelerator.synchronize()
      torch.accelerator.empty_cache()

  def peak_memory_mb(self) -> float:
    """Peak device memory in MB since the last reset."""
    if self.target.device_kind == target_lib.DeviceKind.CPU:
      return 0.0
    return torch.accelerator.max_memory_allocated(self.device) / _MB

  def allocated_memory_mb(self) -> float | None:
    """Current allocated device memory in MB, or None on CPU."""
    if self.target.device_kind == target_lib.DeviceKind.CPU:
      return None
    torch.accelerator.synchronize()
    return torch.accelerator.memory_allocated(self.device) / _MB

  def get_device_time(self, session_id: str | None = None) -> float:
    """Total active device time in seconds across profiling steps from XSpace."""
    if not session_id:
      return -1.0
    try:
      client = xprof_adapter.XprofAnalysisClient()
      return device_utils.get_max_total_device_time(session_id, client)
    except Exception:  # pylint: disable=broad-except
      return -1.0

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

  @contextlib.contextmanager
  def event_device_time_session(self) -> Iterator[None]:
    """Scopes consecutive `measure_step_device_time` calls for one case.

    If the loop exits early after an intermediate step deferred CUPTI teardown
    (for example, `post_warmup_hook()` or a recompile check raises), triggers
    teardown once so CUPTI callbacks do not leak to later in-process CUDA cases.
    """
    self._cupti_teardown_deferred = False
    try:
      yield
    finally:
      if self._cupti_teardown_deferred:
        self._cupti_teardown_deferred = False
        env = os.environ  # PY_ENVIRON_OK=Kineto reads TEARDOWN_CUPTI via getenv
        if env.get("TEARDOWN_CUPTI") == "1":
          try:
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            ):
              pass
          except Exception:  # pylint: disable=broad-exception-caught
            logging.warning(
                "Best-effort CUPTI teardown failed during early session exit.",
                exc_info=True,
            )

  def measure_step_device_time(
      self, step_fn: Callable[[], Any], *, final_step: bool = True
  ) -> float:
    """Executes one step and returns its active device time in seconds, or -1.0.

    Args:
      step_fn: Callable executing one benchmark step.
      final_step: Whether this is the last event-timed step of the current case.
        When False on CUDA, `TEARDOWN_CUPTI` is temporarily suppressed on normal
        profile exit so Kineto's async teardown thread cannot race with the next
        step's profiler entry.
    """
    if not self.supports_event_device_time():
      out = step_fn()
      self.await_result(out)
      self.check_result(out)
      return -1.0
    self.await_result(None)
    # Kineto's TEARDOWN_CUPTI=1 spawns an unsynchronized detached thread on
    # profile exit. Suppress teardown on normal exit of intermediate steps so it
    # cannot race with the next step's profile entry, while keeping
    # TEARDOWN_CUPTI=1 across __enter__() so lazy CUPTI callback re-init runs.
    env = os.environ  # PY_ENVIRON_OK=Kineto reads TEARDOWN_CUPTI via getenv
    suppressed = False
    try:
      with torch.profiler.profile(
          activities=[torch.profiler.ProfilerActivity.CUDA],
          record_shapes=False,
      ) as prof:
        # Entering the profiler guarantees __exit__ runs; clear any deferred
        # teardown flag unless this step also suppresses teardown below.
        self._cupti_teardown_deferred = False
        out = step_fn()
        self.await_result(out)
        if not final_step and env.get("TEARDOWN_CUPTI") == "1":
          env["TEARDOWN_CUPTI"] = "0"
          suppressed = True
          self._cupti_teardown_deferred = True
    finally:
      if suppressed:
        env["TEARDOWN_CUPTI"] = "1"
    self.check_result(out)
    return _cuda_device_time_from_profile(prof)

  def agree_on_step_count(self, steps: int) -> int:
    """Returns the largest step count proposed by the benchmark's processes.

    The processes of a distributed benchmark must run the same number of steps,
    as each step runs collectives across them.

    Args:
      steps: The step count that this process proposes.
    """
    if not torch.distributed.is_initialized():
      return steps
    # int32, as TorchTPU's all_reduce only sums and averages 64-bit integers.
    proposal = torch.tensor([steps], dtype=torch.int32, device=self.device)
    torch.distributed.all_reduce(proposal, op=torch.distributed.ReduceOp.MAX)
    return int(proposal.item())

  def host_barrier(self) -> None:
    """Blocks on the host until all distributed ranks reach this point.

    Every rank must call `host_barrier()` the same number of times per
    process-group store lifecycle.
    """
    if not torch.distributed.is_initialized():
      return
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

  def compile_count(self) -> int:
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
