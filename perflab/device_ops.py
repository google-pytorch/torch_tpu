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

"""Backend capability protocols for per-device and per-framework primitives.

Everything backend-specific is funnelled through `Backend` and its narrow
capability protocols so measuring utilities stay free of framework imports.
"""

from collections.abc import Callable
import contextlib
import dataclasses
from typing import Any, Protocol

_OUT_OF_MEMORY_MESSAGES = ("resource_exhausted", "out of memory")
_MAX_EXCEPTION_CHAIN = 16


def is_out_of_memory_message(error: BaseException) -> bool:
  """Returns whether `error` or its exception chain carries an OOM message."""
  seen: set[int] = set()
  current: BaseException | None = error
  while current is not None and len(seen) < _MAX_EXCEPTION_CHAIN:
    if id(current) in seen:
      break
    seen.add(id(current))
    message = str(current).lower()
    if any(needle in message for needle in _OUT_OF_MEMORY_MESSAGES):
      return True
    current = current.__cause__ or current.__context__
  return False


class Sync(Protocol):
  """Device synchronization, launch, result verification, and OOM predicate."""

  def await_result(self, out: Any) -> None:
    """Blocks until the work that produced `out` has actually completed.

    Takes the step output so backends can synchronize either at device level
    (e.g. `torch.accelerator.synchronize()`, ignoring `out`) or at value level
    (e.g. `jax.block_until_ready(out)`, blocking on every future reachable from
    `out`).
    """
    ...

  def launch_result(self, out: Any) -> None:
    """Starts the work that produced `out` without waiting for completion.

    Called on every pipelined step's output before releasing it so backends
    that defer execution until consumption (such as TorchTPU's `eager_optimized`
    mode) still execute each pipelined step. Eager-dispatch backends may
    implement this as a no-op.
    """
    ...

  def check_result(self, out: Any) -> None:
    """Raises if the asynchronous work that produced `out` failed.

    Called after `await_result` outside the timed region so backends whose
    device barrier does not surface asynchronous failures (e.g. HBM OOMs that
    only mark output tensors as failed) still report errors before a step is
    counted. Backends whose `await_result` already raises may implement this as
    a no-op.
    """
    ...

  def is_out_of_memory(self, exc: BaseException) -> bool:
    """Returns whether `exc` represents a device out-of-memory failure."""
    ...


class Coordinator(Protocol):
  """Cross-rank coordination injected explicitly by the caller/executor."""

  def all_max(self, value: int) -> int:
    """Returns the maximum `value` across all participating ranks.

    Used so distributed ranks agree on step counts derived from local timings
    before executing collective steps. Single-process backends return `value`.
    """
    ...

  def host_barrier(self) -> None:
    """Blocks on the host until all participating ranks reach this barrier.

    Must synchronize purely on the host (e.g. via `torch.distributed`'s store)
    without dispatching device collectives, so `measure()` can align ranks
    inside an active profiler session without injecting extra XLA modules.
    Every rank must invoke `host_barrier()` the same number of times per
    process-group store lifecycle. Single-process backends implement a no-op.
    """
    ...


class SingleProcessCoordinator:
  """No-op `Coordinator` for single-process benchmark execution."""

  def all_max(self, value: int) -> int:
    return value

  def host_barrier(self) -> None:
    pass


class Memory(Protocol):
  """Device memory accounting and peak-reset capability.

  `peak_mb()` and `allocated_mb()` return `float | None` until unavailable
  backends (e.g. CPU) omit `Backend.memory` in a follow-up behavior change.
  """

  @property
  def can_reset_peak(self) -> bool:
    """Whether `reset_peak()` reliably clears the device peak-memory counter."""
    ...

  def reset_peak(self) -> None:
    """Resets the peak-memory counter."""
    ...

  def peak_mb(self) -> float | None:
    """Returns peak device memory in MB since the last reset, or None."""
    ...

  def allocated_mb(self) -> float | None:
    """Returns live allocated device memory in MB, or None if unsupported.

    Callers invoke this only after synchronizing pending device work so
    post-step drift checks observe a quiescent device. Whether this returns
    `None` must depend only on the backend and device kind so all ranks of a
    distributed benchmark agree on support.
    """
    ...

  def release_cached(self) -> None:
    """Releases cached unused device memory (e.g. after pipelined OOM)."""
    ...


class CompileCounter(Protocol):
  """Monotonic compilation counter across cache clears."""

  def count(self) -> int:
    """Returns the monotonic count of compilations performed in this process."""
    ...


@dataclasses.dataclass
class WarmupTrace:
  """Per-invocation warmup trace URL and profiler start/stop wall overhead.

  Attributes:
    url: Captured warmup profile URL, or None if tracing was disabled or did not
      produce a session ID.
    overhead_seconds: Wall-clock time spent starting and stopping the profiler
      session, subtracted from reported warmup overhead.
  """

  url: str | None = None
  overhead_seconds: float = 0.0


class Tracer(Protocol):
  """Captures a fresh `WarmupTrace` for one warmup invocation."""

  def capture_warmup(
      self, clock: Callable[[], float]
  ) -> contextlib.AbstractContextManager[WarmupTrace]:
    """Enters a warmup profiling window and yields a per-invocation trace.

    Callers read `WarmupTrace.url` and `WarmupTrace.overhead_seconds` after the
    context exits.
    """
    ...


@dataclasses.dataclass(frozen=True)
class DeviceTimeResult:
  """Average per-step active device time and optional profile URL.

  Attributes:
    average_seconds: Mean per-step active device execution time in seconds, or
      None when device timing was unavailable or produced no valid samples.
    trace_url: Profile URL for the post-warmup profiling session, or None when
      no trace was uploaded.
  """

  average_seconds: float | None = None
  trace_url: str | None = None


class DeviceTimeSession(Protocol):
  """Active profiling window over the post-warmup device-time steps."""

  def step(self, step_index: int) -> contextlib.AbstractContextManager[None]:
    """Wraps execution of post-warmup profiled step `step_index`."""
    ...

  def result(self) -> DeviceTimeResult:
    """Returns the measured device time after the `session()` context exits."""
    ...


class DeviceTimeProbe(Protocol):
  """Factory for per-measurement post-warmup device-time profiling sessions."""

  def session(
      self, num_steps: int, *, clock: Callable[[], float]
  ) -> contextlib.AbstractContextManager[DeviceTimeSession]:
    """Enters a device-time profiling session covering `num_steps` steps."""
    ...


@dataclasses.dataclass(frozen=True)
class Backend:
  """Composable capability bundle consumed by `measure()`.

  Attributes:
    sync: Required device synchronization, launch, failure-check, and OOM
      detection primitives.
    coordinator: Required cross-rank step-count agreement and host-only barrier.
      Single-process runs supply `SingleProcessCoordinator`.
    memory: Optional device memory accounting and cache-release capability. When
      `None`, `measure()` omits peak-memory reporting, memory-drift diagnostics,
      and the isolated peak-memory probe phase.
    compile_counter: Optional monotonic compilation counter. When `None`, warmup
      runs for `MeasureConfig.min_warmup_steps` without stability checks and
      post-warmup recompilation assertions are skipped.
    tracer: Optional warmup profiler. When `None`, warmup executes without
      capturing a warmup trace or subtracting profiler overhead.
    device_time: Optional post-warmup device-time probe. When `None`,
      `measure()` still executes `MeasureConfig.device_time_steps` synchronized
      steps (with per-step `coordinator.host_barrier()` calls) without starting
      a profiler session, keeping non-capturing ranks of a distributed run in
      collective lockstep with rank 0.
  """

  sync: Sync
  coordinator: Coordinator
  memory: Memory | None = None
  compile_counter: CompileCounter | None = None
  tracer: Tracer | None = None
  device_time: DeviceTimeProbe | None = None
