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

"""Warmup tracers and post-warmup device-time probes for perflab."""

import collections
from collections.abc import Callable, Iterator, Mapping, Sequence
import contextlib
import random
import time
from typing import Any
import urllib.parse

from absl import logging
from torch_tpu._internal.benchmarks import xprof_adapter
from perflab.core import device_ops as device_ops_lib

_NS_PER_SECOND = 1e9

# This limit is enough to measure two steps for fsdp benchmark which is
# currently the longest running benchmark. Without the limit, the
# process uploading profile can fail health checks and die.
_PROFILE_MAX_BYTES = 500 * 1024 * 1024  # 500 MB


def _session_id_from_url(url: str | None) -> str | None:
  """Extracts the `session_id` query parameter from an xprof URL."""
  if not url:
    return None
  parsed = urllib.parse.urlparse(url)
  session_ids = urllib.parse.parse_qs(parsed.query).get("session_id")
  if session_ids:
    return session_ids[0]
  # Some xprof URLs carry the id as the final path segment.
  tail = parsed.path.rstrip("/").rsplit("/", 1)[-1]
  return tail or None


# xprof derives the user-visible session id from the request's session id,
# generating a random one only when the caller leaves it unset. Left unset,
# benchmarks that run under one test target end up sharing a session, so their
# XProf links all point at the same merged page. Supplying our own id per
# session keeps each benchmark's profile separate.
_MAX_UINT64 = (1 << 64) - 1


def _new_xprof_session_id() -> int:
  """Returns an id that is unique across benchmarks, processes, and hosts."""
  return random.SystemRandom().randrange(1, _MAX_UINT64)


# External background profilers or concurrent profiling sessions may collect
# traces for up to 10 seconds while holding the process-wide
# tsl::profiler::ProfilerLock. Retrying with a fresh XprofSession instance
# allows the benchmark to wait out any transient lock contention and still
# capture its own XSpace, device time, and XProf URL.
#
# The retry is a single, late attempt rather than frequent polling: xprof's
# start_session holds the GIL while it waits for the session manager's mutex,
# and an external session holds that mutex while it stops the Python tracer,
# which needs the GIL. Sleeping releases the GIL so the external session can
# finish.
# TODO(b/571245040): Poll again once start_session releases the GIL.
_XPROF_START_MAX_ATTEMPTS = 2
_XPROF_START_RETRY_DELAY_SECONDS = 30.0
_ANOTHER_SESSION_ACTIVE_ERROR = "Another profiling session active"


class XprofContext:
  """Context manager for in-process XProf sessions that logs the session URL.

  Attributes:
    name: Label used in logs for this profiling phase.
    enable_xprof: Whether XProf tracing is enabled for this context.
    trace_only_host: Whether to collect host traces without device traces.
    clock: Monotonic clock used to measure profiler start/stop overhead.
    session: Active `xprof_adapter.XprofSession`, or `None` when inactive.
    session_id: Uploaded XProf session identifier, or `None` if unavailable.
    xspace: Captured serialized XSpace proto bytes, or `None` if unavailable.
    overhead_seconds: Elapsed wall time spent starting and stopping XProf.
  """

  def __init__(
      self,
      *,
      name: str,
      enable_xprof: bool,
      trace_only_host: bool = False,
      clock: Callable[[], float] = time.perf_counter,
  ):
    """Initializes the XProf context.

    Args:
      name: Label identifying this profiling phase in log output.
      enable_xprof: Whether to start an XProf session on enter.
      trace_only_host: If `True`, captures host-only traces (used for warmup).
      clock: Monotonic timer function used to account for profiler overhead.
    """
    self.name = name
    self.enable_xprof = enable_xprof
    self.trace_only_host = trace_only_host
    self.clock = clock
    self.session = None
    self.session_id = None
    self.xspace = None
    self.overhead_seconds = 0.0

  def _start_session(
      self,
      *,
      host_trace_level: int,
      enable_python_tracer: bool,
      kwargs: Mapping[str, str],
  ):
    """Creates and starts a new XprofSession."""
    session = xprof_adapter.XprofSession()
    try:
      session.start_session(
          host_trace_level=host_trace_level,
          enable_python_tracer=enable_python_tracer,
          host_cpu_profile=True,
          response_max_bytes=_PROFILE_MAX_BYTES,
          session_id=_new_xprof_session_id(),
          **kwargs,
      )
    except TypeError:
      logging.warning(
          "xprof start_session does not accept session_id; xprof links may"
          " be shared between benchmarks.",
          exc_info=True,
      )
      session.start_session(
          host_trace_level=host_trace_level,
          enable_python_tracer=enable_python_tracer,
          host_cpu_profile=True,
          response_max_bytes=_PROFILE_MAX_BYTES,
          **kwargs,
      )
    return session

  def __enter__(self):
    self.session = None
    self.session_id = None
    self.xspace = None
    self.overhead_seconds = 0.0
    if self.enable_xprof:
      start_time = self.clock()
      kwargs = {}
      host_trace_level = 3
      enable_python_tracer = True
      if self.trace_only_host:
        kwargs["trace_mode"] = "TRACE_ONLY_HOST"
        host_trace_level = 1
        enable_python_tracer = False
      for attempt in range(1, _XPROF_START_MAX_ATTEMPTS + 1):
        try:
          self.session = self._start_session(
              host_trace_level=host_trace_level,
              enable_python_tracer=enable_python_tracer,
              kwargs=kwargs,
          )
          break
        except Exception as e:  # pylint: disable=broad-except
          if (
              _ANOTHER_SESSION_ACTIVE_ERROR not in str(e)
              or attempt == _XPROF_START_MAX_ATTEMPTS
          ):
            raise
          logging.warning(
              "xprof session for %s blocked by another active profiling"
              " session (attempt %d/%d); retrying in %.1fs: %s",
              self.name,
              attempt,
              _XPROF_START_MAX_ATTEMPTS,
              _XPROF_START_RETRY_DELAY_SECONDS,
              e,
          )
          time.sleep(_XPROF_START_RETRY_DELAY_SECONDS)
      self.overhead_seconds += self.clock() - start_time
    return self

  def __exit__(self, exc_type, exc_val, exc_tb):
    if not self.session:
      return

    start_time = self.clock()
    try:
      xspace, url = self.session.end_session_and_get_xspace_and_url()
      self.xspace = xspace
      self.session_id = _session_id_from_url(url)
    except (AttributeError, TypeError, ValueError):
      logging.warning(
          "end_session_and_get_xspace_and_url unavailable; falling back to"
          " session id only for %s. Device time will be reported as"
          " unavailable rather than risking another benchmark's value.",
          self.name,
          exc_info=True,
      )
      self.session_id = self.session.end_session_and_get_session_id()
    self.overhead_seconds += self.clock() - start_time

    logging.info(
        "%s xprof URL: http://xprof/?session_id=%s",
        self.name,
        self.session_id,
    )


class XprofWarmupTracer:
  """Host-only XProf warmup tracer emitting a fresh `WarmupTrace` per call."""

  @contextlib.contextmanager
  def capture_warmup(
      self, clock: Callable[[], float]
  ) -> Iterator[device_ops_lib.WarmupTrace]:
    """Starts a host-only XProf warmup session and populates `WarmupTrace`.

    Args:
      clock: Monotonic timer used to record XProf start/stop overhead.

    Yields:
      A `WarmupTrace` whose `overhead_seconds` and `url` are populated on exit.
    """
    trace = device_ops_lib.WarmupTrace()
    ctx = XprofContext(
        name="warmup_run",
        enable_xprof=True,
        trace_only_host=True,
        clock=clock,
    )
    try:
      with ctx:
        yield trace
    finally:
      trace.overhead_seconds = ctx.overhead_seconds
      if ctx.session_id:
        trace.url = f"http://xprof/?session_id={ctx.session_id}"


class _XProfSession:

  def __init__(
      self,
      ctx: XprofContext,
      num_steps: int,
      parse_xspace: Callable[[Any, int | None], float] | None,
  ) -> None:
    self._ctx = ctx
    self._num_steps = num_steps
    self._parse_xspace = parse_xspace

  def step(self, step_index: int) -> contextlib.AbstractContextManager[None]:
    return xprof_adapter.TraceMe("post_warmup_step", step_num=step_index)

  def result(self) -> device_ops_lib.DeviceTimeResult:
    trace_url = (
        f"http://xprof/?session_id={self._ctx.session_id}"
        if self._ctx.session_id
        else None
    )
    avg_seconds = None
    if (
        self._ctx.xspace is not None
        and self._num_steps > 0
        and self._parse_xspace is not None
    ):
      total = self._parse_xspace(self._ctx.xspace, self._num_steps)
      if total != -1.0:
        avg_seconds = total / self._num_steps
    return device_ops_lib.DeviceTimeResult(
        average_seconds=avg_seconds, trace_url=trace_url
    )


class XProfProbe:
  """Post-warmup device-time probe backed by an in-process XProf session."""

  def __init__(
      self,
      parse_xspace: Callable[[Any, int | None], float] | None = None,
  ) -> None:
    """Initializes the XProf device-time probe.

    Args:
      parse_xspace: Optional callback `(xspace, num_steps) -> total_seconds`
        extracting aggregate device time from captured XSpace bytes.
    """
    self._parse_xspace = parse_xspace

  @contextlib.contextmanager
  def session(
      self, num_steps: int, *, clock: Callable[[], float]
  ) -> Iterator[device_ops_lib.DeviceTimeSession]:
    """Opens an XProf capture session spanning `num_steps` post-warmup steps.

    Args:
      num_steps: Number of profiled steps expected inside the session.
      clock: Monotonic timer passed to `XprofContext`.

    Yields:
      A `DeviceTimeSession` providing per-step TraceMe scopes and final timing.
    """
    ctx = XprofContext(
        name="post_warmup_run",
        enable_xprof=True,
        trace_only_host=False,
        clock=clock,
    )
    with ctx:
      yield _XProfSession(ctx, num_steps, self._parse_xspace)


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


def cuda_device_time_from_profile(prof: Any) -> float:
  """Computes active CUDA device time in seconds from a torch.profiler run.

  Sums the union of CUDA device execution intervals (excluding pre-launch CPU
  overhead and inter-kernel host idle gaps) per GPU device and returns the max
  across devices, or -1.0 if no CUDA execution events were captured.
  """
  import torch  # pylint: disable=g-import-not-at-top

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


class _CudaKinetoSession:

  def __init__(self, sync: device_ops_lib.Sync, num_steps: int) -> None:
    self._sync = sync
    self._num_steps = num_steps
    self._timings: list[float] = []

  @contextlib.contextmanager
  def step(self, step_index: int) -> Iterator[None]:
    del step_index
    import torch  # pylint: disable=g-import-not-at-top

    # Drain prior device work before entering Kineto so idle setup matches the
    # legacy CUDA loop without injecting an extra sync into TPU XProf runs.
    self._sync.await_result(None)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
        record_shapes=False,
    ) as prof:
      yield
    self._timings.append(cuda_device_time_from_profile(prof))

  def result(self) -> device_ops_lib.DeviceTimeResult:
    if (
        self._num_steps > 0
        and len(self._timings) == self._num_steps
        and all(t >= 0.0 for t in self._timings)
    ):
      return device_ops_lib.DeviceTimeResult(
          average_seconds=sum(self._timings) / self._num_steps,
          trace_url=None,
      )
    return device_ops_lib.DeviceTimeResult()


class CudaKinetoProbe:
  """Post-warmup per-step CUDA active device-time probe via Kineto."""

  def __init__(self, sync: device_ops_lib.Sync) -> None:
    """Initializes the CUDA Kineto probe.

    Args:
      sync: Device synchronization helper used to drain GPU queues between
        profiled steps.
    """
    self._sync = sync

  @contextlib.contextmanager
  def session(
      self, num_steps: int, *, clock: Callable[[], float]
  ) -> Iterator[device_ops_lib.DeviceTimeSession]:
    """Opens a Kineto profiling session over `num_steps` post-warmup steps.

    Args:
      num_steps: Number of steps to profile inside the session.
      clock: Unused monotonic timer kept for `DeviceTimeProbe` parity.

    Yields:
      A `DeviceTimeSession` measuring active CUDA kernel duration per step.
    """
    del clock
    yield _CudaKinetoSession(self._sync, num_steps)
