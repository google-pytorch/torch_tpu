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

"""Utilities for measuring a torch step function."""

from collections.abc import Callable, Iterator, Sequence
import contextlib
import dataclasses
import gc
import math
import resource
import time

from absl import logging
import numpy as np
from perflab.core import config as config_lib
from perflab.core import device_ops as device_ops_lib
from perflab.core import metrics
from perflab.core import step_lib

_SYNC_WINDOW_PEAK_MEMORY_KEY = "sync_window_peak_device_memory_mb"
_ALLOCATED_MEMORY_DRIFT_KEY = "allocated_memory_drift_mb"
# Windows of up to this many timed steps log every step time at the default
# verbosity.
_MAX_LOGGED_TIMINGS = 50


def _do_post_warmup(config: config_lib.MeasureConfig) -> bool:
  return config.post_warmup_steps > 0


# Used to disable some of the checks if the user
# just wants a single warmup run.
def _is_warmup_only(config: config_lib.MeasureConfig) -> bool:
  return (
      config.min_warmup_steps == 1
      and config.post_warmup_steps == 0
      and config.max_warmup_steps == 1
  )


class PostWarmupRecompileError(AssertionError):
  """Raised when a recompilation happens during the post warmup loop."""


class _ProfilingTime:
  """Accumulates the wall time spent only on profiling.

  measure() leaves it out of the e2e wall time, so that runs with and without
  xprof report comparable wall times.
  """

  def __init__(self) -> None:
    self.seconds = 0.0


@contextlib.contextmanager
def gc_disabled() -> Iterator[None]:
  """Disable cyclic GC for the duration of the block, restoring prior state on exit.

  Cyclic collection landing mid-loop adds a latency spike to measurements. This
  defers
  the garbage collection to outside the measurement loop. Refcounting still runs
  inside the block, so acyclic garbage is still freed.

  NOTE: this does not call gc.collect(). The pre-timing collect must happen
  before
  the peak-memory reset, which is outside this scope of this context manager.
  """
  was_enabled = gc.isenabled()
  gc.disable()
  try:
    yield
  finally:
    if was_enabled:
      gc.enable()


def _get_warmup_overhead(
    warmup_seconds: float, num_warmup_steps: int, warm_step_seconds: float
) -> float:
  """Returns the extra time that the warmup steps took over warm steps.

  Args:
    warmup_seconds: The total time of the warmup steps.
    num_warmup_steps: The number of warmup steps.
    warm_step_seconds: The time of a warm step.

  Returns:
    The warmup overhead in seconds, at least 0: a warmup can only add time,
    so a negative difference is noise in the estimate of a warm step.
  """
  return max(0.0, warmup_seconds - warm_step_seconds * num_warmup_steps)


def _warmup_run(
    step: step_lib.Step,
    backend: device_ops_lib.Backend,
    config: config_lib.MeasureConfig,
    *,
    name: str,
    profiling_time: _ProfilingTime | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> tuple[metrics.WarmupRunResult, float]:
  """Runs the step until compilation count stabilizes across ranks."""
  timings = np.zeros(config.max_warmup_steps, dtype=np.float64)
  compile_count = np.zeros(config.max_warmup_steps, dtype=np.int64)
  num_warmup_steps = None

  # gc is explicitly disabled below to prevent GC pauses from affecting the
  # warmup measurements. Collect garbage once before the warmup loop.
  gc.collect()
  # As in `_post_warmup_run`, the first agreement compiles its collective (on
  # TPU), so run one before the compile counts that the loop compares. It also
  # aligns the processes, so the first step's time leaves out their setup skew.
  backend.coordinator.all_max(0)

  warmup_cm: contextlib.AbstractContextManager[
      device_ops_lib.WarmupTrace | None
  ] = (
      backend.tracer.capture_warmup(clock)
      if backend.tracer is not None
      else contextlib.nullcontext()
  )

  with gc_disabled(), warmup_cm as warmup_trace:
    # The first step is timed from before materialize(): the compilation
    # belongs to it whether a step compiles on the first call or ahead of
    # it during materialization (e.g. the single-trace training stepper).
    start_time = clock()
    step.materialize()
    for step_idx in range(config.max_warmup_steps):
      if step_idx > 0:
        start_time = clock()
      out = step.run()
      backend.sync.await_result(out)
      timings[step_idx] = clock() - start_time
      # Outside the timed region: fail instead of timing a failed step.
      backend.sync.check_result(out)
      del out
      # E.g. reset kv cache to its post-prefill state.
      step.reset()
      compile_count[step_idx] = (
          backend.compile_counter.count()
          if backend.compile_counter is not None
          else 0
      )

      # SPMD invariant: the short-circuited `step_idx > 0 and step_idx >= MIN - 1`
      # depends only on `step_idx` and `config`, so every process reaches the
      # agreement at the same steps. Never put a process-local condition
      # before it.
      if (
          step_idx > 0
          and step_idx >= config.min_warmup_steps - 1
          and _all_processes_agree(
              backend.coordinator,
              bool(compile_count[step_idx] == compile_count[step_idx - 1]),
          )
      ):
        num_warmup_steps = step_idx + 1
        break

  if profiling_time is not None and warmup_trace is not None:
    profiling_time.seconds += warmup_trace.overhead_seconds

  if num_warmup_steps is None:
    if _is_warmup_only(config):
      num_warmup_steps = 1
    else:
      raise RuntimeError(  # RAW_RAISE_OK=benchmark
          "Benchmark function compilations have not stabilized after"
          f" {config.max_warmup_steps} warmup runs."
      )

  logging.info("Warmup Timings for %s: %s", name, timings)
  logging.info("Warmup compile counts for %s: %s", name, compile_count)
  warmup_session_xprof_url = (
      warmup_trace.url if warmup_trace is not None else None
  )

  warmup_seconds = float(np.sum(timings[:num_warmup_steps]))
  if _is_warmup_only(config):
    warmup_overhead_seconds = float(timings[0])
  else:
    # The last warmup step stands in for a warm step until `measure()` has
    # timed the post-warmup steps.
    warmup_overhead_seconds = _get_warmup_overhead(
        warmup_seconds, num_warmup_steps, float(timings[num_warmup_steps - 1])
    )
  return (
      metrics.WarmupRunResult(
          num_warmup_steps=num_warmup_steps,
          first_step_time_seconds=float(timings[0]),
          warmup_overhead_seconds=warmup_overhead_seconds,
          warmup_session_xprof_url=warmup_session_xprof_url,
      ),
      warmup_seconds,
  )


def _timings_summary(timings: np.ndarray) -> str:
  """Returns the count, total and distribution of step times, in seconds."""
  p10, median, p90 = np.percentile(timings, [10, 50, 90])
  return (
      f"count={timings.size} total={np.sum(timings):.6g}"
      f" mean={np.mean(timings):.6g} median={median:.6g}"
      f" min={np.min(timings):.6g} p10={p10:.6g} p90={p90:.6g}"
      f" max={np.max(timings):.6g}"
  )


def _all_processes_agree(
    coordinator: device_ops_lib.Coordinator, value: bool
) -> bool:
  """Returns whether `value` is True in every process of the benchmark."""
  return coordinator.all_max(0 if value else 1) == 0


def _run_timed_window(
    run_steps: Callable[[int], Sequence[float]],
    coordinator: device_ops_lib.Coordinator,
    config: config_lib.MeasureConfig,
    *,
    initial_steps: int | None = None,
) -> np.ndarray:
  """Runs timed steps until the window is long enough, and returns their times.

  The window runs at least `config.post_warmup_steps` steps, and continues until
  their times add up to `config.post_warmup_min_seconds`, up to
  `config.post_warmup_max_steps` steps. A few fast steps would otherwise make a
  short and noisy window, and miss slower steady states such as a GPU clocking
  down under sustained load.

  The steps run in rounds: the first round runs `initial_steps` steps, and each
  further round runs as many more as the mean step time so far predicts are
  needed to reach `config.post_warmup_min_seconds`. The ranks of a distributed
  benchmark agree on the total step count of every round via
  `coordinator.all_max()`, including the first, so every rank executes the same
  steps in lockstep.

  Args:
    run_steps: Runs the given number of steps and returns the wall time of each,
      in seconds.
    coordinator: Cross-rank coordinator used to agree on each round's step
      count.
    config: Measurement step-count and window-duration bounds.
    initial_steps: Optional first-round step count, clamped between
      `config.post_warmup_steps` and `config.post_warmup_max_steps`. Defaults to
      `config.post_warmup_steps`.
  """
  min_steps = config.post_warmup_steps
  max_steps = max(min_steps, config.post_warmup_max_steps)
  target_steps = min_steps
  if initial_steps is not None:
    target_steps = min(max_steps, max(min_steps, initial_steps))
  timings: list[float] = []
  while True:
    target_steps = coordinator.all_max(target_steps)
    if target_steps <= len(timings):
      return np.array(timings, dtype=np.float64)
    timings.extend(run_steps(target_steps - len(timings)))
    timed_seconds = math.fsum(timings)
    target_steps = len(timings)
    if timed_seconds < config.post_warmup_min_seconds:
      mean_step_seconds = max(timed_seconds / len(timings), 1e-9)
      target_steps = min(
          max_steps,
          max(
              len(timings) + 1,
              math.ceil(config.post_warmup_min_seconds / mean_step_seconds),
          ),
      )


def _release_device_memory(memory: device_ops_lib.Memory | None) -> None:
  """Frees what a failed step left behind."""
  gc.collect()
  if memory is not None:
    memory.release_cached()


def _run_pipelined_window(
    step: step_lib.Step,
    backend: device_ops_lib.Backend,
    config: config_lib.MeasureConfig,
    *,
    expected_compile_count: int | None,
    synchronized_step_seconds: float,
    clock: Callable[[], float],
) -> tuple[float, int]:
  """Times steps dispatched back to back and returns `(mean_seconds, count)`.

  Unlike the synchronized steps, which each wait for their result, pipelined
  steps are dispatched without waiting so the host enqueues subsequent steps
  while the device executes earlier ones, matching a training or serving loop.
  Each round waits only for its final step's result. Each step's output is
  released before the next step is dispatched so at most one output is live at a
  time, matching synchronized memory behavior. Its work is launched first via
  `backend.sync.launch_result()` so deferred-execution backends do not drop
  unread outputs.

  The window grows in rank-agreed rounds (see `_run_timed_window`) until elapsed
  time reaches `config.post_warmup_min_seconds`. The first round is sized from
  `synchronized_step_seconds` so steps that pipelining does not speed up finish
  in a single round.
  """

  def run_steps(steps: int) -> list[float]:
    out = None
    # Start from an idle device, so that no earlier work is timed.
    backend.sync.await_result(None)
    start_time = clock()
    for _ in range(steps):
      # Release the previous step's output first: holding it while the next
      # step allocates its own would double the peak memory of the outputs.
      out = None
      out = step.run()
      backend.sync.launch_result(out)
      step.reset()
    backend.sync.await_result(out)
    elapsed = clock() - start_time
    backend.sync.check_result(out)
    del out
    _check_no_recompile(
        backend.compile_counter,
        expected_compile_count,
        "the pipelined post warmup steps",
    )
    return [elapsed / steps] * steps

  initial_steps = None
  if synchronized_step_seconds > 0:
    initial_steps = math.ceil(
        config.post_warmup_min_seconds / synchronized_step_seconds
    )
  timings = _run_timed_window(
      run_steps, backend.coordinator, config, initial_steps=initial_steps
  )
  if not timings.size:
    return 0.0, 0
  return float(np.mean(timings)), int(timings.size)


def _check_no_recompile(
    compile_counter: device_ops_lib.CompileCounter | None,
    expected_compile_count: int | None,
    phase: str = "the post warmup loop",
) -> None:
  """Raises `PostWarmupRecompileError` if `compile_counter.count()` changed."""
  if compile_counter is None or expected_compile_count is None:
    return
  step_compile_count = compile_counter.count()
  if step_compile_count != expected_compile_count:
    raise PostWarmupRecompileError(  # RAW_RAISE_OK=benchmark
        f"Recompilation happened inside {phase}. Expected"
        f" {expected_compile_count}, got {step_compile_count}"
    )


def _run_single_step(
    step: step_lib.Step,
    backend: device_ops_lib.Backend,
    *,
    expected_compile_count: int | None,
    clock: Callable[[], float],
    run_reset: bool = True,
    step_context: contextlib.AbstractContextManager[None] | None = None,
    phase: str = "the post warmup loop",
) -> float:
  """Runs one synchronized step and returns its wall time in seconds."""
  active_context: contextlib.AbstractContextManager[None] = (
      step_context if step_context is not None else contextlib.nullcontext()
  )
  with active_context:
    start_time = clock()
    out = step.run()
    backend.sync.await_result(out)
    elapsed = clock() - start_time
  # Outside the timed region: fail instead of timing a failed step.
  backend.sync.check_result(out)
  del out
  if run_reset:
    step.reset()
  _check_no_recompile(backend.compile_counter, expected_compile_count, phase)
  return elapsed


def _measure_sync_step_time(
    step: step_lib.Step,
    backend: device_ops_lib.Backend,
    config: config_lib.MeasureConfig,
    *,
    name: str,
    expected_compile_count: int | None,
    clock: Callable[[], float],
) -> tuple[float, int, dict[str, float]]:
  """Measures median synchronized step latency and timed-window diagnostics."""
  # gc is explicitly disabled below to prevent GC pauses from affecting the
  # measurements. Collect garbage and reset peak memory once before the window.
  gc.collect()
  if backend.memory is not None:
    backend.memory.reset_peak()
    alloc_before = backend.memory.allocated_mb()
  else:
    alloc_before = None
  with gc_disabled():
    for _ in range(config.post_warmup_untimed_steps):
      _run_single_step(
          step,
          backend,
          expected_compile_count=expected_compile_count,
          clock=clock,
      )
    ru_nivcsw_before = resource.getrusage(resource.RUSAGE_SELF).ru_nivcsw
    timings = _run_timed_window(
        lambda steps: [
            _run_single_step(
                step,
                backend,
                expected_compile_count=expected_compile_count,
                clock=clock,
            )
            for _ in range(steps)
        ],
        backend.coordinator,
        config,
    )
    ru_nivcsw_after = resource.getrusage(resource.RUSAGE_SELF).ru_nivcsw

  sync_window_peak_mb = (
      backend.memory.peak_mb() if backend.memory is not None else None
  )
  gc.collect()
  alloc_after = (
      backend.memory.allocated_mb() if backend.memory is not None else None
  )

  if not timings.size:
    return 0.0, 0, {}

  logging.info(
      "Post Warmup Timings summary for %s: %s", name, _timings_summary(timings)
  )
  # Log lines are truncated past a few KB, so long windows only log every step
  # time at a higher verbosity.
  if timings.size <= _MAX_LOGGED_TIMINGS:
    logging.info("Post Warmup Timings for %s: %s", name, timings)
  else:
    logging.vlog(
        1,
        "Post Warmup Timings for %s: %s",
        name,
        " ".join(f"{t:.6g}" for t in timings),
    )

  median_step_time = float(np.median(timings))
  p10, p90 = np.percentile(timings, [10, 90])
  diagnostics = {
      "post_warmup_step_time_mean_seconds": float(np.mean(timings)),
      "post_warmup_step_time_p10_seconds": float(p10),
      "post_warmup_step_time_p90_seconds": float(p90),
      "post_warmup_step_time_max_seconds": float(np.max(timings)),
      "ru_nivcsw": float(ru_nivcsw_after - ru_nivcsw_before),
  }
  if sync_window_peak_mb is not None:
    diagnostics[_SYNC_WINDOW_PEAK_MEMORY_KEY] = float(sync_window_peak_mb)
  if alloc_before is not None and alloc_after is not None:
    diagnostics[_ALLOCATED_MEMORY_DRIFT_KEY] = float(alloc_after - alloc_before)
  return median_step_time, int(timings.size), diagnostics


def _measure_peak_memory(
    step: step_lib.Step,
    backend: device_ops_lib.Backend,
    config: config_lib.MeasureConfig,
    *,
    expected_compile_count: int | None,
    num_synchronized_steps: int,
    clock: Callable[[], float],
) -> float | None:
  """Measures steady-state single-step peak device memory across isolated steps."""
  memory = backend.memory
  assert memory is not None
  probe_steps = (
      1
      if num_synchronized_steps <= config.peak_memory_short_window_max_steps
      else config.peak_memory_probe_steps
  )
  probe_peaks: list[float | None] = []
  for probe_idx in range(probe_steps):
    # _measure_sync_step_time already collected garbage right before returning,
    # so skip a back-to-back collection before the first probe step.
    if probe_idx > 0:
      gc.collect()
    memory.reset_peak()
    with gc_disabled():
      _run_single_step(
          step,
          backend,
          expected_compile_count=expected_compile_count,
          clock=clock,
          run_reset=False,
          phase="the peak-memory probe",
      )
    probe_peaks.append(memory.peak_mb())
    step.reset()
    _check_no_recompile(
        backend.compile_counter,
        expected_compile_count,
        "the peak-memory probe",
    )
  if not probe_peaks or any(p is None for p in probe_peaks):
    return None
  return float(np.median(np.asarray(probe_peaks, dtype=np.float64)))


def _measure_pipelined_step_time(
    step: step_lib.Step,
    backend: device_ops_lib.Backend,
    config: config_lib.MeasureConfig,
    *,
    name: str,
    expected_compile_count: int | None,
    synchronized_step_seconds: float,
    num_synchronized_steps: int,
    clock: Callable[[], float],
) -> tuple[float | None, int]:
  """Measures back-to-back pipelined step time, or (None, 0) if skipped/OOM."""
  if (
      not config.pipelined_steps
      or not step.supports_pipelining
      or num_synchronized_steps <= 0
  ):
    return None, 0
  # Best effort: the synchronized results stand even if the pipelined steps
  # run out of memory, e.g. because the device's runtime keeps more steps'
  # buffers in flight.
  try:
    with gc_disabled():
      pipelined_step_time, num_pipelined_steps = _run_pipelined_window(
          step,
          backend,
          config,
          expected_compile_count=expected_compile_count,
          synchronized_step_seconds=synchronized_step_seconds,
          clock=clock,
      )
  except Exception as e:  # pylint: disable=broad-except
    if not backend.sync.is_out_of_memory(e):
      raise
    logging.warning(
        "Pipelined post warmup steps for %s ran out of memory; not"
        " reporting the pipelined step time nor the throughput: %s",
        name,
        e,
    )
    del e
    _release_device_memory(backend.memory)
    return None, 0

  # Only the whole pipelined window is timed, not its steps.
  logging.info(
      "Post Warmup pipelined step time for %s: %.6gs over %d steps in"
      " %.6gs (synchronized: %.6gs)",
      name,
      pipelined_step_time,
      num_pipelined_steps,
      pipelined_step_time * num_pipelined_steps,
      synchronized_step_seconds,
  )
  return pipelined_step_time, num_pipelined_steps


def _measure_device_time(
    step: step_lib.Step,
    backend: device_ops_lib.Backend,
    config: config_lib.MeasureConfig,
    *,
    name: str,
    expected_compile_count: int | None,
    profiling_time: _ProfilingTime | None,
    clock: Callable[[], float],
) -> device_ops_lib.DeviceTimeResult:
  """Measures post-warmup device time via `backend.device_time` in lockstep."""
  num_steps = config.device_time_steps
  if num_steps <= 0:
    return device_ops_lib.DeviceTimeResult()

  step_timings = np.zeros(num_steps, dtype=np.float64)
  session: device_ops_lib.DeviceTimeSession | None = None
  session_cm: contextlib.AbstractContextManager[
      device_ops_lib.DeviceTimeSession | None
  ] = (
      backend.device_time.session(num_steps, clock=clock)
      if backend.device_time is not None
      else contextlib.nullcontext()
  )
  profiling_start_time = clock()
  with gc_disabled():
    with session_cm as session:
      # Align all ranks to host barrier-RPC granularity before each profiled
      # step (both after rank 0 starts profiling and after rank 0's slower
      # Python-traced post-step work) without dispatching a TPU collective into
      # the trace.
      for step_idx in range(num_steps):
        backend.coordinator.host_barrier()
        step_cm: contextlib.AbstractContextManager[None] = (
            session.step(step_idx)
            if session is not None
            else contextlib.nullcontext()
        )
        step_timings[step_idx] = _run_single_step(
            step,
            backend,
            expected_compile_count=expected_compile_count,
            clock=clock,
            run_reset=(step_idx < num_steps - 1),
            step_context=step_cm,
        )
    step.reset()
    _check_no_recompile(backend.compile_counter, expected_compile_count)
  if profiling_time is not None:
    profiling_time.seconds += clock() - profiling_start_time

  result = (
      session.result()
      if session is not None
      else device_ops_lib.DeviceTimeResult()
  )
  logging.info("Post Warmup Device Timings for %s: %s", name, step_timings)
  return result


def _post_warmup_run(
    step: step_lib.Step,
    backend: device_ops_lib.Backend,
    config: config_lib.MeasureConfig,
    *,
    name: str,
    profiling_time: _ProfilingTime | None = None,
    clock: Callable[[], float] = time.perf_counter,
) -> metrics.PostWarmupRunResult:
  """Executes the post-warmup measurement phases in strict isolation.

  Runs four sequential post-warmup phases after warmup completes:
    - Synchronized latency window (`_measure_sync_step_time`): untimed
      cache-warming steps followed by synchronized timed steps (median latency)
      and window diagnostics.
    - Isolated peak-memory probe (`_measure_peak_memory`): executed strictly
      before pipelined steps, reading `backend.memory.peak_mb()` before
      `step.reset()`.
    - Pipelined throughput window (`_measure_pipelined_step_time`): back-to-back
      steps for steppers with `step.supports_pipelining`.
    - Device-time probe loop (`_measure_device_time`): per-step active device
      time excluded from `e2e_wall_time_seconds`, with host-only rank barriers
      before every profiled step (or lockstep non-capturing steps when
      `backend.device_time` is `None`).
  """
  # The first agreement on a step count compiles its collective (on TPU), so
  # run one before reading the compile count that the steps must not change.
  backend.coordinator.all_max(config.post_warmup_steps)

  compile_count_before = (
      backend.compile_counter.count()
      if backend.compile_counter is not None
      else None
  )

  sync_step_time, num_sync_steps, diagnostics = _measure_sync_step_time(
      step,
      backend,
      config,
      name=name,
      expected_compile_count=compile_count_before,
      clock=clock,
  )

  # Keep existing probe gating (ignoring `memory.can_reset_peak`) so TorchAX
  # step counts remain unchanged until the isolated can_reset_peak change lands.
  if (
      backend.memory is not None
      and config.peak_memory_probe_steps > 0
      and num_sync_steps > 0
      and _ALLOCATED_MEMORY_DRIFT_KEY in diagnostics
  ):
    memory_usage = _measure_peak_memory(
        step,
        backend,
        config,
        expected_compile_count=compile_count_before,
        num_synchronized_steps=num_sync_steps,
        clock=clock,
    )
  else:
    memory_usage = diagnostics.get(_SYNC_WINDOW_PEAK_MEMORY_KEY)

  pipelined_step_time, num_pipelined_steps = _measure_pipelined_step_time(
      step,
      backend,
      config,
      name=name,
      expected_compile_count=compile_count_before,
      synchronized_step_seconds=sync_step_time,
      num_synchronized_steps=num_sync_steps,
      clock=clock,
  )

  if pipelined_step_time is not None and pipelined_step_time > 0:
    throughput_step_time = pipelined_step_time
  elif step.supports_pipelining:
    throughput_step_time = None
  elif num_sync_steps > 0:
    throughput_step_time = sync_step_time
  else:
    throughput_step_time = None

  device_time_result = _measure_device_time(
      step,
      backend,
      config,
      name=name,
      expected_compile_count=compile_count_before,
      profiling_time=profiling_time,
      clock=clock,
  )

  return metrics.PostWarmupRunResult(
      post_warmup_step_time_seconds=sync_step_time,
      num_post_warmup_steps=num_sync_steps,
      pipelined_step_time_seconds=pipelined_step_time,
      num_pipelined_steps=num_pipelined_steps,
      throughput_step_time_seconds=throughput_step_time,
      peak_device_memory_mb=memory_usage,
      post_warmup_run_session_xprof_url=device_time_result.trace_url,
      average_post_warmup_device_time_seconds=(
          device_time_result.average_seconds
      ),
      diagnostics=diagnostics or None,
  )


def measure(
    step: step_lib.Step,
    backend: device_ops_lib.Backend,
    config: config_lib.MeasureConfig,
    *,
    name: str,
    clock: Callable[[], float] = time.perf_counter,
) -> metrics.PerformanceMetrics:
  """Warms up and measures `step` using the capabilities in `backend`.

  Args:
    step: The benchmark step lifecycle object to measure.
    backend: Composable backend capability bundle.
    config: Measurement step counts and window limits. Must agree across ranks.
    name: Benchmark name used in log messages.
    clock: Monotonic clock in seconds.

  Returns:
    The measured metrics, excluding profiling overhead from
    `e2e_wall_time_seconds`.
  """
  result_kwargs = {}
  profiling_time = _ProfilingTime()
  start_time = clock()

  step.prepare()

  # Collect once, then freeze the survivors (the model, its inputs, the
  # imported modules, ...). They live through the measurement, and leaving
  # them out of the later collections keeps the post-warmup collection from
  # traversing the whole heap.
  gc.collect()
  gc.freeze()
  try:
    warmup, warmup_seconds = _warmup_run(
        step,
        backend,
        config,
        name=name,
        profiling_time=profiling_time,
        clock=clock,
    )
    result_kwargs |= dataclasses.asdict(warmup)

    if _do_post_warmup(config):
      post_warmup = _post_warmup_run(
          step,
          backend,
          config,
          name=name,
          profiling_time=profiling_time,
          clock=clock,
      )
      result_kwargs |= dataclasses.asdict(post_warmup)
      if post_warmup.num_post_warmup_steps > 0:
        result_kwargs["warmup_overhead_seconds"] = _get_warmup_overhead(
            warmup_seconds,
            warmup.num_warmup_steps,
            post_warmup.post_warmup_step_time_seconds,
        )
  finally:
    gc.unfreeze()

  return metrics.PerformanceMetrics(
      e2e_wall_time_seconds=(clock() - start_time - profiling_time.seconds),
      **result_kwargs,
  )
