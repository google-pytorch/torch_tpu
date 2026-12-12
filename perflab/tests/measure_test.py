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

"""Tests for measure()."""

import ast
import contextlib
import dataclasses
import gc
import inspect
import resource
import threading
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import torch
from perflab import device_utils
from perflab.core import config as config_lib
from perflab.core import device_ops as device_ops_lib
from perflab.core import metrics as metrics_lib
from perflab.core import result as result_lib
from perflab.core import step_lib
from perflab.core import workload as workload_lib
from perflab.frameworks import probes as probes_lib
from perflab.measure import measure as measure_lib
from perflab.tests import fakes
from tests import seed_test_utils

_ONE_MS_IN_PS = 10**9
_CONTENDED = "UNAVAILABLE: Another profiling session active."


def _make_config(
    *,
    steps: int = 10,
    min_warmup: int = 10,
    max_warmup: int | None = None,
    xprof_steps: int = 0,
    min_seconds: float = 0.0,
    max_steps: int = 2000,
    pipelined: bool = True,
    untimed_steps: int = 0,
    probe_steps: int = 0,
) -> config_lib.MeasureConfig:
  return config_lib.MeasureConfig(
      min_warmup_steps=min_warmup,
      max_warmup_steps=(
          max_warmup if max_warmup is not None else min_warmup + 10
      ),
      post_warmup_steps=steps,
      post_warmup_min_seconds=min_seconds,
      post_warmup_max_steps=max_steps,
      pipelined_steps=pipelined,
      device_time_steps=xprof_steps,
      post_warmup_untimed_steps=untimed_steps,
      peak_memory_probe_steps=probe_steps,
  )


def _run_measure(
    step,
    ops,
    steps,
    min_warmup,
    max_warmup=None,
    xprof_steps=None,
    name="test",
    enable_xprof=False,
    clock=None,
    min_seconds=0.0,
    max_steps=None,
    pipelined=True,
    untimed_steps=0,
    probe_steps=0,
    capture_xprof=None,
) -> metrics_lib.PerformanceMetrics:
  capture = enable_xprof and capture_xprof is not False
  uses_event_probe = isinstance(ops, _EventTimingOps)
  if isinstance(ops, device_ops_lib.Backend):
    backend = ops
  elif uses_event_probe:
    backend = ops.to_backend(
        tracer=probes_lib.XprofWarmupTracer() if capture else None
    )
  elif capture:
    probe = (
        ops.make_xprof_probe()
        if isinstance(ops, XspaceDeviceTimeOps)
        else probes_lib.XProfProbe()
    )
    backend = ops.to_backend(
        tracer=probes_lib.XprofWarmupTracer(), device_time=probe
    )
  else:
    backend = ops.to_backend(device_time=None)
  requested_steps = 2 if xprof_steps is None else xprof_steps
  device_time_steps = (
      requested_steps if (uses_event_probe or enable_xprof) else 0
  )
  config = _make_config(
      steps=steps,
      min_warmup=min_warmup,
      max_warmup=max_warmup,
      xprof_steps=device_time_steps,
      min_seconds=min_seconds,
      max_steps=2000 if max_steps is None else max_steps,
      pipelined=pipelined,
      untimed_steps=untimed_steps,
      probe_steps=probe_steps,
  )
  return measure_lib.measure(
      step,
      backend,
      config,
      name=name,
      clock=clock or fakes.FakeClock(),
  )


class XspaceDeviceTimeOps(fakes.RecordingBackend):
  """RecordingBackend that parses device time from a real XSpace."""

  def make_xprof_probe(self) -> probes_lib.XProfProbe:
    return probes_lib.XProfProbe(
        lambda xspace, expected_steps: (
            device_utils.get_total_device_time_from_xspace(
                xspace, expected_steps=expected_steps
            )
        )
    )

  def to_backend(self, **kwargs):
    kwargs.setdefault("device_time", self.make_xprof_probe())
    return super().to_backend(**kwargs)


class _FakeEventProbe:
  """Fake `DeviceTimeProbe` returning scripted per-step durations."""

  def __init__(self, timings):
    self._timings = list(timings)

  @contextlib.contextmanager
  def session(self, num_steps, *, clock):
    del clock
    recorded = []
    timings = self._timings

    class _Session:

      @contextlib.contextmanager
      def step(self, step_index):
        del step_index
        yield
        recorded.append(timings.pop(0) if timings else 0.010)

      def result(self):
        if (
            num_steps > 0
            and len(recorded) == num_steps
            and all(t >= 0.0 for t in recorded)
        ):
          return device_ops_lib.DeviceTimeResult(
              average_seconds=sum(recorded) / num_steps,
              trace_url=None,
          )
        return device_ops_lib.DeviceTimeResult()

    yield _Session()


class _EventTimingOps(fakes.RecordingBackend):
  """RecordingBackend that simulates event-timed step device time, as on CUDA."""

  def __init__(
      self, timings=(), recompile_on_calls=None, fail_check_on_calls=None
  ):
    super().__init__(
        recompile_on_calls=recompile_on_calls,
        fail_check_on_calls=fail_check_on_calls,
    )
    self._probe = _FakeEventProbe(timings)

  def to_backend(self, **kwargs):
    kwargs.setdefault("device_time", self._probe)
    return super().to_backend(**kwargs)


class _EventLoggingXprofSession(fakes.FakeXprofSession):
  """FakeXprofSession that logs when it starts and ends to `events`."""

  def __init__(self, events, label, **kwargs):
    super().__init__(session_id=f"{label}_id", **kwargs)
    self._events = events
    self._label = label

  def start_session(self, **kwargs):
    super().start_session(**kwargs)
    self._events.append(f"{self._label}_xprof_start")

  def end_session_and_get_xspace_and_url(self):
    self._events.append(f"{self._label}_xprof_end")
    return super().end_session_and_get_xspace_and_url()


class _XprofTestCase(seed_test_utils.RepeatableTest):
  """Base class that swaps the XProf profiler for stateful fakes."""

  def install_xprof(
      self, factory: fakes.FakeXprofSessionFactory
  ) -> fakes.FakeXprofSessionFactory:
    # TODO(wan): revisit DECISION (b/568592811): the profiler boundary is
    # swapped at `xprof_adapter.XprofSession` rather than through a new
    # `session_factory=` parameter threaded through measure() and XprofContext.
    self.enter_context(
        mock.patch.object(probes_lib.xprof_adapter, "XprofSession", factory)
    )
    return factory

  def install_sleep(self) -> fakes.FakeClock:
    clock = fakes.FakeClock()
    self.enter_context(mock.patch.object(probes_lib.time, "sleep", clock.sleep))
    return clock


class MeasureGcTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self.assertTrue(gc.isenabled(), "test precondition: GC starts enabled")
    self.addCleanup(gc.enable)

  def test_disabled_inside_restored_after(self):
    self.assertTrue(gc.isenabled())
    with measure_lib.gc_disabled():
      self.assertFalse(gc.isenabled())
    self.assertTrue(gc.isenabled())

  def test_restored_on_exception(self):
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=benchmark
      with measure_lib.gc_disabled():
        self.assertFalse(gc.isenabled())
        raise RuntimeError("boom")
    self.assertTrue(gc.isenabled(), "must restore even when the block raises")

  def test_prior_disabled_state_honoured(self):
    """If GC was already off on entry, leave it off -- don't blindly enable."""
    gc.disable()
    try:
      with measure_lib.gc_disabled():
        self.assertFalse(gc.isenabled())
      self.assertFalse(
          gc.isenabled(), "must not enable GC that was off on entry"
      )
    finally:
      gc.enable()

  def test_gc_disabled_during_timed_loop(self):
    ops = fakes.RecordingBackend()
    seen = []

    class GcTestStep(fakes.CountingStep):

      def run(self):
        seen.append(gc.isenabled())
        return super().run()

    _run_measure(GcTestStep(), ops, steps=3, min_warmup=2)
    # GC is off during both warmup and post warmup loops.
    self.assertEqual(seen[:2], [False, False])
    self.assertEqual(seen[2:], [False, False, False])

  def test_gc_reenabled_after_normal_run(self):
    _run_measure(
        fakes.CountingStep(), fakes.RecordingBackend(), steps=2, min_warmup=2
    )
    self.assertTrue(gc.isenabled())

  def test_gc_reenabled_when_step_raises(self):
    # 2 warmup, then explode on 1st timed step
    step = fakes.CountingStep(raise_at=3)
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=benchmark
      _run_measure(step, fakes.RecordingBackend(), steps=3, min_warmup=2)
    self.assertTrue(gc.isenabled(), "GC must be restored even on failure")


class MeasureGcFreezeTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self.assertEqual(gc.get_freeze_count(), 0, "precondition: nothing frozen")
    self.addCleanup(gc.unfreeze)

  def test_heap_frozen_during_measure_and_unfrozen_after(self):
    freeze_counts = []

    class FreezeTrackingStep(fakes.CountingStep):

      def run(self):
        freeze_counts.append(gc.get_freeze_count())
        return super().run()

    _run_measure(
        FreezeTrackingStep(), fakes.RecordingBackend(), steps=2, min_warmup=2
    )

    self.assertLen(freeze_counts, 4)
    self.assertTrue(all(count > 0 for count in freeze_counts))
    self.assertEqual(gc.get_freeze_count(), 0)

  def test_heap_unfrozen_when_step_raises(self):
    step = fakes.CountingStep(raise_at=3)
    with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=benchmark
      _run_measure(step, fakes.RecordingBackend(), steps=3, min_warmup=2)
    self.assertEqual(gc.get_freeze_count(), 0)


class MeasureUntimedStepsTest(seed_test_utils.RepeatableTest):

  def _measure(self, step_seconds, untimed_steps, steps=3, ops=None):
    clock = fakes.FakeClock()
    step = fakes.CountingStep(clock=clock, step_seconds=step_seconds)
    m = _run_measure(
        step,
        ops or fakes.RecordingBackend(),
        steps=steps,
        min_warmup=2,
        clock=clock,
        untimed_steps=untimed_steps,
    )
    return step, m

  def test_runs_fixed_untimed_steps_whatever_their_timings(self):
    # The same steps whether the steps settle at once, later or never.
    for step_seconds in (
        [10.0, 1.0],
        [10.0, 1.0, 3.0, 2.0, 1.0],
        [10.0, 1.0, 8.0, 4.0, 2.0, 1.0, 0.5, 0.25, 0.1, 0.05],
    ):
      with self.subTest(step_seconds=step_seconds):
        step, _ = self._measure(step_seconds, untimed_steps=4)
        self.assertEqual(step.calls, 2 + 4 + 3)

  def test_untimed_steps_are_not_timed(self):
    # Warmup: 10, 1. Untimed: 3, 2. Timed: 1, 1, 1.
    _, m = self._measure([10.0, 1.0, 3.0, 2.0, 1.0], untimed_steps=2)
    self.assertEqual(m.post_warmup_step_time_seconds, 1.0)

  def test_peak_reset_happens_before_untimed_steps(self):
    ops = fakes.RecordingBackend()
    self._measure([10.0, 1.0], untimed_steps=4, steps=2, ops=ops)
    # 2 warmup steps, then the reset, then 4 untimed and 2 timed steps.
    reset_at = ops.events.index("reset")
    self.assertEqual(ops.events[:reset_at].count("await"), 2)
    self.assertEqual(ops.events[reset_at:].count("await"), 6)


class MeasurePeakMemoryProbeTest(_XprofTestCase):

  def setUp(self):
    super().setUp()
    self.addCleanup(gc.enable)
    self.addCleanup(gc.unfreeze)

  def _measure_with_probe(
      self,
      step,
      ops,
      *,
      probe_steps=5,
      steps=16,
      pipelined=False,
      xprof_steps=0,
      enable_xprof=False,
      min_seconds=0.0,
  ):
    clock = step.clock or fakes.FakeClock()
    return _run_measure(
        step,
        ops,
        steps=steps,
        min_warmup=2,
        xprof_steps=xprof_steps,
        enable_xprof=enable_xprof,
        clock=clock,
        min_seconds=min_seconds,
        pipelined=pipelined,
        probe_steps=probe_steps,
    )

  def test_long_sync_window_reports_median_across_five_probe_steps(self):
    # Keyed by reset_count (1 = sync window, 2..6 = 5 isolated probe steps) so
    # extra reads never fail with StopIteration.
    peaks_by_reset = {
        1: 9800.0,  # Sync-window max inflated by a host preemption stall.
        4: 7500.0,  # Single-step outlier inside the 5-step probe window.
    }

    class ProbePeakOps(fakes.RecordingBackend):

      def __init__(self):
        super().__init__(allocated_mb=100.0)

      def peak_mb(self):
        return peaks_by_reset.get(self.reset_count, 3100.0)

    step = fakes.CountingStep()
    m = self._measure_with_probe(step, ProbePeakOps(), probe_steps=5, steps=16)

    self.assertEqual(step.calls, 2 + 16 + 5)
    self.assertEqual(m.peak_device_memory_mb, 3100.0)
    self.assertEqual(m.diagnostics["sync_window_peak_device_memory_mb"], 9800.0)
    metric_map = m.metric_map()
    self.assertEqual(metric_map["peak_device_memory_mb"], 3100.0)
    self.assertNotIn("sync_window_peak_device_memory_mb", metric_map)

  def test_short_sync_window_runs_single_isolated_probe_step(self):
    class ShortWindowOps(fakes.RecordingBackend):

      def __init__(self):
        super().__init__(allocated_mb=100.0)

      def peak_mb(self):
        return 9800.0 if self.reset_count == 1 else 3100.0

    step = fakes.CountingStep()
    m = self._measure_with_probe(
        step, ShortWindowOps(), probe_steps=5, steps=10
    )

    # Short windows (<= 15 timed steps) run 1 isolated step instead of 5.
    self.assertEqual(step.calls, 2 + 10 + 1)
    self.assertEqual(m.peak_device_memory_mb, 3100.0)
    self.assertEqual(m.diagnostics["sync_window_peak_device_memory_mb"], 9800.0)

  def test_skips_probe_steps_when_allocated_memory_unsupported(self):
    # CPU TorchDeviceOps returns peak_memory_mb() == 0.0 and
    # allocated_memory_mb() is None.
    step = fakes.CountingStep()
    ops = fakes.RecordingBackend(peak_mb=0.0, allocated_mb=None)

    m = self._measure_with_probe(step, ops, probe_steps=5, steps=16)

    self.assertEqual(step.calls, 2 + 16)
    self.assertEqual(m.peak_device_memory_mb, 0.0)
    self.assertNotIn("allocated_memory_drift_mb", m.diagnostics)

  def test_gc_order_and_allocated_memory_drift_in_diagnostics_only(self):
    events = []
    probe_gc_enabled = []

    class GcCheckingStep(fakes.CountingStep):

      def run(self):
        # Calls 1..2 are warmup, 3..18 are sync, 19..23 are the 5 probe steps.
        if self.calls >= 18:
          probe_gc_enabled.append(gc.isenabled())
        events.append("step")
        return super().run()

    step = GcCheckingStep()

    class DriftOps(fakes.RecordingBackend):

      def __init__(self):
        super().__init__(peak_mb=2048.0)

      def reset_peak(self):
        super().reset_peak()
        events.append("reset")

      def allocated_mb(self):
        events.append("alloc")
        # Before the timed window (only the 2 warmup steps ran): 1024.0 MB;
        # after the timed window: 1040.5 MB.
        return 1024.0 if step.calls <= 2 else 1040.5

    real_collect = gc.collect

    def tracking_collect(*args, **kwargs):
      events.append("gc_collect")
      return real_collect(*args, **kwargs)

    with mock.patch.object(measure_lib.gc, "collect", tracking_collect):
      m = self._measure_with_probe(step, DriftOps(), probe_steps=5, steps=16)

    self.assertAlmostEqual(m.diagnostics["allocated_memory_drift_mb"], 16.5)
    self.assertNotIn("allocated_memory_drift_mb", m.metric_map())
    # GC must be disabled inside all 5 probe steps.
    self.assertEqual(probe_gc_enabled, [False] * 5)
    # After the timed window: gc_collect runs before alloc_after, probe step 1
    # reuses that collection (no back-to-back gc_collect), and probe steps 2..5
    # each run gc_collect before reset_peak_memory().
    second_alloc_idx = [i for i, ev in enumerate(events) if ev == "alloc"][1]
    self.assertEqual(events[second_alloc_idx - 1], "gc_collect")
    self.assertEqual(
        events[second_alloc_idx + 1 :],
        ["reset", "step"] + ["gc_collect", "reset", "step"] * 4,
    )

  def test_post_warmup_hook_runs_after_peak_read_and_before_next_reset(self):
    events = []

    class DecodeLikeStep(fakes.CountingStep):
      """Simulates DecodeStepper whose post_warmup_hook rewinds KV cache."""

      def __init__(self):
        super().__init__()
        self.cache_dirty = False
        self.hook_transient_mb = 0.0

      def run(self):
        if self.cache_dirty:
          raise AssertionError("step ran before post_warmup_hook rewound cache")
        self.cache_dirty = True
        events.append("step")
        return super().run()

      def reset(self):
        super().reset()
        self.cache_dirty = False
        # Eager cache zeroing/cloning allocates transient buffers that must not
        # inflate the step peak read before the hook, and must be cleared by the
        # next probe step's reset_peak_memory().
        self.hook_transient_mb = 900.0
        events.append("hook")

    step = DecodeLikeStep()

    class HookSensitiveOps(fakes.RecordingBackend):

      def __init__(self):
        super().__init__(allocated_mb=100.0)

      def reset_peak(self):
        super().reset_peak()
        step.hook_transient_mb = 0.0
        events.append("reset")

      def await_result(self, out):
        super().await_result(out)
        events.append("await")

      def check_result(self, out):
        super().check_result(out)
        events.append("check")

      def peak_mb(self):
        events.append("peak")
        return 512.0 + step.hook_transient_mb

    m = self._measure_with_probe(
        step, HookSensitiveOps(), probe_steps=5, steps=16
    )

    self.assertEqual(m.peak_device_memory_mb, 512.0)
    self.assertFalse(step.cache_dirty)
    # After the sync-window peak read ("peak" #1), the 5 probe iterations must
    # each follow: reset -> step -> await -> check -> peak -> hook.
    first_sync_peak_idx = events.index("peak")
    self.assertEqual(
        events[first_sync_peak_idx + 1 :],
        ["reset", "step", "await", "check", "peak", "hook"] * 5,
    )

  def test_probe_runs_strictly_before_pipelined_steps(self):
    events = []
    step = PipelinedStep(fakes.FakeClock(), [10.0, 1.0], events)

    class OrderOps(EventOps):

      def __init__(self):
        super().__init__(events, allocated_mb=100.0)

      def reset_peak(self):
        super().reset_peak()
        events.append("reset")

      def peak_mb(self):
        events.append("peak")
        # If pipelined steps ran before the probe, step.calls would exceed
        # 2 warmup + 16 sync + 5 probe = 23.
        return 400.0 if step.calls <= 23 else 9999.0

    m = self._measure_with_probe(
        step, OrderOps(), probe_steps=5, steps=16, pipelined=True
    )

    self.assertEqual(m.peak_device_memory_mb, 400.0)
    self.assertEqual(step.calls, 2 + 16 + 5 + 16)
    last_probe_peak_idx = len(events) - 1 - events[::-1].index("peak")
    first_pipelined_step_idx = events.index("step out-24")
    self.assertLess(last_probe_peak_idx, first_pipelined_step_idx)

  def test_probe_recompile_raises_for_step_and_post_warmup_hook(self):
    # 2 warmup + 10 sync = 12 awaits; 13th await is inside the probe step.
    ops = fakes.RecordingBackend(
        peak_mb=256.0, allocated_mb=100.0, recompile_on_calls={13}
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        measure_lib.PostWarmupRecompileError, "peak-memory probe"
    ):
      self._measure_with_probe(
          fakes.CountingStep(), ops, probe_steps=5, steps=10
      )
    self.assertTrue(gc.isenabled())

    hook_ops = fakes.RecordingBackend(peak_mb=256.0, allocated_mb=100.0)

    class RecompilingHookStep(fakes.CountingStep):

      def reset(self):
        super().reset()
        if self.calls == 13:
          hook_ops._recompiles += 1  # pylint: disable=protected-access

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        measure_lib.PostWarmupRecompileError, "peak-memory probe"
    ):
      self._measure_with_probe(
          RecompilingHookStep(), hook_ops, probe_steps=5, steps=10
      )
    self.assertTrue(gc.isenabled())

  def test_mixed_none_probe_reads_keep_lockstep_and_return_none(self):
    class MixedNonePeakOps(fakes.RecordingBackend):

      def __init__(self):
        super().__init__(allocated_mb=100.0)

      def peak_mb(self):
        # Reset 3 (2nd probe step) returns None; others return 512.0.
        return None if self.reset_count == 3 else 512.0

    step = fakes.CountingStep()
    m = self._measure_with_probe(
        step, MixedNonePeakOps(), probe_steps=5, steps=16
    )

    # All 5 probe steps still run so SPMD ranks never diverge on collectives.
    self.assertEqual(step.calls, 2 + 16 + 5)
    self.assertIsNone(m.peak_device_memory_mb)

  def test_two_ranks_run_agreed_probe_steps_in_lockstep(self):
    agreement = _ThreadedAgreement(num_processes=2)
    step_barrier = threading.Barrier(2, timeout=5.0)

    class BarrierStep(fakes.CountingStep):

      def run(self):
        step_barrier.wait()
        return super().run()

    # Rank 0 takes 0.2s/step (10 steps = 2.0s >= 1.6s, so alone it would stop at
    # 10 <= 15 and run 1 probe step); rank 1 takes 0.1s/step (proposes 16 > 15).
    # Agreement produces 16 sync steps on both ranks, so both run 5 probe steps.
    clocks = [fakes.FakeClock(), fakes.FakeClock()]
    steps = [
        BarrierStep(clock=clocks[0], step_seconds=0.2),
        BarrierStep(clock=clocks[1], step_seconds=0.1),
    ]
    ops = [
        _ThreadedAgreeingOps(
            agreement, process=0, peak_mb=512.0, allocated_mb=100.0
        ),
        _ThreadedAgreeingOps(
            agreement, process=1, peak_mb=512.0, allocated_mb=100.0
        ),
    ]
    errors = []

    config = _make_config(
        min_warmup=2,
        max_warmup=12,
        steps=10,
        min_seconds=1.6,
        pipelined=False,
        xprof_steps=0,
        probe_steps=5,
    )

    def run_rank(rank: int) -> None:
      try:
        measure_lib.measure(
            steps[rank],
            ops[rank].to_backend(),
            config,
            name="test",
            clock=clocks[rank],
        )
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        errors.append((rank, exc))

    threads = [
        threading.Thread(target=run_rank, args=(r,), daemon=True)
        for r in range(2)
    ]
    for t in threads:
      t.start()
    for t in threads:
      t.join(timeout=5.0)
      self.assertFalse(t.is_alive())
    self.assertEmpty(errors)
    self.assertEqual(steps[0].calls, 2 + 16 + 5)
    self.assertEqual(steps[1].calls, 2 + 16 + 5)

  def test_end_to_end_with_probe_pipelining_and_xprof(self):
    xspace = fakes.make_xspace(
        {"/device:TPU:0": [20 * _ONE_MS_IN_PS, 20 * _ONE_MS_IN_PS]}
    )
    self.install_xprof(
        fakes.FakeXprofSessionFactory(
            fakes.FakeXprofSession(session_id="warmup_e2e"),
            fakes.FakeXprofSession(session_id="post_warmup_e2e", xspace=xspace),
        )
    )
    clock = fakes.FakeClock()
    step = PipelinedStep(clock, [10.0, 1.0])
    ops = XspaceDeviceTimeOps(peak_mb=512.0, allocated_mb=256.0)

    m = self._measure_with_probe(
        step,
        ops,
        probe_steps=5,
        steps=16,
        pipelined=True,
        xprof_steps=2,
        enable_xprof=True,
    )

    # 2 warmup + 16 sync + 5 probe + 16 pipelined + 2 xprof = 41 steps.
    self.assertEqual(step.calls, 41)
    self.assertEqual(m.peak_device_memory_mb, 512.0)
    self.assertEqual(m.pipelined_step_time_seconds, 1.0)
    self.assertAlmostEqual(m.average_post_warmup_device_time_seconds, 0.02)
    self.assertEqual(
        m.post_warmup_run_session_xprof_url,
        "http://xprof/?session_id=post_warmup_e2e",
    )
    self.assertEqual(m.diagnostics["sync_window_peak_device_memory_mb"], 512.0)
    self.assertEqual(m.diagnostics["allocated_memory_drift_mb"], 0.0)


class AgreeingOps(fakes.RecordingBackend):
  """DeviceOps of a process whose other process proposes more steps once.

  The other process proposes `other_process_extra_steps` more steps for the
  `extra_on_proposal`-th post-warmup timed-window proposal: the first is the
  first round of the timed window, the second is the second round, and so on.
  """

  def __init__(self, other_process_extra_steps, extra_on_proposal=2):
    super().__init__()
    self.proposals = []
    self._extra = other_process_extra_steps
    self._extra_on_proposal = extra_on_proposal

  def all_max(self, steps):
    # Agree with the warmup agreements, which come before the post-warmup peak
    # memory reset; only post-warmup proposals are recorded.
    if "reset" not in self.events:
      return steps
    self.proposals.append(steps)
    if len(self.proposals) == self._extra_on_proposal:
      return steps + self._extra
    return steps


class MeasureWindowTest(seed_test_utils.RepeatableTest):

  def _measure(self, step_seconds, steps, min_seconds, max_steps, ops=None):
    clock = fakes.FakeClock()
    step = fakes.CountingStep(
        clock=clock, step_seconds=[10.0] + list(step_seconds)
    )
    m = _run_measure(
        step,
        ops or fakes.RecordingBackend(),
        steps=steps,
        min_warmup=2,
        min_seconds=min_seconds,
        max_steps=max_steps,
        clock=clock,
    )
    return step, m

  def test_fixed_steps_when_long_enough(self):
    step, m = self._measure([1.0], steps=3, min_seconds=2.0, max_steps=100)
    self.assertEqual(step.calls, 2 + 3)
    self.assertEqual(m.num_post_warmup_steps, 3)
    self.assertEqual(m.post_warmup_step_time_seconds, 1.0)

  def test_extends_until_min_seconds(self):
    step, m = self._measure([0.125], steps=3, min_seconds=2.0, max_steps=100)
    self.assertEqual(m.num_post_warmup_steps, 16)
    self.assertEqual(step.calls, 2 + 16)
    self.assertEqual(m.post_warmup_step_time_seconds, 0.125)

  def test_extends_again_when_steps_speed_up(self):
    step, m = self._measure(
        [1.0, 1.0, 1.0, 0.25], steps=2, min_seconds=3.0, max_steps=100
    )
    self.assertEqual(m.num_post_warmup_steps, 6)
    self.assertEqual(m.post_warmup_step_time_seconds, 0.25)
    self.assertEqual(m.diagnostics["post_warmup_step_time_mean_seconds"], 0.5)

  def test_capped_at_max_steps(self):
    step, m = self._measure([0.001], steps=3, min_seconds=2.0, max_steps=50)
    self.assertEqual(m.num_post_warmup_steps, 50)

  def test_min_steps_win_over_max_steps(self):
    step, m = self._measure([0.001], steps=10, min_seconds=2.0, max_steps=5)
    self.assertEqual(m.num_post_warmup_steps, 10)

  def test_processes_agree_on_the_step_count(self):
    # The other process wants 7 more steps than the 16 of the second round.
    ops = AgreeingOps(other_process_extra_steps=7)
    step, m = self._measure(
        [0.125], steps=3, min_seconds=2.0, max_steps=100, ops=ops
    )
    self.assertEqual(m.num_post_warmup_steps, 23)

  def test_processes_agree_on_the_first_round(self):
    # The other process wants 7 more steps than the 3 of the first round, and
    # 10 steps of 0.125 s then extend to 16 steps for 2 s.
    ops = AgreeingOps(other_process_extra_steps=7, extra_on_proposal=1)
    step, m = self._measure(
        [0.125], steps=3, min_seconds=2.0, max_steps=100, ops=ops
    )
    self.assertEqual(ops.proposals, [3, 16, 16])
    self.assertEqual(m.num_post_warmup_steps, 16)

  def test_logs_summary_and_every_step_time_of_a_short_window(self):
    with self.assertLogs(level="INFO") as logs:
      self._measure([1.0], steps=3, min_seconds=0.0, max_steps=100)
    output = "\n".join(logs.output)
    self.assertIn(
        "Post Warmup Timings summary for test: count=3 total=3 mean=1", output
    )

  def test_logs_only_summary_of_a_long_window(self):
    with self.assertLogs(level="INFO") as logs:
      self._measure([0.125], steps=3, min_seconds=10.0, max_steps=100)
    output = "\n".join(logs.output)
    self.assertIn(
        "Post Warmup Timings summary for test: count=80 total=10", output
    )

  def test_recompile_in_extended_window_raises(self):
    ops = fakes.RecordingBackend(recompile_on_calls={8})
    with self.assertRaises(measure_lib.PostWarmupRecompileError):
      self._measure([0.125], steps=3, min_seconds=2.0, max_steps=100, ops=ops)


class PipelinedStep(fakes.CountingStep):
  """CountingStep of a stepper that supports pipelined steps."""

  supports_pipelining = True

  def __init__(self, clock, step_seconds, events=None):
    super().__init__(clock=clock, step_seconds=step_seconds)
    self.events = events if events is not None else []

  def run(self):
    out = super().run()
    self.events.append(f"step {out}")
    return out

  def reset(self):
    super().reset()
    self.events.append("hook")


class EventOps(fakes.RecordingBackend):
  """RecordingBackend that logs its awaits and checks into a shared event list."""

  def __init__(self, events, **kwargs):
    super().__init__(**kwargs)
    self.shared_events = events

  def await_result(self, out):
    super().await_result(out)
    self.shared_events.append(f"await {out}")

  def launch_result(self, out):
    super().launch_result(out)
    self.shared_events.append(f"launch {out}")

  def check_result(self, out):
    super().check_result(out)
    self.shared_events.append(f"check {out}")


class MeasurePipelinedTest(seed_test_utils.RepeatableTest):

  def _measure(
      self,
      step,
      ops,
      steps=3,
      min_seconds=0.0,
      max_steps=None,
      pipelined=True,
  ):
    return _run_measure(
        step,
        ops,
        steps=steps,
        min_warmup=2,
        min_seconds=min_seconds,
        max_steps=max_steps,
        pipelined=pipelined,
        xprof_steps=0,
        clock=step.clock,
    )

  def test_pipelined_steps_wait_only_for_the_last_step(self):
    events = []
    step = PipelinedStep(
        fakes.FakeClock(), [10.0, 1.0, 1.0, 1.0, 1.0, 0.5], events
    )
    m = self._measure(step, EventOps(events), steps=3)

    # 2 warmup + 3 synchronized steps, then 3 pipelined steps, each launched
    # but not awaited.
    self.assertEqual(step.calls, 2 + 3 + 3)
    pipelined = events[events.index("step out-5") + 4 :]
    self.assertEqual(
        pipelined,
        [
            "await None",
            "step out-6",
            "launch out-6",
            "hook",
            "step out-7",
            "launch out-7",
            "hook",
            "step out-8",
            "launch out-8",
            "hook",
            "await out-8",
            "check out-8",
        ],
    )
    self.assertEqual(m.num_pipelined_steps, 3)
    self.assertAlmostEqual(m.pipelined_step_time_seconds, 0.5)
    self.assertAlmostEqual(m.throughput_step_time_seconds, 0.5)
    self.assertEqual(m.post_warmup_step_time_seconds, 1.0)

  def test_only_pipelined_steps_are_launched(self):
    # The synchronized steps await every result, so they need no launch.
    step = PipelinedStep(fakes.FakeClock(), [10.0, 1.0])
    ops = fakes.RecordingBackend()
    m = self._measure(step, ops, steps=3)

    self.assertEqual(m.num_pipelined_steps, 3)
    self.assertEqual(ops.launched, 3)

  def test_pipelined_steps_sized_from_synchronized_step_time(self):
    # Synchronized steps of 0.25 s: 2 s takes 8 pipelined steps.
    step = PipelinedStep(fakes.FakeClock(), [10.0, 0.25])
    m = self._measure(step, fakes.RecordingBackend(), steps=3, min_seconds=2.0)

    self.assertEqual(m.num_post_warmup_steps, 8)
    self.assertEqual(m.num_pipelined_steps, 8)
    self.assertEqual(step.calls, 2 + 8 + 8)

  def test_pipelined_steps_seeded_from_median_synchronized_step_time(self):
    # 2 warmup steps [10.0, 0.25], then 3 sync steps [0.25, 0.25, 1.0] (total
    # 1.5s >= min_seconds=1.5s; median=0.25s, mean=0.5s), then pipelined steps
    # of 0.25s. Seeding initial_steps from the median runs ceil(1.5 / 0.25) = 6
    # pipelined steps in a single round rather than ceil(1.5 / 0.5) = 3.
    events = []
    step = PipelinedStep(
        fakes.FakeClock(),
        [10.0, 0.25, 0.25, 0.25, 1.0, 0.25],
        events,
    )
    m = self._measure(step, EventOps(events), steps=3, min_seconds=1.5)

    self.assertEqual(m.num_post_warmup_steps, 3)
    self.assertEqual(m.post_warmup_step_time_seconds, 0.25)
    self.assertEqual(m.num_pipelined_steps, 6)
    pipelined = events[events.index("step out-5") + 4 :]
    self.assertEqual(pipelined.count("await None"), 1)

  def _faster_pipelined_step(self, events=None):
    # 2 warmup steps, then synchronized steps of 0.25 s, and from the 11th step
    # on, i.e. once 8 synchronized steps have taken 2 s, pipelined steps of
    # 0.125 s.
    return PipelinedStep(
        fakes.FakeClock(), [10.0] + [0.25] * 9 + [0.125], events
    )

  def test_pipelined_steps_grow_until_min_seconds(self):
    events = []
    ops = EventOps(events)
    m = self._measure(
        self._faster_pipelined_step(events), ops, steps=3, min_seconds=2.0
    )

    # Sized from the synchronized steps, 8 pipelined steps take only 1 s, so a
    # second round runs 8 more.
    self.assertEqual(m.num_post_warmup_steps, 8)
    self.assertEqual(m.num_pipelined_steps, 16)
    self.assertAlmostEqual(m.pipelined_step_time_seconds, 0.125)
    pipelined = events[events.index("step out-11") - 1 :]
    self.assertEqual(pipelined.count("await None"), 2)
    self.assertEqual(
        [e for e in pipelined if e.startswith("check")],
        ["check out-18", "check out-26"],
    )

  def test_pipelined_steps_grow_up_to_max_steps(self):
    m = self._measure(
        self._faster_pipelined_step(),
        fakes.RecordingBackend(),
        steps=3,
        min_seconds=2.0,
        max_steps=12,
    )

    self.assertEqual(m.num_post_warmup_steps, 8)
    self.assertEqual(m.num_pipelined_steps, 12)
    self.assertAlmostEqual(m.pipelined_step_time_seconds, 0.125)

  def test_processes_agree_on_every_pipelined_round(self):
    class ProposalOps(fakes.RecordingBackend):

      def __init__(self):
        super().__init__()
        self.proposals = []

      def all_max(self, steps):
        # Only post-warmup proposals, which come after the peak memory reset,
        # are recorded.
        if "reset" in self.events:
          self.proposals.append(steps)
        return steps

    ops = ProposalOps()
    self._measure(self._faster_pipelined_step(), ops, steps=3, min_seconds=2.0)

    # The synchronized rounds of 3 and 8 steps and the final count; then the
    # pipelined rounds of 8 and 16 steps and the final count.
    self.assertEqual(ops.proposals, [3, 8, 8, 8, 16, 16])

  def test_no_pipelined_steps_when_disabled(self):
    step = PipelinedStep(fakes.FakeClock(), [10.0, 1.0])
    m = self._measure(step, fakes.RecordingBackend(), steps=3, pipelined=False)

    self.assertEqual(step.calls, 2 + 3)
    self.assertIsNone(m.pipelined_step_time_seconds)
    self.assertIsNone(m.throughput_step_time_seconds)

    m = dataclasses.replace(
        m,
        step_work=workload_lib.StepWork(
            workload_lib.Workload(batch_size=1),
            samples_per_step=1,
            tokens_per_step=None,
        ),
    )
    self.assertNotIn("pipelined_step_time_seconds", m.metric_map())
    self.assertNotIn("samples_per_second", m.metric_map())

  def test_no_pipelined_steps_for_unsupported_stepper(self):
    step = fakes.CountingStep(clock=fakes.FakeClock(), step_seconds=[10.0, 1.0])
    m = self._measure(step, fakes.RecordingBackend(), steps=3)

    self.assertEqual(step.calls, 2 + 3)
    self.assertEqual(m.num_pipelined_steps, 0)
    # The throughput comes from the synchronized steps.
    self.assertEqual(m.throughput_step_time_seconds, 1.0)

  def test_peak_memory_is_read_before_pipelined_steps(self):
    events = []
    step = PipelinedStep(fakes.FakeClock(), [10.0, 1.0], events)

    class PeakOps(EventOps):

      def peak_mb(self):
        events.append("peak")
        return 1.0

    self._measure(step, PeakOps(events), steps=2)
    self.assertLess(events.index("peak"), events.index("step out-5"))

  def test_pipelined_steps_hold_one_output_at_a_time(self):
    live = [0]
    max_live = [0]

    class Output:

      def __init__(self):
        live[0] += 1
        max_live[0] = max(max_live[0], live[0])

      def __del__(self):
        live[0] -= 1

    class OutputStep(PipelinedStep):

      def run(self):
        super().run()
        return Output()

    class NonRetainingOps(fakes.RecordingBackend):
      """RecordingBackend that does not keep references to the outputs."""

      def await_result(self, out):
        del out
        super().await_result(None)

      def check_result(self, out):
        del out
        super().check_result(None)

    step = OutputStep(fakes.FakeClock(), [10.0, 1.0])
    self._measure(step, NonRetainingOps(), steps=3)

    self.assertEqual(step.calls, 2 + 3 + 3)
    self.assertEqual(max_live[0], 1)

  def test_out_of_memory_in_pipelined_steps_keeps_synchronized_results(self):
    class OomStep(PipelinedStep):

      def run(self):
        if self.calls == 5:  # The first pipelined step (2 warmup, 3 timed).
          self.calls += 1
          raise RuntimeError("CUDA out of memory. Tried to allocate 62.6 GiB")
        return super().run()

    ops = fakes.RecordingBackend()
    with self.assertLogs(level="WARNING") as logs:
      m = self._measure(OomStep(fakes.FakeClock(), [10.0, 1.0]), ops, steps=3)

    self.assertEqual(m.post_warmup_step_time_seconds, 1.0)
    self.assertEqual(m.num_post_warmup_steps, 3)
    self.assertIsNone(m.pipelined_step_time_seconds)
    self.assertEqual(m.num_pipelined_steps, 0)
    self.assertIsNone(m.throughput_step_time_seconds)
    self.assertNotIn("pipelined_step_time_seconds", m.metric_map())
    self.assertEqual(ops.released, 1)
    self.assertIn("nor the throughput", "\n".join(logs.output))

  def test_other_errors_in_pipelined_steps_raise(self):
    class FailingStep(PipelinedStep):

      def run(self):
        if self.calls == 5:
          raise ValueError("bad step")
        return super().run()

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        ValueError, "bad step"
    ):
      self._measure(
          FailingStep(fakes.FakeClock(), [10.0, 1.0]), fakes.RecordingBackend()
      )

  def test_recompile_in_pipelined_steps_raises(self):
    # Awaits: 2 warmup, 3 synchronized, 1 before the pipelined steps, then 1
    # after them, which sees the recompile.
    step = PipelinedStep(fakes.FakeClock(), [10.0, 1.0])
    with self.assertRaises(  # ASSERT_RAISES_OK=benchmark
        measure_lib.PostWarmupRecompileError
    ):
      self._measure(
          step, fakes.RecordingBackend(recompile_on_calls={7}), steps=3
      )


class _ThreadedAgreement:
  """Agrees on step counts across threads that stand for processes."""

  def __init__(self, num_processes: int):
    self._barrier = threading.Barrier(num_processes, timeout=10.0)
    self._proposals = [0] * num_processes

  def agree(self, process: int, steps: int) -> int:
    self._proposals[process] = steps
    self._barrier.wait()
    agreed = max(self._proposals)
    # Nobody proposes the next count before everybody has read this one.
    self._barrier.wait()
    return agreed


class _ThreadedAgreeingOps(fakes.RecordingBackend):

  def __init__(self, agreement: _ThreadedAgreement, process: int, **kwargs):
    super().__init__(**kwargs)
    self._agreement = agreement
    self._process = process

  def all_max(self, steps):
    return self._agreement.agree(self._process, steps)


class _CompilingAgreementOps(fakes.RecordingBackend):
  """Its first agreement compiles and waits for peers, like a TPU collective."""

  def __init__(self, clock: fakes.FakeClock, **kwargs):
    super().__init__(**kwargs)
    self._clock = clock
    self._agreed = False

  def all_max(self, steps):
    if not self._agreed:
      self._agreed = True
      self._recompiles += 1
      self._clock.advance(5.0)
    return steps


class MeasureWarmupAgreementTest(seed_test_utils.RepeatableTest):

  def test_processes_run_the_warmup_steps_of_the_last_to_settle(self):
    # Both threads toggle the process-global gc state.
    self.addCleanup(gc.enable)
    self.addCleanup(gc.unfreeze)
    agreement = _ThreadedAgreement(num_processes=2)
    # Process 0 settles after 2 warmup steps, process 1 after 4.
    ops = [
        _ThreadedAgreeingOps(agreement, process=0),
        _ThreadedAgreeingOps(agreement, process=1, recompile_on_calls={2, 3}),
    ]
    steps = [fakes.CountingStep(), fakes.CountingStep()]
    results: list[metrics_lib.PerformanceMetrics | None] = [None, None]
    errors = []

    config = _make_config(min_warmup=2, max_warmup=10, steps=3)

    def _process(i: int) -> None:
      try:
        results[i] = measure_lib.measure(
            steps[i],
            ops[i].to_backend(),
            config,
            name="test",
            clock=fakes.FakeClock(),
        )
      except Exception as e:  # pylint: disable=broad-exception-caught
        errors.append(e)

    threads = [threading.Thread(target=_process, args=(i,)) for i in (0, 1)]
    for t in threads:
      t.start()
    for t in threads:
      t.join(timeout=30.0)
      self.assertFalse(t.is_alive(), "measure hung")

    self.assertEmpty(errors)
    self.assertEqual([m.num_warmup_steps for m in results], [4, 4])
    self.assertEqual([step.calls for step in steps], [4 + 3, 4 + 3])

  def test_first_agreement_runs_before_the_first_warmup_step(self):
    clock = fakes.FakeClock()
    step = fakes.CountingStep(clock=clock, step_seconds=[10.0, 1.0])
    # The second step recompiles, so warmup settles on the third.
    ops = _CompilingAgreementOps(clock, recompile_on_calls={2})

    m = _run_measure(step, ops, steps=2, min_warmup=2, clock=clock)

    # Compiling the agreement neither delays settling nor counts as step time.
    self.assertEqual(m.num_warmup_steps, 3)
    self.assertEqual(m.first_step_time_seconds, 10.0)
    self.assertEqual(step.calls, 3 + 2)


class MeasureSequenceTest(seed_test_utils.RepeatableTest):

  def test_run_step_called_warmup_plus_steps_times(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    _run_measure(step, ops, steps=4, min_warmup=2)
    self.assertEqual(step.calls, 6)

  def test_run_step_called_warmup_plus_steps_times_with_recompile(self):
    step = fakes.CountingStep()
    ops = fakes.RecordingBackend(recompile_on_calls={1, 2, 3, 4})
    _run_measure(step, ops, steps=4, min_warmup=2)
    # Compilation stablises on 5th warmup step + 4 timed steps = 9 steps
    self.assertEqual(step.calls, 9)

  def test_peak_reset_happens_after_warmup_and_before_timed_loop(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend(
        recompile_on_calls={2}
    )
    _run_measure(step, ops, steps=4, min_warmup=2)

    reset_at = ops.events.index("reset")
    awaits_before = ops.events[:reset_at].count("await")
    awaits_after = ops.events[reset_at:].count("await")

    self.assertEqual(ops.reset_count, 1, "peak must be reset exactly once")
    self.assertEqual(awaits_before, 3, "reset must come after ALL warmup steps")
    self.assertEqual(awaits_after, 4, "reset must come before ALL timed steps")

  def test_await_result_called_once_per_step_including_warmup(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    _run_measure(step, ops, steps=4, min_warmup=2)
    self.assertLen(ops.awaited, 6)

  def test_await_result_receives_the_steps_output_untouched(self):
    """The pass-through contract.

    torchax's block_until_ready needs the actual value; the runner must not
    inspect, unwrap, or replace it.
    """
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    _run_measure(step, ops, steps=2, min_warmup=2)
    self.assertEqual(ops.awaited, ["out-1", "out-2", "out-3", "out-4"])

  def test_stepper_hooks_run_around_warmup(self):
    step = fakes.CountingStep()
    _run_measure(step, fakes.RecordingBackend(), steps=2, min_warmup=2)
    self.assertEqual(step.prepare_calls, 1)
    # Once per warmup step and once per timed step.
    self.assertEqual(step.reset_calls, 2 + 2)

  def test_previous_step_output_released_before_next_step_and_hook(self):
    """Ensures warmup and timed loops do not hold 2x step outputs in memory."""
    live_outputs = 0
    max_live_outputs_in_step = 0
    max_live_outputs_in_hook = 0

    class _TrackedOutput:

      def __init__(self) -> None:
        nonlocal live_outputs
        live_outputs += 1

      def __del__(self) -> None:
        nonlocal live_outputs
        live_outputs -= 1

    class _TrackingOps(fakes.RecordingBackend):

      def await_result(self, out) -> None:
        del out
        self.events.append("await")
        self.calls += 1

      def check_result(self, out) -> None:
        del out
        self.events.append("check")

    class _OutputLifetimeStep:

      supports_pipelining = False

      def prepare(self):
        pass

      def materialize(self):
        pass

      def run(self):
        nonlocal max_live_outputs_in_step
        out = _TrackedOutput()
        max_live_outputs_in_step = max(max_live_outputs_in_step, live_outputs)
        return out

      def reset(self):
        nonlocal max_live_outputs_in_hook
        max_live_outputs_in_hook = max(max_live_outputs_in_hook, live_outputs)

    _run_measure(_OutputLifetimeStep(), _TrackingOps(), steps=3, min_warmup=3)
    self.assertEqual(max_live_outputs_in_step, 1)
    self.assertEqual(max_live_outputs_in_hook, 0)
    self.assertEqual(live_outputs, 0)


class MeasureCheckResultTest(_XprofTestCase):

  def test_check_result_follows_every_await(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    _run_measure(step, ops, steps=4, min_warmup=2)

    steps = [e for e in ops.events if e in ("await", "check")]
    self.assertEqual(steps, ["await", "check"] * 6)
    self.assertEqual(ops.checked, ops.awaited)

  def test_check_result_runs_once_per_profiled_step(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    self.install_xprof(fakes.FakeXprofSessionFactory())
    measure_lib._post_warmup_run(
        step,
        ops.to_backend(device_time=probes_lib.XProfProbe()),
        _make_config(steps=3, xprof_steps=2),
        name="test_post_warmup",
    )

    # 3 timed steps + 2 profiled steps.
    self.assertEqual(ops.checked, ["out-1", "out-2", "out-3", "out-4", "out-5"])

  def test_failed_warmup_step_raises(self):
    # A failed asynchronous execution must fail the benchmark instead of
    # being timed as if the step had run.
    ops = fakes.RecordingBackend(fail_check_on_calls={1})
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        RuntimeError, "execution failed for out-1"
    ):
      _run_measure(fakes.CountingStep(), ops, steps=3, min_warmup=2)

  def test_failed_timed_step_raises(self):
    ops = fakes.RecordingBackend(fail_check_on_calls={4})
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        RuntimeError, "execution failed for out-4"
    ):
      _run_measure(fakes.CountingStep(), ops, steps=3, min_warmup=2)
    self.assertTrue(gc.isenabled())

  def test_check_result_is_not_timed(self):
    clock = fakes.FakeClock()

    class SlowCheckOps(fakes.RecordingBackend):

      def check_result(self, out):
        clock.advance(100.0)
        super().check_result(out)

    m = _run_measure(
        fakes.CountingStep(clock=clock, step_seconds=1.0),
        SlowCheckOps(),
        steps=3,
        min_warmup=2,
        clock=clock,
    )

    self.assertEqual(m.first_step_time_seconds, 1.0)
    self.assertEqual(m.post_warmup_step_time_seconds, 1.0)


class MeasureRecompileGuardTest(seed_test_utils.RepeatableTest):

  def test_no_recompiles_finds_min_warmup_steps(self):
    m = _run_measure(
        fakes.CountingStep(), fakes.RecordingBackend(), steps=3, min_warmup=2
    )
    self.assertEqual(m.num_warmup_steps, 2)

  def test_recompile_during_timed_loop_raises(self):
    # min_warmup=2 =>calls 1,2 are warmup; 3,4,5 are timed. Recompile on call 4.
    ops = fakes.RecordingBackend(recompile_on_calls={4})
    with self.assertRaises(  # ASSERT_RAISES_OK=benchmark
        measure_lib.PostWarmupRecompileError
    ):
      _run_measure(
          fakes.CountingStep(),
          ops,
          steps=3,
          min_warmup=2,
          name="llama_compiled",
      )

  def test_recompiles_during_warmup_are_fine(self):
    ops = fakes.RecordingBackend(
        recompile_on_calls={1, 2}
    )  # both during warmup
    m = _run_measure(fakes.CountingStep(), ops, steps=3, min_warmup=3)
    self.assertEqual(m.num_warmup_steps, 3)

  def test_gc_reenabled_when_recompile_guard_fires(self):
    ops = fakes.RecordingBackend(recompile_on_calls={4})
    with self.assertRaises(  # ASSERT_RAISES_OK=benchmark
        measure_lib.PostWarmupRecompileError
    ):
      _run_measure(fakes.CountingStep(), ops, steps=3, min_warmup=2)
    self.assertTrue(gc.isenabled())

  def test_recompiles_not_stabilized_during_warmup_raises(self):
    # Set max_warmup=3. Recompile on every warmup step (calls 1, 2, 3).
    ops = fakes.RecordingBackend(recompile_on_calls={1, 2, 3})
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        RuntimeError,
        "Benchmark function compilations have not stabilized",
    ):
      _run_measure(
          fakes.CountingStep(), ops, steps=3, min_warmup=2, max_warmup=3
      )


class MeasureMetricsTest(_XprofTestCase):

  def test_peak_memory_passed_through(self):
    m = _run_measure(
        fakes.CountingStep(),
        fakes.RecordingBackend(peak_mb=512.0),
        steps=2,
        min_warmup=2,
    )
    self.assertEqual(m.peak_device_memory_mb, 512.0)

  def test_peak_memory_none_when_backend_cannot_report(self):
    m = _run_measure(
        fakes.CountingStep(),
        fakes.RecordingBackend(peak_mb=None),
        steps=2,
        min_warmup=2,
    )
    self.assertIsNone(m.peak_device_memory_mb)

  def test_timing_metrics_come_from_the_clock(self):
    clock = fakes.FakeClock()
    step = fakes.CountingStep(
        clock=clock,
        init_seconds=1.0,
        # Warmup stabilizes after min_warmup=3 steps, then 3 timed steps.
        step_seconds=[10.0, 2.0, 2.0, 2.0, 3.0, 4.0],
    )
    m = _run_measure(
        step, fakes.RecordingBackend(), steps=3, min_warmup=3, clock=clock
    )

    self.assertEqual(m.first_step_time_seconds, 10.0)
    # Post warmup timings: 2.0, 3.0, 4.0 -> median = 3.0
    self.assertEqual(m.post_warmup_step_time_seconds, 3.0)
    # Warmup timings: 10.0, 2.0, 2.0, against warm steps of 3.0.
    # overhead = (10.0 + 2.0 + 2.0) - (3.0 * 3) = 5.0
    self.assertEqual(m.warmup_overhead_seconds, 5.0)
    # The end-to-end time also covers pre_warmup_init.
    self.assertEqual(m.e2e_wall_time_seconds, 1.0 + 14.0 + 9.0)

  def test_first_step_time_includes_compilation_in_get_step_fn(self):
    clock = fakes.FakeClock()
    step = fakes.CountingStep(
        clock=clock, step_seconds=1.0, compile_seconds=100.0
    )
    m = _run_measure(
        step, fakes.RecordingBackend(), steps=3, min_warmup=2, clock=clock
    )

    self.assertEqual(m.first_step_time_seconds, 101.0)
    # Warmup timings: 101.0, 1.0 -> overhead = 102.0 - 1.0 * 2 = 100.0
    self.assertEqual(m.warmup_overhead_seconds, 100.0)
    self.assertEqual(m.post_warmup_step_time_seconds, 1.0)

  def _warmup_overhead(self, step_seconds, steps=3):
    clock = fakes.FakeClock()
    step = fakes.CountingStep(clock=clock, step_seconds=step_seconds)
    return _run_measure(
        step, fakes.RecordingBackend(), steps=steps, min_warmup=3, clock=clock
    ).warmup_overhead_seconds

  def test_warmup_overhead_is_measured_against_median_post_warmup_steps(self):
    # Neither a slow last warmup step (5.0s) nor a single post-warmup outlier
    # stall (20.0s across [2.0, 2.0, 20.0] -> median 2.0s) skews the warm step
    # baseline: (10.0 + 2.0 + 5.0) - 2.0 * 3 = 11.0.
    self.assertEqual(
        self._warmup_overhead([10.0, 2.0, 5.0, 2.0, 2.0, 20.0]), 11.0
    )

  def test_warmup_overhead_is_never_negative(self):
    # Warmup steps faster than the post-warmup steps, as noise can make them.
    self.assertEqual(self._warmup_overhead([1.0, 1.0, 1.0, 2.0]), 0.0)

  def test_warmup_overhead_without_post_warmup_steps(self):
    # The last warmup step stands in for a warm step.
    self.assertEqual(
        self._warmup_overhead([10.0, 2.0, 3.0], steps=0), 15.0 - 3.0 * 3
    )

  def test_e2e_wall_time_excludes_profiling(self):
    def run(enable_xprof):
      clock = fakes.FakeClock()
      self.install_xprof(
          fakes.FakeXprofSessionFactory(clock=clock, overhead_seconds=5.0)
      )
      return _run_measure(
          fakes.CountingStep(clock=clock, step_seconds=1.0),
          fakes.RecordingBackend(),
          steps=3,
          min_warmup=2,
          xprof_steps=2,
          enable_xprof=enable_xprof,
          clock=clock,
      )

    profiled = run(enable_xprof=True)
    unprofiled = run(enable_xprof=False)

    # 2 warmup steps + 3 post-warmup steps of 1 s each.
    self.assertEqual(unprofiled.e2e_wall_time_seconds, 5.0)
    self.assertEqual(profiled.e2e_wall_time_seconds, 5.0)
    self.assertEqual(profiled.first_step_time_seconds, 1.0)

  def test_backend_reuse_does_not_accumulate_warmup_trace_overhead(self):
    clock = fakes.FakeClock()
    self.install_xprof(
        fakes.FakeXprofSessionFactory(
            fakes.FakeXprofSession(
                session_id="warmup_1", clock=clock, overhead_seconds=5.0
            ),
            fakes.FakeXprofSession(
                session_id="warmup_2", clock=clock, overhead_seconds=5.0
            ),
        )
    )
    backend = fakes.RecordingBackend().to_backend(
        tracer=probes_lib.XprofWarmupTracer()
    )
    config = _make_config(min_warmup=2, max_warmup=5, steps=3, xprof_steps=0)

    first = measure_lib.measure(
        fakes.CountingStep(clock=clock, step_seconds=1.0),
        backend,
        config,
        name="run_1",
        clock=clock,
    )
    second = measure_lib.measure(
        fakes.CountingStep(clock=clock, step_seconds=1.0),
        backend,
        config,
        name="run_2",
        clock=clock,
    )

    self.assertEqual(first.e2e_wall_time_seconds, 5.0)
    self.assertEqual(second.e2e_wall_time_seconds, 5.0)
    self.assertEqual(
        first.warmup_session_xprof_url, "http://xprof/?session_id=warmup_1"
    )
    self.assertEqual(
        second.warmup_session_xprof_url, "http://xprof/?session_id=warmup_2"
    )
    self.assertEqual(clock(), 30.0)

  def test_timing_metrics_emit_milliseconds(self):
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=12.123456789,
        first_step_time_seconds=1.123456789,
        warmup_overhead_seconds=0.987654321,
        post_warmup_step_time_seconds=0.001234567,
        average_post_warmup_device_time_seconds=0.000987654,
    )
    metric_map = perf_metrics.metric_map()
    self.assertAlmostEqual(
        metric_map["first_step_time_ms"], 1123.456789, places=6
    )
    self.assertAlmostEqual(
        metric_map["warmup_overhead_ms"], 987.654321, places=6
    )
    self.assertAlmostEqual(
        metric_map["post_warmup_step_time_ms"], 1.234567, places=6
    )
    self.assertAlmostEqual(
        metric_map["average_post_warmup_device_time_ms"], 0.987654, places=6
    )

  def test_negative_durations_are_converted_to_milliseconds(self):
    # Negative durations passed directly to PerformanceMetrics convert cleanly.
    metric_map = metrics_lib.PerformanceMetrics(
        warmup_overhead_seconds=-0.25
    ).metric_map()

    self.assertEqual(metric_map["warmup_overhead_seconds"], -0.25)
    self.assertEqual(metric_map["warmup_overhead_ms"], -250.0)

  def test_unavailable_device_time_is_not_exported(self):
    # Without a profile, e.g. on GPU, device time stays at its -1.0 default.
    metric_map = metrics_lib.PerformanceMetrics(
        post_warmup_step_time_seconds=0.001234567
    ).metric_map()

    self.assertNotIn("average_post_warmup_device_time_seconds", metric_map)
    self.assertNotIn("average_post_warmup_device_time_ms", metric_map)

  def test_unmeasured_host_compilation_memory_is_not_exported(self):
    # measure() does not measure it, so perflab benchmarks never set it.
    metric_map = metrics_lib.PerformanceMetrics(
        post_warmup_step_time_seconds=0.001234567
    ).metric_map()

    self.assertNotIn("peak_host_compilation_memory_mb", metric_map)

  def test_metric_map_keys(self):
    """The exported metric names are what the benchmark dashboards query."""
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=10.0,
        num_warmup_steps=3,
        first_step_time_seconds=2.0,
        warmup_overhead_seconds=1.0,
        post_warmup_step_time_seconds=0.5,
        peak_device_memory_mb=1024.0,
        average_post_warmup_device_time_seconds=0.25,
        peak_host_compilation_memory_mb=512.0,
    )

    self.assertCountEqual(
        perf_metrics.metric_map(),
        [
            "num_warmup_steps",
            "first_step_time_seconds",
            "first_step_time_ms",
            "warmup_overhead_seconds",
            "warmup_overhead_ms",
            "post_warmup_step_time_seconds",
            "post_warmup_step_time_ms",
            "num_post_warmup_steps",
            "average_post_warmup_device_time_seconds",
            "average_post_warmup_device_time_ms",
            "peak_device_memory_mb",
            "peak_host_compilation_memory_mb",
        ],
    )

  def test_post_warmup_step_time_uses_median_and_records_diagnostics(self):
    clock = fakes.FakeClock()
    # 2 warmup steps, then 9 fast 0.01s steps + 1 preemption stall of 0.21s.
    # Median = 0.01s, mean = 0.03s, p10 = 0.01s, p90 = 0.03s, max = 0.21s.
    step = fakes.CountingStep(
        clock=clock,
        step_seconds=[1.0, 0.01] + [0.01] * 9 + [0.21],
    )
    rusage_calls = 0

    def fake_getrusage(_who):
      nonlocal rusage_calls
      rusage_calls += 1
      return types.SimpleNamespace(ru_nivcsw=100 if rusage_calls == 1 else 107)

    with mock.patch.object(
        resource,
        "getrusage",
        autospec=True,
        side_effect=fake_getrusage,
    ):
      m = _run_measure(
          step, fakes.RecordingBackend(), steps=10, min_warmup=2, clock=clock
      )

    self.assertAlmostEqual(m.post_warmup_step_time_seconds, 0.01)
    # Non-pipelined stepper fallback throughput uses the median too.
    self.assertAlmostEqual(m.throughput_step_time_seconds, 0.01)
    self.assertIsNotNone(m.diagnostics)
    self.assertAlmostEqual(
        m.diagnostics["post_warmup_step_time_mean_seconds"], 0.03
    )
    self.assertAlmostEqual(
        m.diagnostics["post_warmup_step_time_p10_seconds"], 0.01
    )
    self.assertAlmostEqual(
        m.diagnostics["post_warmup_step_time_p90_seconds"], 0.03
    )
    self.assertAlmostEqual(
        m.diagnostics["post_warmup_step_time_max_seconds"], 0.21
    )
    self.assertEqual(m.diagnostics["ru_nivcsw"], 7.0)
    # metric_map() must remain 100% free of diagnostics keys.
    metric_map = m.metric_map()
    for key in m.diagnostics:
      self.assertNotIn(key, metric_map)
    self.assertNotIn("diagnostics", metric_map)


class XprofContextTest(
    _XprofTestCase,
    parameterized.TestCase,  # ABSLTEST_OK=seeded by RepeatableTest
):

  def test_xprof_disabled(self):
    xprof = self.install_xprof(fakes.FakeXprofSessionFactory())
    with probes_lib.XprofContext(
        name="test_disabled", enable_xprof=False
    ) as ctx:
      self.assertIsNone(ctx.session)
    self.assertIsNone(ctx.session_id)
    self.assertIsNone(ctx.xspace)
    self.assertEmpty(xprof.created)

  @parameterized.named_parameters(
      dict(
          testcase_name="full_trace",
          trace_only_host=False,
          expected_config=dict(
              host_trace_level=3,
              enable_python_tracer=True,
              host_cpu_profile=True,
              response_max_bytes=probes_lib._PROFILE_MAX_BYTES,
          ),
      ),
      dict(
          testcase_name="host_only_trace",
          trace_only_host=True,
          expected_config=dict(
              host_trace_level=1,
              enable_python_tracer=False,
              host_cpu_profile=True,
              response_max_bytes=probes_lib._PROFILE_MAX_BYTES,
              trace_mode="TRACE_ONLY_HOST",
          ),
      ),
  )
  def test_trace_config(self, trace_only_host, expected_config):
    xprof = self.install_xprof(fakes.FakeXprofSessionFactory())
    with probes_lib.XprofContext(
        name="trace", enable_xprof=True, trace_only_host=trace_only_host
    ):
      pass
    (session,) = xprof.started
    config = dict(session.start_kwargs)
    config.pop("session_id")
    self.assertEqual(config, expected_config)

  def test_xprof_enabled_returns_session_id_and_xspace_after_exit(self):
    xspace = fakes.make_xspace({"/device:TPU:0": [_ONE_MS_IN_PS]})
    xprof = self.install_xprof(
        fakes.FakeXprofSessionFactory(session_id="session_123", xspace=xspace)
    )
    with probes_lib.XprofContext(name="test_session", enable_xprof=True) as ctx:
      (session,) = xprof.started
      self.assertIs(ctx.session, session)
      self.assertFalse(session.ended)
      self.assertIsNone(ctx.session_id)
      self.assertIsNone(ctx.xspace)

    self.assertTrue(session.ended)
    self.assertEqual(ctx.session_id, "session_123")
    self.assertIs(ctx.xspace, xspace)

  def test_xprof_enabled_exception_propagates_and_session_ends(self):
    xprof = self.install_xprof(
        fakes.FakeXprofSessionFactory(session_id="session_err")
    )
    with self.assertRaises(ValueError):  # ASSERT_RAISES_OK=benchmark
      with probes_lib.XprofContext(name="err_trace", enable_xprof=True) as ctx:
        raise ValueError("test error")

    self.assertTrue(xprof.created[0].ended)
    self.assertEqual(ctx.session_id, "session_err")

  def test_xprof_falls_back_when_xspace_api_unavailable(self):
    xprof = self.install_xprof(
        fakes.FakeXprofSessionFactory(
            session_id="fallback_id", returns_xspace=False
        )
    )
    with probes_lib.XprofContext(name="fallback", enable_xprof=True) as ctx:
      pass

    self.assertTrue(xprof.created[0].ended)
    self.assertEqual(ctx.session_id, "fallback_id")
    # Without an XSpace, device time is reported as unavailable rather than
    # being resolved through a possibly-shared session id.
    self.assertIsNone(ctx.xspace)

  def test_each_session_gets_a_distinct_session_id(self):
    """Distinct ids are what stop benchmarks sharing one XProf link."""
    xprof = self.install_xprof(fakes.FakeXprofSessionFactory())
    for _ in range(25):
      with probes_lib.XprofContext(name="s", enable_xprof=True):
        pass

    ids = [session.start_kwargs["session_id"] for session in xprof.started]
    self.assertLen(ids, 25)
    self.assertLen(set(ids), 25)
    for session_id in ids:
      self.assertIsInstance(session_id, int)
      # Must fit in the uint64 the xprof API expects.
      self.assertGreater(session_id, 0)
      self.assertLess(session_id, 1 << 64)

  def test_start_session_falls_back_when_session_id_unsupported(self):
    xprof = self.install_xprof(
        fakes.FakeXprofSessionFactory(
            session_id="legacy", accepts_session_id=False
        )
    )
    with probes_lib.XprofContext(name="legacy", enable_xprof=True) as ctx:
      pass

    (session,) = xprof.started
    self.assertNotIn("session_id", session.start_kwargs)
    self.assertTrue(session.ended)
    self.assertEqual(ctx.session_id, "legacy")

  def test_start_session_retries_with_fresh_session_when_another_session_active(
      self,
  ):
    xspace = fakes.make_xspace({"/device:TPU:0": [_ONE_MS_IN_PS]})
    contended = fakes.FakeXprofSession(start_error=RuntimeError(_CONTENDED))
    active = fakes.FakeXprofSession(session_id="recovered_id", xspace=xspace)
    xprof = self.install_xprof(fakes.FakeXprofSessionFactory(contended, active))
    sleeper = self.install_sleep()

    with probes_lib.XprofContext(name="contended", enable_xprof=True) as ctx:
      self.assertIs(ctx.session, active)

    self.assertEqual(xprof.created, [contended, active])
    self.assertEqual(
        sleeper.sleeps, [probes_lib._XPROF_START_RETRY_DELAY_SECONDS]
    )
    self.assertFalse(contended.ended)
    self.assertTrue(active.ended)
    self.assertEqual(ctx.session_id, "recovered_id")
    self.assertIs(ctx.xspace, xspace)

  def test_start_session_raises_after_exhausting_retries(self):
    xprof = self.install_xprof(
        fakes.FakeXprofSessionFactory(start_error=RuntimeError(_CONTENDED))
    )
    sleeper = self.install_sleep()

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        RuntimeError, "Another profiling session active"
    ):
      with probes_lib.XprofContext(name="contended", enable_xprof=True):
        pass

    self.assertLen(xprof.created, probes_lib._XPROF_START_MAX_ATTEMPTS)
    self.assertEmpty(xprof.started)
    self.assertLen(sleeper.sleeps, probes_lib._XPROF_START_MAX_ATTEMPTS - 1)

  def test_start_session_does_not_retry_other_errors(self):
    xprof = self.install_xprof(
        fakes.FakeXprofSessionFactory(start_error=RuntimeError("other"))
    )
    sleeper = self.install_sleep()

    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        RuntimeError, "other"
    ):
      with probes_lib.XprofContext(name="broken", enable_xprof=True):
        pass

    self.assertLen(xprof.created, 1)
    self.assertEmpty(sleeper.sleeps)


class MeasureWarmupXprofTest(_XprofTestCase):

  def test_warmup_with_xprof_enabled(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    xprof = self.install_xprof(
        fakes.FakeXprofSessionFactory(session_id="warmup_sess_id")
    )

    result, _ = measure_lib._warmup_run(
        step,
        ops.to_backend(tracer=probes_lib.XprofWarmupTracer()),
        _make_config(min_warmup=2, max_warmup=10),
        name="test_warmup",
    )

    (session,) = xprof.started
    # Warmup traces only the host, so it does not perturb device timings.
    self.assertEqual(session.start_kwargs["trace_mode"], "TRACE_ONLY_HOST")
    self.assertTrue(session.ended)
    self.assertEqual(
        result.warmup_session_xprof_url,
        "http://xprof/?session_id=warmup_sess_id",
    )
    self.assertEqual(step.calls, 2)

  def test_warmup_with_xprof_disabled(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    xprof = self.install_xprof(fakes.FakeXprofSessionFactory())
    result, _ = measure_lib._warmup_run(
        step,
        ops.to_backend(),
        _make_config(min_warmup=2, max_warmup=10),
        name="test_warmup",
    )
    self.assertEmpty(xprof.created)
    self.assertIsNone(result.warmup_session_xprof_url)
    self.assertEqual(step.calls, 2)

  def test_warmup_run_result_unpacks_into_performance_metrics(self):
    # Legacy callers (google/examples/benchmarks/e2e/benchmark_utils.py) unpack
    # dataclasses.asdict(WarmupRunResult) directly into PerformanceMetrics.
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    warmup_result, _ = measure_lib._warmup_run(
        step,
        ops.to_backend(),
        _make_config(min_warmup=2, max_warmup=10),
        name="test_warmup",
    )
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=1.0,
        **dataclasses.asdict(warmup_result),
    )
    self.assertEqual(perf_metrics.num_warmup_steps, 2)


class MeasurePostWarmupXprofTest(_XprofTestCase):

  def test_post_warmup_with_xprof_enabled_runs_additional_profiling_steps(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    xprof = self.install_xprof(
        fakes.FakeXprofSessionFactory(session_id="post_warmup_sess_id")
    )

    result = measure_lib._post_warmup_run(
        step,
        ops.to_backend(device_time=probes_lib.XProfProbe()),
        _make_config(steps=3, xprof_steps=2),
        name="test_post_warmup",
    )

    (session,) = xprof.started
    self.assertNotIn("trace_mode", session.start_kwargs)
    self.assertTrue(session.ended)
    self.assertEqual(
        result.post_warmup_run_session_xprof_url,
        "http://xprof/?session_id=post_warmup_sess_id",
    )
    # RecordingBackend cannot parse an XSpace, so device time is unavailable.
    self.assertIsNone(result.average_post_warmup_device_time_seconds)
    # 3 non-profiling steps + 2 profiling steps = 5 steps total
    self.assertEqual(step.calls, 5)

  def test_post_warmup_with_xprof_device_time_calculated(self):
    # Two profiled steps, 20 ms of XLA modules each, on the busiest device.
    xspace = fakes.make_xspace({
        "/device:TPU:0": [20 * _ONE_MS_IN_PS, 20 * _ONE_MS_IN_PS],
        "/device:TPU:1": [5 * _ONE_MS_IN_PS, 5 * _ONE_MS_IN_PS],
        "/host:CPU": [1000 * _ONE_MS_IN_PS],
    })
    self.install_xprof(fakes.FakeXprofSessionFactory(xspace=xspace))
    step, ops = fakes.CountingStep(), XspaceDeviceTimeOps()

    result = measure_lib._post_warmup_run(
        step,
        ops.to_backend(),
        _make_config(steps=3, xprof_steps=2),
        name="test_post_warmup",
    )

    self.assertAlmostEqual(result.average_post_warmup_device_time_seconds, 0.02)

  def test_post_warmup_device_time_ignores_shared_session_id(self):
    """Device time must come from this process's XSpace, not the session id.

    xprof can hand the same session id to several benchmark processes. Looking
    the trace up by id then returns whichever of them was slowest, so the
    session-id path must not be consulted at all.
    """

    class _SessionIdSpyBackend(XspaceDeviceTimeOps):

      def __init__(self):
        super().__init__()
        self.session_id_lookups = 0

      def get_device_time(self, session_id=None, expected_steps=None):
        del session_id, expected_steps
        self.session_id_lookups += 1
        return -1.0

    xspace = fakes.make_xspace(
        {"/device:TPU:0": [20 * _ONE_MS_IN_PS, 20 * _ONE_MS_IN_PS]}
    )
    self.install_xprof(
        fakes.FakeXprofSessionFactory(
            session_id="shared_sess_id", xspace=xspace
        )
    )
    step, ops = fakes.CountingStep(), _SessionIdSpyBackend()

    result = measure_lib._post_warmup_run(
        step,
        ops.to_backend(),
        _make_config(steps=3, xprof_steps=2),
        name="test_post_warmup",
    )

    self.assertEqual(ops.session_id_lookups, 0)
    self.assertAlmostEqual(result.average_post_warmup_device_time_seconds, 0.02)

  def test_post_warmup_with_xprof_disabled_does_not_run_profiling_steps(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    xprof = self.install_xprof(fakes.FakeXprofSessionFactory())
    result = measure_lib._post_warmup_run(
        step,
        ops.to_backend(),
        _make_config(steps=3, xprof_steps=0),
        name="test_post_warmup",
    )
    self.assertEmpty(xprof.created)
    self.assertIsNone(result.post_warmup_run_session_xprof_url)
    # Only 3 non-profiling steps
    self.assertEqual(step.calls, 3)

  def test_post_warmup_recompile_during_profiling_steps_raises(self):
    # Calls 1, 2, 3 are non-profiling steps. Call 4 is 1st profiling step.
    step = fakes.CountingStep()
    ops = fakes.RecordingBackend(recompile_on_calls={4})
    xprof = self.install_xprof(fakes.FakeXprofSessionFactory())
    with self.assertRaises(  # ASSERT_RAISES_OK=benchmark
        measure_lib.PostWarmupRecompileError
    ):
      measure_lib._post_warmup_run(
          step,
          ops.to_backend(device_time=probes_lib.XProfProbe()),
          _make_config(steps=3, xprof_steps=2),
          name="test_post_warmup",
      )
    # The profiling session is still closed when the guard fires.
    self.assertTrue(xprof.created[0].ended)

  def test_full_measure_with_xprof_enabled(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    xprof = self.install_xprof(
        fakes.FakeXprofSessionFactory(
            fakes.FakeXprofSession(session_id="warmup_id"),
            fakes.FakeXprofSession(session_id="post_warmup_id"),
        )
    )

    m = _run_measure(
        step, ops, steps=3, min_warmup=2, xprof_steps=2, enable_xprof=True
    )

    # 2 warmup + 3 post warmup non-profiling + 2 post warmup profiling = 7 steps
    self.assertEqual(step.calls, 7)
    self.assertTrue(all(session.ended for session in xprof.created))
    self.assertEqual(
        m.warmup_session_xprof_url, "http://xprof/?session_id=warmup_id"
    )
    self.assertEqual(
        m.post_warmup_run_session_xprof_url,
        "http://xprof/?session_id=post_warmup_id",
    )

  def test_post_warmup_with_event_device_time_when_xprof_disabled(self):
    step, ops = fakes.CountingStep(), _EventTimingOps([0.012, 0.018])
    xprof = self.install_xprof(fakes.FakeXprofSessionFactory())
    result = measure_lib._post_warmup_run(
        step,
        ops.to_backend(),
        _make_config(steps=3, xprof_steps=2),
        name="test_cuda_event_time",
    )
    self.assertEmpty(xprof.created)
    self.assertIsNone(result.post_warmup_run_session_xprof_url)
    # 3 E2E wall-time steps + 2 event-timed steps = 5 steps total.
    self.assertEqual(step.calls, 5)
    self.assertEqual(ops.checked, ["out-1", "out-2", "out-3", "out-4", "out-5"])
    self.assertAlmostEqual(
        result.average_post_warmup_device_time_seconds, 0.015
    )

  def test_post_warmup_with_event_device_time_when_xprof_enabled(self):
    step, ops = fakes.CountingStep(), _EventTimingOps([0.012, 0.018])
    xprof = self.install_xprof(fakes.FakeXprofSessionFactory())
    result = measure_lib._post_warmup_run(
        step,
        ops.to_backend(tracer=probes_lib.XprofWarmupTracer()),
        _make_config(steps=3, xprof_steps=2),
        name="test_cuda_event_time_xprof_flag",
    )
    # Event timing replaces the post-warmup XProf session.
    self.assertEmpty(xprof.created)
    self.assertEqual(step.calls, 5)
    self.assertAlmostEqual(
        result.average_post_warmup_device_time_seconds, 0.015
    )

  def test_e2e_wall_time_excludes_event_device_time_profiling(self):
    clock = fakes.FakeClock()
    m = _run_measure(
        fakes.CountingStep(clock=clock, step_seconds=1.0),
        _EventTimingOps([0.012, 0.018]),
        steps=3,
        min_warmup=2,
        xprof_steps=2,
        enable_xprof=False,
        clock=clock,
    )

    # 2 warmup steps + 3 post-warmup steps of 1 s each; 2 event-timed steps
    # are excluded from e2e_wall_time_seconds.
    self.assertEqual(m.e2e_wall_time_seconds, 5.0)
    self.assertAlmostEqual(m.average_post_warmup_device_time_seconds, 0.015)

  def test_post_warmup_recompile_during_event_timed_steps_raises(self):
    step, ops = fakes.CountingStep(), _EventTimingOps(recompile_on_calls={4})
    with self.assertRaises(  # ASSERT_RAISES_OK=benchmark
        measure_lib.PostWarmupRecompileError
    ):
      measure_lib._post_warmup_run(
          step,
          ops.to_backend(),
          _make_config(steps=3, xprof_steps=2),
          name="test_cuda_recompile",
      )

  def test_post_warmup_hook_per_step_and_final_xprof_hook_outside_session(
      self,
  ):
    events = []

    class HookTrackingStep(fakes.CountingStep):

      def run(self):
        events.append("step")
        return super().run()

      def prepare(self) -> None:
        events.append("pre_warmup_init")
        super().prepare()

      def reset(self) -> None:
        events.append("post_warmup_hook")
        super().reset()

    class SessionTrackingOps(fakes.RecordingBackend):

      def await_result(self, out) -> None:
        events.append("await")
        super().await_result(out)

      def check_result(self, out) -> None:
        events.append("check")
        super().check_result(out)

    self.install_xprof(
        fakes.FakeXprofSessionFactory(
            _EventLoggingXprofSession(events, "warmup"),
            _EventLoggingXprofSession(events, "post_warmup"),
        )
    )
    _run_measure(
        HookTrackingStep(),
        SessionTrackingOps(),
        steps=2,
        min_warmup=2,
        xprof_steps=2,
        enable_xprof=True,
    )

    # 2 warmup steps + 2 post-warmup steps + 2 profiled steps = 6 steps, so
    # post_warmup_hook must run exactly 6 times (never twice between warmup and
    # post-warmup), and the final profiled step's post_warmup_hook must run
    # AFTER post_warmup_xprof_end so it is not captured in XSpace.
    self.assertEqual(events.count("step"), 6)
    self.assertEqual(events.count("post_warmup_hook"), 6)
    xprof_start_idx = events.index("post_warmup_xprof_start")
    xprof_end_idx = events.index("post_warmup_xprof_end")
    hooks_inside_xprof = events[xprof_start_idx:xprof_end_idx].count(
        "post_warmup_hook"
    )
    hooks_after_xprof = events[xprof_end_idx:].count("post_warmup_hook")
    self.assertEqual(hooks_inside_xprof, 1)
    self.assertEqual(hooks_after_xprof, 1)

  def test_post_warmup_xprof_runs_host_barrier_after_start_and_before_steps(
      self,
  ):
    events = []

    class BarrierStep(fakes.CountingStep):

      def run(self):
        events.append("step")
        return super().run()

    class BarrierTrackingOps(fakes.RecordingBackend):

      def all_max(self, steps):
        events.append("agree")
        return super().all_max(steps)

      def host_barrier(self) -> None:
        events.append("host_barrier")
        super().host_barrier()

    ops = BarrierTrackingOps()
    self.install_xprof(
        fakes.FakeXprofSessionFactory(
            _EventLoggingXprofSession(events, "post_warmup"),
        )
    )
    measure_lib._post_warmup_run(
        BarrierStep(),
        ops.to_backend(device_time=probes_lib.XProfProbe()),
        _make_config(steps=2, xprof_steps=2),
        name="test_barrier_order",
    )

    xprof_start_idx = events.index("post_warmup_xprof_start")
    xprof_end_idx = events.index("post_warmup_xprof_end")
    inside_xprof = events[xprof_start_idx + 1 : xprof_end_idx]
    self.assertEqual(
        inside_xprof, ["host_barrier", "step", "host_barrier", "step"]
    )
    self.assertEqual(ops.host_barriers, 2)

  def test_post_warmup_recompile_in_final_xprof_post_warmup_hook_raises(self):
    ops = fakes.RecordingBackend()

    class RecompilingFinalHookStep(fakes.CountingStep):

      def reset(self):
        super().reset()
        # 3 timed + 2 profiled = 5th step's hook runs after XprofContext exits.
        if self.calls == 5:
          ops._recompiles += 1  # pylint: disable=protected-access

    self.install_xprof(fakes.FakeXprofSessionFactory())
    with self.assertRaises(  # ASSERT_RAISES_OK=benchmark
        measure_lib.PostWarmupRecompileError
    ):
      measure_lib._post_warmup_run(
          RecompilingFinalHookStep(),
          ops.to_backend(device_time=probes_lib.XProfProbe()),
          _make_config(steps=3, xprof_steps=2),
          name="test_final_xprof_hook_recompile",
      )

  def test_device_time_steps_run_in_lockstep_without_probe(self):
    step, ops = fakes.CountingStep(), fakes.RecordingBackend()
    result = measure_lib._post_warmup_run(
        step,
        ops.to_backend(),
        _make_config(steps=2, xprof_steps=3),
        name="test_lockstep_no_probe",
    )
    self.assertEqual(step.calls, 5)
    self.assertEqual(ops.host_barriers, 3)
    self.assertIsNone(result.post_warmup_run_session_xprof_url)

  def test_final_step_reset_runs_outside_device_time_session(self):
    events: list[str] = []

    class _TrackingStep(fakes.CountingStep):

      def run(self):
        events.append("run")
        return super().run()

      def reset(self):
        events.append("reset")
        super().reset()

    class _TrackingProbe:

      @contextlib.contextmanager
      def session(self, num_steps, *, clock):
        del num_steps, clock
        events.append("session_enter")

        class _Session:

          @contextlib.contextmanager
          def step(self, step_index):
            events.append(f"step_enter:{step_index}")
            try:
              yield
            finally:
              events.append(f"step_exit:{step_index}")

          def result(self):
            events.append("result")
            return device_ops_lib.DeviceTimeResult(average_seconds=0.25)

        try:
          yield _Session()
        finally:
          events.append("session_exit")

    result = measure_lib._post_warmup_run(
        _TrackingStep(),
        fakes.RecordingBackend().to_backend(device_time=_TrackingProbe()),
        _make_config(steps=1, xprof_steps=2),
        name="test_probe_lifecycle",
    )
    session_start = events.index("session_enter")
    self.assertEqual(
        events[session_start:],
        [
            "session_enter",
            "step_enter:0",
            "run",
            "step_exit:0",
            "reset",
            "step_enter:1",
            "run",
            "step_exit:1",
            "session_exit",
            "reset",
            "result",
        ],
    )
    self.assertAlmostEqual(result.average_post_warmup_device_time_seconds, 0.25)


class CudaKinetoProbeTest(seed_test_utils.RepeatableTest):

  def _fake_profiler(self, events: list[str], tokens: list[object]):
    @contextlib.contextmanager
    def _profile(**kwargs):
      del kwargs
      events.append("profiler_enter")
      token = object()
      tokens.append(token)
      try:
        yield token
      finally:
        events.append("profiler_exit")

    return _profile

  def test_drains_prior_work_before_entering_profiler_and_averages(self):
    events: list[str] = []
    tokens: list[object] = []

    class _Sync(fakes.RecordingBackend):

      def await_result(self, out) -> None:
        events.append(f"await:{out}")
        super().await_result(out)

    probe = probes_lib.CudaKinetoProbe(_Sync())
    timings = iter([0.012, 0.018])
    with (
        mock.patch.object(
            torch.profiler, "profile", self._fake_profiler(events, tokens)
        ),
        mock.patch.object(
            probes_lib,
            "cuda_device_time_from_profile",
            autospec=True,
            side_effect=lambda prof: next(timings),
        ),
    ):
      with probe.session(2, clock=fakes.FakeClock()) as session:
        with session.step(0):
          events.append("step:0")
        with session.step(1):
          events.append("step:1")
      result = session.result()

    self.assertEqual(
        events,
        [
            "await:None",
            "profiler_enter",
            "step:0",
            "profiler_exit",
            "await:None",
            "profiler_enter",
            "step:1",
            "profiler_exit",
        ],
    )
    self.assertLen(tokens, 2)
    self.assertAlmostEqual(result.average_seconds, 0.015)
    self.assertIsNone(result.trace_url)

  def test_returns_none_when_any_step_has_no_cuda_events(self):
    probe = probes_lib.CudaKinetoProbe(fakes.RecordingBackend())
    timings = iter([0.012, -1.0])
    with (
        mock.patch.object(
            torch.profiler, "profile", self._fake_profiler([], [])
        ),
        mock.patch.object(
            probes_lib,
            "cuda_device_time_from_profile",
            autospec=True,
            side_effect=lambda prof: next(timings),
        ),
    ):
      with probe.session(2, clock=fakes.FakeClock()) as session:
        with session.step(0):
          pass
        with session.step(1):
          pass
      result = session.result()

    self.assertIsNone(result.average_seconds)
    self.assertIsNone(result.trace_url)


class PureCoreImportsTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      ("measure", measure_lib),
      ("device_ops", device_ops_lib),
      ("step_lib", step_lib),
      ("config", config_lib),
      ("result", result_lib),
  )
  def test_core_module_has_no_framework_or_xprof_imports(self, module):
    source_path = inspect.getsourcefile(module)
    self.assertIsNotNone(source_path)
    with open(source_path, encoding="utf-8") as f:
      tree = ast.parse(f.read(), filename=source_path)
    forbidden = set()
    for node in ast.walk(tree):
      if isinstance(node, ast.Import):
        for alias in node.names:
          parts = alias.name.split(".")
          if parts[0] in ("torch", "jax") or "xprof_adapter" in parts:
            forbidden.add(alias.name)
      elif isinstance(node, ast.ImportFrom):
        parts = (node.module or "").split(".")
        if parts[0] in ("torch", "jax") or "xprof_adapter" in parts:
          forbidden.add(node.module or "")
        for alias in node.names:
          if alias.name in ("torch", "jax", "xprof_adapter"):
            forbidden.add(f"{node.module}.{alias.name}")
    self.assertEmpty(forbidden)


class _ThreadLocalClock:
  """Per-thread `time.perf_counter` fake for independent rank clocks."""

  def __init__(self):
    self._local = threading.local()
    self._lock = threading.Lock()
    self._clocks = []

  def _clock(self) -> fakes.FakeClock:
    if not hasattr(self._local, "clock"):
      clock = fakes.FakeClock()
      self._local.clock = clock
      with self._lock:
        self._clocks.append(clock)
    return self._local.clock

  def __call__(self) -> float:
    return self._clock()()

  def advance(self, seconds: float) -> None:
    self._clock().advance(seconds)

  def sync_all(self) -> None:
    """Advances every registered rank clock to the latest rank's timestamp."""
    with self._lock:
      if not self._clocks:
        return
      latest = max(c.now for c in self._clocks)
      for c in self._clocks:
        c.now = latest


class _CollectiveStep(fakes.CountingStep):
  """Simulated distributed step blocking at a collective each call."""

  def __init__(
      self,
      clock: _ThreadLocalClock,
      barrier: threading.Barrier,
      exit_barrier: threading.Barrier,
      step_seconds=(1.0,),
  ):
    super().__init__(clock=clock, step_seconds=step_seconds)
    self._barrier = barrier
    self._exit_barrier = exit_barrier
    self.call_durations = []

  def run(self):
    start = self.clock()
    self._barrier.wait()
    out = super().run()
    # Wait for all ranks to advance their own clocks before syncing to the
    # slowest rank's timestamp.
    if self._exit_barrier.wait() == 0:
      self.clock.sync_all()
    self._exit_barrier.wait()
    self.call_durations.append(self.clock() - start)
    return out


class MeasureDistributedXprofTest(seed_test_utils.RepeatableTest):
  """Tests `measure()` across threaded ranks when only rank 0 captures xprof."""

  def setUp(self):
    super().setUp()
    self.addCleanup(gc.enable)
    self.addCleanup(gc.unfreeze)
    self.clock = _ThreadLocalClock()
    self.xprof_sessions = fakes.FakeXprofSessionFactory(
        clock=self.clock,
        overhead_seconds=5.0,
        xspace=fakes.make_xspace({"/device:TPU:0": [1]}),
    )
    self.traceme_threads = []

    def _recording_traceme(name, step_num=None):
      del name, step_num
      self.traceme_threads.append(threading.current_thread().name)
      return contextlib.nullcontext()

    self.enter_context(
        mock.patch.object(measure_lib.time, "perf_counter", new=self.clock)
    )
    self.enter_context(
        mock.patch.object(
            probes_lib.xprof_adapter, "XprofSession", self.xprof_sessions
        )
    )
    self.enter_context(
        mock.patch.object(
            probes_lib.xprof_adapter, "TraceMe", _recording_traceme
        )
    )

  def _run_ranks(self, world_size: int, rank_fn):
    results = [None] * world_size
    errors = []
    errors_lock = threading.Lock()

    def _worker(rank: int):
      try:
        results[rank] = rank_fn(rank)
      except BaseException as exc:  # pylint: disable=broad-exception-caught
        with errors_lock:
          errors.append((rank, exc))

    threads = [
        threading.Thread(
            target=_worker, args=(r,), name=f"rank-{r}", daemon=True
        )
        for r in range(world_size)
    ]
    for t in threads:
      t.start()
    for t in threads:
      t.join(timeout=10.0)
      self.assertFalse(t.is_alive(), f"{t.name} hung during measure()")
    if errors:
      rank, exc = errors[0]
      raise AssertionError(f"Rank {rank} failed: {exc}") from exc
    return results

  def test_all_ranks_run_xprof_steps_when_only_rank_0_captures(self):
    host_sync_barrier = threading.Barrier(2, timeout=5.0)
    clock = self.clock

    class _XspaceDeviceOps(fakes.RecordingBackend):

      def host_barrier(self) -> None:
        super().host_barrier()
        if host_sync_barrier.wait() == 0:
          clock.sync_all()
        host_sync_barrier.wait()

      def to_backend(self, *, capture: bool = False, **kwargs):
        if capture:
          kwargs.setdefault("tracer", probes_lib.XprofWarmupTracer())
          kwargs.setdefault(
              "device_time",
              probes_lib.XProfProbe(
                  lambda xspace, expected_steps: 0.4 * (expected_steps or 1)
              ),
          )
        return super().to_backend(**kwargs)

    min_warmup_steps = 2
    post_warmup_steps = 2
    xprof_steps = 2
    # RecordingBackend never recompiles, so warmup stops after min_warmup_steps.
    num_steps = min_warmup_steps + post_warmup_steps + xprof_steps
    collective_barrier = threading.Barrier(2, timeout=5.0)
    exit_barrier = threading.Barrier(2, timeout=5.0)
    steps_by_rank = [
        _CollectiveStep(
            self.clock, collective_barrier, exit_barrier, step_seconds=[1.0]
        )
        for _ in range(2)
    ]
    ops_by_rank = [_XspaceDeviceOps(), _XspaceDeviceOps()]
    config = _make_config(
        min_warmup=min_warmup_steps,
        max_warmup=5,
        steps=post_warmup_steps,
        xprof_steps=xprof_steps,
    )
    metrics_by_rank = self._run_ranks(
        2,
        lambda r: measure_lib.measure(
            steps_by_rank[r],
            ops_by_rank[r].to_backend(capture=(r == 0)),
            config,
            name="dist_xprof",
            clock=self.clock,
        ),
    )

    # Both ranks run the warmup, post-warmup and xprof steps, so their
    # collectives match.
    self.assertEqual(steps_by_rank[0].calls, num_steps)
    self.assertEqual(steps_by_rank[1].calls, num_steps)
    # Only rank 0 starts XprofSessions (warmup + post_warmup) and emits TraceMe;
    # rank 1 never opens a session.
    self.assertLen(self.xprof_sessions.started, 2)
    self.assertEqual(self.traceme_threads, ["rank-0", "rank-0"])
    self.assertEqual(
        metrics_by_rank[0].post_warmup_run_session_xprof_url,
        "http://xprof/?session_id=fake_session",
    )
    self.assertAlmostEqual(
        metrics_by_rank[0].average_post_warmup_device_time_seconds, 0.4
    )
    self.assertIsNone(metrics_by_rank[1].post_warmup_run_session_xprof_url)
    self.assertIsNone(
        metrics_by_rank[1].average_post_warmup_device_time_seconds
    )
    # 2 warmup + 2 timed steps of 1.0s = 4.0s; rank 0's xprof startup/teardown
    # and profiled steps are excluded.
    self.assertAlmostEqual(metrics_by_rank[0].e2e_wall_time_seconds, 4.0)
    # Because host_barrier() aligns all ranks after rank 0 starts XprofContext
    # (5.0s overhead), rank 1 does not enter profiled step 0 early and stall at
    # its collective: both profiled steps take 1.0s on every rank.
    self.assertSequenceAlmostEqual(
        steps_by_rank[0].call_durations[-2:], [1.0, 1.0]
    )
    self.assertSequenceAlmostEqual(
        steps_by_rank[1].call_durations[-2:], [1.0, 1.0]
    )


if __name__ == "__main__":
  absltest.main()
