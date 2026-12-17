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

"""Base test class for benchmark tests with subprocess isolation.

Runs individual test methods in isolated child processes.

A test method that crashes the interpreter or leaves the device in an unusable
state must not take every later test in the binary down with it.
BaseBenchmarkTest.run executes each test method in a fresh forkserver child and
relays the outcome to the parent's TestResult, so a hard crash, or a hang past
the per-test timeout, is recorded against that one test and the run moves on.

IPC protocol:
  The child transmits a single (outcome, detail, payload) tuple over a
  one-way pipe before exiting:
    (Outcome.SUCCESS, None, payload)      the method passed.
    (Outcome.SKIPPED, reason, payload)    the method called skipTest().
    (Outcome.FAILURE, traceback, payload) an assertion failed.
    (Outcome.ERROR, traceback, payload)   an unexpected exception was raised.
  payload is whatever the method stored in self.isolated_payload (None by
  default); it must be picklable. If the child dies without transmitting, or
  transmits nothing within the timeout, the parent synthesizes Outcome.CRASHED
  or Outcome.TIMED_OUT with a None payload.

Why forkserver rather than subprocess or the other start methods:
  1. fork is unsafe once multithreaded C++ runtimes (CUDA, gRPC, logging)
     are loaded: the child deadlocks or crashes.
  2. spawn re-execs the binary per case, which costs a full interpreter start
     and a re-import of torch for every benchmark. forkserver pays that once.
  3. subprocess.run cannot hand a bound (parameterized) test method to the
     child; re-running the same method by name in the child via pickling the
     TestCase class does that without serializing the method's arguments.
"""

from collections.abc import Mapping, Sequence
import contextlib
import dataclasses
import enum
from multiprocessing import connection as mp_connection
import os
import sys
import traceback
from typing import Any
import unittest

from absl import flags
from absl import logging
from absl.testing import absltest
from torch_tpu._internal.distributed import multiprocessing
from perflab import cases
from perflab import common
from perflab import context as context_lib
from perflab import descriptors
from perflab import device_ops as device_ops_lib
from perflab import discovery as discovery_lib
from perflab import export as export_lib
from perflab import flags as flags_lib
from perflab import measure as measure_lib
from perflab import metrics as metrics_lib
from perflab import mode as mode_lib
from perflab import registry as registry_lib
from perflab import step_lib
from perflab import target as target_lib
from perflab import workload as workload_lib

_DRY_RUN_OUTPUT_FILE = "test_targets.txt"

# Timeout for a child process that has already reported its result to exit
# on its own before killing it. A lingering non-daemon thread (a profiler
# uploader, a compile worker pool) must not block the next test.
_EXIT_GRACE_SECONDS = 60.0

# Timeout for a child process to report its result.
SUBPROCESS_TIMEOUT_SECONDS = 900.0


CaseParams = cases.CaseParams

@dataclasses.dataclass(frozen=True)
class _ThroughputStop:
  """Where the throughput of a benchmark stopped improving in its sweep.

  Attributes:
    batch_size: The batch size at which the sweep stopped; larger ones are not
      run.
    best_batch_size: The batch size with the best throughput up to `batch_size`.
    batch_sizes: The consecutive batch sizes that did not improve on the best
      throughput by --batch_sweep_min_improvement and counted towards
      --batch_sweep_patience, ending at `batch_size`.
  """

  batch_size: int
  best_batch_size: int
  batch_sizes: tuple[int, ...]


def _throughput(
    metrics: metrics_lib.MetricsInterface | metrics_lib.PerformanceMetrics,
) -> float | None:
  """Returns the samples, or else tokens, per second of a case, if known."""
  metric_map = metrics.metric_map()
  for key in ("samples_per_second", "tokens_per_second"):
    value = metric_map.get(key)
    if value:
      return value
  return None


def _find_throughput_stop(
    throughputs: Mapping[int, float],
    min_improvement: float,
    patience: int,
    patience_min_batch_size: int,
) -> _ThroughputStop | None:
  """Returns where the throughputs, by batch size, stop improving, if they do.

  The throughput stops improving once `patience` consecutive batch sizes of at
  least `patience_min_batch_size` each fail to beat the best throughput of the
  smaller batch sizes by `min_improvement`. Any batch size that does resets the
  count. Smaller batch sizes still set the best throughput, but do not count
  towards `patience` when they fail to beat it.

  Args:
    throughputs: The throughput by batch size.
    min_improvement: The fraction by which a batch size must beat the best
      throughput so far to count as an improvement.
    patience: The number of consecutive batch sizes without improvement after
      which the sweep stops.
    patience_min_batch_size: The smallest batch size that counts towards
      `patience` when it does not improve the throughput.
  """
  best_batch_size = None
  best = 0.0
  without_improvement = []
  for batch_size in sorted(throughputs):
    throughput = throughputs[batch_size]
    if best_batch_size is None or throughput >= best * (1 + min_improvement):
      best_batch_size, best = batch_size, throughput
      without_improvement = []
      continue
    if batch_size >= patience_min_batch_size:
      without_improvement.append(batch_size)
    if throughput > best:
      best_batch_size, best = batch_size, throughput
    if len(without_improvement) >= patience:
      return _ThroughputStop(
          batch_size=batch_size,
          best_batch_size=best_batch_size,
          batch_sizes=tuple(without_improvement),
      )
  return None


class SweepController:
  """Tracks per-run batch sweep OOMs, failures, and throughput plateaus."""

  def __init__(self) -> None:
    self._out_of_memory_batch_sizes: dict[tuple[str, common.RunMode], int] = {}
    self._failed_batch_sizes: dict[tuple[str, common.RunMode], int] = {}
    self._throughputs: dict[tuple[str, common.RunMode], dict[int, float]] = {}
    self._stopped_batch_sizes: dict[
        tuple[str, common.RunMode], _ThroughputStop
    ] = {}

  def clear(self) -> None:
    """Clears all recorded batch sweep state."""
    self._out_of_memory_batch_sizes.clear()
    self._failed_batch_sizes.clear()
    self._throughputs.clear()
    self._stopped_batch_sizes.clear()

  def note_out_of_memory(
      self, spec_name: str, mode: common.RunMode, batch_size: int
  ) -> None:
    """Records that a benchmark ran out of device memory at a batch size."""
    key = (spec_name, mode)
    current = self._out_of_memory_batch_sizes.get(key)
    if current is None or batch_size < current:
      self._out_of_memory_batch_sizes[key] = batch_size

  def get_out_of_memory_skip_reason(
      self, spec_name: str, mode: common.RunMode, batch_size: int | None
  ) -> str | None:
    """Returns why a batch sweep case is skipped as too large, or `None`.

    Args:
      spec_name: Name of the benchmark spec being evaluated.
      mode: Execution run mode of the case.
      batch_size: Swept batch size, or `None` for the default (non-sweep) case,
        which is never skipped by sweep OOM tracking.

    Returns:
      Human-readable skip reason if an equal or smaller batch size already hit
      OOM for `(spec_name, mode)`; otherwise `None`.
    """
    if batch_size is None:
      return None
    out_of_memory_batch_size = self._out_of_memory_batch_sizes.get(
        (spec_name, mode)
    )
    if (
        out_of_memory_batch_size is None
        or batch_size < out_of_memory_batch_size
    ):
      return None
    return (
        f"Benchmark {spec_name} ran out of device memory in run mode"
        f" {mode.value} at batch size {out_of_memory_batch_size}, so batch size"
        f" {batch_size} is not run"
    )

  def note_failure(
      self, spec_name: str, mode: common.RunMode, batch_size: int
  ) -> None:
    """Records that a batch sweep case of a benchmark failed at a batch size."""
    key = (spec_name, mode)
    current = self._failed_batch_sizes.get(key)
    if current is None or batch_size < current:
      self._failed_batch_sizes[key] = batch_size

  def note_throughput(
      self,
      spec_name: str,
      mode: common.RunMode,
      batch_size: int,
      throughput: float,
  ) -> None:
    """Records the throughput of a benchmark at a batch size."""
    key = (spec_name, mode)
    self._throughputs.setdefault(key, {})[batch_size] = throughput
    min_improvement = flags_lib.BATCH_SWEEP_MIN_IMPROVEMENT.value
    if min_improvement <= 0:
      return
    stop = _find_throughput_stop(
        self._throughputs[key],
        min_improvement,
        flags_lib.BATCH_SWEEP_PATIENCE.value,
        flags_lib.BATCH_SWEEP_PATIENCE_MIN_BS.value,
    )
    # Recompute the stop from all the throughputs so far rather than keeping an
    # earlier one: the default case runs before the sweep cases, so its batch
    # size can complete the patience before smaller sweep batch sizes run, and
    # one of those may then improve the throughput and undo the stop.
    if stop is None:
      self._stopped_batch_sizes.pop(key, None)
    else:
      self._stopped_batch_sizes[key] = stop

  def note_record(self, data: export_lib.BenchmarkData) -> None:
    """Records what a case's result means for the rest of its batch sweep.

    Includes default cases (`data.batch_size is None`) at their default
    workload batch size so throughput plateaus include the baseline case.
    """
    if data.out_of_memory:
      if data.batch_size is not None:
        self.note_out_of_memory(data.spec_name, data.run_mode, data.batch_size)
      return
    if data.skipped:
      return
    if not data.succeeded:
      if data.batch_size is not None:
        self.note_failure(data.spec_name, data.run_mode, data.batch_size)
      return
    if data.metrics is None:
      return
    batch_size = data.batch_size
    step_work = getattr(data.metrics, "step_work", None)
    if batch_size is None and step_work is not None:
      batch_size = step_work.workload.batch_size
    throughput = _throughput(data.metrics)
    if batch_size is not None and throughput is not None:
      self.note_throughput(
          data.spec_name, data.run_mode, batch_size, throughput
      )

  def get_stop_reason(
      self, spec_name: str, mode: common.RunMode, batch_size: int | None
  ) -> str | None:
    """Returns why a batch sweep case is stopped before execution, or `None`.

    Args:
      spec_name: Name of the benchmark spec being evaluated.
      mode: Execution run mode of the case.
      batch_size: Swept batch size, or `None` for the default (non-sweep) case,
        which is never stopped by batch-sweep early stopping.

    Returns:
      Human-readable stop reason if an equal or smaller batch size hit OOM,
      failed, or reached the throughput plateau for `(spec_name, mode)`;
      otherwise `None`.
    """
    if batch_size is None:
      return None
    out_of_memory_reason = self.get_out_of_memory_skip_reason(
        spec_name, mode, batch_size
    )
    if out_of_memory_reason is not None:
      return out_of_memory_reason
    key = (spec_name, mode)
    failed_batch_size = self._failed_batch_sizes.get(key)
    if failed_batch_size is not None and batch_size >= failed_batch_size:
      return (
          f"Benchmark {spec_name} failed in run mode {mode.value} at batch size"
          f" {failed_batch_size}, so batch size {batch_size} is not run"
      )
    stop = self._stopped_batch_sizes.get(key)
    if stop is not None and batch_size > stop.batch_size:
      sizes = ", ".join(str(b) for b in stop.batch_sizes)
      if len(stop.batch_sizes) == 1:
        not_improved = f"batch size {sizes} improved"
      else:
        not_improved = f"batch sizes {sizes} each improved"
      return (
          f"Benchmark {spec_name} stopped improving its throughput in run mode"
          f" {mode.value}: {not_improved} on the best"
          " throughput of the smaller batch sizes by less than"
          f" {flags_lib.BATCH_SWEEP_MIN_IMPROVEMENT.value:.0%} (the best is at"
          f" batch size {stop.best_batch_size}), so batch size {batch_size} is"
          " not run"
      )
    return None


class Outcome(enum.Enum):
  """How an isolated test method finished."""

  SUCCESS = "success"
  SKIPPED = "skipped"
  FAILURE = "failure"
  ERROR = "error"
  # Synthesized by the parent; never sent by the child.
  CRASHED = "crashed"
  TIMED_OUT = "timed_out"


def _run_in_child(
    cls: type[absltest.TestCase],  # ABSLTEST_OK=Reference to absltest.TestCase
    method_name: str,
    argv: Sequence[str],
    conn: mp_connection.Connection,
) -> None:
  """Executes a single test method and reports its outcome over conn.

  Must be called in a child process.

  Args:
    cls: The test case class.
    method_name: The name of the test method to run.
    argv: Flag arguments to parse before running.
    conn: The connection to send the (outcome, detail, payload) tuple to.
  """
  try:
    flags.FLAGS(list(argv), known_only=True)
    # Enable logging to stderr in the child process. This is the same as the
    # default behavior in the parent process.
    flags.FLAGS.set_default("alsologtostderr", True)
    logging.use_absl_handler()

    instance = cls(method_name)
    setattr(instance, "in_isolated_child", True)
    res = unittest.TestResult()  # UNITTEST_OK=TestResult object for subprocess
    absltest.TestCase.run(  # ABSLTEST_OK=Subprocess runner execution
        instance, res
    )
    payload = getattr(instance, "isolated_payload", None)
    if res.failures:
      conn.send((Outcome.FAILURE, res.failures[0][1], payload))
    elif res.errors:
      conn.send((Outcome.ERROR, res.errors[0][1], payload))
    elif res.skipped:
      conn.send((Outcome.SKIPPED, res.skipped[0][1], payload))
    else:
      conn.send((Outcome.SUCCESS, None, payload))
  except Exception:  # pylint: disable=broad-exception-caught
    conn.send((Outcome.ERROR, traceback.format_exc(), None))
  finally:
    conn.close()
    sys.stdout.flush()
    sys.stderr.flush()


def _kill(process) -> None:
  if process.is_alive():
    process.kill()
  process.join()


def run_isolated(
    cls: type[absltest.TestCase],  # ABSLTEST_OK=Reference to absltest.TestCase
    method_name: str,
    *,
    timeout_seconds: float | None = None,
) -> tuple[Outcome, str | None, Any]:
  """Runs cls(method_name) in a forkserver child and returns its outcome.

  Args:
    cls: The test case class; must be importable by the child (pickled by
      reference).
    method_name: The test method to run.
    timeout_seconds: Kill the child and report Outcome.TIMED_OUT if it has not
      reported within this many seconds. None waits indefinitely.

  Returns:
    The (outcome, detail, payload) tuple described in the module docstring.
  """
  ctx = multiprocessing.get_context("forkserver")
  parent_conn, child_conn = ctx.Pipe(duplex=False)
  process = ctx.Process(
      target=_run_in_child,
      args=(cls, method_name, list(sys.argv), child_conn),
  )
  process.start()
  child_conn.close()

  try:
    if not parent_conn.poll(timeout_seconds):
      _kill(process)
      return (
          Outcome.TIMED_OUT,
          (
              f"{method_name} reported no result within {timeout_seconds} s;"
              " the child process was killed."
          ),
          None,
      )
    try:
      outcome, detail, payload = parent_conn.recv()
    except EOFError:
      # The write end closed without a message: the child died before
      # reporting (device-side assert, SIGSEGV, os._exit).
      process.join(_EXIT_GRACE_SECONDS)
      _kill(process)
      return (
          Outcome.CRASHED,
          (
              f"{method_name} child process exited with code"
              f" {process.exitcode} before reporting a result."
          ),
          None,
      )
  finally:
    parent_conn.close()

  process.join(_EXIT_GRACE_SECONDS)
  _kill(process)
  return outcome, detail, payload


def _record(result, test, outcome: Outcome, detail: str | None) -> None:
  """Translates an Outcome into the matching TestResult call."""
  if outcome == Outcome.SUCCESS:
    result.addSuccess(test)
  elif outcome == Outcome.SKIPPED:
    result.addSkip(test, detail)
  elif outcome == Outcome.FAILURE:
    # Raise and catch so sys.exc_info() provides the (type, value, traceback)
    # tuple expected by TestResult.addFailure.
    try:
      raise AssertionError(f"Subprocess test failed:\n{detail}")
    except AssertionError:
      result.addFailure(test, sys.exc_info())
  else:
    # Raise and catch so sys.exc_info() provides the (type, value, traceback)
    # tuple expected by TestResult.addError.
    try:
      raise RuntimeError(f"Subprocess test {outcome.value}:\n{detail}")
    except RuntimeError:
      result.addError(test, sys.exc_info())


def _get_output_dir(key: str) -> str:
  try:
    return os.environ[key]
  except KeyError:
    raise RuntimeError(
        f"Output directory not set using environment variable {key}"
    )


case_params = cases.case_params
normalize_randomize_ordering_seed = cases.normalize_randomize_ordering_seed
BenchmarkTestLoader = cases.BenchmarkTestLoader


class BaseBenchmarkTest(
    absltest.TestCase  # ABSLTEST_OK=avoid shared lib import
):
  """Base test class for benchmark tests.

  Allows running every test method in its own child process. A test case that
  crashes the device is contained to that case.

  A binary subclasses this together with the `TestCase` of absl's
  `parameterized` module, sets the `framework`, `platform`, `case_params`, and
  `import_failures` attributes, implements the framework hooks
  (`make_device_ops`, `make_run_step`, `reset_state`, and optionally
  `run_context` and `after_measure`), and defines a test method parameterized
  over its cases that calls `run_case`.

  This is a `TestCase` base class with a test method of its own,
  `test_benchmark_imports`. Import this module rather than the class, so that
  test loaders do not collect the class itself.

  Attributes:
    framework: The framework this binary measures; set by the subclass.
    platform: The platform the binary targets; set by the subclass.
    case_params: (spec, mode), plus the batch size of a batch sweep case, behind
      each generated test method name, from case_params(); set by the subclass.
      Lets the parent export a failed record for a child that died before it
      could report.
    import_failures: The benchmark modules that the binary failed to import;
      `test_benchmark_imports` fails if there are any.
    in_isolated_child: True while the method runs inside the child process.
    isolated_payload: Set by the test method in the child; exported by the
      parent. Must be picklable.
    sweep_controller: Per-subclass `SweepController` tracking batch-sweep OOM
      ceilings and skip state across test methods.
  """

  framework: mode_lib.Framework
  platform: target_lib.Platform
  case_params: Mapping[str, CaseParams] = {}
  import_failures: Sequence[discovery_lib.ImportFailure] = ()
  in_isolated_child: bool = False
  isolated_payload: Any = None
  sweep_controller: SweepController

  def __init_subclass__(cls, **kwargs: Any) -> None:
    super().__init_subclass__(**kwargs)
    if "sweep_controller" not in cls.__dict__:
      cls.sweep_controller = SweepController()

  def setUp(self):
    super().setUp()
    log_counter = getattr(logging, "_log_counter_per_token", None)
    if log_counter is not None:
      log_counter.clear()

  def test_benchmark_imports(self):
    if self.import_failures:
      self.fail(
          "benchmark module(s) failed to import:\n  "
          + "\n  ".join(str(f) for f in self.import_failures)
      )

  def should_isolate(self) -> bool:
    # Dry runs only append to a file in TEST_UNDECLARED_OUTPUTS_DIR; keep
    # them in-process rather than paying a child start per line.
    return (
        not self.in_isolated_child
        and flags_lib.RUN_IN_SUBPROCESS.value
        and not flags_lib.DRY_RUN.value
    )

  def _get_parent_skip_reason(self) -> str | None:
    """Returns skip reason if the test method can be skipped without spawning a child.

    Returns:
      The human-readable skip reason string if the test should be skipped in the
      parent process, or None if the test should execute.
    """
    params = self.case_params.get(self._testMethodName)
    if params is None:
      return None
    spec, mode, _ = cases.unpack_case_params(params)
    if self.framework == mode_lib.Framework.TORCHAX and isinstance(
        spec.step, descriptors.Decode
    ):
      return f"TorchAx benchmark does not support stepper {spec.step}"
    skip_reason = cases.get_skip_reason(
        spec,
        mode,
        framework=self.framework,
        device_kind=target_lib.make_target(self.platform).device_kind,
    )
    if flags_lib.SKIP_BEHAVIOR.value == "skip":
      return skip_reason
    if flags_lib.SKIP_BEHAVIOR.value == "run_skipped" and skip_reason is None:
      return (
          f"Benchmark {spec.name} is not skipped for run mode {mode.value},"
          " skipping due to skip_behavior=run_skipped"
      )
    return None

  def run(self, result=None):
    """Runs the test method in a child process and records its outcome.

    Mirrors regular test's startTest/stopTest and the default-result handling
    so runner output, counts and XML reports see the isolated method as an
    ordinary one.

    Args:
      result: The TestResult to populate.

    Returns:
      The populated TestResult.
    """
    if not self.should_isolate():
      return super().run(result)

    orig_result = result
    if result is None:
      result = self.defaultTestResult()
      start_test_run = getattr(result, "startTestRun", None)
      if start_test_run is not None:
        start_test_run()

    result.startTest(self)
    try:
      params = self.case_params.get(self._testMethodName)
      if params is not None:
        spec, mode, batch_size = cases.unpack_case_params(params)
        skip_reason = self._get_parent_skip_reason()
        if skip_reason is not None:
          self.report_skip(spec, mode)
          _record(result, self, Outcome.SKIPPED, skip_reason)
          return result
        if batch_size is not None:
          skip_reason = self.sweep_controller.get_stop_reason(
              spec.name, mode, batch_size
          )
          if skip_reason is not None:
            self.report_batch_sweep_skip(spec, mode, batch_size)
            _record(result, self, Outcome.SKIPPED, skip_reason)
            return result

      outcome, detail, payload = run_isolated(
          self.__class__,
          self._testMethodName,
          timeout_seconds=SUBPROCESS_TIMEOUT_SECONDS,
      )
      if payload is not None:
        export_lib.export(payload)
        self.sweep_controller.note_record(payload)
      elif outcome in (Outcome.CRASHED, Outcome.TIMED_OUT):
        # No payload: the case was skipped, failed before measuring, or the
        # child died. Only the last has no record of its own yet. Reporting
        # the failure also stops the batch sweep of the benchmark.
        if params is not None:
          spec, mode, batch_size = cases.unpack_case_params(params)
          self.report_result(
              spec,
              mode,
              succeeded=False,
              batch_size=batch_size,
              failure_reason=detail,
          )
      elif outcome in (Outcome.FAILURE, Outcome.ERROR) and params is not None:
        # A case that failed before reporting a result still stops the batch
        # sweep of its benchmark.
        spec, mode, batch_size = cases.unpack_case_params(params)
        if batch_size is not None:
          self.sweep_controller.note_failure(spec.name, mode, batch_size)
      _record(result, self, outcome, detail)
    finally:
      result.stopTest(self)
      if orig_result is None:
        stop_test_run = getattr(result, "stopTestRun", None)
        if stop_test_run is not None:
          stop_test_run()
    return result

  def report_result(
      self,
      spec: registry_lib.BenchmarkSpec,
      mode: common.RunMode,
      *,
      succeeded: bool,
      metrics: (
          metrics_lib.MetricsInterface | metrics_lib.PerformanceMetrics | None
      ) = None,
      batch_size: int | None = None,
      failure_reason: str | None = None,
  ) -> None:
    """Exports the case's result, or hands it to the parent to export.

    Args:
      spec: The benchmark of the case.
      mode: The run mode of the case.
      succeeded: Whether the case succeeded.
      metrics: The metrics of the case, if it measured any.
      batch_size: The batch size of a batch sweep case, which keys its results.
      failure_reason: Why a failed case failed, in one line.
    """
    self._report(
        export_lib.make_benchmark_data(
            spec,
            platform=self.platform,
            framework=self.framework,
            run_mode=mode,
            succeeded=succeeded,
            metrics=metrics,
            batch_size=batch_size,
            failure_reason=failure_reason,
        )
    )

  def report_out_of_memory(
      self,
      spec: registry_lib.BenchmarkSpec,
      mode: common.RunMode,
      batch_size: int,
  ) -> None:
    """Exports that a batch sweep case ran out of device memory.

    The parent then skips the larger batch sizes of the benchmark.

    Args:
      spec: The benchmark of the case.
      mode: The run mode of the case.
      batch_size: The batch size that ran out of memory.
    """
    self._report(
        self._batch_sweep_record(spec, mode, batch_size, out_of_memory=True)
    )

  def report_batch_sweep_skip(
      self,
      spec: registry_lib.BenchmarkSpec,
      mode: common.RunMode,
      batch_size: int,
  ) -> None:
    """Exports that a batch sweep case was not run.

    A smaller batch size of the benchmark ran out of device memory or failed in
    the run mode, or its throughput stopped improving at a smaller batch size
    (see `get_stop_reason`), so the case is not run. It is exported as
    skipped, e.g. rather than as out of memory, which it was not measured to
    be.

    Args:
      spec: The benchmark of the case.
      mode: The run mode of the case.
      batch_size: The batch size of the case.
    """
    self._report(self._batch_sweep_record(spec, mode, batch_size, skipped=True))

  def _batch_sweep_record(
      self,
      spec: registry_lib.BenchmarkSpec,
      mode: common.RunMode,
      batch_size: int,
      *,
      out_of_memory: bool = False,
      skipped: bool = False,
  ) -> export_lib.BenchmarkData:
    """Returns the record of a batch sweep case that measured no metrics."""
    return export_lib.make_benchmark_data(
        spec,
        platform=self.platform,
        framework=self.framework,
        run_mode=mode,
        succeeded=True,
        batch_size=batch_size,
        out_of_memory=out_of_memory,
        skipped=skipped,
    )

  def _report(self, data: export_lib.BenchmarkData) -> None:
    """Exports `data`, or hands it to the parent process to export."""
    if self.in_isolated_child:
      self.isolated_payload = data
      return
    export_lib.export(data)
    self.sweep_controller.note_record(data)

  def report_skip(
      self, spec: registry_lib.BenchmarkSpec, mode: common.RunMode
  ) -> None:
    """Exports a skip record if the skipped case is a known failure.

    The record lets dashboards drop the last failure of a benchmark that became
    a known failure. The run modes in `BenchmarkSpec.skipped_run_modes` are not
    recorded, as most of them never ran.

    Args:
      spec: The skipped benchmark.
      mode: The skipped run mode.
    """
    if flags_lib.DRY_RUN.value:
      return
    export_lib.export_known_failure_skip(
        spec_name=spec.name,
        platform=self.platform,
        framework=self.framework,
        run_mode=mode,
    )

  def _dry_run_test(self) -> None:
    """Logs and writes dry run test details to a text file."""
    logging.info(
        "[DRY RUN]: Would have run benchmark test method name %s",
        self._testMethodName,
    )
    output_dir = _get_output_dir("TEST_UNDECLARED_OUTPUTS_DIR")
    txt_path = os.path.join(output_dir, _DRY_RUN_OUTPUT_FILE)
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    with open(txt_path, mode="a", encoding="utf-8") as f:
      f.write(self._testMethodName + "\n")

  def make_device_ops(self, target: target_lib.Target) -> Any:
    """Returns the device operations that measure the cases on `target`."""
    raise NotImplementedError

  def make_backend(self, device_ops: Any) -> device_ops_lib.Backend:
    """Builds the capability `Backend` for `device_ops`."""
    raise NotImplementedError

  def uses_xprof_device_time(self, device_ops: Any) -> bool:
    """Returns whether device-time stepping is gated on `--enable_xprof`."""
    del device_ops  # Unused.
    return True

  def make_run_step(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      mode: common.RunMode,
  ) -> tuple[step_lib.Step, workload_lib.StepWork | None]:
    """Builds the stepper of a benchmark and the work of one of its steps.

    Called inside `run_context`.

    Args:
      spec: The benchmark to build.
      ctx: The context to build the benchmark for, with its resolved workload.
      mode: The run mode to build the benchmark for.

    Returns:
      The stepper of the benchmark and the work of one of its steps, or None if
      the benchmark declares no workload.
    """
    raise NotImplementedError

  def reset_state(
      self,
      target: target_lib.Target,
      device_ops: Any,
      mode: common.RunMode,
  ) -> None:
    """Resets framework and hardware compilation/runtime state before a case."""
    raise NotImplementedError

  def run_context(
      self,
      mode: common.RunMode,
      target: target_lib.Target,
      *,
      allow_data_dependent_fake_outputs: bool = False,
  ) -> contextlib.AbstractContextManager[Any]:
    """Returns the context to build and measure a case in."""
    del mode, target, allow_data_dependent_fake_outputs  # Unused.
    return contextlib.nullcontext()

  def after_measure(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      target: target_lib.Target,
      case_name: str,
      metrics: metrics_lib.PerformanceMetrics,
  ) -> metrics_lib.PerformanceMetrics:
    """Returns updated metrics for a measured case, outside `run_context`."""
    del spec, ctx, target, case_name  # Unused.
    return metrics

  def run_case(
      self,
      spec: registry_lib.BenchmarkSpec,
      mode: common.RunMode,
      batch_size: int | None = None,
  ) -> None:
    """Runs, measures, and reports the case of `spec` in run mode `mode`.

    Args:
      spec: The benchmark to run.
      mode: The run mode to run it in.
      batch_size: The batch size of a batch sweep case, or None to measure the
        benchmark at its own batch size.
    """
    skip_reason = cases.get_skip_reason(
        spec,
        mode,
        framework=self.framework,
        device_kind=target_lib.make_target(self.platform).device_kind,
    )

    if skip_reason is not None and flags_lib.SKIP_BEHAVIOR.value == "skip":
      self.report_skip(spec, mode)
      self.skipTest(skip_reason)
    if skip_reason is None and flags_lib.SKIP_BEHAVIOR.value == "run_skipped":
      self.skipTest(
          f"Benchmark {spec.name} is not skipped for run mode {mode.value},"
          " skipping due to skip_behavior=run_skipped"
      )

    if flags_lib.DRY_RUN.value:
      self._dry_run_test()
      return

    # Batch sizes that the sweep of the benchmark in the run mode stopped
    # before; the parent skips them before starting a child, so this only
    # applies to in-process runs.
    stop_reason = self.sweep_controller.get_stop_reason(
        spec.name, mode, batch_size
    )
    if batch_size is not None and stop_reason is not None:
      self.report_batch_sweep_skip(spec, mode, batch_size)
      self.skipTest(stop_reason)

    if (
        skip_reason is not None
        and flags_lib.SKIP_BEHAVIOR.value == "assert_raise"
    ):
      # Outside assertRaises so that a setup failure (e.g. of the device) is an
      # error rather than the failure that the skipped case is expected to have.
      target, device_ops, ctx = self._set_up_case(spec, mode, batch_size)
      with self.assertRaises(Exception):  # ASSERT_RAISES_OK=benchmark
        self._run_and_measure(spec, mode, target, device_ops, ctx, batch_size)
      return

    try:
      # Inside the reporting try so that setup failures are exported. A batch
      # sweep case that runs out of memory during setup is reported like one
      # that runs out of memory while measuring.
      target, device_ops, ctx = self._set_up_case(spec, mode, batch_size)
      metrics = self._run_and_measure(
          spec, mode, target, device_ops, ctx, batch_size
      )
    except unittest.SkipTest:
      raise
    except Exception as e:
      if batch_size is not None and common.is_out_of_memory(e):
        # The batch size bounds what fits, rather than failing the sweep.
        self.report_out_of_memory(spec, mode, batch_size)
        self.skipTest(
            f"{spec.name} ran out of device memory at batch size"
            f" {batch_size}: {e}"
        )
      self.report_result(
          spec,
          mode,
          succeeded=False,
          batch_size=batch_size,
          failure_reason=export_lib.describe_failure(e),
      )
      raise

    self.report_result(
        spec, mode, succeeded=True, metrics=metrics, batch_size=batch_size
    )

  def _set_up_case(
      self, spec, mode, batch_size
  ) -> tuple[target_lib.Target, Any, context_lib.Context]:
    """Returns the target, device ops, and context of a case, set up to run."""
    try:
      target = target_lib.make_target(self.platform, dtype=spec.dtype)
      device_ops = self.make_device_ops(target)
      ctx = registry_lib.resolve_context(
          spec,
          context_lib.Context(
              target=target,
              run_scope=flags_lib.RUN_SCOPE.value,
              fake_tensor_smoke=mode_lib.fake_tensor_smoke_enabled(),
          ),
          batch_size,
      )
      self.reset_state(target, device_ops, mode)
    except target_lib.UnsupportedBenchmark as e:
      self.skipTest(f"{spec.name}: {e}")
    return target, device_ops, ctx

  def _run_and_measure(
      self, spec, mode, target, device_ops, ctx, batch_size
  ) -> metrics_lib.PerformanceMetrics:
    case_name = (
        f"{spec.name}_{mode.value}"
        if batch_size is None
        else cases.batch_sweep_case_name(spec.name, batch_size, mode)
    )
    try:
      with self.run_context(
          mode,
          target,
          allow_data_dependent_fake_outputs=(
              spec.allow_data_dependent_fake_outputs
          ),
      ):
        run_step, step_work = self.make_run_step(spec, ctx, mode)
        metrics = measure_lib.measure(
            run_step,
            self.make_backend(device_ops),
            flags_lib.measure_config_from_flags(
                uses_xprof_device_time=self.uses_xprof_device_time(device_ops)
            ),
            name=case_name,
        )
    except target_lib.UnsupportedBenchmark as e:
      self.skipTest(f"{spec.name}: {e}")
    metrics = dataclasses.replace(metrics, step_work=step_work)

    # After measuring and outside the run context, so that it changes neither
    # the measured times nor the state of the measured device.
    metrics = self.after_measure(spec, ctx, target, case_name, metrics)

    logging.info("Metrics for %s:\n%s", case_name, metrics)
    self._assert_measured(metrics)
    return metrics

  def _assert_measured(self, metrics: metrics_lib.PerformanceMetrics) -> None:
    self.assertGreater(metrics.e2e_wall_time_seconds, 0.0)
    self.assertGreater(metrics.first_step_time_seconds, 0.0)
    if flags_lib.POST_WARMUP_STEPS.value > 0:
      self.assertGreater(metrics.post_warmup_step_time_seconds, 0.0)
