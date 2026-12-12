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

"""Structured logging and export of benchmark `CaseResult` outcomes."""

from collections.abc import Mapping
import datetime
import json
import math
import re
from typing import Any

from absl import logging
from torch_tpu._internal.benchmarks import export_adapter
from perflab.core import metrics as metrics_lib
from perflab.core import mode as run_mode_lib
from perflab.core import registry as registry_lib
from perflab.core import result as result_lib
from perflab.core import target as target_lib

# The metric that a batch sweep case that ran out of device memory exports, with
# its `batch_size`, instead of its performance metrics.
OUT_OF_MEMORY_METRIC = "out_of_memory"

# The metric that a batch sweep case that was not run exports, with its
# `batch_size`, because a smaller batch size of its benchmark ran out of device
# memory. Like the skip records of `export_skip`, but keyed by the batch size.
SKIPPED_METRIC = "skipped"


# Log-line prefix for the machine-readable JSON record that `export_result` and
# `export_skip` emit for every case, so results are structured and parseable
# from test and runner logs whether or not an external exporter is configured.
# If a log contains more than one record for a case, the last record per
# (test_name, microbenchmark_name) wins.
RESULT_LOG_PREFIX = "PERFLAB_RESULT_JSON"

# The version of the record format logged with `RESULT_LOG_PREFIX`. Bump it
# when a change to the format can break its readers.
_RESULTS_SCHEMA_VERSION = 1


def batch_size_key(batch_size: int) -> str:
  """Returns the microbenchmark name of a batch sweep case, e.g. `bs16`."""
  return f"bs{batch_size}"


# The longest failure reason that is exported, in characters.
_MAX_FAILURE_REASON_LENGTH = 500
# A line that already starts with an exception class prefix, e.g.
# "RuntimeError: ..." or "torch.OutOfMemoryError: ...".
_NAMED_ERROR_RE = re.compile(
    r"[A-Za-z_][\w.]*(?:Error|Exception|Warning|Interrupt|Exit): "
)


def describe_failure(e: BaseException) -> str:
  """Returns why `e` failed a case, in one line.

  The last line of the message, which for an exception relayed from another
  process (e.g. `torch.multiprocessing`) is the original one's, prefixed with
  the exception type unless the line already names it.

  Args:
    e: The exception that failed the case.
  """
  lines = [line.strip() for line in str(e).strip().splitlines()]
  lines = [line for line in lines if line]
  name = type(e).__name__
  if not lines:
    reason = name
  elif _NAMED_ERROR_RE.match(lines[-1]):
    reason = lines[-1]
  else:
    reason = f"{name}: {lines[-1]}"
  if len(reason) > _MAX_FAILURE_REASON_LENGTH:
    reason = reason[: _MAX_FAILURE_REASON_LENGTH - 3] + "..."
  return reason


def microbenchmark_name(
    spec: registry_lib.BenchmarkSpec, batch_size: int | None
) -> str | None:
  """Returns the key that a case exports its results under, if any.

  Args:
    spec: The benchmark of the case; its `microbenchmark_name` keys all of its
      results.
    batch_size: The batch size of a batch sweep case, which also keys its
      results (`bs<N>`), or None.
  """
  if batch_size is None:
    return spec.microbenchmark_name
  key = batch_size_key(batch_size)
  return (
      f"{spec.microbenchmark_name}_{key}" if spec.microbenchmark_name else key
  )


def _finite_or_none(value: Any) -> Any:
  """Returns `value`, or None for a NaN or infinite float, which JSON lacks."""
  if isinstance(value, float) and not math.isfinite(value):
    return None
  return value


def _test_name(
    *,
    spec_name: str,
    platform: target_lib.Platform,
    framework: run_mode_lib.Framework,
    run_mode: run_mode_lib.RunMode,
) -> str:
  """Returns the test name that the export adapter exports a case under.

  The name, `torch_tpu/{platform}/{spec}/{run_mode}/{framework}`, identifies
  the platform, run mode and framework of a record.

  Args:
    spec_name: The name of the benchmark spec.
    platform: The hardware platform of the run.
    framework: The execution framework.
    run_mode: The execution run mode.
  """
  return (
      f"torch_tpu/{platform.value}/{spec_name}/{run_mode.value}/"
      f"{framework.value}"
  )


def _log_result(
    *,
    spec_name: str,
    microbenchmark_name: str | None,
    batch_size: int | None,
    status: str,
    succeeded: bool,
    metrics: Mapping[str, Any],
    test_name: str,
    warmup_xprof_url: str | None = None,
    post_warmup_xprof_url: str | None = None,
    diagnostics: Mapping[str, Any] | None = None,
    failure_reason: str | None = None,
) -> None:
  """Logs a machine-readable JSON record prefixed with `RESULT_LOG_PREFIX`.

  Any failure to build or log the record is logged rather than raised: emitting
  the structured log line must never fail a benchmark.

  Args:
    spec_name: The name of the benchmark spec.
    microbenchmark_name: The name of the microbenchmark, if any.
    batch_size: The batch size of a batch sweep case, or None.
    status: One of "ok", "failed", "skipped" and "oom".
    succeeded: Whether the record counts as succeeded, as exported.
    metrics: The exported metrics. NaN and infinite values are written as null.
    test_name: The test name of the run, as exported by `_test_name`.
    warmup_xprof_url: The XProf URL of the warmup run, if profiled.
    post_warmup_xprof_url: The XProf URL of the post-warmup run, if profiled.
    diagnostics: Optional run diagnostics written only to `PERFLAB_RESULT_JSON`
      when non-empty.
    failure_reason: One-line summary of why a failed case failed, or None.
  """
  try:
    record = {
        "schema_version": _RESULTS_SCHEMA_VERSION,
        "spec_name": spec_name,
        "microbenchmark_name": microbenchmark_name,
        "batch_size": batch_size,
        "status": status,
        "succeeded": succeeded,
        "metrics": {
            name: _finite_or_none(value) for name, value in metrics.items()
        },
        "test_name": test_name,
        "warmup_xprof_url": warmup_xprof_url,
        "post_warmup_xprof_url": post_warmup_xprof_url,
        "failure_reason": failure_reason,
        "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }
    if diagnostics:
      try:
        record["diagnostics"] = {
            str(name): _finite_or_none(float(value))
            for name, value in diagnostics.items()
        }
      except Exception:  # pylint: disable=broad-exception-caught
        logging.exception("Failed to serialize diagnostics for %s", spec_name)
    line = json.dumps(record, sort_keys=True, allow_nan=False)
    logging.info("%s %s", RESULT_LOG_PREFIX, line)
    logging.flush()
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception("Failed to log the result of %s", spec_name)


def export_skip(
    *,
    spec_name: str,
    platform: target_lib.Platform,
    framework: run_mode_lib.Framework,
    run_mode: run_mode_lib.RunMode,
) -> None:
  """Exports that a benchmark case was skipped as a known failure.

  A skipped case reports no result, so without this record dashboards would
  keep showing its last failure until it goes stale.

  Args:
    spec_name: The name of the benchmark spec.
    platform: The hardware platform the benchmark was skipped on.
    framework: The execution framework.
    run_mode: The execution run mode.
  """
  # Like the skip record of the export adapter, which counts as succeeded.
  _log_result(
      spec_name=spec_name,
      microbenchmark_name=None,
      batch_size=None,
      status="skipped",
      succeeded=True,
      metrics={SKIPPED_METRIC: 1.0},
      test_name=_test_name(
          spec_name=spec_name,
          platform=platform,
          framework=framework,
          run_mode=run_mode,
      ),
  )
  export_adapter.export_benchmark_skip(
      spec_name=spec_name,
      platform=platform.value,
      framework=framework.value,
      run_mode=run_mode.value,
  )


def export_result(
    result: result_lib.CaseResult,
    *,
    spec_name: str,
    platform: target_lib.Platform,
    framework: run_mode_lib.Framework,
    run_mode: run_mode_lib.RunMode,
    microbenchmark_name: str | None = None,
    batch_size: int | None = None,
) -> None:
  """Exports a `CaseResult` via the JSON-log-first export contract.

  Args:
    result: Domain outcome for the benchmark case.
    spec_name: Name of the benchmark spec.
    platform: Hardware platform the case ran on.
    framework: Execution framework.
    run_mode: Execution run mode.
    microbenchmark_name: Optional microbenchmark key (e.g. `bs16`).
    batch_size: Batch size for batch-sweep cases, or None.
  """
  warmup_xprof_url: str | None = None
  post_warmup_xprof_url: str | None = None
  diagnostics: Mapping[str, Any] | None = None
  failure_reason: str | None = None
  wall_time: float | None = None

  match result:
    case result_lib.CompletedRemotely() | result_lib.Skipped(
        export_mode="none"
    ):
      return
    case result_lib.Skipped(export_mode="known_failure"):
      export_skip(
          spec_name=spec_name,
          platform=platform,
          framework=framework,
          run_mode=run_mode,
      )
      return
    case result_lib.Measured(metrics=perf_metrics):
      # Teardown errors still export the completed measurement as succeeded.
      status = "ok"
      succeeded = True
      metrics = perf_metrics.metric_map()
      wall_time = perf_metrics.e2e_wall_time_seconds
      if isinstance(perf_metrics, metrics_lib.PerformanceMetrics):
        warmup_xprof_url = perf_metrics.warmup_session_xprof_url
        post_warmup_xprof_url = perf_metrics.post_warmup_run_session_xprof_url
        diagnostics = perf_metrics.diagnostics
    case result_lib.Failed(reason=reason):
      # A case that failed before measuring exports no metrics rather than
      # default zeros, which would read as real measurements.
      status = "failed"
      succeeded = False
      metrics = {}
      failure_reason = reason
    case result_lib.OutOfMemory():
      status = "oom"
      succeeded = True
      metrics = {OUT_OF_MEMORY_METRIC: 1.0}
      if batch_size is not None:
        metrics["batch_size"] = float(batch_size)
    case result_lib.Skipped(export_mode="batch_sweep"):
      status = "skipped"
      succeeded = True
      metrics = {SKIPPED_METRIC: 1.0}
      if batch_size is not None:
        metrics["batch_size"] = float(batch_size)
    case _:
      raise ValueError(  # RAW_RAISE_OK=benchmark
          f"Unsupported case result: {result!r}"
      )

  # Logged first, so that a failed export still leaves a record in the log.
  _log_result(
      spec_name=spec_name,
      microbenchmark_name=microbenchmark_name,
      batch_size=batch_size,
      status=status,
      succeeded=succeeded,
      metrics=metrics,
      test_name=_test_name(
          spec_name=spec_name,
          platform=platform,
          framework=framework,
          run_mode=run_mode,
      ),
      warmup_xprof_url=warmup_xprof_url,
      post_warmup_xprof_url=post_warmup_xprof_url,
      diagnostics=diagnostics,
      failure_reason=failure_reason,
  )
  export_adapter.export_benchmark_results(
      spec_name=spec_name,
      platform=platform.value,
      framework=framework.value,
      run_mode=run_mode.value,
      metrics=metrics,
      succeeded=succeeded,
      wall_time=wall_time,
      microbenchmark_name=microbenchmark_name,
      warmup_xprof_url=warmup_xprof_url,
      post_warmup_xprof_url=post_warmup_xprof_url,
      failure_reason=failure_reason,
  )
