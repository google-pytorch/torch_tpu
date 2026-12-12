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

"""Tests for perflab/export.py.

The MLCompass upload (`export_lib_borg.export_results_to_mlcompass`) is the
only external boundary; it is replaced with a fake that records the uploaded
records so the tests can check what would reach MLCompass.
"""

from collections.abc import Sequence
import datetime
import json
import types
from unittest import mock

from absl.testing import absltest
from absl.testing import flagsaver
from torch_tpu._internal.benchmarks import export_adapter
from perflab.core import metrics as metrics_lib
from perflab.core import mode as run_mode_lib
from perflab.core import result as result_lib
from perflab.core import target as target_lib
from perflab.runner import export as export_lib
from tests import seed_test_utils


class _FakeMlCompass:
  """Records the MLCompass records uploaded via `export_lib_borg`."""

  def __init__(self):
    self.uploaded = []

  def export_results_to_mlcompass(self, data, **unused_kwargs):
    self.uploaded.append(data)


# The MLCompass upload is the I/O edge only in google3; the OSS export_adapter
# writes TensorBoard events instead, so these tests are skipped there rather
# than faking a different boundary per platform.
@absltest.skipUnless(
    hasattr(export_adapter, "export_lib_borg"),
    "MLCompass export is only available in google3.",
)
class ExportTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self.mlcompass = _FakeMlCompass()
    self.enter_context(
        mock.patch.object(
            export_adapter.export_lib_borg,
            "export_results_to_mlcompass",
            self.mlcompass.export_results_to_mlcompass,
        )
    )
    self.enter_context(
        flagsaver.flagsaver(
            (export_adapter.MLCOMPASS_TRACKING_ID, "uuid-1234"),
            (export_adapter.TEST_SUITE, "model"),
        )
    )

  def test_export_uploads_record_keyed_by_test_name(self):
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=10.0,
        post_warmup_step_time_seconds=0.5,
        peak_device_memory_mb=1024.0,
    )

    export_lib.export_result(
        result_lib.Measured(perf_metrics),
        spec_name="test_model",
        platform=target_lib.Platform.CPU,
        framework=run_mode_lib.Framework.TORCH,
        run_mode=run_mode_lib.RunMode.EAGER_DEFAULT,
    )

    self.assertLen(self.mlcompass.uploaded, 1)
    record = self.mlcompass.uploaded[0]
    self.assertEqual(
        record.test_name, "torch_tpu/cpu/test_model/eager_default/torch"
    )
    self.assertEqual(record.platform, "cpu")
    self.assertEqual(record.parameters, "torch")
    self.assertEqual(record.implementation, "eager_default")
    self.assertEqual(record.metrics, perf_metrics.metric_map())
    self.assertEqual(record.wall_time, 10.0)
    self.assertTrue(record.succeeded)
    self.assertFalse(record.micro_result_key)

  def test_export_with_microbenchmark(self):
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=12.5,
        post_warmup_step_time_seconds=0.25,
    )

    export_lib.export_result(
        result_lib.Measured(perf_metrics),
        spec_name="llama3_8b_forward",
        platform=target_lib.Platform.V6E_1X1,
        framework=run_mode_lib.Framework.TORCHAX,
        run_mode=run_mode_lib.RunMode.COMPILED,
        microbenchmark_name="prefill",
    )
    export_lib.export_result(
        result_lib.Failed(reason="RuntimeError: boom"),
        spec_name="llama3_8b_forward",
        platform=target_lib.Platform.V6E_1X1,
        framework=run_mode_lib.Framework.TORCHAX,
        run_mode=run_mode_lib.RunMode.COMPILED,
        microbenchmark_name="decode",
    )

    self.assertLen(self.mlcompass.uploaded, 2)
    measured, failed = self.mlcompass.uploaded
    self.assertEqual(
        measured.test_name,
        "torch_tpu/v6e_1x1/llama3_8b_forward/compiled/torchax",
    )
    self.assertEqual(measured.micro_result_key, "prefill")
    self.assertEqual(measured.wall_time, 12.5)
    self.assertTrue(measured.succeeded)
    self.assertEqual(failed.micro_result_key, "decode")
    self.assertFalse(failed.succeeded)

  @mock.patch.object(export_adapter, "export_benchmark_skip")
  def test_export_skip(self, mock_export_benchmark_skip):
    export_lib.export_skip(
        spec_name="test_model",
        platform=target_lib.Platform.V7_1X1X1,
        framework=run_mode_lib.Framework.TORCH,
        run_mode=run_mode_lib.RunMode.EAGER_OPTIMIZED,
    )
    mock_export_benchmark_skip.assert_called_once_with(
        spec_name="test_model",
        platform="v7_1x1x1",
        framework="torch",
        run_mode="eager_optimized",
    )

  def test_microbenchmark_name(self):
    self.assertIsNone(
        export_lib.microbenchmark_name(
            types.SimpleNamespace(name="model", microbenchmark_name=None),
            None,
        )
    )
    self.assertEqual(
        export_lib.microbenchmark_name(
            types.SimpleNamespace(name="layer", microbenchmark_name="shape_1"),
            None,
        ),
        "shape_1",
    )
    self.assertEqual(
        export_lib.microbenchmark_name(
            types.SimpleNamespace(name="layer", microbenchmark_name="shape_1"),
            16,
        ),
        "shape_1_bs16",
    )
    self.assertEqual(
        export_lib.microbenchmark_name(
            types.SimpleNamespace(name="model", microbenchmark_name=None),
            16,
        ),
        "bs16",
    )

  @mock.patch.object(export_adapter, "export_benchmark_results")
  def test_export_batch_sweep_case(self, mock_export_benchmark_results):
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=3.0, post_warmup_step_time_seconds=0.5
    )
    export_lib.export_result(
        result_lib.Measured(perf_metrics),
        spec_name="test_model",
        platform=target_lib.Platform.V7_1X1X1,
        framework=run_mode_lib.Framework.TORCH,
        run_mode=run_mode_lib.RunMode.COMPILED,
        microbenchmark_name=export_lib.batch_size_key(16),
        batch_size=16,
    )
    mock_export_benchmark_results.assert_called_once_with(
        spec_name="test_model",
        platform="v7_1x1x1",
        framework="torch",
        run_mode="compiled",
        metrics=perf_metrics.metric_map(),
        succeeded=True,
        wall_time=3.0,
        microbenchmark_name="bs16",
        warmup_xprof_url=None,
        post_warmup_xprof_url=None,
        failure_reason=None,
    )

  @mock.patch.object(export_adapter, "export_benchmark_results")
  def test_export_out_of_memory(self, mock_export_benchmark_results):
    export_lib.export_result(
        result_lib.OutOfMemory(),
        spec_name="test_model",
        platform=target_lib.Platform.B200_1,
        framework=run_mode_lib.Framework.TORCH,
        run_mode=run_mode_lib.RunMode.COMPILED,
        microbenchmark_name=export_lib.batch_size_key(64),
        batch_size=64,
    )
    mock_export_benchmark_results.assert_called_once_with(
        spec_name="test_model",
        platform="b200_1",
        framework="torch",
        run_mode="compiled",
        metrics={"out_of_memory": 1.0, "batch_size": 64.0},
        succeeded=True,
        wall_time=None,
        microbenchmark_name="bs64",
        warmup_xprof_url=None,
        post_warmup_xprof_url=None,
        failure_reason=None,
    )

  @mock.patch.object(export_adapter, "export_benchmark_results")
  def test_export_skipped_after_out_of_memory(
      self, mock_export_benchmark_results
  ):
    export_lib.export_result(
        result_lib.Skipped(reason="prior oom", export_mode="batch_sweep"),
        spec_name="test_model",
        platform=target_lib.Platform.B200_1,
        framework=run_mode_lib.Framework.TORCH,
        run_mode=run_mode_lib.RunMode.COMPILED,
        microbenchmark_name=export_lib.batch_size_key(128),
        batch_size=128,
    )
    mock_export_benchmark_results.assert_called_once_with(
        spec_name="test_model",
        platform="b200_1",
        framework="torch",
        run_mode="compiled",
        metrics={"skipped": 1.0, "batch_size": 128.0},
        succeeded=True,
        wall_time=None,
        microbenchmark_name="bs128",
        warmup_xprof_url=None,
        post_warmup_xprof_url=None,
        failure_reason=None,
    )

  def test_export_forwards_xprof_urls_to_link_map(self):
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=10.0,
        post_warmup_step_time_seconds=0.5,
        warmup_session_xprof_url="http://xprof/?session_id=warmup",
        post_warmup_run_session_xprof_url="http://xprof/?session_id=post",
    )

    export_lib.export_result(
        result_lib.Measured(perf_metrics),
        spec_name="test_model",
        platform=target_lib.Platform.V7_1X1X1,
        framework=run_mode_lib.Framework.TORCH,
        run_mode=run_mode_lib.RunMode.COMPILED,
    )

    self.assertLen(self.mlcompass.uploaded, 1)
    record = self.mlcompass.uploaded[0]
    self.assertEqual(
        record.link_map,
        {
            "warmup_xprof_url": "http://xprof/?session_id=warmup",
            "post_warmup_xprof_url": "http://xprof/?session_id=post",
        },
    )

  def test_export_logs_diagnostics_only_in_result_json_not_mlcompass(self):
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=10.0,
        post_warmup_step_time_seconds=0.01,
        diagnostics={
            "post_warmup_step_time_mean_seconds": 0.03,
            "post_warmup_step_time_p10_seconds": 0.01,
            "post_warmup_step_time_p90_seconds": 0.03,
            "post_warmup_step_time_max_seconds": 0.21,
            "ru_nivcsw": 4.0,
            "non_finite": float("nan"),
        },
    )

    with self.assertLogs(level="INFO") as logs:
      export_lib.export_result(
          result_lib.Measured(perf_metrics),
          spec_name="test_model",
          platform=target_lib.Platform.V7_1X1X1,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
      )

    self.assertLen(self.mlcompass.uploaded, 1)
    uploaded = self.mlcompass.uploaded[0]
    self.assertEqual(uploaded.metrics, perf_metrics.metric_map())
    self.assertNotIn("ru_nivcsw", uploaded.metrics)
    self.assertNotIn("post_warmup_step_time_mean_seconds", uploaded.metrics)

    (line,) = _result_lines(logs.output)
    self.assertNotIn("NaN", line)
    parsed = json.loads(line)
    self.assertEqual(parsed["schema_version"], 1)
    self.assertEqual(
        parsed["diagnostics"],
        {
            "post_warmup_step_time_mean_seconds": 0.03,
            "post_warmup_step_time_p10_seconds": 0.01,
            "post_warmup_step_time_p90_seconds": 0.03,
            "post_warmup_step_time_max_seconds": 0.21,
            "ru_nivcsw": 4.0,
            "non_finite": None,
        },
    )

  def test_bad_diagnostics_value_preserves_primary_result_json(self):
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=10.0,
        post_warmup_step_time_seconds=0.01,
        diagnostics={"bad": object()},  # pytype: disable=wrong-arg-types
    )

    with self.assertLogs(level="INFO") as logs:
      export_lib.export_result(
          result_lib.Measured(perf_metrics),
          spec_name="test_model",
          platform=target_lib.Platform.V7_1X1X1,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
      )

    (line,) = _result_lines(logs.output)
    parsed = json.loads(line)
    self.assertEqual(parsed["spec_name"], "test_model")
    self.assertNotIn("diagnostics", parsed)


def _result_lines(log_output: Sequence[str]) -> list[str]:
  """Returns the JSON payloads of `PERFLAB_RESULT_JSON` INFO log lines."""
  prefix = f"{export_lib.RESULT_LOG_PREFIX} "
  lines = []
  for line in log_output:
    # assertLogs formats records as "<LEVEL>:<logger>:<message>".
    parts = line.split(":", 2)
    if len(parts) == 3 and parts[0] == "INFO" and parts[2].startswith(prefix):
      lines.append(parts[2][len(prefix) :])
  return lines


class ResultLogTest(seed_test_utils.RepeatableTest):
  """Tests for PERFLAB_RESULT_JSON structured log records (shared with OSS)."""

  def _read_results(self, log_output: Sequence[str]) -> list[dict[str, object]]:
    records = [json.loads(line) for line in _result_lines(log_output)]
    for record in records:
      # Each record has a timezone-aware ISO 8601 timestamp.
      timestamp = datetime.datetime.fromisoformat(record.pop("timestamp"))
      self.assertIsNotNone(timestamp.tzinfo)
    return records

  def test_describe_failure(self):
    relayed = RuntimeError(
        "\n\n-- Process 0 terminated with the following error:\nTraceback"
        " (most recent call last):\n  File x\nValueError: factory failed\n"
    )
    for error, reason in (
        (RuntimeError("out of memory"), "RuntimeError: out of memory"),
        (relayed, "ValueError: factory failed"),
        (AssertionError("Expected: 5"), "AssertionError: Expected: 5"),
        (ValueError(), "ValueError"),
        (KeyError("platform"), "KeyError: 'platform'"),
    ):
      with self.subTest(reason=reason):
        self.assertEqual(export_lib.describe_failure(error), reason)
    long_reason = export_lib.describe_failure(RuntimeError("x" * 1000))
    self.assertLen(long_reason, 500)
    self.assertTrue(long_reason.endswith("..."))

  @mock.patch.object(export_adapter, "export_benchmark_results", autospec=True)
  def test_failure_exports_its_reason(self, mock_export_benchmark_results):
    with self.assertLogs(level="INFO") as logs:
      export_lib.export_result(
          result_lib.Failed(reason="RuntimeError: out of memory"),
          spec_name="model",
          platform=target_lib.Platform.V7_1X1X1,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
      )
      export_lib.export_result(
          result_lib.Measured(
              metrics=metrics_lib.PerformanceMetrics(),
              teardown_error="ignored on success",
          ),
          spec_name="model",
          platform=target_lib.Platform.V7_1X1X1,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
      )

    self.assertEqual(
        [
            c.kwargs["failure_reason"]
            for c in mock_export_benchmark_results.mock_calls
        ],
        [
            "RuntimeError: out of memory",
            None,
        ],
    )
    self.assertEqual(
        [r["failure_reason"] for r in self._read_results(logs.output)],
        [
            "RuntimeError: out of memory",
            None,
        ],
    )

  @mock.patch.object(export_adapter, "export_benchmark_results")
  def test_unmeasured_failure_exports_no_metrics(
      self, mock_export_benchmark_results
  ):
    with self.assertLogs(level="INFO") as logs:
      export_lib.export_result(
          result_lib.Failed(reason="RuntimeError: boom"),
          spec_name="model",
          platform=target_lib.Platform.V7_1X1X1,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
      )

    kwargs = mock_export_benchmark_results.call_args.kwargs
    self.assertEqual(kwargs["metrics"], {})
    self.assertIsNone(kwargs["wall_time"])
    self.assertFalse(kwargs["succeeded"])
    (record,) = self._read_results(logs.output)
    self.assertEqual((record["status"], record["metrics"]), ("failed", {}))

  @mock.patch.object(export_adapter, "export_benchmark_results")
  def test_export_logs_structured_json_records(self, unused_mock_export):
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=10.0,
        post_warmup_step_time_seconds=0.5,
        warmup_session_xprof_url="http://xprof/warmup",
        post_warmup_run_session_xprof_url="http://xprof/post_warmup",
    )
    with self.assertLogs(level="INFO") as logs:
      export_lib.export_result(
          result_lib.Measured(perf_metrics),
          spec_name="model",
          platform=target_lib.Platform.V7_2X2X1,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
          microbenchmark_name="prefill",
      )
      export_lib.export_result(
          result_lib.Failed(reason="RuntimeError: boom"),
          spec_name="model",
          platform=target_lib.Platform.B200_1,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.EAGER_DEFAULT,
      )
      export_lib.export_result(
          result_lib.OutOfMemory(),
          spec_name="model",
          platform=target_lib.Platform.B200_1,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
          microbenchmark_name="bs64",
          batch_size=64,
      )

    ok, failed, oom = self._read_results(logs.output)
    self.assertEqual(
        ok,
        {
            "schema_version": 1,
            "spec_name": "model",
            "microbenchmark_name": "prefill",
            "batch_size": None,
            "status": "ok",
            "succeeded": True,
            "metrics": dict(perf_metrics.metric_map()),
            "test_name": "torch_tpu/v7_2x2x1/model/compiled/torch",
            "warmup_xprof_url": "http://xprof/warmup",
            "post_warmup_xprof_url": "http://xprof/post_warmup",
            "failure_reason": None,
        },
    )
    self.assertEqual((failed["status"], failed["succeeded"]), ("failed", False))
    self.assertIsNone(failed["warmup_xprof_url"])
    self.assertEqual(
        failed["test_name"],
        f"torch_tpu/b200_1/model/{run_mode_lib.RunMode.EAGER_DEFAULT.value}/torch",
    )
    self.assertEqual((oom["status"], oom["succeeded"]), ("oom", True))
    self.assertEqual(oom["metrics"], {"out_of_memory": 1.0, "batch_size": 64.0})
    self.assertEqual(oom["batch_size"], 64)

  @mock.patch.object(export_adapter, "export_benchmark_skip")
  def test_export_skip_logs_skipped_result(self, unused_mock_export):
    with self.assertLogs(level="INFO") as logs:
      export_lib.export_skip(
          spec_name="model",
          platform=target_lib.Platform.V7_1X1X1,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
      )

    (skipped,) = self._read_results(logs.output)
    self.assertEqual(skipped["spec_name"], "model")
    self.assertEqual(skipped["status"], "skipped")
    self.assertTrue(skipped["succeeded"])
    self.assertEqual(skipped["metrics"], {"skipped": 1.0})
    self.assertEqual(
        skipped["test_name"], "torch_tpu/v7_1x1x1/model/compiled/torch"
    )

  @mock.patch.object(export_adapter, "export_benchmark_skip", autospec=True)
  @mock.patch.object(export_adapter, "export_benchmark_results", autospec=True)
  def test_unexported_outcomes_log_nothing(
      self, mock_export_benchmark_results, mock_export_benchmark_skip
  ):
    with self.assertNoLogs(level="INFO"):
      for outcome in (
          result_lib.Skipped(reason="filtered", export_mode="none"),
          result_lib.CompletedRemotely(),
      ):
        export_lib.export_result(
            outcome,
            spec_name="model",
            platform=target_lib.Platform.V7_1X1X1,
            framework=run_mode_lib.Framework.TORCH,
            run_mode=run_mode_lib.RunMode.COMPILED,
        )
    mock_export_benchmark_results.assert_not_called()
    mock_export_benchmark_skip.assert_not_called()

  @mock.patch.object(export_adapter, "export_benchmark_results")
  def test_export_logs_non_finite_metrics_as_null(self, unused_mock_export):
    with self.assertLogs(level="INFO") as logs:
      export_lib.export_result(
          result_lib.Measured(
              metrics=metrics_lib.PerformanceMetrics(
                  post_warmup_step_time_seconds=float("nan"),
                  first_step_time_seconds=float("inf"),
                  warmup_overhead_seconds=float("-inf"),
                  peak_device_memory_mb=12.0,
              )
          ),
          spec_name="model",
          platform=target_lib.Platform.CPU,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
      )

    (line,) = _result_lines(logs.output)
    # Strict JSON: no NaN or Infinity tokens.
    self.assertNotIn("NaN", line)
    self.assertNotIn("Infinity", line)
    (record,) = self._read_results(logs.output)
    metrics = record["metrics"]
    self.assertIsNone(metrics["post_warmup_step_time_seconds"])
    self.assertIsNone(metrics["first_step_time_seconds"])
    self.assertIsNone(metrics["warmup_overhead_seconds"])
    self.assertEqual(metrics["peak_device_memory_mb"], 12.0)

  @mock.patch.object(export_adapter, "export_benchmark_results")
  def test_export_survives_result_serialization_failure(self, mock_export):
    with (
        mock.patch.object(
            export_lib.json, "dumps", side_effect=TypeError("not serializable")
        ),
        self.assertLogs(level="INFO") as logs,
    ):
      export_lib.export_result(
          result_lib.Measured(metrics_lib.PerformanceMetrics()),
          spec_name="model",
          platform=target_lib.Platform.CPU,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
      )
    # The results still reach the export adapter.
    mock_export.assert_called_once()
    self.assertEmpty(_result_lines(logs.output))

  @mock.patch.object(
      export_adapter,
      "export_benchmark_results",
      side_effect=RuntimeError("adapter failed"),
  )
  def test_export_logs_result_before_adapter_failure(self, unused_mock_export):
    with (
        self.assertLogs(level="INFO") as logs,
        self.assertRaisesRegex(  # ASSERT_RAISES_OK=export propagates adapter errors after logging the record.
            RuntimeError, "adapter failed"
        ),
    ):
      export_lib.export_result(
          result_lib.Measured(metrics_lib.PerformanceMetrics()),
          spec_name="model",
          platform=target_lib.Platform.CPU,
          framework=run_mode_lib.Framework.TORCH,
          run_mode=run_mode_lib.RunMode.COMPILED,
      )
    (record,) = self._read_results(logs.output)
    self.assertEqual(record["spec_name"], "model")
    self.assertEqual(record["status"], "ok")


if __name__ == "__main__":
  absltest.main()
