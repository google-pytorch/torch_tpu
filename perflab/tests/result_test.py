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

"""Contract tests for perflab config, CaseResult, export_result, and metrics."""

from collections.abc import Sequence
import dataclasses
import json
import pickle
from typing import Any
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
from torch_tpu._internal.benchmarks import export_adapter
from perflab import common
from perflab import config as config_lib
from perflab import context as context_lib
from perflab import export as export_lib
from perflab import metrics as metrics_lib
from perflab import mode as mode_lib
from perflab import result as result_lib
from perflab import run_mode as run_mode_lib
from perflab import target as target_lib
from perflab import workload as workload_lib
from tests import seed_test_utils

_STEP_WORK = workload_lib.StepWork(
    workload=workload_lib.Workload(batch_size=4, seq_len=16),
    samples_per_step=4,
    tokens_per_step=64,
)


def _parse_result_records(log_output: Sequence[str]) -> list[dict[str, Any]]:
  """Extracts parsed JSON payloads from `PERFLAB_RESULT_JSON` log lines."""
  marker = f"{export_lib.RESULT_LOG_PREFIX} "
  records = []
  for line in log_output:
    _, sep, payload = line.partition(marker)
    if sep:
      records.append(json.loads(payload))
  return records


class _FakeExportAdapter:
  """Records payloads delivered across the `export_adapter` boundary."""

  def __init__(self, *, fail_with: Exception | None = None):
    self.results: list[dict[str, Any]] = []
    self.skips: list[dict[str, Any]] = []
    self._fail_with = fail_with

  def export_benchmark_results(self, **kwargs: Any) -> None:
    if self._fail_with is not None:
      raise self._fail_with
    self.results.append(kwargs)

  def export_benchmark_skip(self, **kwargs: Any) -> None:
    self.skips.append(kwargs)


class ConfigTest(seed_test_utils.RepeatableTest):

  def test_run_config_defaults_and_pickle_round_trip(self):
    cfg = config_lib.RunConfig()
    self.assertEqual(cfg.target, target_lib.make_target())
    self.assertIs(cfg.run_scope, context_lib.RunScope.FULL)
    self.assertEqual(
        cfg.measure,
        config_lib.MeasureConfig(
            min_warmup_steps=10,
            max_warmup_steps=20,
            post_warmup_steps=10,
            post_warmup_min_seconds=2.0,
            post_warmup_max_steps=2000,
            pipelined_steps=True,
            device_time_steps=2,
            post_warmup_untimed_steps=4,
            peak_memory_probe_steps=5,
            peak_memory_short_window_max_steps=15,
        ),
    )
    self.assertEqual(
        cfg.profiling,
        config_lib.ProfilingConfig(enable_xprof=False, capture_xprof=False),
    )
    self.assertEqual(
        cfg.sweep,
        config_lib.SweepConfig(
            enabled=False,
            batch_sizes=(1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024),
            run_modes=frozenset({run_mode_lib.RunMode.COMPILED}),
            only=False,
            min_improvement=0.03,
            patience=2,
            patience_min_batch_size=8,
        ),
    )
    self.assertEqual(cfg.skip_behavior, "skip")
    self.assertFalse(cfg.dry_run)
    self.assertTrue(cfg.run_in_subprocess)
    self.assertEqual(cfg.distributed_target_timeout_seconds, 1800.0)
    self.assertFalse(cfg.fake_tensor_smoke)
    self.assertFalse(cfg.count_flops)
    self.assertEqual(pickle.loads(pickle.dumps(cfg)), cfg)

  def test_configs_are_frozen(self):
    for instance, field, value in (
        (config_lib.MeasureConfig(), "device_time_steps", 4),
        (config_lib.ProfilingConfig(), "enable_xprof", True),
        (config_lib.SweepConfig(), "enabled", True),
        (config_lib.RunConfig(), "count_flops", True),
    ):
      with self.assertRaises(  # ASSERT_RAISES_OK=verifies frozen dataclass contract.
          dataclasses.FrozenInstanceError
      ):
        setattr(instance, field, value)


class CaseResultTest(seed_test_utils.RepeatableTest):

  @parameterized.named_parameters(
      (
          "measured_default",
          result_lib.Measured(metrics_lib.PerformanceMetrics()),
      ),
      (
          "measured_populated",
          result_lib.Measured(
              metrics=metrics_lib.PerformanceMetrics(
                  e2e_wall_time_seconds=3.5,
                  post_warmup_step_time_seconds=0.25,
                  pipelined_step_time_seconds=0.2,
                  average_post_warmup_device_time_seconds=0.18,
                  step_work=_STEP_WORK,
                  diagnostics={"ru_nivcsw": 2.0},
              ),
              teardown_error="cleanup failed",
          ),
      ),
      ("completed_remotely", result_lib.CompletedRemotely()),
      ("failed", result_lib.Failed(reason="RuntimeError: boom")),
      ("oom", result_lib.OutOfMemory()),
      ("skipped_default", result_lib.Skipped(reason="filtered")),
      (
          "skipped_known_failure",
          result_lib.Skipped(reason="known", export_mode="known_failure"),
      ),
      (
          "skipped_batch_sweep",
          result_lib.Skipped(reason="prior oom", export_mode="batch_sweep"),
      ),
  )
  def test_pickle_round_trip(self, outcome: result_lib.CaseResult):
    for protocol in (pickle.DEFAULT_PROTOCOL, pickle.HIGHEST_PROTOCOL):
      restored = pickle.loads(pickle.dumps(outcome, protocol=protocol))
      self.assertEqual(restored, outcome)


class ExportResultTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self.adapter = _FakeExportAdapter()
    self.enter_context(
        mock.patch.object(
            export_adapter,
            "export_benchmark_results",
            self.adapter.export_benchmark_results,
        )
    )
    self.enter_context(
        mock.patch.object(
            export_adapter,
            "export_benchmark_skip",
            self.adapter.export_benchmark_skip,
        )
    )

  def _call_export(
      self,
      outcome: result_lib.CaseResult,
      *,
      microbenchmark_name: str | None = None,
      batch_size: int | None = None,
  ) -> None:
    export_lib.export_result(
        outcome,
        spec_name="llama_1b_forward",
        platform=target_lib.Platform.V7_1X1X1,
        framework=mode_lib.Framework.TORCH,
        run_mode=common.RunMode.COMPILED,
        microbenchmark_name=microbenchmark_name,
        batch_size=batch_size,
    )

  @parameterized.named_parameters(
      ("clean", None),
      ("with_teardown_error", "teardown failed"),
  )
  def test_measured_exports_succeeded_metrics(self, teardown_error: str | None):
    perf_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=5.0,
        post_warmup_step_time_seconds=0.5,
        warmup_session_xprof_url="https://xprof.example/warmup",
        post_warmup_run_session_xprof_url="https://xprof.example/post",
        diagnostics={"ru_nivcsw": 3.0},
    )
    with self.assertLogs(level="INFO") as logs:
      self._call_export(
          result_lib.Measured(
              metrics=perf_metrics, teardown_error=teardown_error
          )
      )

    (record,) = _parse_result_records(logs.output)
    self.assertEqual(record["status"], "ok")
    self.assertTrue(record["succeeded"])
    self.assertEqual(record["metrics"], perf_metrics.metric_map())
    self.assertEqual(record["diagnostics"], {"ru_nivcsw": 3.0})
    self.assertIsNone(record["failure_reason"])
    self.assertEqual(
        record["test_name"],
        "torch_tpu/v7_1x1x1/llama_1b_forward/compiled/torch",
    )
    self.assertEmpty(self.adapter.skips)
    (exported,) = self.adapter.results
    self.assertTrue(exported["succeeded"])
    self.assertEqual(exported["wall_time"], 5.0)
    self.assertEqual(exported["metrics"], perf_metrics.metric_map())
    self.assertEqual(
        exported["warmup_xprof_url"], "https://xprof.example/warmup"
    )
    self.assertEqual(
        exported["post_warmup_xprof_url"], "https://xprof.example/post"
    )
    self.assertIsNone(exported["failure_reason"])

  def test_measured_with_default_diagnostics_omits_diagnostics_key(self):
    with self.assertLogs(level="INFO") as logs:
      self._call_export(result_lib.Measured(metrics_lib.PerformanceMetrics()))

    (record,) = _parse_result_records(logs.output)
    self.assertNotIn("diagnostics", record)

  def test_failed_exports_failure_without_metrics(self):
    with self.assertLogs(level="INFO") as logs:
      self._call_export(result_lib.Failed(reason="RuntimeError: boom"))

    (record,) = _parse_result_records(logs.output)
    self.assertEqual(record["status"], "failed")
    self.assertFalse(record["succeeded"])
    self.assertEqual(record["metrics"], {})
    self.assertEqual(record["failure_reason"], "RuntimeError: boom")
    self.assertEmpty(self.adapter.skips)
    (exported,) = self.adapter.results
    self.assertFalse(exported["succeeded"])
    self.assertEqual(exported["metrics"], {})
    self.assertIsNone(exported["wall_time"])
    self.assertEqual(exported["failure_reason"], "RuntimeError: boom")

  def test_oom_exports_batch_sweep_succeeded_record(self):
    with self.assertLogs(level="INFO") as logs:
      self._call_export(
          result_lib.OutOfMemory(), microbenchmark_name="bs32", batch_size=32
      )

    (record,) = _parse_result_records(logs.output)
    self.assertEqual(record["status"], "oom")
    self.assertTrue(record["succeeded"])
    self.assertEqual(record["microbenchmark_name"], "bs32")
    self.assertEqual(record["batch_size"], 32)
    self.assertEqual(
        record["metrics"], {"out_of_memory": 1.0, "batch_size": 32.0}
    )
    self.assertIsNone(record["failure_reason"])
    self.assertEmpty(self.adapter.skips)
    (exported,) = self.adapter.results
    self.assertTrue(exported["succeeded"])
    self.assertEqual(
        exported["metrics"], {"out_of_memory": 1.0, "batch_size": 32.0}
    )
    self.assertIsNone(exported["wall_time"])
    self.assertEqual(exported["microbenchmark_name"], "bs32")

  def test_skipped_none_is_noop(self):
    with self.assertNoLogs(level="INFO"):
      self._call_export(
          result_lib.Skipped(reason="not run", export_mode="none")
      )

    self.assertEmpty(self.adapter.results)
    self.assertEmpty(self.adapter.skips)

  def test_skipped_known_failure_routes_to_export_benchmark_skip(self):
    with self.assertLogs(level="INFO") as logs:
      self._call_export(
          result_lib.Skipped(reason="known bug", export_mode="known_failure"),
          microbenchmark_name="ignored",
          batch_size=8,
      )

    (record,) = _parse_result_records(logs.output)
    self.assertEqual(record["status"], "skipped")
    self.assertTrue(record["succeeded"])
    self.assertIsNone(record["microbenchmark_name"])
    self.assertIsNone(record["batch_size"])
    self.assertEqual(record["metrics"], {"skipped": 1.0})
    self.assertEmpty(self.adapter.results)
    self.assertEqual(
        self.adapter.skips,
        [{
            "spec_name": "llama_1b_forward",
            "platform": "v7_1x1x1",
            "framework": "torch",
            "run_mode": "compiled",
        }],
    )

  def test_skipped_batch_sweep_routes_to_export_benchmark_results(self):
    with self.assertLogs(level="INFO") as logs:
      self._call_export(
          result_lib.Skipped(reason="prior oom", export_mode="batch_sweep"),
          microbenchmark_name="bs64",
          batch_size=64,
      )

    (record,) = _parse_result_records(logs.output)
    self.assertEqual(record["status"], "skipped")
    self.assertTrue(record["succeeded"])
    self.assertEqual(record["microbenchmark_name"], "bs64")
    self.assertEqual(record["batch_size"], 64)
    self.assertEqual(record["metrics"], {"skipped": 1.0, "batch_size": 64.0})
    self.assertEmpty(self.adapter.skips)
    (exported,) = self.adapter.results
    self.assertTrue(exported["succeeded"])
    self.assertEqual(exported["metrics"], {"skipped": 1.0, "batch_size": 64.0})
    self.assertEqual(exported["microbenchmark_name"], "bs64")

  def test_export_result_logs_json_before_adapter_error(self):
    failing = _FakeExportAdapter(fail_with=RuntimeError("upload failed"))
    with (
        mock.patch.object(
            export_adapter,
            "export_benchmark_results",
            failing.export_benchmark_results,
        ),
        self.assertLogs(level="INFO") as logs,
        self.assertRaisesRegex(  # ASSERT_RAISES_OK=verifies JSON log precedes adapter failure propagation.
            RuntimeError, "upload failed"
        ),
    ):
      self._call_export(result_lib.Measured(metrics_lib.PerformanceMetrics()))

    (record,) = _parse_result_records(logs.output)
    self.assertEqual(record["status"], "ok")


class PerformanceMetricsContractTest(seed_test_utils.RepeatableTest):

  def test_defaults_virtual_subclass_and_immutability(self):
    perf_metrics = metrics_lib.PerformanceMetrics()
    self.assertIsNone(perf_metrics.pipelined_step_time_seconds)
    self.assertIsNone(perf_metrics.average_post_warmup_device_time_seconds)
    self.assertIsNone(perf_metrics.diagnostics)
    self.assertIsInstance(perf_metrics, metrics_lib.MetricsInterface)
    self.assertTrue(
        issubclass(metrics_lib.PerformanceMetrics, metrics_lib.MetricsInterface)
    )
    with self.assertRaises(  # ASSERT_RAISES_OK=verifies PerformanceMetrics immutability.
        dataclasses.FrozenInstanceError
    ):
      perf_metrics.step_work = _STEP_WORK  # pytype: disable=not-writable

    updated = dataclasses.replace(perf_metrics, step_work=_STEP_WORK)
    self.assertIsNone(perf_metrics.step_work)
    self.assertEqual(updated.step_work, _STEP_WORK)

  @parameterized.named_parameters(
      (
          "defaults_none",
          metrics_lib.PerformanceMetrics(),
          {
              "num_warmup_steps": 0.0,
              "first_step_time_seconds": 0.0,
              "first_step_time_ms": 0.0,
              "warmup_overhead_seconds": 0.0,
              "warmup_overhead_ms": 0.0,
              "post_warmup_step_time_seconds": 0.0,
              "post_warmup_step_time_ms": 0.0,
              "num_post_warmup_steps": 0.0,
          },
      ),
      (
          "legacy_negative_one_sentinels",
          metrics_lib.PerformanceMetrics(
              pipelined_step_time_seconds=-1.0,
              average_post_warmup_device_time_seconds=-1.0,
          ),
          {
              "num_warmup_steps": 0.0,
              "first_step_time_seconds": 0.0,
              "first_step_time_ms": 0.0,
              "warmup_overhead_seconds": 0.0,
              "warmup_overhead_ms": 0.0,
              "post_warmup_step_time_seconds": 0.0,
              "post_warmup_step_time_ms": 0.0,
              "num_post_warmup_steps": 0.0,
          },
      ),
      (
          "zero_pipelined_omitted_zero_device_time_exported",
          metrics_lib.PerformanceMetrics(
              pipelined_step_time_seconds=0.0,
              num_pipelined_steps=4,
              throughput_step_time_seconds=0.0,
              average_post_warmup_device_time_seconds=0.0,
              step_work=_STEP_WORK,
              model_flops_per_step=2e12,
              peak_flops_per_second=1e15,
          ),
          {
              "num_warmup_steps": 0.0,
              "first_step_time_seconds": 0.0,
              "first_step_time_ms": 0.0,
              "warmup_overhead_seconds": 0.0,
              "warmup_overhead_ms": 0.0,
              "post_warmup_step_time_seconds": 0.0,
              "post_warmup_step_time_ms": 0.0,
              "num_post_warmup_steps": 0.0,
              "average_post_warmup_device_time_seconds": 0.0,
              "average_post_warmup_device_time_ms": 0.0,
              "model_flops_per_step": 2e12,
              "batch_size": 4.0,
              "seq_len": 16.0,
              "samples_per_step": 4.0,
              "tokens_per_step": 64.0,
          },
      ),
      (
          "warmup_only_zero_post_warmup_steps",
          metrics_lib.PerformanceMetrics(
              num_warmup_steps=1,
              first_step_time_seconds=2.0,
              num_post_warmup_steps=0,
              post_warmup_step_time_seconds=0.0,
              throughput_step_time_seconds=None,
          ),
          {
              "num_warmup_steps": 1.0,
              "first_step_time_seconds": 2.0,
              "first_step_time_ms": 2000.0,
              "warmup_overhead_seconds": 0.0,
              "warmup_overhead_ms": 0.0,
              "post_warmup_step_time_seconds": 0.0,
              "post_warmup_step_time_ms": 0.0,
              "num_post_warmup_steps": 0.0,
          },
      ),
      (
          "disabled_or_oom_pipelined_omits_wall_rates",
          metrics_lib.PerformanceMetrics(
              post_warmup_step_time_seconds=0.5,
              num_post_warmup_steps=10,
              pipelined_step_time_seconds=None,
              throughput_step_time_seconds=None,
              average_post_warmup_device_time_seconds=0.25,
              step_work=_STEP_WORK,
              model_flops_per_step=2e12,
              peak_flops_per_second=1e13,
          ),
          {
              "num_warmup_steps": 0.0,
              "first_step_time_seconds": 0.0,
              "first_step_time_ms": 0.0,
              "warmup_overhead_seconds": 0.0,
              "warmup_overhead_ms": 0.0,
              "post_warmup_step_time_seconds": 0.5,
              "post_warmup_step_time_ms": 500.0,
              "num_post_warmup_steps": 10.0,
              "average_post_warmup_device_time_seconds": 0.25,
              "average_post_warmup_device_time_ms": 250.0,
              "model_flops_per_step": 2e12,
              "device_achieved_tflops_per_second": 8.0,
              "device_mfu": 0.8,
              "batch_size": 4.0,
              "seq_len": 16.0,
              "samples_per_step": 4.0,
              "device_samples_per_second": 16.0,
              "tokens_per_step": 64.0,
              "device_tokens_per_second": 256.0,
          },
      ),
      (
          "negative_warmup_overhead",
          metrics_lib.PerformanceMetrics(warmup_overhead_seconds=-0.25),
          {
              "num_warmup_steps": 0.0,
              "first_step_time_seconds": 0.0,
              "first_step_time_ms": 0.0,
              "warmup_overhead_seconds": -0.25,
              "warmup_overhead_ms": -250.0,
              "post_warmup_step_time_seconds": 0.0,
              "post_warmup_step_time_ms": 0.0,
              "num_post_warmup_steps": 0.0,
          },
      ),
      (
          "zero_model_flops_omits_rates_and_mfu",
          metrics_lib.PerformanceMetrics(
              pipelined_step_time_seconds=0.5,
              num_pipelined_steps=8,
              throughput_step_time_seconds=0.5,
              average_post_warmup_device_time_seconds=0.25,
              model_flops_per_step=0.0,
              peak_flops_per_second=1e13,
          ),
          {
              "num_warmup_steps": 0.0,
              "first_step_time_seconds": 0.0,
              "first_step_time_ms": 0.0,
              "warmup_overhead_seconds": 0.0,
              "warmup_overhead_ms": 0.0,
              "post_warmup_step_time_seconds": 0.0,
              "post_warmup_step_time_ms": 0.0,
              "num_post_warmup_steps": 0.0,
              "average_post_warmup_device_time_seconds": 0.25,
              "average_post_warmup_device_time_ms": 250.0,
              "pipelined_step_time_seconds": 0.5,
              "pipelined_step_time_ms": 500.0,
              "num_pipelined_steps": 8.0,
              "model_flops_per_step": 0.0,
          },
      ),
      (
          "zero_peak_flops_omits_mfu",
          metrics_lib.PerformanceMetrics(
              throughput_step_time_seconds=0.5,
              average_post_warmup_device_time_seconds=0.25,
              model_flops_per_step=2e12,
              peak_flops_per_second=0.0,
          ),
          {
              "num_warmup_steps": 0.0,
              "first_step_time_seconds": 0.0,
              "first_step_time_ms": 0.0,
              "warmup_overhead_seconds": 0.0,
              "warmup_overhead_ms": 0.0,
              "post_warmup_step_time_seconds": 0.0,
              "post_warmup_step_time_ms": 0.0,
              "num_post_warmup_steps": 0.0,
              "average_post_warmup_device_time_seconds": 0.25,
              "average_post_warmup_device_time_ms": 250.0,
              "model_flops_per_step": 2e12,
              "achieved_tflops_per_second": 4.0,
              "device_achieved_tflops_per_second": 8.0,
          },
      ),
  )
  def test_metric_map(
      self,
      perf_metrics: metrics_lib.PerformanceMetrics,
      expected: dict[str, float],
  ):
    self.assertEqual(perf_metrics.metric_map(), expected)


if __name__ == "__main__":
  absltest.main()
