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

"""Behavioral unit tests for the unified perflab runner stack."""

from collections.abc import Iterator
import contextlib
import dataclasses
import gc
import json
import os
import re
from typing import Any
from unittest import mock
import weakref
from xml.etree import ElementTree

from absl import flags
from absl import logging
from absl.testing import absltest
from absl.testing import flagsaver
from absl.testing import parameterized
import torch
from torch_tpu._internal.distributed import multiprocessing as dist_mp
from perflab import batch_sweep_benchmarks
from perflab import run as run_lib
from perflab.core import config as config_lib
from perflab.core import context as context_lib
from perflab.core import descriptors
from perflab.core import device_ops as device_ops_lib
from perflab.core import discovery as discovery_lib
from perflab.core import metrics as metrics_lib
from perflab.core import mode as run_mode_lib
from perflab.core import registry as registry_lib
from perflab.core import result as result_lib
from perflab.core import target as target_lib
from perflab.core import workload as workload_lib
from perflab.frameworks.torch import torch_framework
from perflab.runner import cli
from perflab.runner import export as export_lib
from perflab.runner import loader as loader_lib
from perflab.runner import planner
from perflab.runner import reporter as reporter_lib
from perflab.runner import run_case as run_case_lib
from perflab.runner import sharding
from perflab.runner import sweep as sweep_lib
from perflab.runner.executors import distributed as dist_exec
from perflab.runner.executors import forkserver as fork_exec
from perflab.runner.executors import inproc as inproc_exec
from perflab.tests import fakes
from tests.distributed import worker_supervisor

_PERFLAB_METRICS_RE = re.compile(
    r"Metrics for (?P<name>\S+):\s*"
    r"PerformanceMetrics\([^)]*?"
    r"post_warmup_step_time_seconds=(?P<post_warmup>[0-9.]+)[^)]*?\)",
    re.DOTALL,
)


class _TrackedStep:
  """Minimal `Step` whose lifetime can be tracked via `weakref`."""

  supports_pipelining = False

  def __init__(self, *, error: BaseException | None = None) -> None:
    self._error = error

  def prepare(self) -> None:
    pass

  def materialize(self) -> None:
    pass

  def run(self) -> Any:
    if self._error is not None:
      raise self._error
    return "ok"

  def reset(self) -> None:
    pass


class _FakeFramework:
  """Stateful in-memory `Framework` double for `run_case` and executor tests."""

  def __init__(
      self,
      *,
      step_factory: Any = None,
      teardown_error: BaseException | None = None,
      flops_total: float | None = None,
      peak_flops: float | None = None,
      supports_decode: bool = True,
  ) -> None:
    self._step_factory = step_factory or (
        lambda spec, ctx, mode: _TrackedStep()
    )
    self._teardown_error = teardown_error
    self._flops_total = flops_total
    self._peak_flops = peak_flops
    self._supports_decode = supports_decode
    self.reset_calls: list[tuple[target_lib.Platform, run_mode_lib.RunMode]] = (
        []
    )
    self.built_max_autotune: list[bool] = []
    self.seen_profiling: list[config_lib.ProfilingConfig] = []

  @property
  def framework(self) -> run_mode_lib.Framework:
    return run_mode_lib.Framework.TORCH

  def supports(self, step: descriptors.StepKind) -> bool:
    if not self._supports_decode and isinstance(step, descriptors.Decode):
      return False
    return True

  def uses_xprof_device_time(self, target: target_lib.Target) -> bool:
    return target.device_kind != target_lib.DeviceKind.CUDA

  def build_step(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      mode: run_mode_lib.RunMode,
      config: config_lib.RunConfig,
  ) -> Any:
    self.built_max_autotune.append(config.sweep.enabled)
    return self._step_factory(spec, ctx, mode)

  def make_backend(
      self,
      target: target_lib.Target,
      coordinator: device_ops_lib.Coordinator,
      profiling: config_lib.ProfilingConfig,
  ) -> device_ops_lib.Backend:
    del target, coordinator
    self.seen_profiling.append(profiling)
    return fakes.RecordingBackend().to_backend()

  @contextlib.contextmanager
  def run_context(
      self,
      mode: run_mode_lib.RunMode,
      target: target_lib.Target,
      ctx: context_lib.Context,
      spec: registry_lib.BenchmarkSpec,
  ) -> Iterator[None]:
    del mode, target, ctx, spec
    yield
    if self._teardown_error is not None:
      raise self._teardown_error

  def reset_state(
      self, target: target_lib.Target, mode: run_mode_lib.RunMode
  ) -> None:
    self.reset_calls.append((target.platform, mode))

  def after_measure(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      target: target_lib.Target,
      case_name: str,
      metrics: metrics_lib.PerformanceMetrics,
      config: config_lib.RunConfig,
  ) -> metrics_lib.PerformanceMetrics:
    del spec, ctx, target, case_name
    if not config.count_flops or self._flops_total is None:
      return metrics
    return dataclasses.replace(
        metrics,
        model_flops_per_step=self._flops_total,
        peak_flops_per_second=self._peak_flops,
    )


def _make_spec(
    name: str,
    *,
    step: descriptors.StepKind | None = None,
    batch_size: int | None = 4,
    seq_len: int | None = 128,
    skipped_run_modes: frozenset[str] = frozenset(),
    presubmit: registry_lib.PresubmitPolicy = registry_lib.PresubmitPolicy.RUN,
    presubmit_reason: str | None = None,
    fake_tensor_smoke_skip_reason: Any = None,
    devices_per_replica: Any = None,
    microbenchmark_name: str | None = None,
) -> registry_lib.BenchmarkSpec:
  workload_fn = (
      None
      if batch_size is None
      else registry_lib.scoped_workload(
          full=workload_lib.Workload(batch_size, seq_len)
      )
  )
  kwargs: dict[str, Any] = dict(
      name=name,
      step=step or descriptors.Forward(),
      workload=workload_fn,
      skipped_run_modes=skipped_run_modes,
      presubmit=presubmit,
      presubmit_reason=presubmit_reason,
      fake_tensor_smoke_skip_reason=fake_tensor_smoke_skip_reason,
      microbenchmark_name=microbenchmark_name,
  )
  if devices_per_replica is not None:
    kwargs["devices_per_replica"] = devices_per_replica
  return fakes.tiny_spec(**kwargs)


def _valid_metrics(
    *,
    step_time: float = 0.25,
    batch_size: int | None = None,
) -> metrics_lib.PerformanceMetrics:
  step_work = (
      None
      if batch_size is None
      else workload_lib.step_work(
          workload_lib.Workload(batch_size), descriptors.Forward()
      )
  )
  return metrics_lib.PerformanceMetrics(
      e2e_wall_time_seconds=1.5,
      num_warmup_steps=2,
      first_step_time_seconds=0.5,
      post_warmup_step_time_seconds=step_time,
      num_post_warmup_steps=4,
      throughput_step_time_seconds=step_time,
      step_work=step_work,
  )


class PlannerAndShardingTest(
    parameterized.TestCase,  # ABSLTEST_OK=pure runner unit tests
):

  @parameterized.named_parameters(
      ("exact", "llama_forward_compiled", ["llama_forward_compiled"]),
      (
          "method_prefix",
          "test_benchmark_llama_forward_compiled",
          ["llama_forward_compiled"],
      ),
      (
          "benchmark_class_prefix",
          "BenchmarkTest.test_benchmark_llama_*",
          ["llama_forward_compiled", "llama_decode_compiled"],
      ),
      (
          "torchax_class_prefix",
          "TorchaxBenchmarkTest.test_benchmark_*_compiled",
          [
              "llama_forward_compiled",
              "llama_decode_compiled",
              "gemma_forward_compiled",
          ],
      ),
      (
          "star_class_prefix",
          "*.test_benchmark_gemma_*",
          ["gemma_forward_compiled", "gemma_forward_eager_default"],
      ),
      (
          "leading_star_with_test_benchmark_prefix",
          "*test_benchmark_gemma_forward_compiled*",
          ["gemma_forward_compiled"],
      ),
      (
          "exclude_leading_star_with_test_benchmark_prefix",
          "-*test_benchmark_gemma_*",
          ["llama_forward_compiled", "llama_decode_compiled"],
      ),
      (
          "multi_token_and_exclusion",
          "llama_* gemma_* -*_decode_* -*_eager_default",
          ["llama_forward_compiled", "gemma_forward_compiled"],
      ),
      (
          "exclusion_only",
          "-*_compiled",
          ["gemma_forward_eager_default"],
      ),
  )
  def test_filter_parsing_and_matching(self, raw_filter, expected):
    universe = [
        "llama_forward_compiled",
        "llama_decode_compiled",
        "gemma_forward_compiled",
        "gemma_forward_eager_default",
    ]
    includes, excludes = planner.parse_filter(raw_filter)
    matched = [
        name
        for name in universe
        if planner.matches_filter(name, includes, excludes)
    ]
    self.assertEqual(matched, expected)

  @parameterized.parameters(1, 8, 50)
  def test_single_device_sharding_matches_stable_hash_and_groups_sweeps(
      self, total_shards
  ):
    reg = registry_lib.Registry.from_specs(
        [_make_spec(f"model_{i}_forward", batch_size=4) for i in range(25)]
    )
    opt_ins = {
        "model_2_forward": batch_sweep_benchmarks.BatchSweepOptIn(),
        "model_7_forward": batch_sweep_benchmarks.BatchSweepOptIn(
            max_batch_size=16, max_batch_size_reason="cap for test"
        ),
        "model_11_forward": batch_sweep_benchmarks.BatchSweepOptIn(),
    }
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.V7_1X1X1),
        sweep=config_lib.SweepConfig(
            enabled=True,
            batch_sizes=(1, 2, 4, 8, 16, 32),
            run_modes=frozenset({run_mode_lib.RunMode.COMPILED}),
        ),
    )

    seen_defaults: dict[str, int] = {}
    sweep_shards: dict[str, set[int]] = {}
    sweep_orders: dict[str, list[int]] = {}
    for shard_idx in range(total_shards):
      plan = planner.plan_cases(
          reg,
          framework=run_mode_lib.Framework.TORCH,
          framework_supports=lambda _: True,
          config=cfg,
          sharding_strategy=sharding.ShardingStrategy.HASH_PRE_SKIP,
          shard_index=shard_idx,
          total_shards=total_shards,
          batch_sweep_opt_ins=opt_ins,
      )
      self.assertEmpty(plan.shared_skips)
      for case in plan.shard_cases:
        if case.ref.batch_size is None:
          expected_bucket = (
              sharding.stable_shard_hash(f"test_benchmark_{case.name}")
              % total_shards
          )
          self.assertEqual(shard_idx, expected_bucket)
          seen_defaults[case.name] = shard_idx
        else:
          group = case.sweep_group
          assert group is not None
          sweep_shards.setdefault(group, set()).add(shard_idx)
          sweep_orders.setdefault(group, []).append(case.ref.batch_size)

    self.assertLen(seen_defaults, 25 * 3)
    sorted_groups = sorted(sweep_shards)
    self.assertEqual(
        sorted_groups,
        [
            "model_11_forward_compiled",
            "model_2_forward_compiled",
            "model_7_forward_compiled",
        ],
    )
    for idx, group in enumerate(sorted_groups):
      self.assertEqual(sweep_shards[group], {idx % total_shards})
      self.assertEqual(sweep_orders[group], sorted(sweep_orders[group]))
    # Default batch size 4 excluded, and cap=16 drops 32.
    self.assertEqual(sweep_orders["model_7_forward_compiled"], [1, 2, 8, 16])

  def test_randomize_seed_keeps_sweep_ascending_and_does_not_mutate_env(self):
    env = {"TEST_RANDOMIZE_ORDERING_SEED": "deadbeefcafe1234"}
    seed_flag_before = flags.FLAGS.test_randomize_ordering_seed
    seed = sharding.resolve_randomize_seed(env)
    self.assertGreater(seed, 0)
    self.assertEqual(env, {"TEST_RANDOMIZE_ORDERING_SEED": "deadbeefcafe1234"})
    self.assertEqual(flags.FLAGS.test_randomize_ordering_seed, seed_flag_before)
    self.assertEqual(
        sharding.resolve_randomize_seed({"TEST_RANDOMIZE_ORDERING_SEED": "0"}),
        0,
    )
    self.assertEqual(
        sharding.resolve_randomize_seed(
            {"TEST_RANDOMIZE_ORDERING_SEED": "random"}
        ),
        0,
    )

    reg = registry_lib.Registry.from_specs([
        _make_spec("alpha", batch_size=2),
        _make_spec("beta", batch_size=2),
    ])
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.B200_1),
        sweep=config_lib.SweepConfig(
            enabled=True,
            batch_sizes=(1, 2, 4, 8, 16),
            run_modes=frozenset({run_mode_lib.RunMode.COMPILED}),
        ),
    )
    plan = planner.plan_cases(
        reg,
        framework=run_mode_lib.Framework.TORCH,
        framework_supports=lambda _: True,
        config=cfg,
        sharding_strategy=sharding.ShardingStrategy.HASH_PRE_SKIP,
        randomize_seed=seed,
        batch_sweep_opt_ins={"alpha": batch_sweep_benchmarks.BatchSweepOptIn()},
    )
    alpha_bs = [
        c.ref.batch_size
        for c in plan.shard_cases
        if c.ref.spec_name == "alpha" and c.ref.batch_size is not None
    ]
    self.assertEqual(alpha_bs, [1, 4, 8, 16])

  def test_distributed_post_skip_round_robin_and_plan_time_skips(self):
    reg = registry_lib.Registry.from_specs([
        _make_spec("a_all"),
        _make_spec(
            "b_compiled_only",
            skipped_run_modes=frozenset({"eager_default", "eager_optimized"}),
        ),
        _make_spec("c_decode", step=descriptors.Decode()),
    ])
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.V7_1X1X1_2TC),
    )

    def _kf(name, *, framework, device_kind, run_mode):
      del framework, device_kind
      if name == "a_all" and run_mode is run_mode_lib.RunMode.EAGER_OPTIMIZED:
        return "known broken"
      return None

    shard0 = planner.plan_cases(
        reg,
        framework=run_mode_lib.Framework.TORCH,
        framework_supports=lambda s: not isinstance(s, descriptors.Decode),
        config=cfg,
        sharding_strategy=sharding.ShardingStrategy.ROUND_ROBIN_POST_SKIP,
        shard_index=0,
        total_shards=2,
        known_failure_lookup=_kf,
    )
    shard1 = planner.plan_cases(
        reg,
        framework=run_mode_lib.Framework.TORCH,
        framework_supports=lambda s: not isinstance(s, descriptors.Decode),
        config=cfg,
        sharding_strategy=sharding.ShardingStrategy.ROUND_ROBIN_POST_SKIP,
        shard_index=1,
        total_shards=2,
        known_failure_lookup=_kf,
    )
    # Runnable: a_all_eager_default, a_all_compiled, b_compiled_only_compiled.
    self.assertEqual(
        [c.name for c in shard0.shard_cases],
        ["a_all_eager_default", "b_compiled_only_compiled"],
    )
    self.assertEqual([c.name for c in shard1.shard_cases], ["a_all_compiled"])
    self.assertEqual(shard0.total_runnable, 3)
    self.assertEqual(shard0.total_matched, 9)
    kf_skips = [c for c in shard0.shared_skips if c.is_known_failure]
    self.assertEqual([c.name for c in kf_skips], ["a_all_eager_optimized"])

  def test_fake_tensor_smoke_unskips_eager_and_omits_unsupported_specs(self):
    reg = registry_lib.Registry.from_specs([
        _make_spec(
            "compiled_only",
            skipped_run_modes=frozenset({"eager_default"}),
        ),
        _make_spec(
            "no_config",
            fake_tensor_smoke_skip_reason=lambda: "missing local config",
        ),
    ])
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.CPU),
        fake_tensor_smoke=True,
    )
    plan = planner.plan_cases(
        reg,
        framework=run_mode_lib.Framework.TORCH,
        framework_supports=lambda _: True,
        config=cfg,
        sharding_strategy=sharding.ShardingStrategy.HASH_PRE_SKIP,
    )
    self.assertEqual(
        [c.name for c in plan.shard_cases], ["compiled_only_eager_default"]
    )
    self.assertIsNone(plan.shard_cases[0].skip_reason)

  def test_read_shard_env_rejects_out_of_range(self):
    with self.assertRaises(ValueError):
      sharding.read_shard_env(
          {"TEST_TOTAL_SHARDS": "4", "TEST_SHARD_INDEX": "4"}
      )
    with self.assertRaises(ValueError):
      sharding.read_shard_env(
          {"TEST_TOTAL_SHARDS": "0", "TEST_SHARD_INDEX": "0"}
      )


class ReporterTest(absltest.TestCase):  # ABSLTEST_OK=pure runner unit tests

  def test_fixed_emit_order_skip_export_teardown_xml_and_regex(self):
    adapter_calls: list[tuple[str, dict[str, Any]]] = []
    xml_path = os.path.join(self.create_tempdir().full_path, "report.xml")

    first_export_log_snapshot: list[str] = []

    def _fake_export_results(**kwargs):
      if not adapter_calls:
        first_export_log_snapshot.extend(logs.output)
      adapter_calls.append(("results", kwargs))

    def _fake_export_skip(**kwargs):
      adapter_calls.append(("skip", kwargs))

    spec = _make_spec("demo_model", microbenchmark_name="mb")
    default_case = planner.PlannedCase(
        ref=run_case_lib.CaseRef("demo_model", run_mode_lib.RunMode.COMPILED),
        spec=spec,
    )
    sweep_case = planner.PlannedCase(
        ref=run_case_lib.CaseRef(
            "demo_model", run_mode_lib.RunMode.COMPILED, 16
        ),
        spec=spec,
    )
    rep = reporter_lib.Reporter(
        platform=target_lib.Platform.V7_1X1X1,
        framework=run_mode_lib.Framework.TORCH,
        suite_name="models",
        node_rank=0,
        shard_index=0,
        xml_output_file=xml_path,
    )

    with (
        self.assertLogs(level="INFO") as logs,
        mock.patch.object(
            export_lib.export_adapter,
            "export_benchmark_results",
            side_effect=_fake_export_results,
            autospec=True,
        ),
        mock.patch.object(
            export_lib.export_adapter,
            "export_benchmark_skip",
            side_effect=_fake_export_skip,
            autospec=True,
        ),
    ):
      # Measured with teardown_error containing illegal XML 1.0 control chars.
      rep.record(
          default_case,
          result_lib.Measured(
              metrics=_valid_metrics(step_time=0.125),
              teardown_error="boom\x00\x1b[31mred\x07\tok",
          ),
          duration_seconds=1.2,
      )
      # SkipExport routing.
      rep.record(
          default_case,
          result_lib.Skipped("unsupported", export_mode="none"),
      )
      rep.record(
          default_case,
          result_lib.Skipped("known", export_mode="known_failure"),
      )
      rep.record(
          sweep_case,
          result_lib.Skipped("stopped", export_mode="batch_sweep"),
      )
      rep.record(sweep_case, result_lib.OutOfMemory())
      self.assertFalse(os.path.exists(xml_path))
      exit_code = rep.finish()

    # Non-zero exit because of teardown_error.
    self.assertEqual(exit_code, 1)
    # Fixed order: JSON log strictly precedes adapter call, which precedes
    # the `Metrics for ...` summary log.
    self.assertTrue(
        any(
            export_lib.RESULT_LOG_PREFIX in line
            for line in first_export_log_snapshot
        )
    )
    self.assertFalse(
        any("Metrics for " in line for line in first_export_log_snapshot)
    )
    self.assertTrue(any("Metrics for " in line for line in logs.output))
    # Four exported records: Measured, known_failure skip, batch_sweep skip, OOM.
    self.assertEqual(
        [kind for kind, _ in adapter_calls],
        ["results", "skip", "results", "results"],
    )
    # Measured with teardown_error still exports succeeded=True with metrics.
    self.assertTrue(adapter_calls[0][1]["succeeded"])
    self.assertEqual(adapter_calls[0][1]["microbenchmark_name"], "mb")
    # batch_sweep skip exports succeeded=True and skipped=1.0 + batch_size=16.0.
    self.assertTrue(adapter_calls[2][1]["succeeded"])
    self.assertEqual(
        adapter_calls[2][1]["metrics"], {"skipped": 1.0, "batch_size": 16.0}
    )
    self.assertEqual(adapter_calls[2][1]["microbenchmark_name"], "mb_bs16")
    # OOM exports succeeded=True and out_of_memory=1.0 + batch_size=16.0.
    self.assertTrue(adapter_calls[3][1]["succeeded"])
    self.assertEqual(
        adapter_calls[3][1]["metrics"],
        {"out_of_memory": 1.0, "batch_size": 16.0},
    )

    # Metrics log line matches PERFLAB_METRICS_RE.
    joined_logs = "\n".join(logs.output)
    match = _PERFLAB_METRICS_RE.search(joined_logs)
    self.assertIsNotNone(match)
    self.assertEqual(match.group("name"), "demo_model_compiled")
    self.assertEqual(match.group("post_warmup"), "0.125")

    # XML is valid XML 1.0 with control chars stripped and test_benchmark_ prefix.
    tree = ElementTree.parse(xml_path)
    cases_xml = tree.findall(".//testcase")
    self.assertLen(cases_xml, 5)
    self.assertEqual(
        cases_xml[0].attrib["name"], "test_benchmark_demo_model_compiled"
    )
    failure = cases_xml[0].find("failure")
    self.assertIsNotNone(failure)
    self.assertEqual(failure.attrib["message"], "boom[31mred\tok")

  def test_import_failures_xml_shard0_only_and_nonzero_all_shards(self):
    tmpdir = self.create_tempdir().full_path
    failure = discovery_lib.ImportFailure(
        module="torch_tpu.perflab.models.broken",
        error=ImportError("missing symbol"),
    )
    for shard_idx, expected_xml_cases in ((0, 1), (1, 0)):
      xml_path = os.path.join(tmpdir, f"shard_{shard_idx}.xml")
      rep = reporter_lib.Reporter(
          platform=target_lib.Platform.CPU,
          framework=run_mode_lib.Framework.TORCH,
          suite_name="models",
          shard_index=shard_idx,
          xml_output_file=xml_path,
      )
      rep.emit_import_failures([failure])
      self.assertEqual(rep.finish(), 1)
      tree = ElementTree.parse(xml_path)
      self.assertLen(tree.findall(".//testcase"), expected_xml_cases)

  def test_shared_skip_exported_only_on_node0_shard0(self):
    spec = _make_spec("kf_model")
    case = planner.PlannedCase(
        ref=run_case_lib.CaseRef("kf_model", run_mode_lib.RunMode.COMPILED),
        spec=spec,
    )
    exported: list[tuple[int, int]] = []
    for node_rank in (0, 1):
      for shard_idx in (0, 1):
        with mock.patch.object(
            export_lib.export_adapter,
            "export_benchmark_skip",
            side_effect=lambda **_: exported.append((node_rank, shard_idx)),
        ):
          rep = reporter_lib.Reporter(
              platform=target_lib.Platform.V7_1X1X1_2TC,
              framework=run_mode_lib.Framework.TORCH,
              suite_name="distributed_models",
              node_rank=node_rank,
              shard_index=shard_idx,
          )
          rep.record(
              case,
              result_lib.Skipped("known", export_mode="known_failure"),
              shared=True,
          )
    self.assertEqual(exported, [(0, 0)])


class SweepControllerTest(
    absltest.TestCase,  # ABSLTEST_OK=pure runner unit tests
):

  def test_default_case_throughput_and_early_stop_rules(self):
    cfg = config_lib.SweepConfig(
        enabled=True,
        min_improvement=0.05,
        patience=2,
        patience_min_batch_size=8,
    )
    ctrl = sweep_lib.SweepController(cfg)
    mode = run_mode_lib.RunMode.COMPILED

    # Default case (batch_size=None) records throughput at workload bs=4: 4 / 0.1 = 40.
    ctrl.note_result(
        "m",
        mode,
        None,
        result_lib.Measured(_valid_metrics(step_time=0.1, batch_size=4)),
    )
    # bs=8 -> 8 / 0.2 = 40 (no improvement, patience 1/2).
    ctrl.note_result(
        "m",
        mode,
        8,
        result_lib.Measured(_valid_metrics(step_time=0.2, batch_size=8)),
    )
    self.assertIsNone(ctrl.get_stop_reason("m", mode, 16))
    # bs=16 -> 16 / 0.4 = 40 (no improvement, patience 2/2 -> stops above 16).
    ctrl.note_result(
        "m",
        mode,
        16,
        result_lib.Measured(_valid_metrics(step_time=0.4, batch_size=16)),
    )
    self.assertIn(
        "stopped improving", ctrl.get_stop_reason("m", mode, 32) or ""
    )

    # OOM stops >= oom batch size; failure stops >= failed batch size.
    ctrl.note_result("oom_m", mode, 32, result_lib.OutOfMemory())
    self.assertIsNone(ctrl.get_stop_reason("oom_m", mode, 16))
    self.assertIn(
        "out of device memory", ctrl.get_stop_reason("oom_m", mode, 64) or ""
    )
    ctrl.note_result("fail_m", mode, 8, result_lib.Failed("err"))
    self.assertIn("failed", ctrl.get_stop_reason("fail_m", mode, 16) or "")


class RunCaseAndExecutorsTest(
    absltest.TestCase,  # ABSLTEST_OK=pure runner unit tests
):

  def test_run_case_attaches_step_work_and_flops_immutably(self):
    base_metrics = _valid_metrics(step_time=0.5)
    spec = _make_spec("m", batch_size=8, devices_per_replica=lambda ws: 2)
    fw = _FakeFramework(flops_total=1e12, peak_flops=2e14)
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.CPU),
        count_flops=True,
    )
    res = run_case_lib.run_case(
        run_case_lib.CaseRef("m", run_mode_lib.RunMode.EAGER_DEFAULT),
        fw,
        {"m": spec},
        cfg,
        device_ops_lib.SingleProcessCoordinator(),
        world_size=4,
        rank=0,
        measure_fn=lambda *args, **kwargs: base_metrics,
    )
    self.assertIsInstance(res, result_lib.Measured)
    assert isinstance(res, result_lib.Measured)
    self.assertIsNone(base_metrics.step_work)
    self.assertIsNone(base_metrics.model_flops_per_step)
    assert res.metrics.step_work is not None
    # 8 samples / 2 devices per replica = 4.0 samples per device per step.
    self.assertEqual(res.metrics.step_work.samples_per_step, 4.0)
    self.assertEqual(res.metrics.model_flops_per_step, 1e12)
    self.assertEqual(res.metrics.peak_flops_per_second, 2e14)

  def test_run_case_error_classification_and_teardown(self):
    spec = _make_spec("m", batch_size=4)
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.CPU)
    )
    coord = device_ops_lib.SingleProcessCoordinator()

    # Default-case OOM -> Failed.
    oom_fw = _FakeFramework()
    res_default_oom = run_case_lib.run_case(
        run_case_lib.CaseRef("m", run_mode_lib.RunMode.EAGER_DEFAULT),
        oom_fw,
        {"m": spec},
        cfg,
        coord,
        measure_fn=lambda *_, **__: (_ for _ in ()).throw(
            RuntimeError("RESOURCE_EXHAUSTED: HBM out of memory")
        ),
    )
    self.assertIsInstance(res_default_oom, result_lib.Failed)
    assert isinstance(res_default_oom, result_lib.Failed)
    self.assertFalse(res_default_oom.is_infrastructure_error)

    # Setup failure in make_backend -> Failed(is_infrastructure_error=True).
    class _BrokenBackendFramework(_FakeFramework):

      def make_backend(self, target, coordinator, profiling):
        del target, coordinator, profiling
        raise RuntimeError("device count mismatch")

    res_setup_err = run_case_lib.run_case(
        run_case_lib.CaseRef("m", run_mode_lib.RunMode.EAGER_DEFAULT),
        _BrokenBackendFramework(),
        {"m": spec},
        cfg,
        coord,
    )
    self.assertIsInstance(res_setup_err, result_lib.Failed)
    assert isinstance(res_setup_err, result_lib.Failed)
    self.assertTrue(res_setup_err.is_infrastructure_error)

    # Batch-sweep OOM -> OutOfMemory.
    res_sweep_oom = run_case_lib.run_case(
        run_case_lib.CaseRef(
            "m", run_mode_lib.RunMode.EAGER_DEFAULT, batch_size=64
        ),
        oom_fw,
        {"m": spec},
        cfg,
        coord,
        measure_fn=lambda *_, **__: (_ for _ in ()).throw(
            RuntimeError("RESOURCE_EXHAUSTED: HBM out of memory")
        ),
    )
    self.assertIsInstance(res_sweep_oom, result_lib.OutOfMemory)

    # Runtime UnsupportedBenchmark -> unexported Skipped.
    res_unsup = run_case_lib.run_case(
        run_case_lib.CaseRef("m", run_mode_lib.RunMode.EAGER_DEFAULT),
        oom_fw,
        {"m": spec},
        cfg,
        coord,
        measure_fn=lambda *_, **__: (_ for _ in ()).throw(
            target_lib.UnsupportedBenchmark("needs more chips")
        ),
    )
    self.assertEqual(
        res_unsup,
        result_lib.Skipped("m: needs more chips", export_mode="none"),
    )

    # Post-measurement teardown failure -> Measured(metrics, teardown_error=...).
    td_fw = _FakeFramework(teardown_error=RuntimeError("context exit boom"))
    res_td = run_case_lib.run_case(
        run_case_lib.CaseRef("m", run_mode_lib.RunMode.EAGER_DEFAULT),
        td_fw,
        {"m": spec},
        cfg,
        coord,
        measure_fn=lambda *_, **__: _valid_metrics(),
    )
    self.assertIsInstance(res_td, result_lib.Measured)
    assert isinstance(res_td, result_lib.Measured)
    self.assertEqual(res_td.teardown_error, "RuntimeError: context exit boom")

    # Zero metrics fail validation as Failed (never Measured with teardown_error).
    res_zero = run_case_lib.run_case(
        run_case_lib.CaseRef("m", run_mode_lib.RunMode.EAGER_DEFAULT),
        oom_fw,
        {"m": spec},
        cfg,
        coord,
        measure_fn=lambda *_, **__: metrics_lib.PerformanceMetrics(),
    )
    self.assertIsInstance(res_zero, result_lib.Failed)

  def test_inproc_executor_clears_log_counters_and_releases_step_on_oom(self):
    step_refs: list[weakref.ReferenceType[_TrackedStep]] = []

    def _build(spec, ctx, mode):
      del spec, ctx, mode
      step = _TrackedStep()
      step_refs.append(weakref.ref(step))
      return step

    fw = _FakeFramework(step_factory=_build)
    spec = _make_spec("oom_spec")
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.CPU)
    )
    counter = getattr(logging, "_log_counter_per_token", None)
    if counter is not None:
      counter["sentinel_token"] = 42

    def _raise_oom(step, backend, measure_cfg, *, name):
      del step, backend, measure_cfg, name
      raise RuntimeError("CUDA out of memory")

    with inproc_exec.InProcessExecutor(
        framework=fw,
        registry={"oom_spec": spec},
        config=cfg,
        measure_fn=_raise_oom,
    ) as executor:
      res = executor.run(
          run_case_lib.CaseRef("oom_spec", run_mode_lib.RunMode.EAGER_DEFAULT)
      )

    self.assertIsInstance(res, result_lib.Failed)
    if counter is not None:
      self.assertNotIn("sentinel_token", counter)
    gc.collect()
    self.assertLen(step_refs, 1)
    self.assertIsNone(step_refs[0]())

  def test_forkserver_preload_excludes_heavy_and_runtime_init_modules(self):
    forbidden = (
        "torchtitan",
        "torch_tpu.tests.module_registry",
        "torch_xla2",
        "jax",
    )
    for fw_name in ("torch", "torchax"):
      preload = fork_exec.preload_modules_for(fw_name)
      for mod in forbidden:
        self.assertNotIn(mod, preload)
    self.assertIn("torch", fork_exec.preload_modules_for("torch"))
    self.assertIn(
        run_case_lib.__name__,
        fork_exec.preload_modules_for("torch"),
    )
    self.assertNotIn("torch", fork_exec.preload_modules_for("torchax"))
    self.assertNotIn(
        run_case_lib.__name__,
        fork_exec.preload_modules_for("torchax"),
    )

  def test_distributed_executor_timeout_after_metrics_and_cache_cleanup(self):
    tmpdir = self.create_tempdir().full_path
    tier2_root = os.path.join(tmpdir, "tier2")
    os.makedirs(tier2_root, exist_ok=True)
    with dist_exec.owned_compilation_caches(2, tier2_cache_root=tier2_root):
      inductor_dir = os.environ["TORCHINDUCTOR_CACHE_DIR"]  # PY_ENVIRON_OK=test
      tier2_name = os.environ[  # PY_ENVIRON_OK=test
          "TORCH_TPU_TIER2_COMPILATION_CACHE"
      ]
      self.assertTrue(os.path.isdir(inductor_dir))
      tier2_dir = os.path.join(tier2_root, tier2_name)
      os.makedirs(tier2_dir, exist_ok=True)
    self.assertFalse(os.path.exists(inductor_dir))
    self.assertFalse(os.path.exists(tier2_dir))

    recorded_retries: list[int] = []
    metrics = _valid_metrics(step_time=0.2)

    def _timeout_after_write(
        nprocs,
        fn,
        case,
        suite,
        cfg,
        result_file,
        *,
        max_retries,
        timeout_seconds,
    ):
      del nprocs, fn, case, suite, cfg, timeout_seconds
      recorded_retries.append(max_retries)
      dist_exec.write_result_json_atomic(
          result_file, result_lib.Measured(metrics)
      )
      raise worker_supervisor.WorkerTimeoutError("deadline exceeded")

    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.V7_1X1X1_2TC)
    )
    with dist_exec.DistributedSpawnExecutor(
        suite_module_name="torch_tpu.perflab.distributed_models",
        config=cfg,
        timeout_seconds=120.0,
        dist_run_fn=_timeout_after_write,
    ) as executor:
      res = executor.run(
          run_case_lib.CaseRef("m", run_mode_lib.RunMode.COMPILED)
      )
    self.assertEqual(recorded_retries, [3])
    self.assertIsInstance(res, result_lib.Measured)
    self.assertEqual(res.metrics, metrics)
    self.assertIn("120 s", res.teardown_error or "")

    # Clean exit without local IPC file (e.g. non-node-0 host).
    with dist_exec.DistributedSpawnExecutor(
        suite_module_name="torch_tpu.perflab.distributed_models",
        config=cfg,
        dist_run_fn=lambda *args, **kwargs: None,
    ) as executor:
      res_worker_node = executor.run(
          run_case_lib.CaseRef("m", run_mode_lib.RunMode.COMPILED)
      )
    self.assertEqual(res_worker_node, result_lib.CompletedRemotely())

  def test_distributed_json_ipc_roundtrip(self):
    tmpdir = self.create_tempdir().full_path
    rich_metrics = metrics_lib.PerformanceMetrics(
        e2e_wall_time_seconds=2.5,
        num_warmup_steps=2,
        first_step_time_seconds=0.8,
        warmup_overhead_seconds=0.4,
        post_warmup_step_time_seconds=0.2,
        num_post_warmup_steps=5,
        pipelined_step_time_seconds=0.18,
        num_pipelined_steps=4,
        throughput_step_time_seconds=0.18,
        peak_device_memory_mb=128.0,
        warmup_session_xprof_url="http://xprof/warmup",
        post_warmup_run_session_xprof_url="http://xprof/post",
        average_post_warmup_device_time_seconds=0.15,
        peak_host_compilation_memory_mb=512.0,
        model_flops_per_step=1e12,
        peak_flops_per_second=1e14,
        step_work=workload_lib.StepWork(
            workload=workload_lib.Workload(batch_size=8, seq_len=128),
            samples_per_step=4.0,
            tokens_per_step=512.0,
        ),
        diagnostics={"sync_p50_ms": 200.0},
    )
    payloads = (
        result_lib.Measured(metrics=rich_metrics, teardown_error="err"),
        result_lib.CompletedRemotely(),
        result_lib.Failed(reason="boom", is_infrastructure_error=True),
        result_lib.Failed(reason="model err", is_infrastructure_error=False),
        result_lib.OutOfMemory(),
        result_lib.Skipped(reason="kf", export_mode="known_failure"),
    )
    for idx, payload in enumerate(payloads):
      path = os.path.join(tmpdir, f"res_{idx}.json")
      dist_exec.write_result_json_atomic(path, payload)
      self.assertEqual(dist_exec.read_result_json_if_exists(path), payload)
    self.assertIsNone(
        dist_exec.read_result_json_if_exists(os.path.join(tmpdir, "missing"))
    )

  def test_distributed_executor_preserves_infrastructure_error_flag(self):
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.V7_1X1X1_2TC)
    )
    case_ref = run_case_lib.CaseRef("m", run_mode_lib.RunMode.COMPILED)

    # Worker timeout without metrics is an infrastructure error.
    def _raise_timeout(*args, **kwargs):
      del args, kwargs
      raise worker_supervisor.WorkerTimeoutError("deadline exceeded")

    with dist_exec.DistributedSpawnExecutor(
        suite_module_name="torch_tpu.perflab.distributed_models",
        config=cfg,
        timeout_seconds=60.0,
        dist_run_fn=_raise_timeout,
    ) as executor:
      res_timeout = executor.run(case_ref)
    self.assertIsInstance(res_timeout, result_lib.Failed)
    self.assertTrue(res_timeout.is_infrastructure_error)

    # Worker crash with no IPC file written is an infrastructure error.
    def _raise_crash(*args, **kwargs):
      del args, kwargs
      raise RuntimeError("worker killed by SIGSEGV")

    with dist_exec.DistributedSpawnExecutor(
        suite_module_name="torch_tpu.perflab.distributed_models",
        config=cfg,
        dist_run_fn=_raise_crash,
    ) as executor:
      res_crash = executor.run(case_ref)
    self.assertIsInstance(res_crash, result_lib.Failed)
    self.assertTrue(res_crash.is_infrastructure_error)

    # Benchmark failure recorded by rank 0 preserves is_infrastructure_error=False.
    def _record_model_failure(
        nprocs, fn, case, suite, run_cfg, result_file, **_kwargs
    ):
      del nprocs, fn, case, suite, run_cfg
      dist_exec.write_result_json_atomic(
          result_file,
          result_lib.Failed(
              reason="ValueError: bad shape", is_infrastructure_error=False
          ),
      )
      raise RuntimeError("ValueError: bad shape")

    with dist_exec.DistributedSpawnExecutor(
        suite_module_name="torch_tpu.perflab.distributed_models",
        config=cfg,
        dist_run_fn=_record_model_failure,
    ) as executor:
      res_model = executor.run(case_ref)
    self.assertEqual(
        res_model,
        result_lib.Failed(
            reason="ValueError: bad shape", is_infrastructure_error=False
        ),
    )

  def test_forkserver_executor_run_success_timeout_and_eof(self):
    cfg = config_lib.RunConfig()
    case_ref = run_case_lib.CaseRef("m", run_mode_lib.RunMode.EAGER_DEFAULT)
    want_measured = result_lib.Measured(metrics=_valid_metrics(step_time=0.1))

    class _FakeConn:

      def __init__(self, *, poll_result: bool, recv_value: Any):
        self._poll_result = poll_result
        self._recv_value = recv_value
        self.closed = False

      def poll(self, timeout):
        del timeout
        return self._poll_result

      def recv(self):
        if isinstance(self._recv_value, BaseException):
          raise self._recv_value
        return self._recv_value

      def close(self):
        self.closed = True

    class _FakeProcess:

      def __init__(self, *, alive_until_kill: bool = False, exitcode: int = 0):
        self._alive = alive_until_kill
        self.exitcode = exitcode
        self.killed = False
        self.started_autoload_env: str | None = None

      def start(self):
        self.started_autoload_env = os.environ.get(  # PY_ENVIRON_OK=test
            "TORCH_DEVICE_BACKEND_AUTOLOAD"
        )

      def is_alive(self):
        return self._alive

      def kill(self):
        self.killed = True
        self._alive = False

      def join(self, timeout=None):
        del timeout

    for mode, poll_ok, recv_val, alive, exitcode in (
        ("success", True, want_measured, False, 0),
        ("timeout", False, None, True, -9),
        ("eof", True, EOFError("closed"), False, 137),
    ):
      with self.subTest(mode):
        parent_conn = _FakeConn(poll_result=poll_ok, recv_value=recv_val)
        child_conn = _FakeConn(poll_result=True, recv_value=None)
        proc = _FakeProcess(alive_until_kill=alive, exitcode=exitcode)

        class _FakeMpCtx:

          def __init__(self, pconn, cconn, process):
            self._pconn = pconn
            self._cconn = cconn
            self._process = process
            self.preloaded: list[str] = []

          def set_forkserver_preload(self, mods):
            self.preloaded = list(mods)

          def Pipe(self, duplex=False):  # pylint: disable=invalid-name
            del duplex
            return self._pconn, self._cconn

          def Process(self, target, args):  # pylint: disable=invalid-name
            del target, args
            return self._process

        fake_ctx = _FakeMpCtx(parent_conn, child_conn, proc)
        with mock.patch.object(
            dist_mp, "get_context", return_value=fake_ctx, autospec=True
        ):
          with fork_exec.ForkserverExecutor(
              suite_module_name="fake.suite",
              framework_name="torchax",
              config=cfg,
              timeout_seconds=10.0,
          ) as executor:
            got = executor.run(case_ref)

        self.assertEqual(proc.started_autoload_env, "0")
        self.assertTrue(parent_conn.closed)
        self.assertTrue(child_conn.closed)
        if mode == "success":
          self.assertEqual(got, want_measured)
        elif mode == "timeout":
          self.assertTrue(proc.killed)
          self.assertIsInstance(got, result_lib.Failed)
          self.assertTrue(got.is_infrastructure_error)
          self.assertIn("10.0 s", got.reason)
        else:
          self.assertIsInstance(got, result_lib.Failed)
          self.assertTrue(got.is_infrastructure_error)
          self.assertIn("137", got.reason)

  def test_forkserver_run_in_child_sends_result_and_handles_crash(self):
    cfg = config_lib.RunConfig()
    case_ref = run_case_lib.CaseRef("m", run_mode_lib.RunMode.EAGER_DEFAULT)
    expected = result_lib.Measured(metrics=_valid_metrics(step_time=0.25))

    class _RecordingConn:

      def __init__(self):
        self.sent: list[Any] = []
        self.closed = False

      def send(self, obj):
        self.sent.append(obj)

      def close(self):
        self.closed = True

    conn_ok = _RecordingConn()
    with (
        mock.patch.object(
            fork_exec,
            "_load_worker_runtime",
            return_value=(object(), {}),
            autospec=True,
        ),
        mock.patch.object(
            run_case_lib, "run_case", return_value=expected, autospec=True
        ),
    ):
      fork_exec._run_in_child(  # pylint: disable=protected-access
          "fake.suite", "torch", case_ref, cfg, ["prog"], conn_ok
      )
    self.assertEqual(conn_ok.sent, [expected])
    self.assertTrue(conn_ok.closed)

    conn_err = _RecordingConn()
    with mock.patch.object(
        fork_exec,
        "_load_worker_runtime",
        side_effect=RuntimeError("boom in child"),
        autospec=True,
    ):
      fork_exec._run_in_child(  # pylint: disable=protected-access
          "fake.suite", "torch", case_ref, cfg, ["prog"], conn_err
      )
    self.assertLen(conn_err.sent, 1)
    self.assertIsInstance(conn_err.sent[0], result_lib.Failed)
    self.assertTrue(conn_err.sent[0].is_infrastructure_error)
    self.assertIn("boom in child", conn_err.sent[0].reason)
    self.assertTrue(conn_err.closed)

  def test_distributed_worker_task_and_cleanup_state(self):
    tmpdir = self.create_tempdir().full_path
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.CPU)
    )
    spec = _make_spec("m")
    registry = registry_lib.Registry.from_specs((spec,))
    case_ref = run_case_lib.CaseRef("m", run_mode_lib.RunMode.EAGER_DEFAULT)
    measured_metrics = _valid_metrics(step_time=0.12)

    for label, outcome, raises in (
        ("measured", result_lib.Measured(metrics=measured_metrics), False),
        ("skipped", result_lib.Skipped(reason="kf"), False),
        (
            "failed",
            result_lib.Failed(reason="bad", is_infrastructure_error=False),
            True,
        ),
        ("oom", result_lib.OutOfMemory(), True),
    ):
      with self.subTest(label):
        result_file = os.path.join(tmpdir, f"{label}.json")
        # Seed a stale IPC file to confirm retry attempts unlink it first.
        dist_exec.write_result_json_atomic(
            result_file,
            result_lib.Failed(reason="stale prior attempt"),
        )
        cleanup_policies: list[dist_exec.BarrierPolicy] = []

        def _record_cleanup(rank, target=None, barrier_policy=None):
          del rank, target
          cleanup_policies.append(barrier_policy)

        with (
            mock.patch.dict(os.environ, {"RANK": "0"}),  # PY_ENVIRON_OK=test
            mock.patch.object(dist_mp, "parse_absl_flags", autospec=True),
            mock.patch.object(
                dist_exec.importlib,
                "import_module",
                return_value=object(),
                autospec=True,
            ),
            mock.patch.object(
                loader_lib,
                "load_registry",
                return_value=(registry, ()),
                autospec=True,
            ),
            mock.patch.object(
                torch.distributed, "init_process_group", autospec=True
            ),
            mock.patch.object(torch.distributed, "barrier", autospec=True),
            mock.patch.object(
                torch.distributed,
                "get_world_size",
                return_value=2,
                autospec=True,
            ),
            mock.patch.object(
                run_case_lib, "run_case", return_value=outcome, autospec=True
            ),
            mock.patch.object(
                dist_exec,
                "cleanup_distributed_worker_state",
                side_effect=_record_cleanup,
                autospec=True,
            ),
        ):
          if raises:
            with self.assertRaises(RuntimeError):  # ASSERT_RAISES_OK=benchmark
              dist_exec._distributed_worker_task(  # pylint: disable=protected-access
                  case_ref, "fake.suite", cfg, result_file
              )
          else:
            dist_exec._distributed_worker_task(  # pylint: disable=protected-access
                case_ref, "fake.suite", cfg, result_file
            )

        written = dist_exec.read_result_json_if_exists(result_file)
        if label == "measured":
          self.assertEqual(written, outcome)
          self.assertEqual(
              cleanup_policies, [dist_exec.BarrierPolicy.SYNCHRONIZE]
          )
        elif label == "skipped":
          self.assertEqual(
              written,
              result_lib.Skipped(reason="kf", export_mode="known_failure"),
          )
          self.assertEqual(
              cleanup_policies, [dist_exec.BarrierPolicy.SYNCHRONIZE]
          )
        elif label == "failed":
          self.assertEqual(written, outcome)
          self.assertEqual(cleanup_policies, [dist_exec.BarrierPolicy.SKIP])
        else:
          self.assertIsInstance(written, result_lib.Failed)
          self.assertFalse(written.is_infrastructure_error)
          self.assertEqual(cleanup_policies, [dist_exec.BarrierPolicy.SKIP])

    # Exercise cleanup_distributed_worker_state directly on CPU target.
    with (
        mock.patch.object(
            torch.distributed,
            "is_initialized",
            return_value=True,
            autospec=True,
        ),
        mock.patch.object(torch.distributed, "barrier", autospec=True) as bar,
        mock.patch.object(
            torch.distributed, "destroy_process_group", autospec=True
        ) as destroy,
        mock.patch.object(torch.compiler, "reset", autospec=True) as reset,
    ):
      dist_exec.cleanup_distributed_worker_state(
          0,
          target=cfg.target,
          barrier_policy=dist_exec.BarrierPolicy.SYNCHRONIZE,
      )
      bar.assert_called_once()
      destroy.assert_called_once()
      reset.assert_called_once()

  def test_torch_framework_prepare_inputs_single_device_only(self):
    seen_inputs: list[torch.Tensor] = []

    def _non_contiguous_factory(ctx):
      del ctx
      x = torch.randn(4, 4).t()
      self.assertFalse(x.is_contiguous())
      seen_inputs.append(x)
      return descriptors.ModelInputs(model=torch.nn.Linear(4, 4), args=(x,))

    spec = registry_lib.make_spec(
        factory=_non_contiguous_factory,
        step=descriptors.Forward(),
        name="lin",
        presubmit=registry_lib.PresubmitPolicy.RUN,
        workload=None,
    )
    single_ctx = context_lib.Context(
        target=target_lib.make_target(
            target_lib.Platform.CPU, dtype=target_lib.DType.FP32
        ),
        run_scope=context_lib.RunScope.FULL,
    )
    dist_ctx = context_lib.Context(
        target=target_lib.make_target(
            target_lib.Platform.V7_1X1X1_2TC, dtype=target_lib.DType.FP32
        ),
        run_scope=context_lib.RunScope.FULL,
    )
    run_cfg = config_lib.RunConfig()
    torch_framework.TorchFramework().build_step(
        spec, single_ctx, run_mode_lib.RunMode.EAGER_DEFAULT, run_cfg
    )
    self.assertTrue(seen_inputs[-1].is_contiguous())

    torch_framework.TorchFramework().build_step(
        spec, dist_ctx, run_mode_lib.RunMode.EAGER_DEFAULT, run_cfg
    )
    self.assertFalse(seen_inputs[-1].is_contiguous())

    torch_framework.TorchFramework(prepare_inputs=False).build_step(
        spec, single_ctx, run_mode_lib.RunMode.EAGER_DEFAULT, run_cfg
    )
    self.assertFalse(seen_inputs[-1].is_contiguous())


class CliAndEntrypointTest(
    absltest.TestCase,  # ABSLTEST_OK=pure runner unit tests
):

  def test_zero_global_match_exits_nonzero_and_empty_shard_exits_zero(self):
    tmpdir = self.create_tempdir().full_path
    reg = registry_lib.Registry.from_specs([_make_spec("only_one")])
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.CPU)
    )
    executor_created = False

    def _boom_executor():
      nonlocal executor_created
      executor_created = True
      raise AssertionError("executor must not be constructed for empty runs")

    # Zero global matches -> exit 1.
    status_file_0 = os.path.join(tmpdir, "shard_status_0")
    xml_0 = os.path.join(tmpdir, "zero.xml")
    rc = cli.execute_run(
        suite_name="models",
        framework=run_mode_lib.Framework.TORCH,
        framework_supports=lambda _: True,
        registry=reg,
        import_failures=(),
        config=cfg,
        sharding_strategy=sharding.ShardingStrategy.HASH_PRE_SKIP,
        executor_factory=_boom_executor,
        test_filter="nonexistent_*",
        env={
            "TEST_SHARD_STATUS_FILE": status_file_0,
            "XML_OUTPUT_FILE": xml_0,
        },
    )
    self.assertEqual(rc, 1)
    self.assertTrue(os.path.exists(status_file_0))
    self.assertFalse(executor_created)

    # Empty individual shard when another shard owns the matched case -> exit 0.
    owner = (
        sharding.stable_shard_hash("test_benchmark_only_one_eager_default") % 2
    )
    empty_shard = 1 - owner
    status_file_1 = os.path.join(tmpdir, "shard_status_1")
    xml_1 = os.path.join(tmpdir, "empty_shard.xml")
    rc_empty = cli.execute_run(
        suite_name="models",
        framework=run_mode_lib.Framework.TORCH,
        framework_supports=lambda _: True,
        registry=reg,
        import_failures=(),
        config=cfg,
        sharding_strategy=sharding.ShardingStrategy.HASH_PRE_SKIP,
        executor_factory=_boom_executor,
        test_filter="only_one_eager_default",
        env={
            "TEST_TOTAL_SHARDS": "2",
            "TEST_SHARD_INDEX": str(empty_shard),
            "TEST_SHARD_STATUS_FILE": status_file_1,
            "XML_OUTPUT_FILE": xml_1,
        },
    )
    self.assertEqual(rc_empty, 0)
    self.assertTrue(os.path.exists(status_file_1))
    self.assertFalse(executor_created)
    suite = ElementTree.parse(xml_1).find("testsuite")
    self.assertIsNotNone(suite)
    self.assertEqual(suite.attrib["tests"], "0")
    self.assertEqual(suite.attrib["failures"], "0")
    self.assertEqual(suite.attrib["skipped"], "0")

  def test_dry_run_writes_targets_without_executor_or_export(self):
    tmpdir = self.create_tempdir().full_path
    out_dir = os.path.join(tmpdir, "outputs")
    status_file = os.path.join(tmpdir, "shard_status")
    reg = registry_lib.Registry.from_specs([
        _make_spec("alpha"),
        _make_spec("beta", skipped_run_modes=frozenset({"eager_default"})),
    ])
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.CPU),
        dry_run=True,
    )
    with mock.patch.object(
        export_lib,
        "export_result",
        side_effect=AssertionError("must not export"),
    ):
      rc = cli.execute_run(
          suite_name="models",
          framework=run_mode_lib.Framework.TORCH,
          framework_supports=lambda _: True,
          registry=reg,
          import_failures=(),
          config=cfg,
          sharding_strategy=sharding.ShardingStrategy.HASH_PRE_SKIP,
          executor_factory=lambda: (_ for _ in ()).throw(
              AssertionError("must not construct executor")
          ),
          env={
              "TEST_UNDECLARED_OUTPUTS_DIR": out_dir,
              "TEST_SHARD_STATUS_FILE": status_file,
          },
      )
    self.assertEqual(rc, 0)
    self.assertTrue(os.path.exists(status_file))
    with open(os.path.join(out_dir, "test_targets.txt"), encoding="utf-8") as f:
      lines = f.read().splitlines()
    self.assertEqual(lines, ["test_benchmark_alpha_eager_default"])

  def test_device_time_steps_derivation_for_xprof_vs_cuda(self):
    with flagsaver.flagsaver(enable_xprof=False, xprof_steps=3):
      tpu_cfg = cli.build_run_config(
          target_lib.Platform.V7_1X1X1, uses_xprof_device_time=True
      )
      cuda_cfg = cli.build_run_config(
          target_lib.Platform.B200_1, uses_xprof_device_time=False
      )
    self.assertEqual(tpu_cfg.measure.device_time_steps, 0)
    self.assertEqual(cuda_cfg.measure.device_time_steps, 3)

    with flagsaver.flagsaver(enable_xprof=True, xprof_steps=0):
      zero_cfg = cli.build_run_config(
          target_lib.Platform.B200_1, uses_xprof_device_time=False
      )
    self.assertEqual(zero_cfg.measure.device_time_steps, 0)

  def test_run_entrypoint_defaults_and_torchax_pre_import_env(self):
    self.assertEqual(
        run_lib.inject_defaults(
            ["/bin/distributed_runner", "--enable_xprof=true"],
            run_lib._infer_defaults_from_argv0("/bin/distributed_runner"),
        ),
        [
            "/bin/distributed_runner",
            "--suite=distributed_models",
            "--framework=torch",
            "--executor=distributed",
            "--enable_xprof=true",
        ],
    )
    self.assertEqual(
        run_lib.inject_defaults(
            ["run.py", "--executor=inproc"],
            ("--suite=models", "--framework=torch", "--executor=forkserver"),
        ),
        ["run.py", "--suite=models", "--framework=torch", "--executor=inproc"],
    )
    with mock.patch.dict(os.environ, {}, clear=False):  # PY_ENVIRON_OK=test
      os.environ.pop(
          "TORCH_DEVICE_BACKEND_AUTOLOAD", None
      )  # PY_ENVIRON_OK=test
      run_lib._configure_pre_import_env(["run.py", "--framework=torchax"])
      self.assertEqual(
          os.environ.get("TORCH_DEVICE_BACKEND_AUTOLOAD"),  # PY_ENVIRON_OK=test
          "0",
      )

  def test_perflab_result_json_is_valid_json_when_logged(self):
    spec = _make_spec("json_check")
    case = planner.PlannedCase(
        ref=run_case_lib.CaseRef(
            "json_check", run_mode_lib.RunMode.EAGER_DEFAULT
        ),
        spec=spec,
    )
    rep = reporter_lib.Reporter(
        platform=target_lib.Platform.CPU,
        framework=run_mode_lib.Framework.TORCH,
        suite_name="models",
    )
    with (
        mock.patch.object(
            export_lib.export_adapter, "export_benchmark_results"
        ),
        self.assertLogs(level="INFO") as logs,
    ):
      rep.record(case, result_lib.Measured(_valid_metrics(step_time=0.5)))
    json_lines = [
        line.split(f"{export_lib.RESULT_LOG_PREFIX} ", 1)[1]
        for line in logs.output
        if f"{export_lib.RESULT_LOG_PREFIX} " in line
    ]
    self.assertLen(json_lines, 1)
    payload = json.loads(json_lines[0])
    self.assertEqual(payload["status"], "ok")
    self.assertTrue(payload["succeeded"])

  def test_assert_raise_fails_on_setup_error_and_does_not_export_unexpected_pass(
      self,
  ):
    reg = registry_lib.Registry.from_specs([
        _make_spec("bad_setup", skipped_run_modes=frozenset({"eager_default"})),
        _make_spec(
            "unexpected_ok", skipped_run_modes=frozenset({"eager_default"})
        ),
    ])
    cfg = config_lib.RunConfig(
        target=target_lib.make_target(target_lib.Platform.CPU),
        skip_behavior="assert_raise",
    )

    class _FakeExec:

      def __enter__(self):
        return self

      def __exit__(self, *args):
        return None

      def run(self, ref):
        if ref.spec_name == "bad_setup":
          return result_lib.Failed(
              reason="DeviceCountMismatch: expected 1",
              is_infrastructure_error=True,
          )
        return result_lib.Measured(_valid_metrics())

    with (
        mock.patch.object(
            export_lib, "export_result", autospec=True
        ) as mock_export,
    ):
      rc = cli.execute_run(
          suite_name="models",
          framework=run_mode_lib.Framework.TORCH,
          framework_supports=lambda _: True,
          registry=reg,
          import_failures=(),
          config=cfg,
          sharding_strategy=sharding.ShardingStrategy.HASH_PRE_SKIP,
          executor_factory=_FakeExec,
      )
    self.assertEqual(rc, 1)
    mock_export.assert_not_called()

  def test_run_rejects_distributed_executor_for_non_torch_framework(self):
    with flagsaver.flagsaver(
        suite="distributed_models",
        framework="torchax",
        executor="distributed",
    ):
      with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
          ValueError,
          "--executor=distributed is only supported with --framework=torch",
      ):
        run_lib._resolve_and_run(["run.py"])


if __name__ == "__main__":
  absltest.main()
