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

"""Tests for case planning, batch-sweep expansion, and seed helpers."""

from collections.abc import Collection, Mapping, Sequence, Set
from unittest import mock

from absl.testing import absltest
from perflab import batch_sweep_benchmarks
from perflab import known_failures
from perflab.core import config as config_lib
from perflab.core import context as context_lib
from perflab.core import descriptors
from perflab.core import mode as run_mode_lib
from perflab.core import registry as registry_lib
from perflab.core import target as target_lib
from perflab.core import workload as workload_lib
from perflab.runner import planner
from perflab.runner import run_case as run_case_lib
from perflab.runner import sharding
from tests import seed_test_utils


def _factory() -> descriptors.ModelInputs:
  return descriptors.ModelInputs(model="model")


_RUN = registry_lib.PresubmitPolicy.RUN


def _make_spec(
    name: str,
    skipped_run_modes: frozenset[str] = frozenset(),
    step: descriptors.StepKind = descriptors.Forward(),
    presubmit: registry_lib.PresubmitPolicy = _RUN,
    presubmit_reason: str | None = None,
) -> registry_lib.BenchmarkSpec:
  return registry_lib.BenchmarkSpec(
      name=name,
      factory=_factory,
      step=step,
      skipped_run_modes=skipped_run_modes,
      presubmit=presubmit,
      presubmit_reason=presubmit_reason,
  )


def _plan_single_device(
    registry: Mapping[str, registry_lib.BenchmarkSpec],
    *,
    platform: target_lib.Platform = target_lib.Platform.CPU,
    framework: run_mode_lib.Framework = run_mode_lib.Framework.TORCH,
    run_scope: context_lib.RunScope = context_lib.RunScope.FULL,
    fake_tensor_smoke: bool = False,
    sweep: config_lib.SweepConfig = config_lib.SweepConfig(),
    order_seed: str = "",
    batch_sweep_opt_ins: (
        Mapping[str, batch_sweep_benchmarks.BatchSweepOptIn] | None
    ) = None,
    known_failure_lookup: planner.KnownFailureLookup | None = (
        known_failures.get_known_failure_reason
    ),
    strategy: sharding.ShardingStrategy = (
        sharding.ShardingStrategy.HASH_PRE_SKIP
    ),
) -> planner.Plan:
  cfg = config_lib.RunConfig(
      target=target_lib.make_target(platform),
      run_scope=run_scope,
      fake_tensor_smoke=fake_tensor_smoke,
      sweep=sweep,
  )
  return planner.plan_cases(
      registry,
      framework=framework,
      framework_supports=lambda _: True,
      config=cfg,
      sharding_strategy=strategy,
      order_seed=order_seed,
      batch_sweep_opt_ins=batch_sweep_opt_ins,
      known_failure_lookup=known_failure_lookup,
  )


# One spec per presubmit policy.
_PRESUBMIT_REGISTRY = {
    "run": _make_spec("run", presubmit=registry_lib.PresubmitPolicy.RUN),
    "smoke_only": _make_spec(
        "smoke_only",
        presubmit=registry_lib.PresubmitPolicy.CPU_SMOKE_ONLY,
        presubmit_reason="too big",
    ),
    "skipped": _make_spec(
        "skipped",
        presubmit=registry_lib.PresubmitPolicy.SKIP,
        presubmit_reason="never in presubmit",
    ),
}


class PresubmitPolicyTest(seed_test_utils.RepeatableTest):

  def _case_benchmarks(
      self,
      run_scope: context_lib.RunScope,
      fake_tensor_mode: bool,
      *,
      sweep: config_lib.SweepConfig = config_lib.SweepConfig(),
  ) -> Set[str]:
    plan = _plan_single_device(
        _PRESUBMIT_REGISTRY,
        run_scope=run_scope,
        fake_tensor_smoke=fake_tensor_mode,
        sweep=sweep,
    )
    return {case.spec.name for case in plan.shard_cases}

  def test_full_scope_collects_every_benchmark(self):
    for fake_tensor_mode in (False, True):
      with self.subTest(fake_tensor_mode=fake_tensor_mode):
        self.assertEqual(
            self._case_benchmarks(context_lib.RunScope.FULL, fake_tensor_mode),
            set(_PRESUBMIT_REGISTRY),
        )

  def test_presubmit_scope_collects_runnable_benchmarks(self):
    self.assertEqual(
        self._case_benchmarks(context_lib.RunScope.PRESUBMIT, False), {"run"}
    )

  def test_presubmit_cpu_smoke_also_collects_smoke_only_benchmarks(self):
    self.assertEqual(
        self._case_benchmarks(context_lib.RunScope.PRESUBMIT, True),
        {"run", "smoke_only"},
    )

  def test_plan_cases_logs_left_out_benchmarks(self):
    with self.assertLogs(level="INFO") as logs:
      self._case_benchmarks(context_lib.RunScope.PRESUBMIT, False)
    output = "\n".join(logs.output)
    self.assertIn("Left 2 benchmarks out", output)
    self.assertIn("CPU_SMOKE_ONLY (too big): smoke_only", output)
    self.assertIn("SKIP (never in presubmit): skipped", output)

  def test_batch_sweep_only_collects_no_default_cases(self):
    self.assertEmpty(
        self._case_benchmarks(
            context_lib.RunScope.FULL,
            False,
            sweep=config_lib.SweepConfig(enabled=True, only=True),
        )
    )

  def test_plan_cases_logs_nothing_in_full_scope(self):
    with self.assertNoLogs(level="INFO"):
      self._case_benchmarks(context_lib.RunScope.FULL, False)

  def test_presubmit_skip_reason(self):
    for name, fake_tensor_mode, expected in (
        ("run", False, None),
        ("run", True, None),
        ("smoke_only", True, None),
        (
            "smoke_only",
            False,
            (
                "Benchmark smoke_only runs in presubmit scope only in the"
                " FakeTensorMode CPU smoke (--fake_tensor_mode): too big"
            ),
        ),
        (
            "skipped",
            True,
            (
                "Benchmark skipped does not run in presubmit scope: never in"
                " presubmit"
            ),
        ),
    ):
      with self.subTest(name=name, fake_tensor_mode=fake_tensor_mode):
        self.assertEqual(
            planner.get_presubmit_skip_reason(
                _PRESUBMIT_REGISTRY[name], fake_tensor_mode=fake_tensor_mode
            ),
            expected,
        )

  def test_annotate_case_applies_presubmit_policy_in_presubmit_scope(self):
    spec = _PRESUBMIT_REGISTRY["skipped"]
    for run_scope, expected in (
        (context_lib.RunScope.FULL, None),
        (
            context_lib.RunScope.PRESUBMIT,
            (
                "Benchmark skipped does not run in presubmit scope: never in"
                " presubmit"
            ),
        ),
    ):
      with self.subTest(run_scope=run_scope):
        plan = _plan_single_device(
            {"skipped": spec},
            platform=target_lib.Platform.V7_1X1X1,
            run_scope=run_scope,
            strategy=sharding.ShardingStrategy.ROUND_ROBIN_POST_SKIP,
        )
        all_cases = {
            c.ref.run_mode: c for c in (*plan.shard_cases, *plan.shared_skips)
        }
        self.assertEqual(
            all_cases[run_mode_lib.RunMode.COMPILED].skip_reason, expected
        )


class SkipAnnotationAndOrderingTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self.enter_context(
        mock.patch.object(
            known_failures,
            "KNOWN_FAILURES",
            (
                known_failures.KnownFailure(
                    benchmark="known_bad",
                    framework=run_mode_lib.Framework.TORCH,
                    run_modes=frozenset({run_mode_lib.RunMode.COMPILED}),
                    reason="compiled failure",
                ),
            ),
        )
    )

  def _planned_by_mode(
      self,
      spec: registry_lib.BenchmarkSpec,
      *,
      platform: target_lib.Platform = target_lib.Platform.V7_1X1X1,
      run_scope: context_lib.RunScope = context_lib.RunScope.FULL,
      fake_tensor_smoke: bool = False,
      strategy: sharding.ShardingStrategy = (
          sharding.ShardingStrategy.HASH_PRE_SKIP
      ),
  ) -> dict[run_mode_lib.RunMode, planner.PlannedCase]:
    plan = _plan_single_device(
        {spec.name: spec},
        platform=platform,
        run_scope=run_scope,
        fake_tensor_smoke=fake_tensor_smoke,
        strategy=strategy,
    )
    return {c.ref.run_mode: c for c in (*plan.shard_cases, *plan.shared_skips)}

  def test_returns_none_for_case_to_run(self):
    by_mode = self._planned_by_mode(_make_spec("known_bad"))
    self.assertIsNone(by_mode[run_mode_lib.RunMode.EAGER_DEFAULT].skip_reason)

  def test_returns_known_failure_reason(self):
    by_mode = self._planned_by_mode(_make_spec("known_bad"))
    self.assertEqual(
        by_mode[run_mode_lib.RunMode.COMPILED].skip_reason,
        "Benchmark known_bad is known to fail: compiled failure",
    )

  def test_returns_skipped_run_mode_reason(self):
    by_mode = self._planned_by_mode(
        _make_spec("healthy", skipped_run_modes=frozenset({"compiled"}))
    )
    self.assertEqual(
        by_mode[run_mode_lib.RunMode.COMPILED].skip_reason,
        "Benchmark healthy explicitly skips run mode compiled",
    )

  def test_fake_tensor_smoke_skip_reason_filters_only_in_fake_tensor_mode(self):
    registry = {
        "in_tree": _make_spec("in_tree"),
        "gcs_only": registry_lib.BenchmarkSpec(
            name="gcs_only",
            factory=_factory,
            step=descriptors.Forward(),
            presubmit=_RUN,
            fake_tensor_smoke_skip_reason=lambda: "config is not in-tree",
        ),
    }
    self.assertEqual(
        {
            case.spec.name
            for case in _plan_single_device(
                registry,
                platform=target_lib.Platform.CPU,
                run_scope=context_lib.RunScope.FULL,
                fake_tensor_smoke=False,
            ).shard_cases
        },
        {"in_tree", "gcs_only"},
    )
    self.assertEqual(
        {
            case.spec.name
            for case in _plan_single_device(
                registry,
                platform=target_lib.Platform.CPU,
                run_scope=context_lib.RunScope.FULL,
                fake_tensor_smoke=True,
            ).shard_cases
        },
        {"in_tree"},
    )
    by_mode = self._planned_by_mode(
        registry["gcs_only"],
        platform=target_lib.Platform.CPU,
        run_scope=context_lib.RunScope.FULL,
        fake_tensor_smoke=True,
        strategy=sharding.ShardingStrategy.ROUND_ROBIN_POST_SKIP,
    )
    self.assertIn(
        "config is not in-tree",
        by_mode[run_mode_lib.RunMode.EAGER_DEFAULT].skip_reason or "",
    )

  def test_plan_cases_applies_smoke_skipped_run_modes(self):
    compiled_only = _make_spec(
        "compiled_only",
        skipped_run_modes=frozenset({"eager_default", "eager_optimized"}),
    )
    self.assertIsNotNone(
        self._planned_by_mode(
            compiled_only,
            platform=target_lib.Platform.CPU,
            fake_tensor_smoke=False,
        )[run_mode_lib.RunMode.EAGER_DEFAULT].skip_reason
    )
    self.assertIsNone(
        self._planned_by_mode(
            compiled_only,
            platform=target_lib.Platform.CPU,
            fake_tensor_smoke=True,
        )[run_mode_lib.RunMode.EAGER_DEFAULT].skip_reason
    )

  def test_plan_cases_deterministic_across_shards_and_permuted_by_seed(self):
    fake_registry = {
        name: _make_spec(name)
        for name in ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
    }
    seed_a_first = [
        case.name
        for case in _plan_single_device(
            fake_registry, order_seed="cl_1001"
        ).shard_cases
    ]
    seed_a_second = [
        case.name
        for case in _plan_single_device(
            fake_registry, order_seed="cl_1001"
        ).shard_cases
    ]
    seed_b = [
        case.name
        for case in _plan_single_device(
            fake_registry, order_seed="cl_1002"
        ).shard_cases
    ]
    self.assertEqual(seed_a_first, seed_a_second)
    self.assertCountEqual(seed_a_first, seed_b)
    self.assertNotEqual(seed_a_first, seed_b)

  def test_resolve_order_seed_reads_env_and_matches_explicit_seed(self):
    fake_registry = {
        name: _make_spec(name)
        for name in ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot")
    }
    env_seed = sharding.resolve_order_seed(
        {"TORCH_TPU_BENCHMARK_ORDER_SEED": "cl_1001"}
    )
    from_env = [
        case.name
        for case in _plan_single_device(
            fake_registry, order_seed=env_seed
        ).shard_cases
    ]
    explicit = [
        case.name
        for case in _plan_single_device(
            fake_registry, order_seed="cl_1001"
        ).shard_cases
    ]
    self.assertEqual(from_env, explicit)

  def test_seed_to_int(self):
    self.assertEqual(sharding.seed_to_int(""), 0)
    self.assertEqual(sharding.seed_to_int("0"), 0)
    self.assertEqual(sharding.seed_to_int("996893289"), 996893289)
    self.assertGreaterEqual(sharding.seed_to_int("²"), 1)
    self.assertGreaterEqual(sharding.seed_to_int("38215948283"), 1)
    self.assertLessEqual(sharding.seed_to_int("38215948283"), 4294967295)

    hex_sha = "adac8863c4f1d05b3f53a53aab84c8e77490766f"
    sha_seed = sharding.seed_to_int(hex_sha)
    self.assertGreaterEqual(sha_seed, 1)
    self.assertLessEqual(sha_seed, 4294967295)
    self.assertEqual(sharding.seed_to_int(hex_sha), sha_seed)


# The default workload of the swept test benchmarks: a batch size that the
# sweeps below do not list, so that no sweep batch size is the default.
_SWEEP_DEFAULT_WORKLOAD = registry_lib.scoped_workload(
    full=workload_lib.Workload(16)
)


def _make_sweep_spec(
    name: str,
    step: descriptors.StepKind = descriptors.Forward(),
    batch_sweep: registry_lib.BatchSweep | None = None,
    workload: registry_lib.WorkloadFn | None = _SWEEP_DEFAULT_WORKLOAD,
) -> registry_lib.BenchmarkSpec:
  return registry_lib.BenchmarkSpec(
      name=name,
      factory=_factory,
      step=step,
      presubmit=_RUN,
      workload=workload,
      batch_sweep=batch_sweep or registry_lib.BatchSweep(),
  )


_OPT_IN = batch_sweep_benchmarks.BatchSweepOptIn()

# One benchmark whose default workload has batch size 4.
_DEFAULT_BATCH_SIZE_4_REGISTRY = {
    "alpha": _make_sweep_spec(
        "alpha",
        workload=registry_lib.scoped_workload(
            full=workload_lib.Workload(4, 128),
            presubmit=workload_lib.Workload(1, 128),
        ),
    )
}

_SWEEP_REGISTRY = {
    "alpha": _make_sweep_spec("alpha"),
    "bravo": _make_sweep_spec(
        "bravo", batch_sweep=registry_lib.BatchSweep(batch_sizes=(8, 2))
    ),
    "charlie": _make_sweep_spec(
        "charlie", batch_sweep=registry_lib.BatchSweep.disabled("packed")
    ),
    "delta": _make_sweep_spec("delta", step=descriptors.Decode()),
    "echo": _make_sweep_spec("echo", workload=None),
}


class BatchSweepCasesTest(seed_test_utils.RepeatableTest):

  def setUp(self):
    super().setUp()
    self.opt_ins: dict[str, batch_sweep_benchmarks.BatchSweepOptIn] = {
        name: _OPT_IN for name in _SWEEP_REGISTRY
    }

  def _sweep_cases(
      self,
      platform: target_lib.Platform = target_lib.Platform.B200_1,
      order_seed: str = "",
      run_modes: Collection[run_mode_lib.RunMode] = frozenset(
          run_mode_lib.RunMode
      ),
      opt_ins: (
          Mapping[str, batch_sweep_benchmarks.BatchSweepOptIn] | None
      ) = None,
  ) -> list[planner.PlannedCase]:
    plan = _plan_single_device(
        _SWEEP_REGISTRY,
        platform=platform,
        order_seed=order_seed,
        sweep=config_lib.SweepConfig(
            enabled=True,
            batch_sizes=(4, 1),
            run_modes=frozenset(run_modes),
        ),
        batch_sweep_opt_ins=self.opt_ins if opt_ins is None else opt_ins,
    )
    return [c for c in plan.shard_cases if c.ref.batch_size is not None]

  def _batch_sizes_by_mode(
      self,
      platform: target_lib.Platform,
      registry: Mapping[str, registry_lib.BenchmarkSpec],
      *,
      batch_sizes: Sequence[int] = (1, 2, 4, 8),
      run_modes: Collection[run_mode_lib.RunMode] = (
          config_lib.SweepConfig().run_modes
      ),
      only: bool = False,
  ) -> dict[run_mode_lib.RunMode, list[int]]:
    """Returns the swept batch sizes by run mode for `registry`."""
    plan = _plan_single_device(
        registry,
        platform=platform,
        sweep=config_lib.SweepConfig(
            enabled=True,
            batch_sizes=tuple(batch_sizes),
            run_modes=frozenset(run_modes),
            only=only,
        ),
        batch_sweep_opt_ins=self.opt_ins,
    )
    by_mode: dict[run_mode_lib.RunMode, list[int]] = {}
    for case in plan.shard_cases:
      if case.ref.batch_size is not None:
        by_mode.setdefault(case.ref.run_mode, []).append(case.ref.batch_size)
    return by_mode

  def test_one_case_per_swept_benchmark_run_mode_and_batch_size(self):
    eager = run_mode_lib.RunMode.EAGER_DEFAULT
    compiled = run_mode_lib.RunMode.COMPILED
    self.assertCountEqual(
        [
            (case.name, case.spec.name, case.ref.run_mode, case.ref.batch_size)
            for case in self._sweep_cases()
        ],
        [
            ("alpha_bs1_eager_default", "alpha", eager, 1),
            ("alpha_bs4_eager_default", "alpha", eager, 4),
            ("alpha_bs1_compiled", "alpha", compiled, 1),
            ("alpha_bs4_compiled", "alpha", compiled, 4),
            ("bravo_bs2_eager_default", "bravo", eager, 2),
            ("bravo_bs8_eager_default", "bravo", eager, 8),
            ("bravo_bs2_compiled", "bravo", compiled, 2),
            ("bravo_bs8_compiled", "bravo", compiled, 8),
        ],
    )

  def test_sweeps_the_run_modes_of_the_platform(self):
    for platform in (
        target_lib.Platform.CPU,
        target_lib.Platform.B200_1,
        target_lib.Platform.V7_1X1X1,
    ):
      with self.subTest(platform=platform):
        kind = target_lib.make_target(platform).device_kind
        self.assertCountEqual(
            {case.ref.run_mode for case in self._sweep_cases(platform)},
            run_mode_lib.modes_for(run_mode_lib.Framework.TORCH, kind),
        )

  def test_cases_of_a_benchmark_and_run_mode_are_consecutive_and_ascending(
      self,
  ):
    for seed in ("", "cl_1001", "cl_1002"):
      with self.subTest(seed=seed):
        sweep_cases = self._sweep_cases(order_seed=seed)
        groups = [(case.spec.name, case.ref.run_mode) for case in sweep_cases]
        batch_sizes = [case.ref.batch_size for case in sweep_cases]
        for i in range(0, len(sweep_cases), 2):
          self.assertEqual(groups[i], groups[i + 1])
          self.assertLess(batch_sizes[i], batch_sizes[i + 1])
        for case in sweep_cases:
          batch_size = case.ref.batch_size
          self.assertIsNotNone(batch_size)
          self.assertEqual(
              case.name,
              run_case_lib.batch_sweep_case_name(
                  case.spec.name, batch_size, case.ref.run_mode
              ),
          )

  def test_case_names_end_in_the_run_mode(self):
    self.assertEqual(
        run_case_lib.batch_sweep_case_name(
            "gemma_2_2b_forward", 16, run_mode_lib.RunMode.EAGER_OPTIMIZED
        ),
        "gemma_2_2b_forward_bs16_eager_optimized",
    )

  def test_default_batch_size_is_not_a_sweep_case(self):
    # The default case (batch size 4) is expanded as a default case.
    self.assertEqual(
        self._batch_sizes_by_mode(
            target_lib.Platform.V7_1X1X1, _DEFAULT_BATCH_SIZE_4_REGISTRY
        ),
        {run_mode_lib.RunMode.COMPILED: [1, 2, 8]},
    )

  def test_batch_sweep_only_also_sweeps_the_default_batch_size(self):
    # `only=True` omits default cases, so the sweep measures the whole curve.
    self.assertEqual(
        self._batch_sizes_by_mode(
            target_lib.Platform.V7_1X1X1,
            _DEFAULT_BATCH_SIZE_4_REGISTRY,
            only=True,
        ),
        {run_mode_lib.RunMode.COMPILED: [1, 2, 4, 8]},
    )

  def test_batch_sweep_only_adds_the_default_batch_size_to_its_own(self):
    registry = {
        "alpha": _make_sweep_spec(
            "alpha",
            batch_sweep=registry_lib.BatchSweep(batch_sizes=(32, 8)),
            workload=_DEFAULT_BATCH_SIZE_4_REGISTRY["alpha"].workload,
        )
    }
    self.assertEqual(
        self._batch_sizes_by_mode(
            target_lib.Platform.V7_1X1X1,
            registry,
            only=True,
        ),
        {run_mode_lib.RunMode.COMPILED: [4, 8, 32]},
    )

  def test_sweeps_only_compiled_by_default(self):
    for platform in (target_lib.Platform.B200_1, target_lib.Platform.V7_1X1X1):
      with self.subTest(platform=platform):
        self.assertEqual(
            self._batch_sizes_by_mode(platform, _DEFAULT_BATCH_SIZE_4_REGISTRY),
            {run_mode_lib.RunMode.COMPILED: [1, 2, 8]},
        )

  def test_sweeps_the_run_modes_of_the_config_that_the_platform_runs(self):
    run_modes = (
        run_mode_lib.RunMode.EAGER_OPTIMIZED,
        run_mode_lib.RunMode.EAGER_DEFAULT,
    )
    self.assertCountEqual(
        self._batch_sizes_by_mode(
            target_lib.Platform.V7_1X1X1,
            _DEFAULT_BATCH_SIZE_4_REGISTRY,
            run_modes=run_modes,
        ),
        [
            run_mode_lib.RunMode.EAGER_OPTIMIZED,
            run_mode_lib.RunMode.EAGER_DEFAULT,
        ],
    )
    # GPUs do not run eager_optimized.
    self.assertCountEqual(
        self._batch_sizes_by_mode(
            target_lib.Platform.B200_1,
            _DEFAULT_BATCH_SIZE_4_REGISTRY,
            run_modes=run_modes,
        ),
        [run_mode_lib.RunMode.EAGER_DEFAULT],
    )
    # CPUs only run eager_default, so they sweep nothing by default.
    self.assertEmpty(
        self._batch_sizes_by_mode(
            target_lib.Platform.CPU, _DEFAULT_BATCH_SIZE_4_REGISTRY
        )
    )

  def test_benchmarks_that_do_not_opt_in_are_not_swept(self):
    opt_ins = {"bravo": _OPT_IN}
    self.assertEqual(
        {case.spec.name for case in self._sweep_cases(opt_ins=opt_ins)},
        {"bravo"},
    )
    self.assertEqual(
        planner.get_batch_sweep_skip_reason(
            _SWEEP_REGISTRY["alpha"], batch_sweep_opt_ins=opt_ins
        ),
        "Benchmark alpha is not batch swept: it is not opted in to the batch"
        " sweep (see BATCH_SWEEP_BENCHMARKS)",
    )
    # Not opting in comes first, whatever else keeps it out of the sweep.
    self.assertIn(
        "not opted in",
        planner.get_batch_sweep_skip_reason(
            _SWEEP_REGISTRY["charlie"], batch_sweep_opt_ins=opt_ins
        )
        or "",
    )

  def _cap_alpha(self, max_batch_size: int) -> None:
    self.opt_ins = {
        "alpha": batch_sweep_benchmarks.BatchSweepOptIn(
            max_batch_size=max_batch_size,
            max_batch_size_reason="too big",
        )
    }

  def test_cap_drops_the_larger_batch_sizes(self):
    self._cap_alpha(2)
    self.assertEqual(
        self._batch_sizes_by_mode(
            target_lib.Platform.V7_1X1X1, _DEFAULT_BATCH_SIZE_4_REGISTRY
        ),
        {run_mode_lib.RunMode.COMPILED: [1, 2]},
    )

  def test_cap_keeps_the_default_batch_size(self):
    self._cap_alpha(2)
    self.assertEqual(
        self._batch_sizes_by_mode(
            target_lib.Platform.V7_1X1X1,
            _DEFAULT_BATCH_SIZE_4_REGISTRY,
            only=True,
        ),
        {run_mode_lib.RunMode.COMPILED: [1, 2, 4]},
    )

  def test_cap_applies_to_batch_sweep_sizes(self):
    self._cap_alpha(16)
    self.assertEqual(
        self._batch_sizes_by_mode(
            target_lib.Platform.V7_1X1X1,
            _DEFAULT_BATCH_SIZE_4_REGISTRY,
            batch_sizes=(1, 16, 64, 128),
        ),
        {run_mode_lib.RunMode.COMPILED: [1, 16]},
    )

  def test_cap_applies_to_the_benchmarks_own_batch_sizes(self):
    self._cap_alpha(8)
    registry = {
        "alpha": _make_sweep_spec(
            "alpha",
            batch_sweep=registry_lib.BatchSweep(batch_sizes=(32, 8, 2)),
            workload=_DEFAULT_BATCH_SIZE_4_REGISTRY["alpha"].workload,
        )
    }
    self.assertEqual(
        self._batch_sizes_by_mode(
            target_lib.Platform.V7_1X1X1,
            registry,
            only=True,
        ),
        {run_mode_lib.RunMode.COMPILED: [2, 4, 8]},
    )

  def test_logs_the_cap_and_its_reason(self):
    self._cap_alpha(2)
    with self.assertLogs(level="INFO") as logs:
      self._batch_sizes_by_mode(
          target_lib.Platform.V7_1X1X1, _DEFAULT_BATCH_SIZE_4_REGISTRY
      )
    self.assertIn(
        "alpha: batch sweep capped at 2 (its default batch size 4 is still"
        " measured), dropping batch sizes 8: too big",
        "\n".join(logs.output),
    )

  def test_logs_the_opted_in_benchmarks_left_out(self):
    with self.assertLogs(level="INFO") as logs:
      self._sweep_cases()
    output = "\n".join(logs.output)
    self.assertIn(
        "Left 0 benchmarks that are not opted in to the batch sweep"
        " (BATCH_SWEEP_BENCHMARKS) out of it, and 3 that are:",
        output,
    )
    self.assertIn("Benchmark charlie is not batch swept: packed", output)

  def test_batch_sweep_skip_reason(self):
    self.assertIsNone(
        planner.get_batch_sweep_skip_reason(
            _SWEEP_REGISTRY["alpha"], batch_sweep_opt_ins=self.opt_ins
        )
    )
    self.assertEqual(
        planner.get_batch_sweep_skip_reason(
            _SWEEP_REGISTRY["echo"], batch_sweep_opt_ins=self.opt_ins
        ),
        "Benchmark echo is not batch swept: it declares no workload",
    )
    self.assertEqual(
        planner.get_batch_sweep_skip_reason(
            _SWEEP_REGISTRY["charlie"], batch_sweep_opt_ins=self.opt_ins
        ),
        "Benchmark charlie is not batch swept: packed",
    )
    self.assertIn(
        "decode is not swept yet",
        planner.get_batch_sweep_skip_reason(
            _SWEEP_REGISTRY["delta"], batch_sweep_opt_ins=self.opt_ins
        )
        or "",
    )


if __name__ == "__main__":
  absltest.main()
