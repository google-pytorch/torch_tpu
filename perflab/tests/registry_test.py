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

"""Tests for registry."""

import dataclasses

from absl.testing import absltest
from perflab.core import compile as compile_lib
from perflab.core import context as context_lib
from perflab.core import descriptors
from perflab.core import registry as registry_lib
from perflab.core import target as target_lib
from perflab.core import workload as workload_lib
from tests import seed_test_utils

_RUN = registry_lib.PresubmitPolicy.RUN


def _factory() -> descriptors.ModelInputs:
  return descriptors.ModelInputs(model="model")


class RegisterTest(seed_test_utils.RepeatableTest):

  def test_benchmark_uses_function_name(self):

    @registry_lib.benchmark(
        step=descriptors.Forward(), presubmit=_RUN, workload=None
    )
    def llama_1b_inference():
      return descriptors.ModelInputs(model="m")

    self.assertIsInstance(llama_1b_inference, registry_lib.BenchmarkSpec)
    self.assertEqual(llama_1b_inference.name, "llama_1b_inference")
    self.assertFalse(hasattr(registry_lib, "REGISTRY"))

  def test_decorator_returns_benchmark_spec_wrapping_factory(self):
    """`@benchmark` evaluates to a `BenchmarkSpec` with the original factory."""

    @registry_lib.benchmark(
        step=descriptors.Forward(), presubmit=_RUN, workload=None
    )
    def sample_benchmark():
      return descriptors.ModelInputs(
          model="dummy_model",
          args=("input_args",),
          kwargs={"kw": "input_kwargs"},
      )

    self.assertIsInstance(sample_benchmark, registry_lib.BenchmarkSpec)
    self.assertEqual(sample_benchmark.name, "sample_benchmark")
    self.assertTrue(callable(sample_benchmark.factory))
    self.assertEqual(sample_benchmark.factory().model, "dummy_model")
    self.assertEqual(sample_benchmark.factory().args, ("input_args",))
    self.assertEqual(sample_benchmark.factory().kwargs, {"kw": "input_kwargs"})

  def test_registry_duplicate_name_raises(self):
    spec_a = registry_lib.benchmark(
        step=descriptors.Forward(), presubmit=_RUN, workload=None
    )(_factory)
    spec_b = registry_lib.benchmark(
        step=descriptors.Forward(), presubmit=_RUN, workload=None
    )(_factory)
    with self.assertRaises(ValueError):  # ASSERT_RAISES_OK=benchmark
      registry_lib.Registry.from_specs([spec_a, spec_b])
    with self.assertRaises(ValueError):  # ASSERT_RAISES_OK=benchmark
      registry_lib.Registry.merge(
          registry_lib.Registry.from_specs([spec_a]),
          registry_lib.Registry.from_specs([spec_b]),
      )

  def test_registry_is_immutable_and_merges(self):
    spec_a = registry_lib.make_spec(
        factory=_factory,
        step=descriptors.Forward(),
        name="a",
        presubmit=_RUN,
        workload=None,
    )
    spec_b = registry_lib.make_spec(
        factory=_factory,
        step=descriptors.Forward(),
        name="b",
        presubmit=_RUN,
        workload=None,
    )
    reg_a = registry_lib.Registry.from_specs([spec_a])
    reg_b = registry_lib.Registry.from_specs([spec_b])
    merged = registry_lib.Registry.merge(reg_a, reg_b)
    self.assertEqual(set(merged), {"a", "b"})
    self.assertLen(merged, 2)
    self.assertIs(merged["a"], spec_a)
    with self.assertRaises(TypeError):  # ASSERT_RAISES_OK=benchmark
      merged["c"] = spec_a  # type: ignore[index]

  def test_step_descriptor_is_frozen(self):
    step = descriptors.Training(accum_steps=4)
    spec = registry_lib.benchmark(
        step=step,
        presubmit=_RUN,
        workload=None,
    )(_factory)
    self.assertEqual(spec.step, step)
    with self.assertRaises(  # ASSERT_RAISES_OK=benchmark
        dataclasses.FrozenInstanceError
    ):
      step.accum_steps = 999  # type: ignore[misc]

  def test_spec_defaults(self):
    spec = registry_lib.benchmark(
        step=descriptors.Forward(), presubmit=_RUN, workload=None
    )(_factory)
    self.assertEqual(spec.step, descriptors.Forward())
    self.assertIsNone(spec.compile_config)
    self.assertIsNone(spec.microbenchmark_name)
    self.assertIsNone(spec.fake_tensor_smoke_skip_reason)
    self.assertFalse(spec.allow_data_dependent_fake_outputs)

  def test_benchmark_with_microbenchmark_name(self):
    spec = registry_lib.benchmark(
        step=descriptors.Forward(),
        presubmit=_RUN,
        workload=None,
        microbenchmark_name="batch_size_1",
    )(_factory)
    self.assertEqual(spec.microbenchmark_name, "batch_size_1")

  def test_make_spec_with_optional_smoke_fields(self):
    skip_fn = lambda: "no config"
    spec = registry_lib.make_spec(
        factory=_factory,
        step=descriptors.Forward(),
        name="linear_batch_size_1",
        presubmit=_RUN,
        workload=None,
        microbenchmark_name="batch_size_1",
        fake_tensor_smoke_skip_reason=skip_fn,
        allow_data_dependent_fake_outputs=True,
    )
    self.assertEqual(spec.name, "linear_batch_size_1")
    self.assertEqual(spec.microbenchmark_name, "batch_size_1")
    self.assertIs(spec.fake_tensor_smoke_skip_reason, skip_fn)
    self.assertTrue(spec.allow_data_dependent_fake_outputs)

  def test_benchmark_with_compile_config(self):
    cfg = compile_lib.CompileConfig(
        scope=compile_lib.Scope.STEP, dynamic=True, fullgraph=True
    )
    spec = registry_lib.benchmark(
        step=descriptors.Forward(),
        compile_config=cfg,
        presubmit=_RUN,
        workload=None,
    )(_factory)
    self.assertEqual(spec.compile_config, cfg)

  def test_spec_entry_frozen(self):
    spec = registry_lib.benchmark(
        step=descriptors.Forward(), presubmit=_RUN, workload=None
    )(_factory)
    with self.assertRaises(  # ASSERT_RAISES_OK=benchmark
        dataclasses.FrozenInstanceError
    ):
      spec.name = "other"  # type: ignore[misc]

  def test_presubmit_policy_is_required(self):
    with self.assertRaisesRegex(TypeError, "presubmit"):
      registry_lib.benchmark(  # pytype: disable=missing-parameter
          step=descriptors.Forward()
      )
    with self.assertRaisesRegex(TypeError, "presubmit"):
      registry_lib.make_spec(  # pytype: disable=missing-parameter
          factory=_factory, step=descriptors.Forward()
      )

  def test_presubmit_policy_must_be_enum(self):
    with self.assertRaisesRegex(TypeError, "must be a PresubmitPolicy"):
      registry_lib.benchmark(
          step=descriptors.Forward(),
          presubmit="run",
          workload=None,  # pytype: disable=wrong-arg-types
      )(_factory)

  def test_sets_presubmit_policy_and_reason(self):
    spec = registry_lib.benchmark(
        step=descriptors.Forward(),
        presubmit=registry_lib.PresubmitPolicy.SKIP,
        workload=None,
        presubmit_reason="too big",
    )(_factory)
    self.assertIs(spec.presubmit, registry_lib.PresubmitPolicy.SKIP)
    self.assertEqual(spec.presubmit_reason, "too big")

  def test_presubmit_reason_required_for_policies_that_exclude(self):
    for policy in (
        registry_lib.PresubmitPolicy.CPU_SMOKE_ONLY,
        registry_lib.PresubmitPolicy.SKIP,
    ):
      for reason in (None, ""):
        with self.subTest(policy=policy, reason=reason):
          with self.assertRaisesRegex(
              ValueError, "requires a presubmit_reason"
          ):
            registry_lib.make_spec(
                factory=_factory,
                step=descriptors.Forward(),
                presubmit=policy,
                workload=None,
                presubmit_reason=reason,
            )

  def test_workload_is_required(self):
    with self.assertRaisesRegex(TypeError, "workload"):
      registry_lib.make_spec(  # pytype: disable=missing-parameter
          factory=_factory, step=descriptors.Forward(), presubmit=_RUN
      )

  def test_sets_workload(self):
    workload_fn = registry_lib.scoped_workload(
        full=workload_lib.Workload(16, 2048)
    )
    spec = registry_lib.benchmark(
        step=descriptors.Forward(),
        presubmit=_RUN,
        workload=workload_fn,
    )(_factory)
    self.assertIs(spec.workload, workload_fn)

  def test_devices_per_replica_defaults_to_one(self):
    spec = registry_lib.benchmark(
        step=descriptors.Forward(), presubmit=_RUN, workload=None
    )(_factory)
    self.assertEqual(spec.devices_per_replica(8), 1)

  def test_sets_devices_per_replica(self):
    spec = registry_lib.benchmark(
        step=descriptors.Forward(),
        presubmit=_RUN,
        workload=None,
        devices_per_replica=lambda world_size: world_size // 2,
    )(_factory)
    self.assertEqual(spec.devices_per_replica(8), 4)

  def test_presubmit_reason_rejected_for_run_policy(self):
    with self.assertRaisesRegex(ValueError, "presubmit_reason is only allowed"):
      registry_lib.make_spec(
          factory=_factory,
          step=descriptors.Forward(),
          presubmit=_RUN,
          workload=None,
          presubmit_reason="unused",
      )


class BatchSweepTest(seed_test_utils.RepeatableTest):

  def test_defaults_to_sweeping_at_the_flag_batch_sizes(self):
    batch_sweep = registry_lib.BatchSweep()
    self.assertTrue(batch_sweep.enabled)
    self.assertIsNone(batch_sweep.batch_sizes)
    self.assertIsNone(batch_sweep.reason)

  def test_disabled_requires_a_reason(self):
    self.assertEqual(
        registry_lib.BatchSweep.disabled("packed").reason, "packed"
    )
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        ValueError, "reason"
    ):
      registry_lib.BatchSweep(enabled=False)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        ValueError, "reason"
    ):
      registry_lib.BatchSweep(reason="not disabled")

  def test_batch_sizes_must_be_positive(self):
    for batch_sizes in ((), (0, 2), (-1,)):
      with self.subTest(batch_sizes=batch_sizes):
        with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
            ValueError, "batch_sizes"
        ):
          registry_lib.BatchSweep(batch_sizes=batch_sizes)


def _ctx(
    run_scope: context_lib.RunScope = context_lib.RunScope.FULL,
) -> context_lib.Context:
  return context_lib.Context(
      target=target_lib.make_target(target_lib.Platform.CPU),
      run_scope=run_scope,
  )


def _spec(
    workload: registry_lib.WorkloadFn | None,
) -> registry_lib.BenchmarkSpec:
  return registry_lib.BenchmarkSpec(
      name="spec",
      factory=_factory,
      step=descriptors.Forward(),
      presubmit=_RUN,
      workload=workload,
  )


class WorkloadTest(seed_test_utils.RepeatableTest):

  def test_scoped_workload(self):
    workload_fn = registry_lib.scoped_workload(
        full=workload_lib.Workload(16, 2048),
        presubmit=workload_lib.Workload(1, 128),
    )
    self.assertEqual(
        workload_fn(_ctx(context_lib.RunScope.FULL)),
        workload_lib.Workload(16, 2048),
    )
    self.assertEqual(
        workload_fn(_ctx(context_lib.RunScope.PRESUBMIT)),
        workload_lib.Workload(1, 128),
    )

  def test_scoped_workload_defaults_presubmit_to_full(self):
    workload_fn = registry_lib.scoped_workload(full=workload_lib.Workload(4))
    self.assertEqual(
        workload_fn(_ctx(context_lib.RunScope.PRESUBMIT)),
        workload_lib.Workload(4),
    )

  def test_resolve_context_sets_the_default_workload(self):
    spec = _spec(
        registry_lib.scoped_workload(full=workload_lib.Workload(8, 64))
    )
    ctx = registry_lib.resolve_context(spec, _ctx())
    self.assertEqual(ctx.workload, workload_lib.Workload(8, 64))
    self.assertEqual(ctx.require_workload(), workload_lib.Workload(8, 64))

  def test_resolve_context_at_another_batch_size(self):
    spec = _spec(
        registry_lib.scoped_workload(full=workload_lib.Workload(8, 64))
    )
    ctx = registry_lib.resolve_context(spec, _ctx(), batch_size=32)
    self.assertEqual(ctx.workload, workload_lib.Workload(32, 64))

  def test_resolve_context_without_workload(self):
    spec = _spec(None)
    self.assertIsNone(registry_lib.resolve_context(spec, _ctx()).workload)
    with self.assertRaisesRegex(  # ASSERT_RAISES_OK=benchmark
        ValueError, "declares no workload"
    ):
      registry_lib.resolve_context(spec, _ctx(), batch_size=4)

  def test_workload_may_depend_on_the_target(self):
    spec = _spec(
        lambda ctx: workload_lib.Workload(
            2 if ctx.device_kind is target_lib.DeviceKind.CUDA else 1, 2048
        )
    )
    gpu_ctx = context_lib.Context(
        target=target_lib.make_target(target_lib.Platform.B200_4),
        run_scope=context_lib.RunScope.FULL,
    )
    self.assertEqual(
        registry_lib.resolve_workload(spec, gpu_ctx),
        workload_lib.Workload(2, 2048),
    )
    self.assertEqual(
        registry_lib.resolve_workload(spec, _ctx()),
        workload_lib.Workload(1, 2048),
    )


if __name__ == "__main__":
  absltest.main()
