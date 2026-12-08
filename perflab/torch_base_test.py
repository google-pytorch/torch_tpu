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

"""Test base class for the single-host torch benchmark binaries.

This is a library, not an entry point: it has no `main`. The binaries, such as
`torch_benchmark_test.py`, subclass `BaseTorchBenchmarkTest` and run it.

Runs one registered benchmark case (a spec and a run mode) on the platform of
the binary. This assembles a step function according to the benchmark spec,
resolves the run-scope, and calls measure on the step function to get metrics.

This module does not discover benchmarks: each binary imports the benchmark
modules it runs, collects its cases, and parameterizes a subclass of
`BaseTorchBenchmarkTest` over them.
"""

from collections.abc import Iterator
import contextlib
import dataclasses
import functools
from typing import Any
import torch
from perflab import base_test
from perflab import common
from perflab import compile as compile_lib
from perflab import context as context_lib
from perflab import device_ops as device_ops_lib
from perflab import fake_memory
from perflab import flags as flags_lib
from perflab import flops as flops_lib
from perflab import metrics as metrics_lib
from perflab import mode as mode_lib
from perflab import registry as registry_lib
from perflab import step_lib
from perflab import target as target_lib
from perflab import torch_compile
from perflab import torch_device_ops
from perflab import workload as workload_lib
from perflab.steps import resolve as step_resolve


def make_run_step(
    spec: registry_lib.BenchmarkSpec,
    ctx: context_lib.Context,
    mode: common.RunMode,
) -> tuple[step_lib.Step, workload_lib.StepWork | None]:
  """Collapse every axis into one bound zero-arg callable.

  Seeding lives here before construction so deterministic init is a harness
  guarantee. Everything the runner shouldn't know about is closed over rather
  than passed through.

  Args:
    spec: The benchmark to build.
    ctx: The context to build the benchmark for, with its resolved workload.
    mode: The run mode to build the benchmark for.

  Returns:
    The stepper of the benchmark and the work of one of its steps, or None if
    the benchmark declares no workload.

  Raises:
    ValueError: In the FakeTensorMode CPU smoke test, if the factory did not
      build its inputs at the workload of the context.
  """
  common.seed_rngs()
  runner = step_resolve.resolve_stepper(spec.step)
  if ctx.fake_tensor_smoke:
    # FakeTensorMode allocates nothing, so check here that building the
    # benchmark would fit in the memory of the device.
    with fake_memory.TensorMemoryTracker() as tracker:
      model_inputs = spec.factory(ctx)
    fake_memory.check_construction_peak(tracker, name=spec.name)
    # The smoke test builds every benchmark, so it also checks that each builds
    # its inputs at the workload that the harness exports.
    if ctx.workload is not None:
      mismatch = workload_lib.check_built_inputs(ctx.workload, model_inputs)
      if mismatch is not None:
        raise ValueError(
            f"Benchmark {spec.name} did not build its inputs at its workload:"
            f" {mismatch}. Build them from `ctx.require_workload()`."
        )
  else:
    model_inputs = spec.factory(ctx)
  common.prepare_inputs(
      model_inputs.model, (model_inputs.args, model_inputs.kwargs)
  )
  runner.init_with_benchmark_args(model_inputs)

  if common.is_torch_compile(mode):
    compile_config = spec.compile_config or compile_lib.CompileConfig()
    runner.compile(
        compile_config,
        ctx.target,
        functools.partial(
            torch_compile.apply,
            compile_config,
            target=ctx.target,
            max_autotune=flags_lib.BATCH_SWEEP.value,
        ),
    )

  step_work = (
      None
      if ctx.workload is None
      else workload_lib.step_work(ctx.workload, spec.step)
  )
  return runner, step_work


def reset_state(
    target: target_lib.Target,
    device: torch.device,
    run_mode: common.RunMode,
) -> None:
  """Resets framework and hardware compilation/runtime state."""
  if target.device_kind.value == "tpu":
    getattr(torch, "tpu")._clear_cache()  # pylint: disable=protected-access
    if device.type == "tpu":
      from torch_tpu._internal import testing as tt_testing  # pylint: disable=g-import-not-at-top

      tt_testing.reset_eager_state()
  if common.is_torch_compile(run_mode):
    torch._dynamo.reset()


class BaseTorchBenchmarkTest(base_test.BaseBenchmarkTest):
  """Runs and reports one torch benchmark case per test method.

  Implements the framework hooks of `base_test.BaseBenchmarkTest` for torch. A
  binary subclasses this together with the `TestCase` of absl's `parameterized`
  module, sets the `framework`, `platform`, `case_params`, and `import_failures`
  attributes of `base_test.BaseBenchmarkTest`, and defines a test method
  parameterized over its cases that calls `run_case`.

  This is a `TestCase` base class with a test method of its own,
  `test_benchmark_imports`. Import this module rather than the class, so
  that test loaders do not collect the class itself.
  """

  def make_device_ops(
      self, target: target_lib.Target
  ) -> torch_device_ops.TorchDeviceOps:
    return torch_device_ops.TorchDeviceOps(
        target, coordinator=device_ops_lib.SingleProcessCoordinator()
    )

  def make_backend(self, device_ops: Any) -> device_ops_lib.Backend:
    assert isinstance(device_ops, torch_device_ops.TorchDeviceOps)
    return device_ops.to_backend(enable_xprof=flags_lib.ENABLE_XPROF.value)

  def uses_xprof_device_time(self, device_ops: Any) -> bool:
    assert isinstance(device_ops, torch_device_ops.TorchDeviceOps)
    return not device_ops.supports_event_device_time()

  def make_run_step(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      mode: common.RunMode,
  ) -> tuple[step_lib.Step, workload_lib.StepWork | None]:
    return make_run_step(spec, ctx, mode)

  def reset_state(
      self,
      target: target_lib.Target,
      device_ops: Any,
      mode: common.RunMode,
  ) -> None:
    assert isinstance(device_ops, torch_device_ops.TorchDeviceOps)
    reset_state(target, device_ops.device, mode)

  @contextlib.contextmanager
  def run_context(
      self,
      mode: common.RunMode,
      target: target_lib.Target,
      *,
      allow_data_dependent_fake_outputs: bool = False,
  ) -> Iterator[None]:
    with (
        mode_lib.run_mode_context(mode, target),
        (
            mode_lib.fake_tensor_context(
                allow_data_dependent_outputs=allow_data_dependent_fake_outputs
            )
            if mode_lib.fake_tensor_smoke_enabled()
            else contextlib.nullcontext()
        ),
    ):
      yield

  def after_measure(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      target: target_lib.Target,
      case_name: str,
      metrics: metrics_lib.PerformanceMetrics,
  ) -> metrics_lib.PerformanceMetrics:
    if not flags_lib.COUNT_FLOPS.value:
      return metrics
    # After measuring and outside the run mode, so that counting changes
    # neither the measured times nor the state of the measured device.
    flop_count = flops_lib.count_step_flops(
        spec, ctx.run_scope, workload=ctx.workload
    )
    if flop_count is not None:
      metrics = dataclasses.replace(
          metrics,
          model_flops_per_step=float(flop_count.total),
          peak_flops_per_second=target_lib.peak_flops_per_device(target),
      )
      flops_lib.check_utilization(case_name, metrics.metric_map())
    return metrics
