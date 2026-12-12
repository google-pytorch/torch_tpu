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

"""Picklable `CaseRef` and shared single-case execution entry point."""

from collections.abc import Callable, Mapping
import dataclasses
from typing import Any

from perflab.core import config as config_lib
from perflab.core import context as context_lib
from perflab.core import device_ops as device_ops_lib
from perflab.core import framework as framework_lib
from perflab.core import metrics as metrics_lib
from perflab.core import mode as run_mode_lib
from perflab.core import registry as registry_lib
from perflab.core import result as result_lib
from perflab.core import target as target_lib
from perflab.core import workload as workload_lib
from perflab.measure import measure as measure_lib
from perflab.runner import export as export_lib


def batch_sweep_case_name(
    spec_name: str, batch_size: int, mode: run_mode_lib.RunMode
) -> str:
  """Returns the name of a batch sweep case, e.g. `gemma_2_2b_forward_bs16_compiled`.

  The run mode stays the suffix of the name, as in every other case name, so
  that filters such as `*_compiled` select the cases of a run mode in both
  default and batch sweep runs.

  Args:
    spec_name: The name of the benchmark.
    batch_size: The batch size of the case.
    mode: The run mode of the case.
  """
  return f"{spec_name}_bs{batch_size}_{mode.value}"


@dataclasses.dataclass(frozen=True)
class CaseRef:
  """Picklable reference to one benchmark case across process boundaries.

  Benchmark specs hold non-picklable closures, so executors pass `CaseRef` and
  re-resolve the spec from the loaded registry inside each worker process.
  """

  spec_name: str
  run_mode: run_mode_lib.RunMode
  batch_size: int | None = None

  @property
  def name(self) -> str:
    """Returns the case name without the `test_benchmark_` prefix."""
    if self.batch_size is None:
      return f"{self.spec_name}_{self.run_mode.value}"
    return batch_sweep_case_name(self.spec_name, self.batch_size, self.run_mode)

  @property
  def test_name(self) -> str:
    """Returns the JUnit and shard-hash test method name."""
    return f"test_benchmark_{self.name}"


def _resolve_step_work(
    spec: registry_lib.BenchmarkSpec,
    ctx: context_lib.Context,
    world_size: int,
) -> workload_lib.StepWork | None:
  if ctx.workload is None:
    return None
  if world_size <= 1:
    return workload_lib.step_work(ctx.workload, spec.step)
  devices_per_replica = spec.devices_per_replica(world_size)
  if devices_per_replica < 1 or world_size % devices_per_replica:
    raise ValueError(  # RAW_RAISE_OK=benchmark
        f"{spec.name} declares {devices_per_replica} devices per replica,"
        f" which must be >= 1 and divide the world size {world_size}."
    )
  return workload_lib.step_work(
      ctx.workload, spec.step, devices_per_replica=devices_per_replica
  )


def _validate_metrics(
    metrics: metrics_lib.PerformanceMetrics,
    measure_config: config_lib.MeasureConfig,
    name: str,
) -> None:
  if metrics.e2e_wall_time_seconds <= 0.0:
    raise AssertionError(  # RAW_RAISE_OK=benchmark
        f"{name}: expected positive e2e_wall_time_seconds, got"
        f" {metrics.e2e_wall_time_seconds}"
    )
  if metrics.first_step_time_seconds <= 0.0:
    raise AssertionError(  # RAW_RAISE_OK=benchmark
        f"{name}: expected positive first_step_time_seconds, got"
        f" {metrics.first_step_time_seconds}"
    )
  if (
      measure_config.post_warmup_steps > 0
      and metrics.post_warmup_step_time_seconds <= 0.0
  ):
    raise AssertionError(  # RAW_RAISE_OK=benchmark
        f"{name}: expected positive post_warmup_step_time_seconds, got"
        f" {metrics.post_warmup_step_time_seconds}"
    )


def _classify_error(
    exc: BaseException,
    *,
    case: CaseRef,
    backend: device_ops_lib.Backend | None,
    is_infrastructure_error: bool = False,
) -> result_lib.CaseResult:
  is_oom = (
      backend.sync.is_out_of_memory(exc)
      if backend is not None
      else device_ops_lib.is_out_of_memory_message(exc)
  )
  if case.batch_size is not None and is_oom:
    return result_lib.OutOfMemory()
  return result_lib.Failed(
      reason=export_lib.describe_failure(exc),
      is_infrastructure_error=is_infrastructure_error,
  )


def run_case(
    case: CaseRef,
    framework: framework_lib.Framework,
    registry: Mapping[str, registry_lib.BenchmarkSpec],
    config: config_lib.RunConfig,
    coordinator: device_ops_lib.Coordinator,
    *,
    world_size: int = 1,
    rank: int = 0,
    reset_before_measure: bool = True,
    measure_fn: Callable[..., metrics_lib.PerformanceMetrics] = (
        measure_lib.measure
    ),
) -> result_lib.CaseResult:
  """Builds, measures, and classifies a single benchmark case.

  Maps runtime `UnsupportedBenchmark` to an unexported `Skipped`, batch-sweep
  OOMs to `OutOfMemory`, default-case OOMs and other errors to `Failed`, and
  teardown failures occurring after `measure_fn` finishes to
  `Measured(metrics, teardown_error=...)`.
  """
  spec = registry[case.spec_name]
  backend: device_ops_lib.Backend | None = None
  measured_metrics: metrics_lib.PerformanceMetrics | None = None
  in_execution = False
  in_teardown = False
  step: Any = None
  step_work: workload_lib.StepWork | None = None

  try:
    target = target_lib.make_target(config.target.platform, dtype=spec.dtype)
    backend = framework.make_backend(target, coordinator, config.profiling)
    ctx = registry_lib.resolve_context(
        spec,
        context_lib.Context(
            target=target,
            run_scope=config.run_scope,
            fake_tensor_smoke=config.fake_tensor_smoke,
        ),
        case.batch_size,
    )
    if reset_before_measure:
      framework.reset_state(target, case.run_mode)

    in_execution = True
    with framework.run_context(case.run_mode, target, ctx, spec):
      try:
        step = framework.build_step(
            spec,
            ctx,
            case.run_mode,
            config,
        )
        step_work = _resolve_step_work(spec, ctx, world_size)
        measured_metrics = measure_fn(
            step,
            backend,
            config.measure,
            name=case.name,
        )
        in_teardown = True
      finally:
        # Release the step reference immediately so exception tracebacks (such
        # as OOMs) do not pin model weights and tensors in device memory.
        step = None

    in_teardown = False
    measured_metrics = dataclasses.replace(
        measured_metrics, step_work=step_work
    )
    if rank == 0:
      _validate_metrics(measured_metrics, config.measure, case.name)
    in_teardown = True
    if rank == 0:
      measured_metrics = framework.after_measure(
          spec,
          ctx,
          target,
          case.name,
          measured_metrics,
          config,
      )
    return result_lib.Measured(metrics=measured_metrics)
  except target_lib.UnsupportedBenchmark as exc:
    return result_lib.Skipped(reason=f"{spec.name}: {exc}", export_mode="none")
  except Exception as exc:  # pylint: disable=broad-exception-caught
    if in_teardown and measured_metrics is not None:
      final_metrics = (
          dataclasses.replace(measured_metrics, step_work=step_work)
          if measured_metrics.step_work is None and step_work is not None
          else measured_metrics
      )
      return result_lib.Measured(
          metrics=final_metrics,
          teardown_error=export_lib.describe_failure(exc),
      )
    return _classify_error(
        exc,
        case=case,
        backend=backend,
        is_infrastructure_error=not in_execution,
    )
