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

"""PyTorch implementation of the perflab `Framework` adapter protocol."""

from collections.abc import Iterator
import contextlib
import dataclasses
import functools

import torch
from perflab.core import common
from perflab.core import compile as compile_lib
from perflab.core import config as config_lib
from perflab.core import context as context_lib
from perflab.core import descriptors
from perflab.core import device_ops as device_ops_lib
from perflab.core import metrics as metrics_lib
from perflab.core import mode as run_mode_lib
from perflab.core import registry as registry_lib
from perflab.core import step_lib
from perflab.core import target as target_lib
from perflab.core import workload as workload_lib
from perflab.frameworks.torch import torch_compile
from perflab.frameworks.torch import torch_device_ops
from perflab.frameworks.torch.steps import resolve as step_resolve
from perflab.symbolic import fake_mode
from perflab.symbolic import memory_tracker


def _target_world_size(target: target_lib.Target) -> int:
  topology = target.platform_spec.topology
  return topology.nnodes * topology.nprocs_per_node


@contextlib.contextmanager
def run_mode_context(
    run_mode: run_mode_lib.RunMode | str,
    target: target_lib.Target,
) -> Iterator[None]:
  """Configures the PyTorch/TorchTPU execution environment for `run_mode`."""
  run_mode = run_mode_lib.RunMode(run_mode)
  if target.device_kind is not target_lib.DeviceKind.TPU:
    if target.device_kind is target_lib.DeviceKind.CUDA:
      torch.set_float32_matmul_precision("high")
    yield
    return

  from torch_tpu._internal import execution_mode  # pylint: disable=g-import-not-at-top

  original_eager_mode = execution_mode.eager_mode
  new_eager_mode = None

  match run_mode:
    case run_mode_lib.RunMode.EAGER_DEFAULT:
      new_eager_mode = execution_mode.EagerMode.DEFER_NEVER
    case run_mode_lib.RunMode.EAGER_OPTIMIZED:
      new_eager_mode = execution_mode.EagerMode.DEFER_AND_FUSE
    case run_mode_lib.RunMode.EAGER_DEFER_NEVER_AND_LAUNCH_BLOCKING:
      new_eager_mode = execution_mode.EagerMode.DEFER_NEVER_AND_LAUNCH_BLOCKING
    case run_mode_lib.RunMode.COMPILED:
      pass  # Explicitly do nothing.

  if new_eager_mode is not None:
    execution_mode.eager_mode = new_eager_mode

  try:
    yield
  finally:
    execution_mode.eager_mode = original_eager_mode


class TorchFramework:
  """`Framework` adapter for single-device and distributed PyTorch runs."""

  def __init__(self, *, prepare_inputs: bool = True) -> None:
    self._prepare_inputs = prepare_inputs

  @property
  def framework(self) -> run_mode_lib.Framework:
    return run_mode_lib.Framework.TORCH

  def supports(self, step: descriptors.StepKind) -> bool:
    return isinstance(
        step, (descriptors.Forward, descriptors.Training, descriptors.Decode)
    )

  def uses_xprof_device_time(self, target: target_lib.Target) -> bool:
    return target.device_kind != target_lib.DeviceKind.CUDA

  def build_step(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      mode: run_mode_lib.RunMode,
      config: config_lib.RunConfig,
  ) -> step_lib.Step:
    """Constructs and optionally compiles the PyTorch `Step` for `spec`."""
    common.seed_rngs()
    runner = step_resolve.resolve_stepper(spec.step)
    if ctx.fake_tensor_smoke:
      with memory_tracker.TensorMemoryTracker() as tracker:
        model_inputs = spec.factory(ctx)
      memory_tracker.check_construction_peak(tracker, name=spec.name)
      if ctx.workload is not None:
        mismatch = workload_lib.check_built_inputs(ctx.workload, model_inputs)
        if mismatch is not None:
          raise ValueError(  # RAW_RAISE_OK=benchmark
              f"Benchmark {spec.name} did not build its inputs at its workload:"
              f" {mismatch}. Build them from `ctx.require_workload()`."
          )
    else:
      model_inputs = spec.factory(ctx)
    # Single-device runs canonicalize parameters, buffers, and inputs in place;
    # distributed runs skip this step to preserve sharded tensor placement.
    if self._prepare_inputs and _target_world_size(ctx.target) == 1:
      common.prepare_inputs(
          model_inputs.model, (model_inputs.args, model_inputs.kwargs)
      )
    runner.init_with_benchmark_args(model_inputs)

    if run_mode_lib.is_torch_compile(mode):
      compile_config = spec.compile_config or compile_lib.CompileConfig()
      runner.compile(
          compile_config,
          ctx.target,
          functools.partial(
              torch_compile.apply,
              compile_config,
              target=ctx.target,
              max_autotune=config.sweep.enabled,
          ),
      )

    return runner

  def make_backend(
      self,
      target: target_lib.Target,
      coordinator: device_ops_lib.Coordinator,
      profiling: config_lib.ProfilingConfig,
  ) -> device_ops_lib.Backend:
    ops = torch_device_ops.TorchDeviceOps(target, coordinator=coordinator)
    return ops.to_backend(
        enable_xprof=profiling.enable_xprof,
        capture=profiling.capture_xprof,
    )

  @contextlib.contextmanager
  def run_context(
      self,
      mode: run_mode_lib.RunMode,
      target: target_lib.Target,
      ctx: context_lib.Context,
      spec: registry_lib.BenchmarkSpec,
  ) -> Iterator[None]:
    with (
        run_mode_context(mode, target),
        (
            fake_mode.fake_tensor_context(
                allow_data_dependent_outputs=(
                    spec.allow_data_dependent_fake_outputs
                )
            )
            if ctx.fake_tensor_smoke
            else contextlib.nullcontext()
        ),
    ):
      yield

  def reset_state(
      self, target: target_lib.Target, mode: run_mode_lib.RunMode
  ) -> None:
    if target.device_kind == target_lib.DeviceKind.TPU:
      getattr(torch, "tpu")._clear_cache()  # pylint: disable=protected-access
      # Imported lazily so CUDA and CPU runs never load TPU testing hooks.
      from torch_tpu._internal import testing as tt_testing  # pylint: disable=g-import-not-at-top

      tt_testing.reset_eager_state()
    if run_mode_lib.is_torch_compile(mode):
      torch._dynamo.reset()

  def after_measure(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      target: target_lib.Target,
      case_name: str,
      metrics: metrics_lib.PerformanceMetrics,
      config: config_lib.RunConfig,
  ) -> metrics_lib.PerformanceMetrics:
    if not config.count_flops:
      return metrics
    from perflab.symbolic import flops as flops_lib  # pylint: disable=g-import-not-at-top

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
