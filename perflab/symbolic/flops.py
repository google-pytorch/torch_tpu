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

"""Counts the model FLOPs of one benchmark step on a fake CPU copy.

The model FLOPs of a step are a property of the benchmark and its run scope,
not of the device or the run mode it is measured on. So instead of counting on
the measured device, which `torch.compile` and the single-trace trainer hide
from a `TorchDispatchMode`, `count_step_flops` builds a second copy of the
benchmark for a CPU target under the FakeTensorMode of the CPU smoke test
(`fake_mode.fake_tensor_context`), which allocates no storage, and runs one
eager
step under `torch.utils.flop_counter.FlopCounterMode`.

What is counted is what `FlopCounterMode` has formulas for: matmuls (`mm`,
`addmm`, `bmm`, `baddbmm`, `_scaled_mm`), convolutions and scaled dot product
attention, forward and backward. Elementwise ops, normalizations and the
optimizer step count zero, as is usual for model FLOPs utilization (MFU). Note
that the attention formula ignores causal masking, and that ops without a
formula or a decomposition into ops with one (e.g. `_grouped_mm`) count zero.
"""

from collections.abc import Callable, Mapping, Sequence
import dataclasses
from typing import Any

from absl import logging
import torch
from torch.utils import flop_counter
from perflab.core import common
from perflab.core import context as context_lib
from perflab.core import registry as registry_lib
from perflab.core import target as target_lib
from perflab.core import workload as workload_lib
from perflab.frameworks.torch.steps import resolve as step_resolve
from perflab.symbolic import fake_mode

# The key of `FlopCounterMode.get_flop_counts()` that holds the counts of the
# whole step rather than of one module.
_GLOBAL_MODULE = "Global"


@dataclasses.dataclass(frozen=True)
class FlopCount:
  """The FLOPs counted for one benchmark step.

  Attributes:
    total: The FLOPs of the step.
    by_op: The FLOPs of the step by op overload packet, e.g. `aten.mm`.
  """

  total: int
  by_op: Mapping[str, int]


def _cpu_sdpa_flop(
    query_shape, key_shape, value_shape, *args, out_shape=None, **kwargs
) -> int:
  """Counts the FLOPs of `aten._scaled_dot_product_flash_attention_for_cpu`."""
  del args, out_shape, kwargs  # Unused.
  return flop_counter.sdpa_flop_count(query_shape, key_shape, value_shape)


def _cpu_sdpa_backward_flop(
    grad_out_shape,
    query_shape,
    key_shape,
    value_shape,
    *args,
    out_shape=None,
    **kwargs,
) -> int:
  """Counts the FLOPs of `..._flash_attention_for_cpu_backward`."""
  del args, out_shape, kwargs  # Unused.
  return flop_counter.sdpa_backward_flop_count(
      grad_out_shape, query_shape, key_shape, value_shape
  )


def _missing_cpu_sdpa_formulas() -> dict[Any, Callable[..., int]]:
  """Returns FLOP formulas for the CPU attention ops that torch lacks.

  The step is counted on CPU, where `F.scaled_dot_product_attention` dispatches
  to `aten._scaled_dot_product_flash_attention_for_cpu` and its backward.
  `torch.utils.flop_counter` registers formulas for them only from torch 2.15
  on; before, `FlopCounterMode` counts them as 0 FLOPs without a warning, which
  drops all attention FLOPs from the count. So this returns the same formulas
  as torch 2.15, for `FlopCounterMode(custom_mapping=...)`, for the ops that
  the installed torch has no formula for, and nothing on newer torch.

  The formulas are our own rather than torch's `sdpa_flop` and
  `sdpa_backward_flop`, where those exist: `register_flop_formula` already
  wrapped those to take tensors, and `custom_mapping` wraps its formulas again.
  """
  aten = torch.ops.aten
  formulas = {
      aten._scaled_dot_product_flash_attention_for_cpu: _cpu_sdpa_flop,  # pylint: disable=protected-access
      aten._scaled_dot_product_flash_attention_for_cpu_backward: (  # pylint: disable=protected-access
          _cpu_sdpa_backward_flop
      ),
  }
  return {
      op: formula
      for op, formula in formulas.items()
      if op not in flop_counter.flop_registry
  }


def _count(
    spec: registry_lib.BenchmarkSpec, ctx: context_lib.Context
) -> FlopCount:
  """Builds `spec` for `ctx` and counts the FLOPs of one step."""
  common.seed_rngs()
  stepper = step_resolve.resolve_stepper(spec.step)
  model_inputs = spec.factory(ctx)
  common.prepare_inputs(
      model_inputs.model, (model_inputs.args, model_inputs.kwargs)
  )
  stepper.init_with_benchmark_args(model_inputs)
  # Not compiled: the FLOPs are those of the eager step, which a dispatch mode
  # sees op by op. E.g. the decode prefill runs here, uncounted.
  stepper.prepare()
  stepper.materialize()
  with flop_counter.FlopCounterMode(
      display=False, custom_mapping=_missing_cpu_sdpa_formulas()
  ) as counter:
    stepper.run()
  by_op = counter.get_flop_counts().get(_GLOBAL_MODULE, {})
  return FlopCount(
      total=int(counter.get_total_flops()),
      by_op={str(op): int(n) for op, n in by_op.items()},
  )


def count_step_flops(
    spec: registry_lib.BenchmarkSpec,
    run_scope: context_lib.RunScope,
    *,
    workload: workload_lib.Workload | None = None,
) -> FlopCount | None:
  """Counts the model FLOPs of one step of `spec` at `run_scope`.

  Builds the benchmark for a CPU target with the same dtype and run scope under
  `fake_mode.fake_tensor_context()`, so it neither allocates nor touches the
  device
  being measured, and counts one eager step. Call it after measuring, outside
  `mode.run_mode_context`.

  Args:
    spec: The benchmark to count.
    run_scope: The run scope to build the benchmark at, which sets e.g. its
      batch size, sequence length and depth.
    workload: The workload of the measured case (`Context.workload`), which the
      copy is built at. Passed rather than resolved for the CPU target, so that
      the FLOPs are those of the measured batch, also for benchmarks whose
      workload depends on the device kind.

  Returns:
    The FLOPs of one step, or None if the benchmark could not be built or
    stepped under FakeTensorMode on CPU. Counting never fails the benchmark.
  """
  ctx = context_lib.Context(
      target=target_lib.make_target(target_lib.Platform.CPU, dtype=spec.dtype),
      run_scope=run_scope,
      workload=workload,
      fake_tensor_smoke=False,
  )
  try:
    with fake_mode.fake_tensor_context(
        allow_data_dependent_outputs=spec.allow_data_dependent_fake_outputs
    ):
      flop_count = _count(spec, ctx)
  except Exception:  # pylint: disable=broad-exception-caught
    logging.exception("Could not count the FLOPs of %s.", spec.name)
    return None
  logging.info(
      "Counted %.4g TFLOPs per step for %s: %s",
      flop_count.total / 1e12,
      spec.name,
      {op: f"{n / 1e12:.4g}" for op, n in flop_count.by_op.items()},
  )
  if flop_count.total == 0:
    logging.warning(
        "Counted 0 FLOPs for %s: its ops may have no FlopCounterMode formula.",
        spec.name,
    )
  return flop_count


def check_utilization(
    name: str, metric_map: Mapping[str, float]
) -> Sequence[str]:
  """Logs a warning for each implausible FLOPs metric of a benchmark case.

  A model FLOPs utilization (MFU) above 1 means that the FLOPs were counted
  wrong or the step was timed wrong, and FLOPs of 0 mean that the ops of the
  benchmark have no `FlopCounterMode` formula, so its MFU is meaningless.

  Args:
    name: The name of the benchmark case, for the warnings.
    metric_map: The exported metrics of the case (`metric_map()`).

  Returns:
    The warnings logged, empty if the metrics are plausible or not counted.
  """
  problems = []
  if metric_map.get("model_flops_per_step") == 0:
    problems.append("counted 0 model FLOPs per step, so its MFU is meaningless")
  for key in ("mfu", "device_mfu"):
    utilization = metric_map.get(key)
    if utilization is not None and utilization > 1.0:
      problems.append(
          f"{key} is {utilization:.3f} > 1: the FLOPs or the step time are"
          " wrong"
      )
  for problem in problems:
    logging.warning("Implausible utilization for %s: %s.", name, problem)
  return problems
