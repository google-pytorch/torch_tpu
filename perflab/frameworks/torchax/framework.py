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

"""TorchAx implementation of the perflab `Framework` adapter protocol."""

from collections.abc import Callable
import contextlib
from typing import Any

import jax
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
from perflab.frameworks.torchax import torchax_device_ops
from perflab.frameworks.torchax import torchax_step
import torchax

_RUNTIME_ENABLED = False


def initialize_runtime(load_suite: Callable[[], Any]) -> Any:
  """Initializes TorchAx in the required startup order and returns the suite.

  Pre-imports `module_registry` so torchvision initializes before
  `XLADispatchMode` is pushed onto PyTorch's dispatch stack, loads the suite
  modules before global TorchAx dispatch is active, and then enables TorchAx
  globally with performance mode.
  """
  global _RUNTIME_ENABLED
  if not _RUNTIME_ENABLED:
    # Imported before enabling TorchAx dispatch mode so torchvision initializes
    # against standard PyTorch dispatch.
    from tests import module_registry  # pylint: disable=g-import-not-at-top,unused-import  # noqa: F401
  suite_result = load_suite()
  if not _RUNTIME_ENABLED:
    torchax.enable_globally()
    torchax.enable_performance_mode()
    _RUNTIME_ENABLED = True
  return suite_result


class TorchaxFramework:
  """`Framework` adapter for TorchAx / JAX single-device benchmark runs."""

  @property
  def framework(self) -> run_mode_lib.Framework:
    return run_mode_lib.Framework.TORCHAX

  def supports(self, step: descriptors.StepKind) -> bool:
    # TODO: b/534438865 - Add support for decoder-only decode steps.
    return not isinstance(step, descriptors.Decode)

  def uses_xprof_device_time(self, target: target_lib.Target) -> bool:
    del target
    return True

  def build_step(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      mode: run_mode_lib.RunMode,
      config: config_lib.RunConfig,
  ) -> step_lib.Step:
    """Builds and optionally compiles a TorchAx `Step` for `spec`."""
    del config
    common.seed_rngs()
    runner: Any = torchax_step.resolve_torchax_stepper(spec.step)
    model_inputs = torchax_step.build_model_inputs(spec, ctx)
    runner.init_with_benchmark_args(model_inputs)

    if run_mode_lib.is_torch_compile(mode):
      compile_config = spec.compile_config or compile_lib.CompileConfig()
      runner.compile(compile_config, ctx.target, None)

    return runner

  def make_backend(
      self,
      target: target_lib.Target,
      coordinator: device_ops_lib.Coordinator,
      profiling: config_lib.ProfilingConfig,
  ) -> device_ops_lib.Backend:
    ops = torchax_device_ops.TorchaxDeviceOps(target, coordinator=coordinator)
    return ops.to_backend(
        enable_xprof=profiling.enable_xprof,
        capture=profiling.capture_xprof,
    )

  def run_context(
      self,
      mode: run_mode_lib.RunMode,
      target: target_lib.Target,
      ctx: context_lib.Context,
      spec: registry_lib.BenchmarkSpec,
  ) -> contextlib.AbstractContextManager[None]:
    del mode, target, ctx, spec
    return contextlib.nullcontext()

  def reset_state(
      self, target: target_lib.Target, mode: run_mode_lib.RunMode
  ) -> None:
    del target, mode
    jax.clear_caches()

  def after_measure(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      target: target_lib.Target,
      case_name: str,
      metrics: metrics_lib.PerformanceMetrics,
      config: config_lib.RunConfig,
  ) -> metrics_lib.PerformanceMetrics:
    del spec, ctx, target, case_name, config
    return metrics
