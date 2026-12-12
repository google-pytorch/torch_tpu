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

"""Framework adapter protocol for benchmark execution.

Kept free of `torch`, `jax`, and `xprof_adapter` imports so core contracts load
without initializing accelerator runtimes.
"""

import contextlib
from typing import Protocol

from perflab.core import config as config_lib
from perflab.core import context as context_lib
from perflab.core import descriptors
from perflab.core import device_ops as device_ops_lib
from perflab.core import metrics as metrics_lib
from perflab.core import mode as run_mode_lib
from perflab.core import registry as registry_lib
from perflab.core import step_lib
from perflab.core import target as target_lib


class Framework(Protocol):
  """Adapter encapsulating framework-specific step construction and runtime hooks."""

  @property
  def framework(self) -> run_mode_lib.Framework:
    """Execution framework enum value (`TORCH` or `TORCHAX`)."""
    ...

  def supports(self, step: descriptors.StepKind) -> bool:
    """Returns whether this framework can execute `step`."""
    ...

  def uses_xprof_device_time(self, target: target_lib.Target) -> bool:
    """Returns whether device-time stepping on `target` is gated on XProf."""
    ...

  def build_step(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      mode: run_mode_lib.RunMode,
      config: config_lib.RunConfig,
  ) -> step_lib.Step:
    """Builds and optionally compiles a `Step` for `spec` under `ctx`."""
    ...

  def make_backend(
      self,
      target: target_lib.Target,
      coordinator: device_ops_lib.Coordinator,
      profiling: config_lib.ProfilingConfig,
  ) -> device_ops_lib.Backend:
    """Constructs the capability `Backend` for `target` and `coordinator`."""
    ...

  def run_context(
      self,
      mode: run_mode_lib.RunMode,
      target: target_lib.Target,
      ctx: context_lib.Context,
      spec: registry_lib.BenchmarkSpec,
  ) -> contextlib.AbstractContextManager[None]:
    """Returns the context manager wrapping step build and measurement."""
    ...

  def reset_state(
      self, target: target_lib.Target, mode: run_mode_lib.RunMode
  ) -> None:
    """Resets framework compilation and eager runtime caches before a case."""
    ...

  def after_measure(
      self,
      spec: registry_lib.BenchmarkSpec,
      ctx: context_lib.Context,
      target: target_lib.Target,
      case_name: str,
      metrics: metrics_lib.PerformanceMetrics,
      config: config_lib.RunConfig,
  ) -> metrics_lib.PerformanceMetrics:
    """Optionally enriches measured `metrics` outside `run_context`."""
    ...
