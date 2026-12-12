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

"""In-process single-device benchmark executor."""

from collections.abc import Callable, Mapping
from typing import Any

from absl import logging
from perflab.core import config as config_lib
from perflab.core import device_ops as device_ops_lib
from perflab.core import framework as framework_lib
from perflab.core import metrics as metrics_lib
from perflab.core import registry as registry_lib
from perflab.core import result as result_lib
from perflab.measure import measure as measure_lib
from perflab.runner import run_case as run_case_lib


def clear_log_counters() -> None:
  """Clears absl's per-token log counters so every case logs identically."""
  log_counter = getattr(logging, "_log_counter_per_token", None)
  if log_counter is not None:
    log_counter.clear()


class InProcessExecutor:
  """Executes benchmark cases directly in the current process."""

  def __init__(
      self,
      *,
      framework: framework_lib.Framework,
      registry: Mapping[str, registry_lib.BenchmarkSpec],
      config: config_lib.RunConfig,
      measure_fn: Callable[..., metrics_lib.PerformanceMetrics] = (
          measure_lib.measure
      ),
  ) -> None:
    self._framework = framework
    self._registry = registry
    self._config = config
    self._measure_fn = measure_fn
    self._coordinator = device_ops_lib.SingleProcessCoordinator()

  def __enter__(self) -> "InProcessExecutor":
    return self

  def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
    return None

  def run(self, case: run_case_lib.CaseRef) -> result_lib.CaseResult:
    """Runs `case` in-process with fresh log counters."""
    clear_log_counters()
    return run_case_lib.run_case(
        case,
        self._framework,
        self._registry,
        self._config,
        self._coordinator,
        measure_fn=self._measure_fn,
    )
