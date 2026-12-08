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

"""Per-run batch-sweep state and early-stopping controller."""

from collections.abc import Mapping
import dataclasses

from perflab.core import config as config_lib
from perflab.core import metrics as metrics_lib
from perflab.core import mode as run_mode_lib
from perflab.core import result as result_lib


@dataclasses.dataclass(frozen=True)
class _ThroughputStop:
  batch_size: int
  best_batch_size: int
  batch_sizes: tuple[int, ...]


def _throughput(metrics: metrics_lib.PerformanceMetrics) -> float | None:
  metric_map = metrics.metric_map()
  for key in ("samples_per_second", "tokens_per_second"):
    value = metric_map.get(key)
    if value:
      return value
  return None


def _find_throughput_stop(
    throughputs: Mapping[int, float],
    *,
    min_improvement: float,
    patience: int,
    patience_min_batch_size: int,
) -> _ThroughputStop | None:
  """Returns the batch size where throughput stopped improving, if any."""
  best_batch_size: int | None = None
  best = 0.0
  without_improvement: list[int] = []
  for batch_size in sorted(throughputs):
    throughput = throughputs[batch_size]
    if best_batch_size is None or throughput >= best * (1 + min_improvement):
      best_batch_size, best = batch_size, throughput
      without_improvement = []
      continue
    if batch_size >= patience_min_batch_size:
      without_improvement.append(batch_size)
    if throughput > best:
      best_batch_size, best = batch_size, throughput
    if len(without_improvement) >= patience:
      return _ThroughputStop(
          batch_size=batch_size,
          best_batch_size=best_batch_size,
          batch_sizes=tuple(without_improvement),
      )
  return None


class SweepController:
  """Tracks batch-sweep OOMs, failures, and throughput plateaus for one run."""

  def __init__(self, config: config_lib.SweepConfig) -> None:
    self._config = config
    self._oom_batch_sizes: dict[tuple[str, run_mode_lib.RunMode], int] = {}
    self._failed_batch_sizes: dict[tuple[str, run_mode_lib.RunMode], int] = {}
    self._throughputs: dict[
        tuple[str, run_mode_lib.RunMode], dict[int, float]
    ] = {}
    self._stopped_batch_sizes: dict[
        tuple[str, run_mode_lib.RunMode], _ThroughputStop
    ] = {}

  def note_out_of_memory(
      self, spec_name: str, mode: run_mode_lib.RunMode, batch_size: int
  ) -> None:
    key = (spec_name, mode)
    current = self._oom_batch_sizes.get(key)
    if current is None or batch_size < current:
      self._oom_batch_sizes[key] = batch_size

  def note_failure(
      self, spec_name: str, mode: run_mode_lib.RunMode, batch_size: int
  ) -> None:
    key = (spec_name, mode)
    current = self._failed_batch_sizes.get(key)
    if current is None or batch_size < current:
      self._failed_batch_sizes[key] = batch_size

  def note_throughput(
      self,
      spec_name: str,
      mode: run_mode_lib.RunMode,
      batch_size: int,
      throughput: float,
  ) -> None:
    key = (spec_name, mode)
    self._throughputs.setdefault(key, {})[batch_size] = throughput
    if self._config.min_improvement <= 0:
      return
    stop = _find_throughput_stop(
        self._throughputs[key],
        min_improvement=self._config.min_improvement,
        patience=self._config.patience,
        patience_min_batch_size=self._config.patience_min_batch_size,
    )
    # Recompute from all recorded throughputs because the default case runs
    # before sweep cases and smaller sweep sizes can later undo an early stop.
    if stop is None:
      self._stopped_batch_sizes.pop(key, None)
    else:
      self._stopped_batch_sizes[key] = stop

  def note_result(
      self,
      spec_name: str,
      mode: run_mode_lib.RunMode,
      batch_size: int | None,
      result: result_lib.CaseResult,
  ) -> None:
    """Ingests a case outcome, including default-case baseline throughput."""
    match result:
      case result_lib.OutOfMemory():
        if batch_size is not None:
          self.note_out_of_memory(spec_name, mode, batch_size)
      case result_lib.Failed():
        if batch_size is not None:
          self.note_failure(spec_name, mode, batch_size)
      case result_lib.Skipped():
        return
      case result_lib.Measured(metrics=metrics):
        effective_batch_size = batch_size
        if effective_batch_size is None and metrics.step_work is not None:
          effective_batch_size = metrics.step_work.workload.batch_size
        throughput = _throughput(metrics)
        if effective_batch_size is not None and throughput is not None:
          self.note_throughput(
              spec_name, mode, effective_batch_size, throughput
          )

  def get_stop_reason(
      self, spec_name: str, mode: run_mode_lib.RunMode, batch_size: int | None
  ) -> str | None:
    """Returns why a batch-sweep case should be skipped, or `None`."""
    if batch_size is None:
      return None
    key = (spec_name, mode)
    oom_bs = self._oom_batch_sizes.get(key)
    if oom_bs is not None and batch_size >= oom_bs:
      return (
          f"Benchmark {spec_name} ran out of device memory in run mode"
          f" {mode.value} at batch size {oom_bs}, so batch size {batch_size} is"
          " not run"
      )
    failed_bs = self._failed_batch_sizes.get(key)
    if failed_bs is not None and batch_size >= failed_bs:
      return (
          f"Benchmark {spec_name} failed in run mode {mode.value} at batch size"
          f" {failed_bs}, so batch size {batch_size} is not run"
      )
    stop = self._stopped_batch_sizes.get(key)
    if stop is not None and batch_size > stop.batch_size:
      sizes = ", ".join(str(b) for b in stop.batch_sizes)
      not_improved = (
          f"batch size {sizes} improved"
          if len(stop.batch_sizes) == 1
          else f"batch sizes {sizes} each improved"
      )
      return (
          f"Benchmark {spec_name} stopped improving its throughput in run mode"
          f" {mode.value}: {not_improved} on the best throughput of the smaller"
          f" batch sizes by less than {self._config.min_improvement:.0%} (the"
          f" best is at batch size {stop.best_batch_size}), so batch size"
          f" {batch_size} is not run"
      )
    return None
