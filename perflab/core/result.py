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

"""Picklable domain outcome variants for a single perflab benchmark case.

Kept free of `torch`, `jax`, and `xprof_adapter` imports so core contracts and
IPC results load without initializing accelerator runtimes.
"""

import dataclasses
from typing import Literal, TypeAlias

from perflab.core import metrics as metrics_lib

SkipExport: TypeAlias = Literal["none", "known_failure", "batch_sweep"]


@dataclasses.dataclass(frozen=True)
class Measured:
  """Outcome of a benchmark case that completed measurement.

  Attributes:
    metrics: Measured performance metrics for the case.
    teardown_error: Post-measurement teardown failure message, if any. Export
      adapters still record `succeeded=True` with `metrics`, while runners
      surface the teardown error in test reports and exit status.
  """

  metrics: metrics_lib.PerformanceMetrics
  teardown_error: str | None = None


@dataclasses.dataclass(frozen=True)
class CompletedRemotely:
  """Outcome on a non-rank-0 host where rank 0 owns metrics and export."""


@dataclasses.dataclass(frozen=True)
class Failed:
  """Outcome of a case that errored, crashed, timed out, or OOMed outside a sweep.

  Attributes:
    reason: Single-line description of the failure.
    is_infrastructure_error: Whether the failure occurred during setup or worker
      process infrastructure (e.g. device count mismatch, child crash, or
      timeout) rather than benchmark model/step execution. Under
      `skip_behavior=assert_raise`, infrastructure errors fail the run instead
      of counting as expected benchmark failures.
  """

  reason: str
  is_infrastructure_error: bool = False


@dataclasses.dataclass(frozen=True)
class OutOfMemory:
  """Outcome of a batch-sweep case (`batch_size is not None`) that hit OOM."""


@dataclasses.dataclass(frozen=True)
class Skipped:
  """Outcome of a benchmark case that was skipped before measurement.

  Attributes:
    reason: Explanation for skipping the case.
    export_mode: Controls external export routing: `"none"` emits nothing,
      `"known_failure"` delegates to `export_benchmark_skip`, and
      `"batch_sweep"` exports a `succeeded=True` skipped metric keyed by batch
      size.
  """

  reason: str
  export_mode: SkipExport = "none"


CaseResult: TypeAlias = (
    Measured | CompletedRemotely | Failed | OutOfMemory | Skipped
)
