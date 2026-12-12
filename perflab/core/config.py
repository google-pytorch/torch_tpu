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

"""Frozen configuration dataclasses for perflab benchmark runs.

Kept free of `torch`, `jax`, and `xprof_adapter` imports so core contracts load
without initializing accelerator runtimes.
"""

import dataclasses
from typing import Literal

from perflab.core import context as context_lib
from perflab.core import mode as run_mode_lib
from perflab.core import target as target_lib

SkipBehavior = Literal["skip", "assert_raise", "ignore", "run_skipped"]

_DEFAULT_BATCH_SWEEP_SIZES: tuple[int, ...] = (
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
)
_DEFAULT_BATCH_SWEEP_RUN_MODES: frozenset[run_mode_lib.RunMode] = frozenset(
    {run_mode_lib.RunMode.COMPILED}
)


@dataclasses.dataclass(frozen=True)
class MeasureConfig:
  """Step counts and window limits consumed by `measure()`.

  Every count must match across ranks in a distributed run so collectives stay
  in lockstep.

  Attributes:
    min_warmup_steps: Minimum number of warmup steps before checking stability.
    max_warmup_steps: Maximum number of warmup steps to execute.
    post_warmup_steps: Minimum number of timed synchronized post-warmup steps. 0
      skips the post-warmup phase.
    post_warmup_min_seconds: Minimum cumulative wall time for timed synchronized
      post-warmup steps.
    post_warmup_max_steps: Upper bound on timed synchronized post-warmup steps.
    pipelined_steps: Whether to run back-to-back pipelined steps when supported.
    device_time_steps: Number of profiled post-warmup steps executed for device
      timing (mapped from `--xprof_steps`).
    post_warmup_untimed_steps: Fixed untimed cache-warming steps run after GC
      and before timed synchronized steps.
    peak_memory_probe_steps: Number of isolated single-step peak-memory probes
      run after long synchronized windows.
    peak_memory_short_window_max_steps: Maximum timed window length that uses a
      single isolated peak-memory probe instead of `peak_memory_probe_steps`.
  """

  min_warmup_steps: int = 10
  max_warmup_steps: int = 20
  post_warmup_steps: int = 10
  post_warmup_min_seconds: float = 2.0
  post_warmup_max_steps: int = 2000
  pipelined_steps: bool = True
  device_time_steps: int = 2
  post_warmup_untimed_steps: int = 4
  peak_memory_probe_steps: int = 5
  peak_memory_short_window_max_steps: int = 15


@dataclasses.dataclass(frozen=True)
class ProfilingConfig:
  """Profiling settings resolved at the CLI edge for backend construction.

  Attributes:
    enable_xprof: Whether XProf profiling is requested for the run.
    capture_xprof: Whether this process actively records XProf traces (typically
      rank 0 only).
  """

  enable_xprof: bool = False
  capture_xprof: bool = False


@dataclasses.dataclass(frozen=True)
class SweepConfig:
  """Batch-sweep execution and early-stopping configuration.

  Attributes:
    enabled: Whether batch-sweep expansion is enabled (`--batch_sweep`).
    batch_sizes: Default sorted, distinct batch sizes to evaluate.
    run_modes: `RunMode` values included in the batch sweep.
    only: Whether to execute only batch-sweep cases without default cases.
    min_improvement: Minimum fractional throughput improvement required to reset
      early-stopping patience; 0 disables throughput-based stopping.
    patience: Consecutive qualifying batch sizes without sufficient improvement
      before stopping the sweep.
    patience_min_batch_size: Smallest batch size counted toward `patience`.
  """

  enabled: bool = False
  batch_sizes: tuple[int, ...] = _DEFAULT_BATCH_SWEEP_SIZES
  run_modes: frozenset[run_mode_lib.RunMode] = _DEFAULT_BATCH_SWEEP_RUN_MODES
  only: bool = False
  min_improvement: float = 0.03
  patience: int = 2
  patience_min_batch_size: int = 8


@dataclasses.dataclass(frozen=True)
class RunConfig:
  """Top-level immutable benchmark run configuration.

  Attributes:
    target: Declared hardware target descriptor.
    run_scope: Execution scope (full vs. presubmit).
    measure: Measurement step counts and timing-window bounds.
    profiling: XProf capture configuration.
    sweep: Batch-sweep configuration.
    skip_behavior: Policy for cases marked as skipped.
    dry_run: Whether to emit matching target names without executing them.
    run_in_subprocess: Whether single-device cases run isolated in children.
    distributed_target_timeout_seconds: Per-target timeout for distributed runs;
      0 disables the limit.
    fake_tensor_smoke: Whether models execute inside CPU FakeTensor smoke mode.
    count_flops: Whether to count per-step model FLOPs after measurement.
  """

  target: target_lib.Target = dataclasses.field(
      default_factory=target_lib.make_target
  )
  run_scope: context_lib.RunScope = context_lib.RunScope.FULL
  measure: MeasureConfig = dataclasses.field(default_factory=MeasureConfig)
  profiling: ProfilingConfig = dataclasses.field(
      default_factory=ProfilingConfig
  )
  sweep: SweepConfig = dataclasses.field(default_factory=SweepConfig)
  skip_behavior: SkipBehavior = "skip"
  dry_run: bool = False
  run_in_subprocess: bool = True
  distributed_target_timeout_seconds: float = 1800.0
  fake_tensor_smoke: bool = False
  count_flops: bool = False
