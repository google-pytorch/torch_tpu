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

"""Step lifecycle protocol for benchmarking."""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Step(Protocol):
  """Minimal lifecycle protocol driven by `measure()`.

  `measure()` invokes the lifecycle hooks in a strict order:
    1. `prepare()` once before `gc.freeze()` and before the step-0 timer starts.
    2. `materialize()` once inside the step-0 timing window, immediately before
       the first `run()`.
    3. `run()` repeatedly across warmup, synchronized, peak-memory, pipelined,
       and device-time windows, with `reset()` called after each step to restore
       per-step state.
  """

  @property
  def supports_pipelining(self) -> bool:
    """Whether `measure()` may dispatch back-to-back steps without syncing."""
    ...

  def prepare(self) -> None:
    """Runs one-time pre-warmup setup (e.g.

    decode prefill) before `gc.freeze()`.
    """
    ...

  def materialize(self) -> None:
    """Constructs or traces the runnable step inside the step-0 wall clock."""
    ...

  def run(self) -> Any:
    """Executes one benchmark step and returns output tensor(s) on the target device."""
    ...

  def reset(self) -> None:
    """Resets mutable per-step state (e.g.

    KV caches) without triggering recompilation.
    """
    ...
