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

"""Stepper types and protocols for benchmarking."""

from collections.abc import Callable
import enum
from typing import Any, Protocol, runtime_checkable
from perflab import descriptors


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


# Relates one-to-one with the actual stepper implementations registered in steps/....
# Individual benchmarks specify desired stepper via this enum upon registration.
class StepperType(enum.Enum):
  """The closed set of step types."""

  # Single trivial forward pass per benchmark step.
  FORWARD = "forward"

  # Training loop with fwd+bwd+loss+opt.step(). Configurable grad acc & loss function.
  TRAINING = "training"

  # Training loop traced with functorch. Only works with compiled.
  SINGLE_TRACE_TRAINING = "single_trace_training"

  # For decoder-only models (e.g. LLama) that have a distinct prefill and decode step.
  # This stepper facilitates an unmeasured prefill, followed by `n` measured decode steps.
  DECODER_ONLY_DECODE = "decoder_only_decode"


STEPPERS: dict[StepperType, Callable[..., Any]] = {}


def register_stepper(name: StepperType):
  """Register a step factory under `name`."""

  def deco(factory):
    if name in STEPPERS:
      raise ValueError(f"duplicate step: {name}")
    STEPPERS[name] = factory
    return factory

  return deco


def resolve_stepper(step: descriptors.StepKind) -> Any:
  """Builds the stepper matching `step`."""
  match step:
    case descriptors.Forward():
      return STEPPERS[StepperType.FORWARD]()
    case descriptors.Training():
      return STEPPERS[StepperType.TRAINING](
          optimizer=step.optimizer,
          loss=step.loss,
          accum_steps=step.accum_steps,
          single_trace=step.single_trace,
      )
    case descriptors.Decode():
      return STEPPERS[StepperType.DECODER_ONLY_DECODE](
          output_tokens=step.output_tokens,
          dynamism=step.dynamism,
      )
    case _:
      raise TypeError(  # RAW_RAISE_OK=benchmark
          f"Unsupported step descriptor: {type(step).__name__}"
      )
