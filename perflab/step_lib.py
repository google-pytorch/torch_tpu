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
from typing import Any, Protocol, TypeAlias, TypeVar, runtime_checkable

# The callable that is actually benchmarked. Nullary as all inputs/model are bound within the factory.
StepFn: TypeAlias = Callable[[], Any]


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


class StepperAdapter:
  """Adapts a legacy `Stepper` onto the `Step` protocol."""

  def __init__(self, stepper: "Stepper") -> None:
    """Wraps a legacy `Stepper` instance behind the `Step` protocol.

    Args:
      stepper: Legacy stepper providing `pre_warmup_init`, `get_step_fn`, and
        `reset`.
    """
    self._stepper = stepper
    self._step_fn: StepFn | None = None

  @property
  def supports_pipelining(self) -> bool:
    return self._stepper.supports_pipelined_steps

  def prepare(self) -> None:
    self._stepper.pre_warmup_init()

  def materialize(self) -> None:
    self._step_fn = self._stepper.get_step_fn()

  def run(self) -> Any:
    if self._step_fn is None:
      self._step_fn = self._stepper.get_step_fn()
    return self._step_fn()

  def reset(self) -> None:
    self._stepper.post_warmup_hook()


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


# The default number of micro-batches that a training step runs before its
# optimizer step (`accum_steps` of the TRAINING and SINGLE_TRACE_TRAINING
# steppers).
DEFAULT_ACCUM_STEPS = 1

# The default number of tokens that a DECODER_ONLY_DECODE step decodes per
# sequence (`output_tokens` of the decode stepper).
DEFAULT_DECODE_OUTPUT_TOKENS = 16


# Basic stepper functionality, single step fn and compile hook.
@runtime_checkable
class Stepper(Protocol):

  # Whether steps can be dispatched back to back without waiting for each
  # step's result, so that measure() times pipelined steps and takes the
  # throughput from them. Steppers that don't support it keep the throughput of
  # the synchronized steps.
  @property
  def supports_pipelined_steps(self) -> bool:
    ...

  # Initialize the stepper with the arguments returned from a benchmark spec's factory.
  def init_with_benchmark_args(self, *args: Any, **kwargs: Any) -> None:
    ...

  # Get actual step callable usable for benchmarking. Any stepper-specific args
  # are bound within this method and the returned callable is nullary.
  def get_step_fn(self) -> StepFn:
    ...

  # Apply compilation to the internals based on config.
  def compile(self, compile_config: Any, target: Any) -> None:
    ...

  # Optional initialization hook called before warmup (e.g. for prefill)
  def pre_warmup_init(self) -> None:
    ...

  # Optional hook called after warmup (e.g. for cache resets)
  def post_warmup_hook(self) -> None:
    ...


# Convenience aliases removed, simple forward and training share same Stepper protocol.

# A factory of a specific stepper type.
StepperT = TypeVar("StepperT", bound=Stepper)
StepperFactory: TypeAlias = Callable[..., StepperT]

STEPPERS: dict[StepperType, Callable[..., Stepper]] = {}


def register_stepper(name: StepperType):
  """Register a step factory under `name`."""

  def deco(factory):
    if name in STEPPERS:
      raise ValueError(f"duplicate step: {name}")
    STEPPERS[name] = factory
    return factory

  return deco


def resolve_stepper(name: StepperType, **kwargs) -> Stepper:
  """Build the stepper with the provided kwargs."""
  return STEPPERS[name](**kwargs)
