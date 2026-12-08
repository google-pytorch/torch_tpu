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

"""Pure-data step, optimizer, and input descriptors for perflab benchmarks."""

from collections.abc import Callable, Mapping
import dataclasses
from typing import Any, TypeAlias

# Default number of micro-batches accumulated before an optimizer step.
DEFAULT_ACCUM_STEPS = 1

# Default number of tokens decoded per sequence in a decode step.
DEFAULT_DECODE_OUTPUT_TOKENS = 16


@dataclasses.dataclass(frozen=True)
class AdamW:
  """Math-only AdamW hyperparameters shared across benchmark frameworks.

  Defaults match the registered production training benchmarks. Execution
  details (such as fused/capturable kernels in PyTorch and bfloat16 moment
  selection in SingleTraceTrainer) are chosen by each framework's builder.
  """

  lr: float = 1e-4
  weight_decay: float = 0.01
  betas: tuple[float, float] = (0.9, 0.999)
  eps: float = 1e-8


# Signature is `(model, args, kwargs) -> loss` because callers such as
# TorchTitan cross-entropy helpers remove `labels` from `kwargs` before calling
# `model(*args, **kwargs)`. Callables attached to `Training(...)` at module
# scope should import heavy dependencies lazily inside the function body.
LossFn: TypeAlias = Callable[[Any, tuple[Any, ...], Mapping[str, Any]], Any]


@dataclasses.dataclass(frozen=True)
class Forward:
  """Single forward-pass step descriptor."""


@dataclasses.dataclass(frozen=True)
class Training:
  """Training step descriptor (forward, backward, and optional optimizer step)."""

  # None runs a gradient-only step (used by layer sweeps).
  optimizer: AdamW | None = AdamW()
  # None uses the framework's default loss computation.
  loss: LossFn | None = None
  accum_steps: int = DEFAULT_ACCUM_STEPS
  # Requests SingleTraceTrainer when compiled on TPU with accum_steps == 1.
  single_trace: bool = True

  def __post_init__(self) -> None:
    if self.accum_steps < 1:
      raise ValueError(  # RAW_RAISE_OK=benchmark
          f"accum_steps must be >= 1, got {self.accum_steps}"
      )


@dataclasses.dataclass(frozen=True)
class Decode:
  """Stateful decoder-only decode step descriptor."""

  output_tokens: int = DEFAULT_DECODE_OUTPUT_TOKENS
  dynamism: bool = False


StepKind: TypeAlias = Forward | Training | Decode


@dataclasses.dataclass(frozen=True)
class ModelInputs:
  """Single return type for benchmark model/input factories."""

  model: Any
  args: tuple[Any, ...] = ()
  kwargs: Mapping[str, Any] = dataclasses.field(default_factory=dict)
