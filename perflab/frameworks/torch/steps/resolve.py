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

"""Exhaustive Torch stepper construction from typed `StepKind` descriptors."""

from typing import Any

from perflab.core import descriptors


def resolve_stepper(step: descriptors.StepKind) -> Any:
  """Builds the Torch stepper matching `step`.

  Imports concrete step modules inside each branch so importing this module
  does not load `torch_tpu` runtime state.

  Args:
    step: Typed step descriptor (`Forward`, `Training`, or `Decode`).

  Returns:
    An uninitialized Torch stepper conforming to `step_lib.Step`.

  Raises:
    TypeError: If `step` is not a supported descriptor.
  """
  match step:
    case descriptors.Forward():
      from perflab.frameworks.torch.steps import forward  # pylint: disable=g-import-not-at-top

      return forward.forward()
    case descriptors.Training():
      from perflab.frameworks.torch.steps import train  # pylint: disable=g-import-not-at-top

      return train.training(
          optimizer=step.optimizer,
          loss=step.loss,
          accum_steps=step.accum_steps,
          single_trace=step.single_trace,
      )
    case descriptors.Decode():
      from perflab.frameworks.torch.steps import decode  # pylint: disable=g-import-not-at-top

      return decode.decode(
          output_tokens=step.output_tokens,
          dynamism=step.dynamism,
      )
    case _:
      raise TypeError(  # RAW_RAISE_OK=benchmark
          f"Unsupported step descriptor: {type(step).__name__}"
      )
