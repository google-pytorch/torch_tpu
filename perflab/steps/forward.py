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

from collections.abc import Mapping
from typing import Any
import torch
from perflab import descriptors
from perflab import step_lib
from perflab.steps import common


class ForwardStepper(common.BaseStepper):
  """Forward only stepper."""

  def __init__(self):
    super().__init__()
    self._input_args = ()
    self._input_kwargs: Mapping[str, Any] = {}

  def init_with_benchmark_args(self, inputs: descriptors.ModelInputs) -> None:
    super().init_with_benchmark_args(inputs)
    self._input_args = inputs.args
    self._input_kwargs = inputs.kwargs

  @staticmethod
  def _step_function(m, args, kwargs):
    with torch.no_grad():
      return m(*args, **kwargs)

  def run(self) -> Any:
    return self._inner_stepper(
        self._model, self._input_args, self._input_kwargs
    )


@step_lib.register_stepper(step_lib.StepperType.FORWARD)
def forward() -> ForwardStepper:
  """Forward only, no grad."""
  return ForwardStepper()
