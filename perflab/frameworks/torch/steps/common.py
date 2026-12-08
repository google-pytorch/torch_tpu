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

import abc
from collections.abc import Callable
import typing
from typing import Any, TypeAlias
from perflab.core import compile as compile_lib
from perflab.core import descriptors
from perflab.core import target as target_lib

CompileFn: TypeAlias = Callable[[Any], Any]


class CompileConfig(typing.Protocol):
  """Protocol representing the compile configuration interface."""

  scope: compile_lib.Scope


class BaseStepper(abc.ABC):
  """Base class providing default trivial compile hook for the step function."""

  # Whether steps can be dispatched back to back without waiting for each
  # step's result (see measure's pipelined steps).
  supports_pipelining = True

  def __init__(self):
    self._model = None
    self._inner_stepper = self._step_function

  def init_with_benchmark_args(self, inputs: descriptors.ModelInputs) -> None:
    self._model = inputs.model

  @staticmethod
  @abc.abstractmethod
  def _step_function(*args: Any, **kwargs: Any) -> Any:
    """The actual step function to be executed."""

  def compile(
      self,
      compile_config: CompileConfig,
      target: target_lib.Target,
      compile_fn: CompileFn,
  ) -> None:
    """Default trivial compile application."""
    del target
    if compile_config.scope == compile_lib.Scope.MODEL:
      self._model = compile_fn(self._model)
    elif compile_config.scope == compile_lib.Scope.STEP:
      self._inner_stepper = compile_fn(self._inner_stepper)
    else:
      raise ValueError(  # RAW_RAISE_OK=benchmark
          f"Unsupported compile scope: {compile_config.scope}"
      )

  def prepare(self) -> None:
    pass

  def materialize(self) -> None:
    pass

  @abc.abstractmethod
  def run(self) -> Any:
    """Executes one benchmark step."""

  def reset(self) -> None:
    pass
