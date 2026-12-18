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

"""CompileConfig specifies how to run torch.compile() on the benchmark.

This is a declarative modifier on the benchmark spec, applied by the harness.
Supports two compilation scopes:

  scope="model"
      torch.compile(model). Compiles the forward pass. For training benchmarks,
      the backward pass is compiled via AOTAutograd. The optimizer step stays
      eager.

  scope="step"
      Wraps the whole forward (+ backward + optimizer.step() for training)
      region in one torch.compile.
"""

import dataclasses
import enum


class Scope(enum.Enum):
  """Compilation scope for a compiled mode benchmark."""

  MODEL = "model"
  STEP = "step"


@dataclasses.dataclass(frozen=True)
class CompileConfig:
  """Settings for the compiled mode. Defaults to step-scope."""

  scope: Scope = Scope.STEP
  dynamic: bool | None = None
  fullgraph: bool = False
  spmd_safe: bool = False
