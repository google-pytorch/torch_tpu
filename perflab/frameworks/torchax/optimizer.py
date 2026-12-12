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

"""Optax optimizer construction for perflab optimizer descriptors."""

import optax
from perflab.core import descriptors


def get_optax_optimizer(
    optimizer: descriptors.AdamW,
) -> optax.GradientTransformation:
  """Builds an Optax optimizer from a math-only optimizer descriptor.

  Args:
    optimizer: Optimizer descriptor attached to a `Training` step.

  Returns:
    The corresponding Optax `GradientTransformation`.

  Raises:
    TypeError: If `optimizer` is not a supported optimizer descriptor.
  """
  if not isinstance(optimizer, descriptors.AdamW):
    raise TypeError(  # RAW_RAISE_OK=benchmark
        f"Unsupported optimizer descriptor: {type(optimizer).__name__}."
        " Expected AdamW."
    )
  return optax.adamw(
      learning_rate=optimizer.lr,
      b1=optimizer.betas[0],
      b2=optimizer.betas[1],
      eps=optimizer.eps,
      weight_decay=optimizer.weight_decay,
  )
