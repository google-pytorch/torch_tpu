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

"""Runtime torch.compile backend selection and application for perflab."""

from collections.abc import Callable
from typing import Any
import torch
from perflab.core import compile as compile_lib
from perflab.core import target as target_lib


def select_backend(
    config: compile_lib.CompileConfig,
    target: target_lib.Target,
    *,
    max_autotune: bool = False,
) -> Any:
  """Returns the torch.compile backend for `target`.

  For non-TPU targets this also configures Inductor for benchmarking, enabling
  max-autotune only on CUDA targets when `max_autotune` is true.

  Args:
    config: Pure-data compilation settings.
    target: The target to compile for.
    max_autotune: Whether to enable Inductor max-autotune on CUDA targets.

  Returns:
    A `TpuBackend` for TPU targets, otherwise the "inductor" backend name.
  """
  if target.device_kind is target_lib.DeviceKind.TPU:
    from torch_tpu._internal import compile as torch_tpu_compile  # pylint: disable=g-import-not-at-top

    return torch_tpu_compile.TpuBackend(dynamism=config.dynamic is not False)

  from perflab import device_utils  # pylint: disable=g-import-not-at-top

  device_utils.configure_inductor_for_benchmarks(
      max_autotune=(
          target.device_kind is target_lib.DeviceKind.CUDA and max_autotune
      )
  )
  return "inductor"


def apply(
    config: compile_lib.CompileConfig,
    obj: Any,
    target: target_lib.Target,
    *,
    max_autotune: bool = False,
) -> Callable[..., Any]:
  """Compiles `obj` for `target` according to `config`.

  Args:
    config: Pure-data compilation settings.
    obj: The object to compile, either an nn.Module (Scope.MODEL) or the step
      callable (Scope.STEP).
    target: The target to compile for, used to pick the backend.
    max_autotune: Whether to enable Inductor max-autotune on CUDA targets.

  Returns:
    The compiled object.
  """
  if config.spmd_safe and target.device_kind is target_lib.DeviceKind.TPU:
    from torch_tpu._internal.distributed import spmd_util  # pylint: disable=g-import-not-at-top

    if isinstance(obj, torch.nn.Module):
      obj.forward = spmd_util.spmd_safe(obj.forward)
    else:
      obj = spmd_util.spmd_safe(obj)

  return torch.compile(
      obj,
      backend=select_backend(config, target, max_autotune=max_autotune),
      dynamic=config.dynamic,
      fullgraph=config.fullgraph,
  )
