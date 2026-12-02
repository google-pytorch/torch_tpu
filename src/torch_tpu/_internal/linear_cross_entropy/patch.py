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

"""Patches LinearCrossEntropyOptions auto acc_dtype resolution for TPU."""

from collections.abc import Callable
import torch

_IS_PATCHED: bool = False


def patch_linear_cross_entropy_options() -> None:
  """Patches LinearCrossEntropyOptions._resolve_auto_acc_dtype for TPU.

  Idempotent; no-op when LinearCrossEntropyOptions is not present on torch.nn.
  """
  global _IS_PATCHED
  if _IS_PATCHED or not hasattr(torch.nn, "LinearCrossEntropyOptions"):
    return
  options_cls = torch.nn.LinearCrossEntropyOptions
  orig_resolve: Callable[
      [torch.dtype, torch.device | None], torch.dtype | None
  ] = options_cls._resolve_auto_acc_dtype  # pylint: disable=protected-access

  def _patched_resolve_auto_acc_dtype(
      dtype: torch.dtype, device: torch.device | None
  ) -> torch.dtype | None:
    """Returns fp32 for fp16/bf16 on TPU; delegates all other cases upstream."""
    if device is not None and device.type == "tpu":
      if dtype in (torch.float16, torch.bfloat16):
        return torch.float32
      return None
    return orig_resolve(dtype, device)

  setattr(
      options_cls,
      "_resolve_auto_acc_dtype",
      staticmethod(_patched_resolve_auto_acc_dtype),
  )
  _IS_PATCHED = True
