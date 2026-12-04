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

"""Op precision context manager."""

from collections.abc import Generator
import contextlib

import torch
from torch_tpu._internal.precision import precision_impl
from torch_tpu._internal.utils import annotations

experimental = annotations.experimental
__all__ = ["precision", "Precision"]


# This enum provides a direct binding to the StableHLO precision configuration.
# For explicit definitions of 'DEFAULT', 'HIGH', and 'HIGHEST', please see the
# StableHLO documentation for 'dot_general':
# https://openxla.org/stablehlo/spec#dot_general
#
# Note: Precision is a standard Python `enum.IntEnum` created in C++ by
# `pybind11::native_enum` in precision_impl, so TorchDynamo handles it like any
# other Python enum. Because Python syntax does not allow @decorator syntax on
# variable assignments, we annotate it functionally via
# experimental(...)(precision_impl.Precision).
Precision = experimental("StableHLO precision configuration.")(
    precision_impl.Precision
)

_VALID_PRECISIONS = (
    Precision.DEFAULT,
    Precision.HIGH,
    Precision.HIGHEST,
)


@experimental("Op precision context manager.")
@contextlib.contextmanager
def precision(mode: Precision) -> Generator[None, None, None]:  # pyrefly: ignore[invalid-annotation]
  """Context manager to set op precisions.

  This provides a direct binding to the StableHLO precision configuration. It is
  primarily used for operations involving matrix multiplication (e.g.,
  matmul and convolution). On TPU, float32 matrix multiplications are natively
  executed in bfloat16. This context manager allows you to increase the
  precision of these operations, mapping directly to StableHLO precision
  settings.

  This setting overrides `torch.set_float32_matmul_precision`, the global knob
  for controlling matmul precision in PyTorch, with a local context. While
  StableHLO ops are generally stable, their lowering to device-specific ISA is
  not fully documented, and as a result, precision may vary across different
  hardwares.

  Args:
      mode: The precision to use. Must be a Precision enum. See the StableHLO
        documentation for details on the numerical behavior of each mode:
        https://openxla.org/stablehlo/spec#dot_general

  Yields:
      None
  """

  # TorchDynamo graph-breaks on the opaque pybind11 calls below. Use an
  # explicit break to provide users an actionable message. It'll trigger eager
  # fallback in default `torch.compile` and raise an exception when using
  # `fullgraph=True`. No-op in eager mode.
  # TODO(b/568859422): remove once precision is traceable.
  torch._dynamo.graph_break(
      msg=(
          "`precision` context manager is not yet traceable by TorchDynamo, "
          "so the surrounding frame will fall back to eager execution. "
          "We plan to make it traceable in future releases."
      )
  )

  if mode not in _VALID_PRECISIONS:
    raise ValueError(
        "expected to be one of 'PrecisionConfig.DEFAULT',"
        f" 'PrecisionConfig.HIGH', or 'PrecisionConfig.HIGHEST', got '{mode}'"
    )

  # Push the new state.
  precision_impl._push_precision(mode)  # pylint: disable=protected-access
  try:
    yield
  finally:
    # Guarantee the state is restored even if Python code throws an exception.
    precision_impl._pop_precision()  # pylint: disable=protected-access
